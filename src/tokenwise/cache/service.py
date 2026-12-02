"""Redis-backed two-layer cache (L1 exact + L2 semantic with cross-encoder verification)."""

from __future__ import annotations

import logging
import time
from collections.abc import Awaitable, Callable
from typing import TypeVar

import numpy as np
from redis.asyncio import Redis
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import TimeoutError as RedisTimeoutError

from tokenwise.cache._redis import redis_errors
from tokenwise.cache.base import LayeredCache
from tokenwise.cache.exact import ExactCache
from tokenwise.cache.semantic import SemanticIndex
from tokenwise.core.config import CacheCfg
from tokenwise.core.errors import CacheError
from tokenwise.core.models import CacheEntry
from tokenwise.core.protocols import MetricsSink, Verifier

log = logging.getLogger(__name__)
T = TypeVar("T")
_CONN_ERRORS = (RedisConnectionError, RedisTimeoutError, OSError, TimeoutError)


class TwoLayerCache(LayeredCache):
    """Implements `core.protocols.Cache`. All Redis failures surface as `CacheError` (pipeline fails open).

    Use `await TwoLayerCache.create(...)` (or construct + `await cache.init()`) so the vector index exists.

    Circuit breaker: after a connection/timeout failure every operation fails fast with CacheError for
    `breaker_cooldown_s` (default redis-py retries take ~3.7 s per call against a dead server, which would be
    added to every request's latency). `healthy()` always really pings and closes the breaker on success.
    """

    def __init__(
        self,
        redis: Redis,
        cfg: CacheCfg,
        verifier: Verifier | None,
        metrics: MetricsSink | None,
        dim: int = 384,
        namespace: str | None = None,
        breaker_cooldown_s: float = 5.0,
    ):
        super().__init__(cfg, verifier=verifier, metrics=metrics, dim=dim)
        self.redis = redis
        self.namespace = namespace or cfg.namespace
        self.exact = ExactCache(redis, self.namespace, cfg.ttl_s)
        self.semantic = SemanticIndex(redis, self.namespace, dim, cfg)
        self.breaker_cooldown_s = breaker_cooldown_s
        self._open_until = 0.0

    # ------------------------------------------------------------------ breaker
    @property
    def breaker_open(self) -> bool:
        return time.monotonic() < self._open_until

    async def _guard(self, op: str, fn: Callable[[], Awaitable[T]]) -> T:
        if self.breaker_open:
            raise CacheError(f"redis {op} skipped: circuit open after a connection failure")
        try:
            return await fn()
        except CacheError as e:
            if isinstance(e.__cause__, _CONN_ERRORS):
                if not self.breaker_open:
                    log.warning(
                        "cache: redis unreachable, failing fast for %.1fs (%s)", self.breaker_cooldown_s, e
                    )
                self._open_until = time.monotonic() + self.breaker_cooldown_s
            raise

    @classmethod
    async def create(
        cls,
        redis: Redis,
        cfg: CacheCfg,
        verifier: Verifier | None,
        metrics: MetricsSink | None,
        dim: int = 384,
        namespace: str | None = None,
        breaker_cooldown_s: float = 5.0,
    ) -> TwoLayerCache:
        cache = cls(
            redis, cfg, verifier, metrics, dim=dim, namespace=namespace, breaker_cooldown_s=breaker_cooldown_s
        )
        await cache.init()
        return cache

    async def init(self) -> None:
        if self.cfg.enabled and self.cfg.l2_enabled:
            await self._guard("ensure_index", self.semantic.ensure_index)

    # ------------------------------------------------------------------ hooks
    async def _l1_get(self, normalized: str, cv: str, pv: str) -> CacheEntry | None:
        return await self._guard("l1 get", lambda: self.exact.get(normalized, cv, pv))

    async def _l1_put(self, entry: CacheEntry) -> None:
        await self._guard("l1 put", lambda: self.exact.put(entry))

    async def _l2_knn(self, vector: np.ndarray, cv: str, pv: str, k: int) -> list[tuple[CacheEntry, float]]:
        return await self._guard("l2 knn", lambda: self.semantic.knn(vector, cv, pv, k))

    async def _l2_put(self, entry: CacheEntry, vector: np.ndarray) -> None:
        await self._guard("l2 put", lambda: self.semantic.put(entry, vector))

    async def _purge(self, corpus_version: str) -> int:
        l1 = await self._guard("l1 purge", lambda: self.exact.purge_version(corpus_version))
        return l1 + await self._guard("l2 purge", lambda: self.semantic.purge_version(corpus_version))

    async def _clear(self) -> None:
        await self._guard("l1 clear", self.exact.clear)
        await self._guard("l2 clear", self.semantic.clear)
        await self.init()

    async def _ping(self) -> bool:
        with redis_errors("ping"):
            ok = bool(await self.redis.ping())
        if ok:
            self._open_until = 0.0
        return ok

    async def stats(self) -> dict[str, int]:
        return {"l1_keys": await self.exact.count(), "l2_docs": await self.semantic.count()}
