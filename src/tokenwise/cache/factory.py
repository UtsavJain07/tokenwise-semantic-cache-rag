"""Wiring helpers: build the configured cache (and verifier) from Settings."""

from __future__ import annotations

import logging

import numpy as np
from redis.asyncio import Redis
from redis.backoff import NoBackoff
from redis.retry import Retry

from tokenwise.cache.service import TwoLayerCache
from tokenwise.cache.verifier import CrossEncoderVerifier
from tokenwise.core.config import CacheCfg, Settings
from tokenwise.core.models import CacheEntry, CacheLookup
from tokenwise.core.protocols import Cache, MetricsSink, Verifier

log = logging.getLogger(__name__)


class DisabledCache:
    """cache.enabled == False: every lookup misses, nothing is stored, always healthy."""

    async def lookup(
        self, query: str, vector: np.ndarray, corpus_version: str, prompt_version: str
    ) -> CacheLookup:
        return CacheLookup()

    async def store(self, entry: CacheEntry, vector: np.ndarray) -> None:
        return None

    async def invalidate_version(self, corpus_version: str) -> int:
        return 0

    async def clear(self) -> None:
        return None

    async def healthy(self) -> bool:
        return True


def make_redis(
    url: str, *, connect_timeout_s: float = 0.5, timeout_s: float = 1.0, retries: int = 1
) -> Redis:
    """Binary-safe async client tuned to fail fast (redis-py defaults retry ~3.7 s against a dead server)."""
    return Redis.from_url(
        url,
        socket_connect_timeout=connect_timeout_s,
        socket_timeout=timeout_s,
        retry=Retry(NoBackoff(), retries),
        health_check_interval=30,
    )


def build_verifier(cfg: CacheCfg) -> Verifier | None:
    """The configured cross-encoder verifier (lazy: the model loads on first use), or None if disabled."""
    if not (cfg.enabled and cfg.l2_enabled and cfg.verifier_enabled):
        return None
    return CrossEncoderVerifier(
        model_id=cfg.verifier_model,
        model_file=cfg.verifier_model_file,
        expand=cfg.verifier_expand_abbreviations,
        threads=cfg.verifier_threads,  # 2 measured fastest on M1 Pro; leaves cores for the embedder
    )


async def build_cache(
    settings: Settings,
    redis: Redis | str,
    verifier: Verifier | None,
    metrics: MetricsSink,
    namespace: str | None = None,
) -> Cache:
    """`redis` may be a `redis.asyncio.Redis` (binary-safe, no decode_responses needed) or a URL (-> make_redis).
    Pass `verifier=build_verifier(settings.cache)` for the real cross-encoder."""
    cfg = settings.cache
    if not cfg.enabled:
        return DisabledCache()
    if isinstance(redis, str):
        redis = make_redis(redis)
    if cfg.verifier_enabled and verifier is None and cfg.l2_enabled:
        log.warning(
            "cache.verifier_enabled but no verifier given: semantic hits will be accepted on tau alone"
        )
    return await TwoLayerCache.create(
        redis, cfg, verifier, metrics, dim=settings.retrieval.dim, namespace=namespace or cfg.namespace
    )
