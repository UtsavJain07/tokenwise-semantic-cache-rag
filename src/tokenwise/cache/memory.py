"""In-memory two-layer cache with exactly the Redis cache's semantics (dict + numpy brute-force KNN).

Used by unit tests, offline tau / verifier-threshold tuning and replay benchmarks (pass a FakeClock so TTLs
follow virtual time).
"""

from __future__ import annotations

import numpy as np

from tokenwise.cache import keys
from tokenwise.cache.base import LayeredCache
from tokenwise.cache.semantic import as_vector_bytes
from tokenwise.core.clock import SystemClock
from tokenwise.core.config import CacheCfg
from tokenwise.core.models import CacheEntry
from tokenwise.core.protocols import Clock, MetricsSink, Verifier
from tokenwise.core.textutil import normalize_query


class InMemoryCache(LayeredCache):
    def __init__(
        self,
        cfg: CacheCfg,
        verifier: Verifier | None = None,
        dim: int = 384,
        metrics: MetricsSink | None = None,
        clock: Clock | None = None,
    ):
        super().__init__(cfg, verifier=verifier, metrics=metrics, dim=dim)
        self.clock: Clock = clock or SystemClock()
        # key -> (entry, expires_at)
        self._l1: dict[tuple[str, str, str], tuple[CacheEntry, float]] = {}
        # entry_id -> (entry, unit vector, expires_at)
        self._l2: dict[str, tuple[CacheEntry, np.ndarray, float]] = {}

    def _expires(self) -> float:
        return self.clock.now() + max(1, int(self.cfg.ttl_s))

    def _alive(self, expires_at: float) -> bool:
        return self.clock.now() < expires_at

    @staticmethod
    def _unit(vector: np.ndarray, dim: int) -> np.ndarray:
        v = np.frombuffer(as_vector_bytes(vector, dim), dtype="<f4").astype(np.float32)
        return v / np.linalg.norm(v)

    # ------------------------------------------------------------------ hooks
    async def _l1_get(self, normalized: str, cv: str, pv: str) -> CacheEntry | None:
        item = self._l1.get((cv, pv, normalized))
        if item is None:
            return None
        if not self._alive(item[1]):
            del self._l1[(cv, pv, normalized)]
            return None
        return item[0]

    async def _l1_put(self, entry: CacheEntry) -> None:
        key = (entry.corpus_version, entry.prompt_version, normalize_query(entry.query))
        self._l1[key] = (entry, self._expires())

    async def _l2_knn(self, vector: np.ndarray, cv: str, pv: str, k: int) -> list[tuple[CacheEntry, float]]:
        q = self._unit(vector, self.dim)
        live = []
        for eid, (entry, vec, exp) in list(self._l2.items()):
            if not self._alive(exp):
                del self._l2[eid]
            elif entry.corpus_version == cv and entry.prompt_version == pv:
                live.append((entry, vec))
        if not live or k <= 0:
            return []
        sims = np.stack([v for _, v in live]) @ q
        order = np.argsort(-sims, kind="stable")[:k]
        return [(live[i][0], float(sims[i])) for i in order]

    async def _l2_put(self, entry: CacheEntry, vector: np.ndarray) -> None:
        vec = self._unit(vector, self.dim)
        eid = keys.entry_id(normalize_query(entry.query), entry.corpus_version, entry.prompt_version)
        self._l2[eid] = (entry, vec, self._expires())

    async def _purge(self, corpus_version: str) -> int:
        l1 = [k for k in self._l1 if k[0] == corpus_version]
        l2 = [k for k, (e, _, _) in self._l2.items() if e.corpus_version == corpus_version]
        for k in l1:
            del self._l1[k]
        for k in l2:
            del self._l2[k]
        return len(l1) + len(l2)

    async def _clear(self) -> None:
        self._l1.clear()
        self._l2.clear()

    async def _ping(self) -> bool:
        return True

    def __len__(self) -> int:
        return len(self._l2)
