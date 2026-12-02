"""Backend-independent two-layer lookup logic shared by the Redis cache and the in-memory cache.

lookup(query, vec, cv, pv):
  1. L1 exact on normalize_query(query)                      -> hit(layer="exact")
  2. L2 KNN(k=knn_k) restricted to (cv, pv)                    -> candidates, best first
  3. keep sim >= tau (others: RejectedCandidate "below_tau")
  4. verifier (if cfg.verifier_enabled and a verifier is set) scores (query, candidate.query) for all kept
     candidates in ONE batch; the first (most similar) with score >= verifier_threshold is the hit;
     the ones before it are RejectedCandidate "verifier".
Metrics: record_cache(layer in {"exact","semantic"}, outcome in {"hit","miss","rejected","error"}).
"rejected" = at least one candidate passed tau but the verifier refused all of them.
"""

from __future__ import annotations

import abc
import logging
import time

import numpy as np

from tokenwise.core.config import CacheCfg
from tokenwise.core.errors import CacheError
from tokenwise.core.models import CacheEntry, CacheHit, CacheLookup, RejectedCandidate
from tokenwise.core.protocols import MetricsSink, Verifier
from tokenwise.core.textutil import normalize_query

log = logging.getLogger(__name__)


class _NoMetrics:
    def record_cache(self, layer: str, outcome: str) -> None:
        return None


def _ms(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000.0


class LayeredCache(abc.ABC):
    """Implements the core `Cache` protocol on top of five backend hooks."""

    def __init__(
        self,
        cfg: CacheCfg,
        verifier: Verifier | None = None,
        metrics: MetricsSink | None = None,
        dim: int = 384,
    ):
        self.cfg = cfg
        self.verifier = verifier
        self.metrics: MetricsSink | _NoMetrics = metrics if metrics is not None else _NoMetrics()
        self.dim = dim

    # ------------------------------------------------------------------ backend hooks
    @abc.abstractmethod
    async def _l1_get(self, normalized: str, cv: str, pv: str) -> CacheEntry | None: ...

    @abc.abstractmethod
    async def _l1_put(self, entry: CacheEntry) -> None: ...

    @abc.abstractmethod
    async def _l2_knn(
        self, vector: np.ndarray, cv: str, pv: str, k: int
    ) -> list[tuple[CacheEntry, float]]: ...

    @abc.abstractmethod
    async def _l2_put(self, entry: CacheEntry, vector: np.ndarray) -> None: ...

    @abc.abstractmethod
    async def _purge(self, corpus_version: str) -> int: ...

    @abc.abstractmethod
    async def _clear(self) -> None: ...

    @abc.abstractmethod
    async def _ping(self) -> bool: ...

    # ------------------------------------------------------------------ helpers
    @property
    def verifying(self) -> bool:
        return bool(self.cfg.verifier_enabled and self.verifier is not None)

    def _record(self, layer: str, outcome: str) -> None:
        try:
            self.metrics.record_cache(layer, outcome)
        except Exception:  # metrics must never break the cache
            log.exception("metrics.record_cache failed")

    # ------------------------------------------------------------------ Cache protocol
    async def lookup(
        self, query: str, vector: np.ndarray, corpus_version: str, prompt_version: str
    ) -> CacheLookup:
        t0 = time.perf_counter()
        if not self.cfg.enabled:
            return CacheLookup()
        normalized = normalize_query(query)

        if self.cfg.l1_enabled:
            try:
                entry = await self._l1_get(normalized, corpus_version, prompt_version)
            except CacheError:
                self._record("exact", "error")
                raise
            if entry is not None:
                self._record("exact", "hit")
                return CacheLookup(
                    hit=CacheHit(layer="exact", entry=entry, similarity=1.0), lookup_ms=_ms(t0)
                )
            self._record("exact", "miss")

        if not self.cfg.l2_enabled:
            return CacheLookup(lookup_ms=_ms(t0))

        try:
            found = await self._l2_knn(vector, corpus_version, prompt_version, self.cfg.knn_k)
        except CacheError:
            self._record("semantic", "error")
            raise

        rejected: list[RejectedCandidate] = []
        kept: list[tuple[CacheEntry, float]] = []
        for entry, sim in found:
            if entry.corpus_version != corpus_version or entry.prompt_version != prompt_version:
                rejected.append(_rej(entry, sim, "version"))
            elif sim < self.cfg.tau:
                rejected.append(_rej(entry, sim, "below_tau"))
            else:
                kept.append((entry, sim))

        hit: CacheHit | None = None
        verify_ms = 0.0
        if kept and not self.verifying:
            entry, sim = kept[0]
            hit = CacheHit(layer="semantic", entry=entry, similarity=sim)
        elif kept:
            tv = time.perf_counter()
            try:
                scores = await self.verifier.score([(query, e.query) for e, _ in kept])  # type: ignore[union-attr]
            except Exception as e:
                self._record("semantic", "error")
                raise CacheError(f"verifier failed: {type(e).__name__}: {e}") from e
            verify_ms = _ms(tv)
            for (entry, sim), score in zip(kept, scores, strict=True):
                if score >= self.cfg.verifier_threshold:
                    hit = CacheHit(layer="semantic", entry=entry, similarity=sim, verifier_score=float(score))
                    break
                rejected.append(_rej(entry, sim, "verifier", float(score)))

        if hit is not None:
            outcome = "hit"
        elif kept:
            outcome = "rejected"
        else:
            outcome = "miss"
        self._record("semantic", outcome)
        return CacheLookup(
            hit=hit, candidates=len(found), rejected=rejected, lookup_ms=_ms(t0), verify_ms=verify_ms
        )

    async def store(self, entry: CacheEntry, vector: np.ndarray) -> None:
        if not self.cfg.enabled:
            return
        if self.cfg.l2_enabled:  # validate the vector first so a bad vector writes nothing
            await self._l2_put(entry, vector)
        if self.cfg.l1_enabled:
            await self._l1_put(entry)

    async def invalidate_version(self, corpus_version: str) -> int:
        return await self._purge(corpus_version)

    async def clear(self) -> None:
        await self._clear()

    async def healthy(self) -> bool:
        try:
            return await self._ping()
        except Exception:
            return False


def _rej(entry: CacheEntry, sim: float, reason: str, score: float | None = None) -> RejectedCandidate:
    return RejectedCandidate(
        entry_id=entry.entry_id,
        query=entry.query,
        similarity=float(sim),
        reason=reason,  # type: ignore[arg-type]
        verifier_score=score,
    )
