"""Shared helpers for cache tests."""

from __future__ import annotations

import numpy as np

from tokenwise.cache import keys
from tokenwise.core.models import CacheEntry, SourceRef, Usage
from tokenwise.core.textutil import normalize_query


def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def rand_unit(rng: np.random.Generator, dim: int = 384) -> np.ndarray:
    return unit(rng.normal(size=dim))


def near(v: np.ndarray, sim: float, rng: np.random.Generator) -> np.ndarray:
    """A unit vector with cosine similarity exactly `sim` to unit vector `v`."""
    w = rng.normal(size=v.shape[0])
    w = w - (w @ v) * v
    w = w / np.linalg.norm(w)
    return unit(sim * v + np.sqrt(max(0.0, 1 - sim**2)) * w)


def make_entry(
    q: str, cv: str = "cv1", pv: str = "v1", answer: str | None = None, intent: str | None = None
) -> CacheEntry:
    n = normalize_query(q)
    return CacheEntry(
        entry_id=keys.entry_id(n, cv, pv),
        query=q,
        normalized_query=n,
        answer=answer or f"answer to {q} [1]",
        sources=[SourceRef(n=1, chunk_id="c1", title="T", url="u", heading_path=[], score=0.9, cited=True)],
        model="gpt-oss-20b",
        tier="t0",
        corpus_version=cv,
        prompt_version=pv,
        created_at=1_700_000_000.0,
        usage=Usage(prompt_tokens=10, completion_tokens=5),
        intent_id=intent,
    )
