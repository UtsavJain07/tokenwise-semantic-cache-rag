"""Router test helpers (imported by the test modules)."""

from __future__ import annotations

import numpy as np

from tokenwise.core.models import QueryOptions, RetrievedChunk, RoutingContext
from tokenwise.testing.fakes import make_chunk

EASY_Q = "What is a Pod?"
HARD_Q = "Why is my StatefulSet pod stuck Pending after draining a node, and how is that different from a Deployment?"


def word_tokens(text: str) -> int:
    return len(text.split())


def retrieved(scores: list[float], docs: list[str] | None = None) -> list[RetrievedChunk]:
    docs = docs or [f"content/en/docs/test/d{i}.md" for i in range(len(scores))]
    return [
        RetrievedChunk(
            chunk=make_chunk(i, f"chunk {i} text", title=f"T{i}", source_path=docs[i]), score=s, rank=i + 1
        )
        for i, s in enumerate(scores)
    ]


def confident() -> list[RetrievedChunk]:
    """One strong, clearly-best match, mostly from one doc."""
    return retrieved([0.88, 0.74, 0.72, 0.70], ["a.md", "a.md", "a.md", "b.md"])


def diffuse() -> list[RetrievedChunk]:
    """Flat, mediocre scores spread over four docs."""
    return retrieved([0.66, 0.65, 0.64, 0.63])


def ctx(query: str, chunks: list[RetrievedChunk] | None = None, **opts: object) -> RoutingContext:
    v = np.zeros(384, dtype=np.float32)
    v[0] = 1.0
    return RoutingContext(query=query, query_vec=v, retrieved=chunks or [], options=QueryOptions(**opts))


def synthetic_training_frame(n: int = 120, seed: int = 0, noise: float = 0.0):  # noqa: ANN201
    """Separable synthetic data: 'hard' rows (troubleshoot cue, long, weak retrieval) are small_ok=0."""
    import pandas as pd

    from tokenwise.router.features import FEATURE_NAMES

    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        hard = i % 2 == 0
        f = {name: 0.0 for name in FEATURE_NAMES}
        f.update(
            q_tokens=float(rng.integers(20, 40) if hard else rng.integers(3, 12)),
            q_words=float(rng.integers(15, 30) if hard else rng.integers(3, 9)),
            n_clauses=float(rng.integers(2, 4) if hard else 1),
            n_qmarks=1.0,
            cue_troubleshoot=1.0 if hard else 0.0,
            cue_what_is=0.0 if hard else 1.0,
            multi_entity=float(rng.integers(2, 4) if hard else 1),
            top1=float(rng.uniform(0.55, 0.7) if hard else rng.uniform(0.75, 0.92)),
            gap12=float(rng.uniform(0.0, 0.02) if hard else rng.uniform(0.05, 0.15)),
            mean_topk=float(rng.uniform(0.5, 0.65)),
            n_distinct_docs=float(rng.integers(3, 5) if hard else rng.integers(1, 3)),
            top_doc_share=float(rng.uniform(0.25, 0.5) if hard else rng.uniform(0.5, 1.0)),
        )
        y = 0 if hard else 1
        if noise and rng.random() < noise:
            y = 1 - y
        rows.append({"qid": f"q{i}", "split": "train" if i < int(n * 0.9) else "test", **f, "small_ok": y})
    return pd.DataFrame(rows)
