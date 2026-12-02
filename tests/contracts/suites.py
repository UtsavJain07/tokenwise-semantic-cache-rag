"""Reusable contract suites. Every implementation of a Protocol must pass its suite.

Usage in a test module:
    from tests.contracts.suites import vector_store_contract
    async def test_my_store(): await vector_store_contract(MyStore(...), collection="tw_test_x")
"""

from __future__ import annotations

import numpy as np

from tokenwise.core.models import (
    CacheEntry,
    ChatMessage,
    LLMRequest,
    LLMResponse,
    RequestLogRow,
    SourceRef,
    StreamChunk,
    Usage,
)
from tokenwise.core.protocols import Cache, LLMClient, RequestLog, VectorStore
from tokenwise.core.textutil import normalize_query
from tokenwise.testing.fakes import make_chunk


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


async def llm_client_contract(client: LLMClient, model: str) -> None:
    req = LLMRequest(model=model, messages=(ChatMessage(role="user", content="Say hi"),), max_tokens=32)
    resp = await client.complete(req)
    assert isinstance(resp, LLMResponse)
    assert isinstance(resp.text, str)
    assert resp.usage.prompt_tokens >= 0 and resp.usage.completion_tokens >= 0
    chunks: list[StreamChunk] = [c async for c in client.stream(req)]
    assert chunks, "stream must yield at least the final chunk"
    finals = [c for c in chunks if c.final is not None]
    assert len(finals) == 1 and chunks[-1].final is not None, "exactly one final chunk, and it is last"
    streamed = "".join(c.delta for c in chunks)
    assert streamed == chunks[-1].final.text


async def vector_store_contract(store: VectorStore, collection: str, dim: int = 8) -> None:
    await store.ensure_collection(collection, dim)
    await store.ensure_collection(collection, dim)  # idempotent
    rng = np.random.default_rng(0)
    chunks = [make_chunk(i, f"text {i}") for i in range(5)]
    vecs = np.stack([_unit(rng.normal(size=dim)) for _ in chunks])
    assert await store.upsert(collection, chunks, vecs) == 5
    await store.upsert(collection, chunks, vecs)  # same ids → no duplicates
    assert await store.count(collection) == 5
    hits = await store.search(collection, vecs[2], k=3)
    assert hits[0].chunk.id == chunks[2].id
    assert abs(hits[0].score - 1.0) < 1e-3
    assert [h.rank for h in hits] == [1, 2, 3]
    assert hits[0].score >= hits[1].score >= hits[2].score
    assert hits[0].chunk == chunks[2]  # payload round-trips exactly
    assert await store.healthy()


def _entry(q: str, cv: str = "cv1", pv: str = "v1") -> CacheEntry:
    n = normalize_query(q)
    return CacheEntry(
        entry_id=f"e-{abs(hash((n, cv, pv)))}",
        query=q,
        normalized_query=n,
        answer=f"answer to {q} [1]",
        sources=[SourceRef(n=1, chunk_id="c1", title="T", url="u", heading_path=[], score=0.9, cited=True)],
        model="gpt-oss-20b",
        tier="t0",
        corpus_version=cv,
        prompt_version=pv,
        created_at=0.0,
        usage=Usage(prompt_tokens=10, completion_tokens=5),
    )


async def cache_contract(cache: Cache, dim: int = 384) -> None:
    """Assumes semantic layer enabled with tau <= 0.99 and a verifier that accepts identical texts."""
    await cache.clear()
    rng = np.random.default_rng(1)
    v = _unit(rng.normal(size=dim))
    miss = await cache.lookup("How do I create a pod?", v, "cv1", "v1")
    assert miss.hit is None
    e = _entry("How do I create a pod?")
    await cache.store(e, v)
    exact = await cache.lookup("  how do I create a POD ", v, "cv1", "v1")
    assert exact.hit is not None and exact.hit.layer == "exact"
    assert exact.hit.entry.answer == e.answer
    # same vector, different text → semantic layer
    sem = await cache.lookup("Creating a pod: how?", v, "cv1", "v1")
    assert sem.hit is not None and sem.hit.layer == "semantic" and sem.hit.similarity is not None
    # other corpus version → miss
    other = await cache.lookup("How do I create a pod?", v, "cv2", "v1")
    assert other.hit is None
    # orthogonal vector → miss
    w = _unit(rng.normal(size=dim))
    w = _unit(w - (w @ v) * v)
    far = await cache.lookup("Totally different question", w, "cv1", "v1")
    assert far.hit is None
    await cache.clear()
    assert (await cache.lookup("How do I create a pod?", v, "cv1", "v1")).hit is None
    assert await cache.healthy()


async def request_log_contract(log: RequestLog) -> None:
    for i in range(3):
        await log.write(RequestLogRow(request_id=f"r{i}", ts=100.0 + i, query=f"q{i}", path="llm"))
    recent = await log.recent(2)
    assert [r.request_id for r in recent] == ["r2", "r1"], "recent() is newest-first"
    since = await log.since(101.0)
    assert {r.request_id for r in since} == {"r1", "r2"}
