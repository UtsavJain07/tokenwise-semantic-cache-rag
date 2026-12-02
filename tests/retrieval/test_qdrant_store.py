from __future__ import annotations

import uuid

import numpy as np
import pytest

from tests.contracts.suites import vector_store_contract
from tokenwise.core.errors import RetrievalError
from tokenwise.retrieval.qdrant_store import QdrantStore
from tokenwise.testing.fakes import make_chunk

pytestmark = pytest.mark.integration


@pytest.fixture
async def store_and_name():
    store = QdrantStore("http://localhost:6333", batch_size=2)
    name = f"tw_test_{uuid.uuid4().hex[:12]}"
    yield store, name
    await store.delete_collection(name)
    await store.aclose()


async def test_qdrant_store_contract(store_and_name) -> None:  # noqa: ANN001
    store, name = store_and_name
    await vector_store_contract(store, collection=name)


async def test_payload_round_trip_and_batches(store_and_name) -> None:  # noqa: ANN001
    store, name = store_and_name
    await store.ensure_collection(name, 4)
    chunks = [make_chunk(i, f"t{i}", heading_path=["H2", f"H3-{i}"]) for i in range(5)]  # 3 batches of 2
    vecs = np.eye(5, 4, dtype=np.float32) + 0.01
    assert await store.upsert(name, chunks, vecs) == 5
    assert await store.count(name) == 5
    hits = await store.search(name, vecs[4], k=5)
    assert hits[0].chunk == chunks[4] and hits[0].chunk.heading_path == ["H2", "H3-4"]
    assert name in await store.list_collections()


async def test_dim_mismatch_and_bad_input(store_and_name) -> None:  # noqa: ANN001
    store, name = store_and_name
    await store.ensure_collection(name, 4)
    with pytest.raises(RetrievalError):
        await store.ensure_collection(name, 8)
    with pytest.raises(RetrievalError):
        await store.upsert(name, [make_chunk(0, "x")], np.zeros((2, 4), dtype=np.float32))


async def test_count_missing_collection_and_health() -> None:
    store = QdrantStore("http://localhost:6333")
    try:
        assert await store.count(f"tw_test_missing_{uuid.uuid4().hex[:8]}") == 0
        assert await store.healthy()
    finally:
        await store.aclose()


async def test_unhealthy_when_unreachable() -> None:
    store = QdrantStore("http://127.0.0.1:1", timeout=1, check_compatibility=False)
    try:
        assert not await store.healthy()
        with pytest.raises(RetrievalError):
            await store.search("x", np.ones(4, dtype=np.float32), 1)
    finally:
        await store.aclose()
