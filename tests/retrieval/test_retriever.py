from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from tokenwise.core.errors import RetrievalError
from tokenwise.core.models import IndexManifest
from tokenwise.retrieval.manifest import read_manifest, write_manifest
from tokenwise.retrieval.retriever import Retriever
from tokenwise.testing.fakes import FakeEmbedder, InMemoryVectorStore, make_chunk

TEXTS = [
    "A PersistentVolumeClaim requests storage from a PersistentVolume",
    "A Pod is the smallest deployable unit in Kubernetes",
    "Drain a node with kubectl drain before maintenance",
    "A liveness probe restarts a container that is unhealthy",
    "StatefulSets give pods stable network identities",
]


@pytest.fixture
async def indexed() -> tuple[InMemoryVectorStore, FakeEmbedder]:
    store, emb = InMemoryVectorStore(), FakeEmbedder()
    chunks = [make_chunk(i, t) for i, t in enumerate(TEXTS)]
    await store.ensure_collection("c", emb.dim)
    await store.upsert("c", chunks, await emb.embed([c.embed_text() for c in chunks], "passage"))
    return store, emb


async def test_retrieve_top_k_ranked(indexed) -> None:  # noqa: ANN001
    store, emb = indexed
    r = Retriever(store, "c", top_k=3)
    q = (await emb.embed(["liveness probe restarts container"], "query"))[0]
    hits = await r.retrieve(q)
    assert len(hits) == 3
    assert hits[0].chunk.text == TEXTS[3]
    assert [h.rank for h in hits] == [1, 2, 3]
    assert hits[0].score >= hits[1].score >= hits[2].score


async def test_retrieve_k_override_and_zero(indexed) -> None:  # noqa: ANN001
    store, emb = indexed
    r = Retriever(store, "c", top_k=2)
    q = (await emb.embed(["pod"], "query"))[0]
    assert len(await r.retrieve(q, k=5)) == 5
    assert await r.retrieve(q, k=0) == []


async def test_retrieve_accepts_2d_vector(indexed) -> None:  # noqa: ANN001
    store, emb = indexed
    q = await emb.embed(["drain a node"], "query")  # shape (1, dim)
    hits = await Retriever(store, "c", 1).retrieve(q)
    assert hits[0].chunk.text == TEXTS[2]


async def test_empty_collection() -> None:
    assert await Retriever(InMemoryVectorStore(), "missing", 4).retrieve(np.ones(384, dtype=np.float32)) == []


async def test_store_errors_wrapped() -> None:
    class Broken(InMemoryVectorStore):
        async def search(self, name, vector, k):  # noqa: ANN001, ANN201
            raise ConnectionError("down")

    with pytest.raises(RetrievalError):
        await Retriever(Broken(), "c", 4).retrieve(np.ones(8, dtype=np.float32))


def test_manifest_roundtrip(tmp_path: Path) -> None:
    m = IndexManifest(
        corpus_version="abc",
        collection="tw_chunks_abc",
        commit="sha",
        chunking={"target_tokens": 350},
        embed_model="BAAI/bge-small-en-v1.5",
        n_docs=2,
        n_chunks=10,
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    p = tmp_path / "deep" / "manifest.json"
    write_manifest(p, m)
    assert read_manifest(p) == m
    assert not p.with_suffix(".json.tmp").exists()


def test_read_missing_manifest(tmp_path: Path) -> None:
    with pytest.raises(RetrievalError, match="tokenwise.ingest"):
        read_manifest(tmp_path / "nope.json")
