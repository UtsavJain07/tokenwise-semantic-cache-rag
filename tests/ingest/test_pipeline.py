from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.conftest import ROOT
from tests.ingest.conftest import FIXTURE_REPO
from tokenwise.core.config import Settings, load_settings
from tokenwise.ingest.ids import collection_name
from tokenwise.ingest.pipeline import build_chunks, ingest, ingest_full, settings_corpus_version
from tokenwise.retrieval.manifest import read_manifest
from tokenwise.testing.fakes import FakeEmbedder, InMemoryVectorStore


@pytest.fixture
def fx_settings(tmp_path: Path) -> Settings:
    return load_settings(
        "test",
        config_dir=ROOT / "config",
        overrides={
            "corpus": {"raw_dir": str(FIXTURE_REPO)},
            "retrieval": {"manifest_path": str(tmp_path / "index" / "manifest.json")},
            "eval": {"results_dir": str(tmp_path / "results")},
        },
    )


async def test_ingest_end_to_end_with_fakes(fx_settings: Settings, tmp_path: Path) -> None:
    emb, store = FakeEmbedder(), InMemoryVectorStore()
    m = await ingest(fx_settings, emb, store)
    cv = settings_corpus_version(fx_settings)
    assert m.corpus_version == cv
    assert m.collection == collection_name(fx_settings.retrieval.collection_prefix, cv)
    assert m.n_docs == 3 and m.n_chunks >= 3
    assert await store.count(m.collection) == m.n_chunks
    assert all(kind == "passage" for _, kind in emb.calls)
    # manifest + stats written
    assert read_manifest(fx_settings.retrieval.manifest_path) == m
    stats = json.loads((tmp_path / "results" / "ingest_stats.json").read_text())
    assert stats["n_chunks"] == m.n_chunks and stats["chunk_tokens"]["max"] <= fx_settings.chunking.max_tokens
    assert set(stats["durations_s"]) == {"load_parse_chunk", "embed", "upsert", "total"}


async def test_ingest_is_idempotent(fx_settings: Settings) -> None:
    emb, store = FakeEmbedder(), InMemoryVectorStore()
    m1 = await ingest(fx_settings, emb, store)
    n_calls = len(emb.calls)
    m2 = await ingest(fx_settings, emb, store)
    assert (m1.collection, m1.n_chunks) == (m2.collection, m2.n_chunks)
    assert await store.count(m1.collection) == m1.n_chunks
    assert len(emb.calls) == n_calls, "complete collection → embedding skipped"
    r3 = await ingest_full(fx_settings, emb, store, force=True)
    assert len(emb.calls) > n_calls and await store.count(m1.collection) == m1.n_chunks
    assert r3.stats["embedding_skipped"] is False


async def test_ingest_limit(fx_settings: Settings) -> None:
    m = await ingest(fx_settings, FakeEmbedder(), InMemoryVectorStore(), limit=1, write_files=False)
    assert m.n_docs == 1
    assert not Path(fx_settings.retrieval.manifest_path).exists()  # noqa: ASYNC240


def test_build_chunks_uses_wordpiece_len(fx_settings: Settings) -> None:
    class WP(FakeEmbedder):
        def __init__(self) -> None:
            super().__init__()
            self.n = 0

        def wordpiece_len(self, s: str) -> int:
            self.n += 1
            return len(s.split())

    e = WP()
    docs, chunks, cv = build_chunks(fx_settings, e)
    assert e.n > 0 and len(docs) == 3 and all(c.corpus_version == cv for c in chunks)
    # search over the fake index finds the doc that mentions the word
    assert any("Zsh completion" in c.text for c in chunks)
