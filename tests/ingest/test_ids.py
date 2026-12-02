from __future__ import annotations

from tokenwise.core.config import ChunkingCfg
from tokenwise.core.hashing import canonical_json, sha256_hex
from tokenwise.ingest.ids import collection_name, corpus_version

C = "bf999f0184431d6fd0908b8f8340ddf42fc4e6a6"
M = "BAAI/bge-small-en-v1.5"


def test_corpus_version_formula_and_stability() -> None:
    cfg = ChunkingCfg()
    v = corpus_version(C, "p1", cfg, M)
    assert v == sha256_hex(C, "p1", canonical_json(cfg.model_dump(mode="json")), M)[:16]
    assert len(v) == 16 and v == corpus_version(C, "p1", ChunkingCfg(), M)


def test_corpus_version_changes_with_any_input() -> None:
    base = corpus_version(C, "p1", ChunkingCfg(), M)
    assert corpus_version("deadbeef", "p1", ChunkingCfg(), M) != base
    assert corpus_version(C, "p2", ChunkingCfg(), M) != base
    assert corpus_version(C, "p1", ChunkingCfg(target_tokens=200), M) != base
    assert corpus_version(C, "p1", ChunkingCfg(), "other/model") != base


def test_collection_name() -> None:
    assert collection_name("tw_chunks", "abc") == "tw_chunks_abc"


def test_settings_corpus_version(settings) -> None:  # noqa: ANN001
    from tokenwise.ingest.pipeline import settings_corpus_version

    assert settings_corpus_version(settings) == corpus_version(
        settings.corpus.commit,
        settings.corpus.parser_version,
        settings.chunking,
        settings.retrieval.embed_model,
    )
