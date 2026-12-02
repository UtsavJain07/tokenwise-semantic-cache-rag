"""Corpus version id: changes whenever the source commit, parser, chunking config or embedder changes."""

from __future__ import annotations

from tokenwise.core.config import ChunkingCfg
from tokenwise.core.hashing import canonical_json, sha256_hex


def corpus_version(commit: str, parser_version: str, chunking: ChunkingCfg, embed_model: str) -> str:
    return sha256_hex(commit, parser_version, canonical_json(chunking.model_dump(mode="json")), embed_model)[
        :16
    ]


def collection_name(prefix: str, version: str) -> str:
    return f"{prefix}_{version}"
