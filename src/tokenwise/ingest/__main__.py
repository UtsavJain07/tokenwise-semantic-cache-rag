"""CLI: `uv run python -m tokenwise.ingest [--limit N] [--chunk-tokens N] [--force]`.

Full profile: real QdrantStore + FastEmbedEmbedder. Downloads the corpus first if it is missing.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from typing import Any

import tokenwise  # noqa: F401  (cache env vars)
from tokenwise.core.config import Settings, load_settings
from tokenwise.ingest.corpus import download_corpus, is_complete
from tokenwise.ingest.pipeline import ingest_full
from tokenwise.retrieval.embedder import FastEmbedEmbedder
from tokenwise.retrieval.qdrant_store import QdrantStore


def _settings(profile: str, chunk_tokens: int | None) -> Settings:
    overrides: dict[str, Any] = {}
    if chunk_tokens:
        base = load_settings(profile).chunking
        ratio = base.max_tokens / base.target_tokens
        overrides["chunking"] = {
            "target_tokens": chunk_tokens,
            "max_tokens": int(round(chunk_tokens * ratio)),
        }
    return load_settings(profile, overrides=overrides or None)


async def _run(args: argparse.Namespace) -> int:
    settings = _settings(args.profile, args.chunk_tokens)
    if not is_complete(settings.corpus):
        download_corpus(settings.corpus)
    embedder = FastEmbedEmbedder(
        settings.retrieval.embed_model, settings.retrieval.query_prefix, dim=settings.retrieval.dim
    )
    store = QdrantStore(
        settings.qdrant_url,
        hnsw_m=settings.retrieval.hnsw_m,
        ef_construct=settings.retrieval.hnsw_ef_construct,
        search_ef=settings.retrieval.search_ef,
    )
    try:
        if not await store.healthy():
            print(
                f"qdrant not reachable at {settings.qdrant_url} (docker compose up -d qdrant)",
                file=sys.stderr,
            )
            return 2
        res = await ingest_full(settings, embedder, store, limit=args.limit, force=args.force)
    finally:
        await store.aclose()
        embedder.close()
    s = res.stats
    summary = {
        k: s[k] for k in ("corpus_version", "collection", "n_docs", "n_chunks", "points_in_collection")
    }
    summary |= {"embedding_skipped": s["embedding_skipped"], "durations_s": s["durations_s"]}
    summary |= {"chunk_tokens": s["chunk_tokens"], "max_wordpieces": s["embed_wordpieces"].get("max")}
    print(json.dumps(summary, indent=2))
    print(f"manifest → {settings.retrieval.manifest_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tokenwise.ingest", description="Build the vector index")
    ap.add_argument("--limit", type=int, default=None, help="only ingest the first N documents")
    ap.add_argument("--chunk-tokens", type=int, default=None, help="override chunking.target_tokens")
    ap.add_argument("--force", action="store_true", help="re-embed even if the collection looks complete")
    ap.add_argument("--profile", default="full")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    return asyncio.run(_run(args))


if __name__ == "__main__":
    sys.exit(main())
