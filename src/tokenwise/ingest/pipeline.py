"""Ingestion: load → parse → chunk → embed passages → upsert → manifest (+ stats)."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from tokenwise.core.config import Settings
from tokenwise.core.models import Chunk, IndexManifest
from tokenwise.core.protocols import Embedder, VectorStore
from tokenwise.ingest.chunker import Chunker
from tokenwise.ingest.ids import collection_name, corpus_version
from tokenwise.ingest.loader import iter_markdown
from tokenwise.ingest.parser import ParsedDoc, parse
from tokenwise.retrieval.manifest import write_manifest

log = logging.getLogger(__name__)

EMBED_BATCH = 128


@dataclass
class IngestResult:
    manifest: IndexManifest
    chunks: list[Chunk]
    stats: dict[str, Any] = field(default_factory=dict)


def settings_corpus_version(settings: Settings) -> str:
    return corpus_version(
        settings.corpus.commit,
        settings.corpus.parser_version,
        settings.chunking,
        settings.retrieval.embed_model,
    )


def build_chunks(
    settings: Settings,
    embedder: Embedder | None = None,
    limit: int | None = None,
    raw_dir: Path | None = None,
) -> tuple[list[ParsedDoc], list[Chunk], str]:
    """Load + parse + chunk (CPU only, no I/O besides reading files). Returns (docs, chunks, corpus_version)."""
    raw = Path(raw_dir or settings.corpus.raw_dir)
    cv = settings_corpus_version(settings)
    wp = getattr(embedder, "wordpiece_len", None) if embedder is not None else None
    chunker = Chunker(settings.chunking, wordpiece_len=wp)
    docs: list[ParsedDoc] = []
    chunks: list[Chunk] = []
    for i, raw_doc in enumerate(iter_markdown(raw, settings.corpus.subdirs)):
        if limit is not None and i >= limit:
            break
        pd = parse(raw_doc, settings.corpus.url_base, raw)
        cs = chunker.chunk(pd, cv)
        if not cs:
            continue
        docs.append(pd)
        chunks.extend(cs)
    return docs, chunks, cv


def _percentiles(values: list[int]) -> dict[str, float]:
    if not values:
        return {}
    arr = np.asarray(values)
    qs = {"min": 0, "p5": 5, "p25": 25, "p50": 50, "p75": 75, "p95": 95, "p99": 99, "max": 100}
    out = {k: float(np.percentile(arr, q)) for k, q in qs.items()}
    out["mean"] = float(arr.mean())
    return out


async def ingest(
    settings: Settings,
    embedder: Embedder,
    store: VectorStore,
    limit: int | None = None,
    *,
    force: bool = False,
    raw_dir: Path | None = None,
    write_files: bool = True,
    stats_path: Path | None = None,
) -> IndexManifest:
    """Build (or reuse) the collection for the current corpus_version and write the manifest.

    Idempotent: point ids are uuid5(source_path, position), so re-running upserts the same points. If the
    collection already holds exactly the expected number of points, embedding is skipped unless `force`.
    """
    return (
        await ingest_full(
            settings,
            embedder,
            store,
            limit,
            force=force,
            raw_dir=raw_dir,
            write_files=write_files,
            stats_path=stats_path,
        )
    ).manifest


async def ingest_full(
    settings: Settings,
    embedder: Embedder,
    store: VectorStore,
    limit: int | None = None,
    *,
    force: bool = False,
    raw_dir: Path | None = None,
    write_files: bool = True,
    stats_path: Path | None = None,
) -> IngestResult:
    t0 = time.perf_counter()
    # CPU + file I/O bound: keep the event loop free
    docs, chunks, cv = await asyncio.to_thread(build_chunks, settings, embedder, limit, raw_dir)
    t_chunk = time.perf_counter()
    coll = collection_name(settings.retrieval.collection_prefix, cv)
    log.info("parsed %d docs into %d chunks (cv=%s) in %.1fs", len(docs), len(chunks), cv, t_chunk - t0)

    await store.ensure_collection(coll, embedder.dim)
    existing = await store.count(coll)
    skipped = existing == len(chunks) and not force and len(chunks) > 0
    embed_s = upsert_s = 0.0
    if skipped:
        log.info(
            "collection %s already holds %d points; skipping embedding (use force to redo)", coll, existing
        )
    else:
        # length-sorted batches: the ONNX model pads each batch to its longest member
        by_len = sorted(chunks, key=lambda c: len(c.embed_text()))
        for i in range(0, len(by_len), EMBED_BATCH):
            batch = by_len[i : i + EMBED_BATCH]
            te = time.perf_counter()
            vecs = await embedder.embed([c.embed_text() for c in batch], "passage")
            tu = time.perf_counter()
            await store.upsert(coll, batch, vecs)
            embed_s += tu - te
            upsert_s += time.perf_counter() - tu
            done = min(i + EMBED_BATCH, len(chunks))
            if (i // EMBED_BATCH) % 5 == 0 or done == len(chunks):
                log.info(
                    "embedded+upserted %d/%d chunks (%.0f chunks/s)",
                    done,
                    len(chunks),
                    done / max(embed_s, 1e-9),
                )
    n_points = await store.count(coll)
    total = time.perf_counter() - t0

    manifest = IndexManifest(
        corpus_version=cv,
        collection=coll,
        commit=settings.corpus.commit,
        chunking=settings.chunking.model_dump(mode="json"),
        embed_model=settings.retrieval.embed_model,
        n_docs=len(docs),
        n_chunks=len(chunks),
        created_at=datetime.now(UTC),
    )
    wp = getattr(embedder, "wordpiece_len", None)
    wordpieces = [wp(c.embed_text()) for c in chunks] if wp is not None else []
    stats: dict[str, Any] = {
        "corpus_version": cv,
        "collection": coll,
        "commit": settings.corpus.commit,
        "embed_model": settings.retrieval.embed_model,
        "chunking": settings.chunking.model_dump(mode="json"),
        "limit": limit,
        "n_docs": len(docs),
        "n_chunks": len(chunks),
        "points_in_collection": n_points,
        "points_before": existing,
        "embedding_skipped": skipped,
        "chunks_per_doc": _percentiles(_chunks_per_doc(chunks)),
        "chunk_tokens": _percentiles([c.n_tokens for c in chunks]),
        "embed_wordpieces": _percentiles(wordpieces),
        "n_chunks_under_40_tokens": sum(1 for c in chunks if c.n_tokens < 40),
        "durations_s": {
            "load_parse_chunk": round(t_chunk - t0, 3),
            "embed": round(embed_s, 3),
            "upsert": round(upsert_s, 3),
            "total": round(total, 3),
        },
        "embed_chunks_per_s": round(len(chunks) / embed_s, 1) if embed_s > 0 else None,
    }
    if write_files:
        write_manifest(settings.retrieval.manifest_path, manifest)
        sp = stats_path or (Path(settings.eval.results_dir) / "ingest_stats.json")
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return IngestResult(manifest=manifest, chunks=chunks, stats=stats)


def _chunks_per_doc(chunks: list[Chunk]) -> list[int]:
    counts: dict[str, int] = {}
    for c in chunks:
        counts[c.doc_id] = counts.get(c.doc_id, 0) + 1
    return list(counts.values())
