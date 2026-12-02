"""Lazy wiring of real components for the eval CLIs.

Library code in eval/ only depends on tokenwise.core Protocols; the CLIs need real objects, which
are imported here lazily so `import eval.*` never pulls in qdrant / redis / onnx, and a missing
component fails with a clear message instead of an ImportError traceback.
"""

from __future__ import annotations

from typing import Any

from tokenwise.core.config import Settings


class WiringError(RuntimeError):
    pass


def _need(what: str, e: Exception) -> WiringError:
    return WiringError(f"{what} is not available yet ({type(e).__name__}: {e}).")


def load_settings_for_cli(profile: str | None = None) -> Settings:
    from tokenwise.core.config import load_settings

    return load_settings(profile)


def load_documents(settings: Settings) -> list[Any]:
    """Cleaned documents (tokenwise.ingest ParsedDoc: doc_id, source_path, url, title, text)."""
    try:
        from tokenwise.ingest.loader import iter_markdown
        from tokenwise.ingest.parser import parse
    except ImportError as e:
        raise _need("tokenwise.ingest (loader/parser)", e) from e
    raw = settings.corpus.raw_dir
    return [parse(d, settings.corpus.url_base, raw) for d in iter_markdown(raw, settings.corpus.subdirs)]


def make_provider_client(settings: Settings) -> Any:
    """Bare provider client (no limiter / retries / failover) — what recording jobs want."""
    try:
        from tokenwise.llm.provider_client import ProviderRouterClient
    except ImportError as e:
        raise _need("tokenwise.llm.ProviderRouterClient", e) from e
    return ProviderRouterClient(settings)


def make_embedder(settings: Settings) -> Any:
    try:
        from tokenwise.retrieval.embedder import FastEmbedEmbedder
    except ImportError as e:
        raise _need("tokenwise.retrieval.embedder.FastEmbedEmbedder", e) from e
    return FastEmbedEmbedder(settings.retrieval.embed_model, settings.retrieval.query_prefix)


def make_verifier(settings: Settings) -> Any:
    try:
        from tokenwise.cache.verifier import CrossEncoderVerifier
    except ImportError as e:
        raise _need("tokenwise.cache.verifier.CrossEncoderVerifier", e) from e
    c = settings.cache
    return CrossEncoderVerifier(
        c.verifier_model, model_file=c.verifier_model_file, expand=c.verifier_expand_abbreviations
    )


def make_retrieval_fns(settings: Settings) -> tuple[Any, Any, Any]:
    """(embed_query, retrieve, close) against the live Qdrant collection from the manifest."""
    try:
        from tokenwise.retrieval.manifest import read_manifest
        from tokenwise.retrieval.qdrant_store import QdrantStore
    except ImportError as e:
        raise _need("tokenwise.retrieval (manifest / QdrantStore)", e) from e
    r = settings.retrieval
    manifest = read_manifest(r.manifest_path)
    store = QdrantStore(
        settings.qdrant_url, hnsw_m=r.hnsw_m, ef_construct=r.hnsw_ef_construct, search_ef=r.search_ef
    )
    embedder = make_embedder(settings)

    async def embed_query(q: str) -> Any:
        return (await embedder.embed([q], "query"))[0]

    async def retrieve(vec: Any, k: int) -> Any:
        return await store.search(manifest.collection, vec, k)

    return embed_query, retrieve, store.aclose


def benchmark_service_factory() -> Any:
    """`tokenwise.container.make_benchmark_service(cfg, llm, clock)`."""
    try:
        from tokenwise.container import make_benchmark_service
    except ImportError as e:
        raise WiringError(
            "tokenwise.container.make_benchmark_service(cfg, llm, clock) -> QueryService could not be "
            f"imported ({e}). Install the project (`uv sync`) and run from the repo root, or call "
            "eval.run_benchmark.run_benchmark() with your own make_service factory."
        ) from e
    return make_benchmark_service
