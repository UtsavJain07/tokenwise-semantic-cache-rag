"""Composition root: builds every real component from Settings and wires them into a Pipeline.

Overrides exist for tests and benchmarks (fake/replay LLMs, virtual clocks, isolated cache namespaces,
private metric registries).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from tokenwise.core.clock import SystemClock
from tokenwise.core.config import Settings
from tokenwise.core.models import IndexManifest
from tokenwise.core.protocols import (
    Cache,
    Clock,
    Embedder,
    LLMClient,
    MetricsSink,
    QuotaView,
    RequestLog,
    Router,
    VectorStore,
)
from tokenwise.pipeline import Pipeline

log = logging.getLogger("tokenwise.container")


@dataclass
class Container:
    settings: Settings
    clock: Clock
    embedder: Embedder
    store: VectorStore
    llm: LLMClient
    quota: QuotaView
    cache: Cache
    router: Router
    metrics: MetricsSink
    request_log: RequestLog
    manifest: IndexManifest
    pipeline: Pipeline
    closers: list[Any] = field(default_factory=list)


async def build_container(
    settings: Settings,
    *,
    llm_inner: LLMClient | None = None,
    clock: Clock | None = None,
    cache_namespace: str | None = None,
    metrics: MetricsSink | None = None,
    request_log: RequestLog | None = None,
    embedder: Embedder | None = None,
    store: VectorStore | None = None,
    cache: Cache | None = None,
    manifest: IndexManifest | None = None,
    use_redis_quota: bool = True,
) -> Container:
    from tokenwise.cache.factory import build_cache, build_verifier, make_redis
    from tokenwise.cache.policy import DefaultWritePolicy
    from tokenwise.llm.accounting import Accountant
    from tokenwise.llm.ratelimit import LimiterRegistry, MemoryDailyCounter, RedisDailyCounter
    from tokenwise.llm.resilient import ResilientLLMClient
    from tokenwise.llm.tokens import TokenEstimator
    from tokenwise.observability.metrics import PrometheusMetrics
    from tokenwise.observability.request_log import SqliteRequestLog
    from tokenwise.retrieval.embedder import FastEmbedEmbedder
    from tokenwise.retrieval.manifest import read_manifest
    from tokenwise.retrieval.qdrant_store import QdrantStore
    from tokenwise.retrieval.retriever import Retriever
    from tokenwise.router.cascade import CascadeEscalator
    from tokenwise.router.policy import build_router

    clock = clock or SystemClock()
    closers: list[Any] = []

    metrics = metrics or PrometheusMetrics()
    if request_log is None:
        rl = SqliteRequestLog(settings.observability.request_log_path)
        await rl.start()
        request_log = rl
        closers.append(rl)

    embedder = embedder or FastEmbedEmbedder(settings.retrieval.embed_model, settings.retrieval.query_prefix)
    if store is None:
        store = QdrantStore(
            settings.qdrant_url,
            hnsw_m=settings.retrieval.hnsw_m,
            ef_construct=settings.retrieval.hnsw_ef_construct,
            search_ef=settings.retrieval.search_ef,
        )
        closers.append(store)
    manifest = manifest or read_manifest(settings.retrieval.manifest_path)
    retriever = Retriever(store, manifest.collection, settings.retrieval.top_k)

    redis = make_redis(settings.redis_url)
    closers.append(redis)

    # LLM stack: provider clients (or an injected inner client) behind limiter + retries + failover
    estimator = TokenEstimator(settings)
    daily = (
        RedisDailyCounter(redis) if (use_redis_quota and not clock.is_virtual) else MemoryDailyCounter(clock)
    )
    limiter = LimiterRegistry(settings, clock, daily)
    if llm_inner is None:
        from tokenwise.llm.provider_client import ProviderRouterClient

        llm_inner = ProviderRouterClient(settings, clock)
        closers.append(llm_inner)
    llm = ResilientLLMClient(llm_inner, limiter, estimator, settings, clock, metrics)

    if cache is None:
        verifier = build_verifier(settings.cache)
        if verifier is not None:
            await verifier.warmup()  # first model load takes ~18 s; do it at startup, not on a request
            closers.append(verifier)
        cache = await build_cache(settings, redis, verifier, metrics, namespace=cache_namespace)

    router = build_router(settings, limiter, estimator.count)
    escalator = CascadeEscalator(settings)

    pipeline = Pipeline(
        settings=settings,
        embedder=embedder,
        retriever=retriever,
        llm=llm,
        cache=cache,
        write_policy=DefaultWritePolicy(settings.cache),
        router=router,
        escalator=escalator,
        quota=limiter,
        accountant=Accountant(settings),
        count_tokens=estimator.count,
        metrics=metrics,
        request_log=request_log,
        manifest=manifest,
        clock=clock,
        vector_store=store,
    )
    return Container(
        settings=settings,
        clock=clock,
        embedder=embedder,
        store=store,
        llm=llm,
        quota=limiter,
        cache=cache,
        router=router,
        metrics=metrics,
        request_log=request_log,
        manifest=manifest,
        pipeline=pipeline,
        closers=closers,
    )


_BENCH_SHARED: dict[str, Any] = {}


async def make_benchmark_service(cfg: Any, llm: LLMClient, clock: Clock) -> Pipeline:
    """Pipeline for replay benchmarks (eval.run_benchmark): replayed LLM + virtual clock + in-memory cache.

    * failover chains are disabled (only the benchmarked tiers have recordings) and the limiter is allowed
      to queue for long, so free-tier TPM pressure shows up as simulated wait time instead of failovers;
    * the cache is an InMemoryCache on the virtual clock (TTL follows simulated time), namespaced per run;
    * embedder, vector store and verifier are shared across benchmark runs (loaded once).
    """
    from tokenwise.cache.factory import build_verifier
    from tokenwise.cache.memory import InMemoryCache
    from tokenwise.cache.policy import DefaultWritePolicy
    from tokenwise.core.config import load_settings
    from tokenwise.llm.accounting import Accountant
    from tokenwise.llm.ratelimit import LimiterRegistry, MemoryDailyCounter
    from tokenwise.llm.resilient import ResilientLLMClient
    from tokenwise.llm.tokens import TokenEstimator
    from tokenwise.observability.metrics import PrometheusMetrics
    from tokenwise.retrieval.embedder import FastEmbedEmbedder
    from tokenwise.retrieval.manifest import read_manifest
    from tokenwise.retrieval.qdrant_store import QdrantStore
    from tokenwise.retrieval.retriever import Retriever
    from tokenwise.router.cascade import CascadeEscalator
    from tokenwise.router.policy import build_router
    from tokenwise.testing.fakes import InMemoryRequestLog

    overrides: dict[str, Any] = {
        "router": {"mode": cfg.router_mode, "quota_aware": False},
        "cache": {
            "enabled": cfg.cache_enabled,
            "verifier_enabled": cfg.verifier_enabled,
            "namespace": cfg.cache_namespace,
        },
        "failover": {"chains": {}},
        "limiter": {"max_queue_wait_s": 3600.0},
    }
    if cfg.fixed_tier:
        overrides["router"]["fixed_tier"] = cfg.fixed_tier
    if cfg.tau is not None:
        overrides["cache"]["tau"] = cfg.tau
    settings = load_settings(overrides=overrides)
    settings.failover.chains = {}  # deep-merge cannot remove keys

    if "embedder" not in _BENCH_SHARED:
        _BENCH_SHARED["embedder"] = FastEmbedEmbedder(
            settings.retrieval.embed_model, settings.retrieval.query_prefix
        )
        _BENCH_SHARED["store"] = QdrantStore(
            settings.qdrant_url,
            hnsw_m=settings.retrieval.hnsw_m,
            ef_construct=settings.retrieval.hnsw_ef_construct,
            search_ef=settings.retrieval.search_ef,
        )
        _BENCH_SHARED["manifest"] = read_manifest(settings.retrieval.manifest_path)
    if settings.cache.verifier_enabled and "verifier" not in _BENCH_SHARED:
        _BENCH_SHARED["verifier"] = build_verifier(settings.cache)
    embedder, store, manifest = _BENCH_SHARED["embedder"], _BENCH_SHARED["store"], _BENCH_SHARED["manifest"]
    verifier = _BENCH_SHARED.get("verifier") if settings.cache.verifier_enabled else None

    metrics = PrometheusMetrics()  # private registry per run
    estimator = TokenEstimator(settings)
    limiter = LimiterRegistry(settings, clock, MemoryDailyCounter(clock))
    resilient = ResilientLLMClient(llm, limiter, estimator, settings, clock, metrics)
    cache: Cache = InMemoryCache(
        settings.cache, verifier=verifier, dim=settings.retrieval.dim, metrics=metrics, clock=clock
    )
    if not settings.cache.enabled:
        from tokenwise.cache.factory import DisabledCache

        cache = DisabledCache()
    return Pipeline(
        settings=settings,
        embedder=embedder,
        retriever=Retriever(store, manifest.collection, settings.retrieval.top_k),
        llm=resilient,
        cache=cache,
        write_policy=DefaultWritePolicy(settings.cache),
        router=build_router(settings, limiter, estimator.count),
        escalator=CascadeEscalator(settings),
        quota=limiter,
        accountant=Accountant(settings),
        count_tokens=estimator.count,
        metrics=metrics,
        request_log=InMemoryRequestLog(),
        manifest=manifest,
        clock=clock,
        vector_store=store,
    )


async def close_container(c: Container) -> None:
    for obj in reversed(c.closers):
        for name in ("aclose", "close"):
            fn = getattr(obj, name, None)
            if fn is None:
                continue
            try:
                res = fn()
                if hasattr(res, "__await__"):
                    await res
            except Exception:  # noqa: BLE001
                log.warning("error closing %r", obj, exc_info=True)
            break
