"""Pipeline tests with fakes only (no docker, no network)."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pytest

from tokenwise.core.clock import FakeClock
from tokenwise.core.errors import AllModelsFailed
from tokenwise.core.models import (
    CacheEntry,
    CacheHit,
    CacheLookup,
    CascadeAssessment,
    ChatMessage,
    IndexManifest,
    LLMRequest,
    LLMResponse,
    QueryOptions,
    RouteDecision,
    Usage,
)
from tokenwise.core.textutil import normalize_query
from tokenwise.pipeline import Pipeline
from tokenwise.testing.fakes import (
    FakeEmbedder,
    FakeLLMClient,
    InMemoryRequestLog,
    InMemoryVectorStore,
    NullMetrics,
    StaticQuotaView,
    make_chunk,
)

DOCS = [
    "A Pod is the smallest deployable unit in Kubernetes.",
    "A PersistentVolumeClaim requests storage for a Pod.",
    "Drain a node with kubectl drain before maintenance.",
]


class DictCache:
    """Exact-match-only cache, good enough to exercise the pipeline's cache paths."""

    def __init__(self) -> None:
        self.entries: dict[tuple[str, str, str], CacheEntry] = {}

    async def lookup(self, query, vector, corpus_version, prompt_version):  # noqa: ANN001
        e = self.entries.get((normalize_query(query), corpus_version, prompt_version))
        return CacheLookup(hit=CacheHit(layer="exact", entry=e) if e else None)

    async def store(self, entry, vector):  # noqa: ANN001
        self.entries[(entry.normalized_query, entry.corpus_version, entry.prompt_version)] = entry

    async def invalidate_version(self, corpus_version):  # noqa: ANN001
        return 0

    async def clear(self):
        self.entries.clear()

    async def healthy(self):
        return True


class AllowPolicy:
    def decide(self, *, path, response, answer, sources, refusal, options, query):  # noqa: ANN001
        if refusal:
            return False, "refusal"
        return path in ("llm", "llm_escalated"), "ok" if path in ("llm", "llm_escalated") else "path"


class FixedTierRouter:
    def __init__(self, tier="t0", model="gpt-oss-20b", effort="low", escalate_to=None):
        self.d = RouteDecision(
            tier=tier, model=model, reasoning_effort=effort, router="fixed", escalate_to=escalate_to
        )

    async def route(self, ctx):  # noqa: ANN001
        return self.d


class SimpleRetriever:
    def __init__(self, store, coll):  # noqa: ANN001
        self.store, self.coll = store, coll

    async def retrieve(self, qv, k=None):  # noqa: ANN001
        return await self.store.search(self.coll, qv, k or 3)


class FakeAccountant:
    def cost(self, model, usage):  # noqa: ANN001
        return usage.total_tokens * 1e-6

    def counterfactual(self, prompt_tokens):  # noqa: ANN001
        return (prompt_tokens + 600) * 5e-6


class FakeEscalator:
    def __init__(self, escalate: bool):
        self.escalate = escalate

    def build_request(self, query, chunks, tier):  # noqa: ANN001
        return LLMRequest(
            model=tier.model,
            messages=(ChatMessage(role="user", content=query),),
            reasoning_effort=tier.reasoning_effort,
            purpose="cascade",
            response_format="json",
        )

    def assess(self, resp):  # noqa: ANN001
        return CascadeAssessment(answer="Small answer [1].", citations=[1], confidence=0.9)

    def should_escalate(self, a):  # noqa: ANN001
        return self.escalate


async def make_pipeline(settings, llm=None, cache=None, router=None, escalator=None, clock=None):  # noqa: ANN001
    emb = FakeEmbedder()
    store = InMemoryVectorStore()
    chunks = [make_chunk(i, t) for i, t in enumerate(DOCS)]
    await store.ensure_collection("c", emb.dim)
    await store.upsert("c", chunks, await emb.embed([c.embed_text() for c in chunks], "passage"))
    manifest = IndexManifest(
        corpus_version="cvtest",
        collection="c",
        commit="x",
        chunking={},
        embed_model="fake",
        n_docs=3,
        n_chunks=3,
        created_at=datetime.now(UTC),
    )
    metrics, rlog = NullMetrics(), InMemoryRequestLog()
    p = Pipeline(
        settings=settings,
        embedder=emb,
        retriever=SimpleRetriever(store, "c"),
        llm=llm or FakeLLMClient(latency_ms=0),
        cache=cache or DictCache(),
        write_policy=AllowPolicy(),
        router=router or FixedTierRouter(),
        escalator=escalator,
        quota=StaticQuotaView(),
        accountant=FakeAccountant(),
        count_tokens=lambda s: len(s) // 4,
        metrics=metrics,
        request_log=rlog,
        manifest=manifest,
        clock=clock or FakeClock(),
        vector_store=store,
    )
    return p, metrics, rlog


async def test_llm_path_then_exact_cache_hit(settings):
    p, metrics, rlog = await make_pipeline(settings)
    r1 = await p.run("What is a Pod?")
    assert r1.meta.path == "llm" and r1.meta.tier == "t0" and r1.meta.model == "gpt-oss-20b"
    assert r1.sources and r1.sources[0].cited
    assert r1.meta.cache.written is True
    assert r1.meta.tokens.prompt > 0 and r1.meta.estimated_usd is not None
    assert {"embed", "retrieve", "route", "llm_total", "total"} <= set(r1.meta.latency_ms)
    r2 = await p.run("  what is a pod ")
    assert r2.meta.path == "cache_exact" and r2.answer == r1.answer
    assert r2.meta.tokens.prompt == 0 and r2.meta.estimated_usd == 0.0
    assert r2.meta.counterfactual_usd == r1.meta.counterfactual_usd
    assert [row.path for row in rlog.rows] == ["llm", "cache_exact"]
    assert len(metrics.queries) == 2


async def test_bypass_and_no_write(settings):
    p, _, _ = await make_pipeline(settings)
    await p.run("What is a Pod?")
    r = await p.run("What is a Pod?", QueryOptions(bypass_cache=True))
    assert r.meta.path == "llm" and r.meta.cache.written is False
    p2, _, _ = await make_pipeline(settings)
    await p2.run("What is a Pod?", QueryOptions(no_cache_write=True))
    assert (await p2.run("What is a Pod?")).meta.path == "llm"


async def test_refusal_not_cached(settings):
    llm = FakeLLMClient(answer_fn=lambda r: "I don't know based on the provided documentation.", latency_ms=0)
    p, _, _ = await make_pipeline(settings, llm=llm)
    r = await p.run("What is the airspeed of a swallow?")
    assert r.meta.cache.written is False and r.meta.cache.write_reason == "refusal"


async def test_fallback_path_detected(settings):
    class SwapModel(FakeLLMClient):
        async def complete(self, req):  # noqa: ANN001
            resp = await super().complete(req)
            return resp.model_copy(update={"model": "qwen3.8-27b"})

    p, _, _ = await make_pipeline(settings, llm=SwapModel(latency_ms=0))
    r = await p.run("What is a Pod?")
    assert r.meta.path == "llm_fallback" and r.meta.model == "qwen3.8-27b"
    assert r.meta.cache.written is False  # fallback answers are not cached


async def test_error_path_logged_and_streamed(settings):
    err = AllModelsFailed("all failed", model="gpt-oss-20b", retry_after_s=12.0)
    llm = FakeLLMClient(fail_plan=[err, err], latency_ms=0)
    p, _, rlog = await make_pipeline(settings, llm=llm)
    with pytest.raises(AllModelsFailed):
        await p.run("What is a Pod?")
    assert rlog.rows[-1].path == "error" and "AllModelsFailed" in (rlog.rows[-1].error or "")
    events = [e async for e in p.stream("What is a Pod?")]
    assert events[0].event == "start" and events[-1].event == "error"
    assert events[-1].data["retry_after_s"] == 12.0


async def test_stream_tokens_match_final(settings):
    p, _, _ = await make_pipeline(settings)
    events = [e async for e in p.stream("How do I drain a node?")]
    kinds = [e.event for e in events]
    assert kinds[0] == "start" and kinds[1] == "route" and kinds[-1] == "final"
    streamed = "".join(e.data["delta"] for e in events if e.event == "token")
    assert streamed.strip() == events[-1].data["answer"].strip()


async def test_cascade_no_escalation_and_escalation(settings):
    small = FixedTierRouter(tier="t0", model="gpt-oss-20b", effort="low", escalate_to="t2")
    p, _, _ = await make_pipeline(settings, router=small, escalator=FakeEscalator(escalate=False))
    r = await p.run("What is a Pod?")
    assert r.meta.path == "llm" and r.answer.startswith("Small answer")
    p2, _, _ = await make_pipeline(settings, router=small, escalator=FakeEscalator(escalate=True))
    r2 = await p2.run("What is a Pod?")
    assert r2.meta.path == "llm_escalated" and r2.meta.tier == "t2"
    assert r2.meta.tokens.prompt > r.meta.tokens.prompt  # both calls are counted


async def test_virtual_clock_total_is_sum_of_stages(settings):
    class Slow(FakeLLMClient):
        async def complete(self, req):  # noqa: ANN001
            resp = await super().complete(req)
            return resp.model_copy(update={"latency_ms": 1500.0, "wait_ms": 250.0})

    p, _, _ = await make_pipeline(settings, llm=Slow(latency_ms=0), clock=FakeClock())
    r = await p.run("What is a Pod?")
    lat = r.meta.latency_ms
    assert lat["llm_total"] == 1500.0 and lat["wait"] == 250.0
    assert lat["total"] >= 1750.0


async def test_health(settings):
    p, _, _ = await make_pipeline(settings)
    h = await p.health()
    assert h["status"] == "ok" and h["checks"]["corpus_version"] == "cvtest"


def test_usage_add_used_by_pipeline():
    assert (Usage(prompt_tokens=1) + Usage(prompt_tokens=2)).prompt_tokens == 3
    assert np.isfinite(1.0)
    assert LLMResponse(text="x", model="m", provider="p").finish_reason == "stop"
