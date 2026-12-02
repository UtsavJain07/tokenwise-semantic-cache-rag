"""The request pipeline: embed → cache → retrieve → route → generate → cache write → metrics/log.

One internal async generator (`_execute`) produces StreamEvents for both modes:
  * run()    — non-streaming LLM call, returns the final QueryResult (raises on error)
  * stream() — streaming LLM call, yields events; errors become an `error` event
"""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from tokenwise.cache.abbrev import expand_abbreviations
from tokenwise.cache.keys import entry_id as cache_entry_id
from tokenwise.core.config import Settings, TierCfg
from tokenwise.core.errors import AllModelsFailed, CacheError, LLMError, TokenwiseError
from tokenwise.core.models import (
    CacheEntry,
    CacheLookup,
    CacheMeta,
    IndexManifest,
    LLMRequest,
    LLMResponse,
    QueryMeta,
    QueryOptions,
    QueryResult,
    RequestLogRow,
    RetrievedChunk,
    RouteDecision,
    RoutingContext,
    ServePath,
    SourceRef,
    StreamEvent,
    TokenCounts,
    Usage,
)
from tokenwise.core.protocols import (
    Cache,
    Clock,
    Embedder,
    Escalator,
    LLMClient,
    MetricsSink,
    QuotaView,
    RequestLog,
    Router,
    VectorStore,
    WritePolicy,
)
from tokenwise.core.textutil import normalize_query
from tokenwise.generation.postprocess import clean_answer, is_refusal, parse_citations, to_sources
from tokenwise.generation.prompts import build_answer_messages, fit_context
from tokenwise.observability.context import add_stage, request_context, stage
from tokenwise.observability.context import current as current_context

log = logging.getLogger("tokenwise.pipeline")

_STAGE_ORDER = ("embed", "cache", "retrieve", "route", "wait", "llm_total", "post")


class _Accountant:  # structural type of tokenwise.llm.accounting.Accountant
    def cost(self, model: str, usage: Usage) -> float | None: ...
    def counterfactual(self, prompt_tokens: int) -> float | None: ...


class _Retriever:  # structural type of tokenwise.retrieval.retriever.Retriever
    async def retrieve(self, query_vec: np.ndarray, k: int | None = None) -> list[RetrievedChunk]: ...


@dataclass
class _State:
    query: str
    options: QueryOptions
    request_id: str
    started_wall: float
    qvec: np.ndarray | None = None
    svec: np.ndarray | None = None
    lookup: CacheLookup = field(default_factory=CacheLookup)
    chunks: list[RetrievedChunk] = field(default_factory=list)
    decision: RouteDecision | None = None


class Pipeline:
    def __init__(
        self,
        *,
        settings: Settings,
        embedder: Embedder,
        retriever: _Retriever,
        llm: LLMClient,
        cache: Cache,
        write_policy: WritePolicy,
        router: Router,
        escalator: Escalator | None,
        quota: QuotaView,
        accountant: _Accountant,
        count_tokens: Callable[[str], int],
        metrics: MetricsSink,
        request_log: RequestLog,
        manifest: IndexManifest,
        clock: Clock,
        vector_store: VectorStore | None = None,
    ):
        self.settings = settings
        self.embedder = embedder
        self.retriever = retriever
        self.llm = llm
        self.cache = cache
        self.write_policy = write_policy
        self.router = router
        self.escalator = escalator
        self.quota = quota
        self.accountant = accountant
        self.count_tokens = count_tokens
        self.metrics = metrics
        self.request_log = request_log
        self.manifest = manifest
        self.clock = clock
        self.vector_store = vector_store
        self.corpus_version = manifest.corpus_version
        self.prompt_version = settings.prompt_version

    # ------------------------------------------------------------------ public API
    async def run(self, query: str, options: QueryOptions | None = None) -> QueryResult:
        final: QueryResult | None = None
        async for ev in self._execute(query, options or QueryOptions(), streaming=False):
            if ev.event == "final":
                final = QueryResult.model_validate(ev.data)
        assert final is not None
        return final

    async def stream(self, query: str, options: QueryOptions | None = None) -> AsyncIterator[StreamEvent]:
        request_id = ""
        try:
            async for ev in self._execute(query, options or QueryOptions(), streaming=True):
                if ev.event == "start":
                    request_id = ev.data.get("request_id", "")
                yield ev
        except Exception as e:  # noqa: BLE001 — surfaced to the client as an SSE error event
            yield StreamEvent(
                event="error",
                data={
                    "type": type(e).__name__,
                    "message": str(e) if isinstance(e, TokenwiseError) else "internal error",
                    "request_id": request_id,
                    "retry_after_s": getattr(e, "retry_after_s", None),
                },
            )

    async def health(self) -> dict[str, Any]:
        checks: dict[str, Any] = {"corpus_version": self.corpus_version}
        try:
            checks["vector_store"] = await self.vector_store.healthy() if self.vector_store else True
        except Exception:  # noqa: BLE001
            checks["vector_store"] = False
        try:
            checks["cache"] = await self.cache.healthy()
        except Exception:  # noqa: BLE001
            checks["cache"] = False
        ok = bool(checks["vector_store"]) and bool(checks["cache"])
        return {"status": "ok" if ok else "degraded", "checks": checks}

    # ------------------------------------------------------------------ core flow
    async def _execute(
        self, query: str, options: QueryOptions, streaming: bool
    ) -> AsyncIterator[StreamEvent]:
        query = query.strip()
        t0 = time.perf_counter()
        outer = current_context()
        with request_context(outer.request_id if outer else None) as ctx:
            st = _State(
                query=query,
                options=options,
                request_id=ctx.request_id,
                started_wall=self.clock.wall().timestamp(),
            )
            yield StreamEvent(event="start", data={"request_id": ctx.request_id})
            try:
                # 1. embed (retrieval vector + similarity vector for the cache)
                with stage("embed"):
                    st.qvec = (await self.embedder.embed([query], "query"))[0]
                    st.svec = (await self.embedder.embed([self._similarity_text(query)], "similarity"))[0]

                # 2. cache lookup
                if self._cache_read_enabled(options):
                    with stage("cache"):
                        st.lookup = await self._safe_lookup(query, st.svec)
                    if st.lookup.verify_ms:
                        add_stage("verify", st.lookup.verify_ms)
                if st.lookup.hit is not None:
                    result = self._result_from_hit(st, ctx.stages, t0)
                    yield StreamEvent(event="route", data=self._route_event(result.meta))
                    yield StreamEvent(event="token", data={"delta": result.answer})
                    await self._finish(result, query)
                    yield StreamEvent(event="final", data=result.model_dump(mode="json"))
                    return

                # 3. retrieve
                with stage("retrieve"):
                    st.chunks = await self.retriever.retrieve(st.qvec, options.top_k)

                # 4. route
                with stage("route"):
                    st.decision = await self.router.route(
                        RoutingContext(query=query, query_vec=st.qvec, retrieved=st.chunks, options=options)
                    )
                yield StreamEvent(
                    event="route",
                    data={
                        "path": "llm",
                        "tier": st.decision.tier,
                        "model": st.decision.model,
                        "cache": st.lookup.model_dump(mode="json", include={"candidates", "rejected"}),
                        "router": st.decision.router,
                    },
                )

                # 5. generate
                gen = self._generate(st, streaming)
                outcome: _GenOutcome | None = None
                async for item in gen:
                    if isinstance(item, _GenOutcome):
                        outcome = item
                    else:
                        yield StreamEvent(event="token", data={"delta": item})
                assert outcome is not None

                # 6. post-process + cache write + accounting
                with stage("post"):
                    result = await self._build_result(st, outcome, ctx.stages, t0)
                await self._finish(result, query)
                yield StreamEvent(event="final", data=result.model_dump(mode="json"))
            except Exception as e:
                await self._record_error(st, e, ctx.stages, t0)
                raise

    # ------------------------------------------------------------------ generation
    async def _generate(self, st: _State, streaming: bool) -> AsyncIterator[str | _GenOutcome]:
        assert st.decision is not None
        decision = st.decision
        tier = self._tier_for(decision)
        fitted = fit_context(st.chunks, self.settings.retrieval.context_token_budget, self.count_tokens)

        if decision.escalate_to and self.escalator is not None:
            # cascade: small model answers with a JSON self-assessment; escalate if weak
            small_req = self.escalator.build_request(st.query, fitted, tier)
            small = await self.llm.complete(small_req)
            assessment = self.escalator.assess(small)
            if not self.escalator.should_escalate(assessment):
                outcome = _GenOutcome(
                    text=assessment.answer,
                    responses=[small],
                    answer_request=small_req,
                    path="llm",
                    tier=tier,
                    fitted=fitted,
                )
                outcome.cited_override = assessment.citations
                yield assessment.answer
                yield outcome
                return
            large_tier = self.settings.tier(decision.escalate_to)
            req = self._answer_request(st.query, fitted, large_tier)
            async for item in self._call(req, streaming):
                if isinstance(item, LLMResponse):
                    yield _GenOutcome(
                        text=item.text,
                        responses=[small, item],
                        answer_request=req,
                        path="llm_escalated",
                        tier=large_tier,
                        fitted=fitted,
                    )
                else:
                    yield item
            return

        req = self._answer_request(st.query, fitted, tier)
        async for item in self._call(req, streaming):
            if isinstance(item, LLMResponse):
                path: ServePath = "llm_fallback" if item.model != req.model else "llm"
                yield _GenOutcome(
                    text=item.text, responses=[item], answer_request=req, path=path, tier=tier, fitted=fitted
                )
            else:
                yield item

    async def _call(self, req: LLMRequest, streaming: bool) -> AsyncIterator[str | LLMResponse]:
        if not streaming:
            yield await self.llm.complete(req)
            return
        final: LLMResponse | None = None
        async for chunk in self.llm.stream(req):
            if chunk.delta:
                yield chunk.delta
            if chunk.final is not None:
                final = chunk.final
        if final is None:
            raise LLMError("stream ended without a final response", model=req.model)
        yield final

    def _answer_request(self, query: str, fitted: list[RetrievedChunk], tier: TierCfg) -> LLMRequest:
        return LLMRequest(
            model=tier.model,
            messages=build_answer_messages(query, fitted, self.prompt_version),
            reasoning_effort=tier.reasoning_effort,
            max_tokens=tier.max_tokens,
            purpose="answer",
        )

    def _tier_for(self, decision: RouteDecision) -> TierCfg:
        return self.settings.tier(decision.tier)

    # ------------------------------------------------------------------ results
    async def _build_result(
        self, st: _State, out: _GenOutcome, stages: dict[str, float], t0: float
    ) -> QueryResult:
        assert st.decision is not None
        fitted = out.fitted if out.fitted is not None else st.chunks
        answer = clean_answer(out.text)
        refusal = is_refusal(answer)
        cited = (
            [c for c in out.cited_override if 1 <= c <= len(fitted)]
            if out.cited_override is not None
            else parse_citations(answer, len(fitted))
        )
        sources = to_sources(fitted, cited)

        usage = Usage()
        est_total: float | None = 0.0
        wait_ms = 0.0
        attempts = []
        for r in out.responses:
            usage = usage + r.usage
            c = self.accountant.cost(r.model, r.usage)
            est_total = None if (est_total is None or c is None) else est_total + c
            wait_ms += r.wait_ms
            attempts.extend(r.attempts)
            self.metrics.record_token_estimate(
                r.model, self._estimate_prompt_tokens(out.answer_request), r.usage.prompt_tokens
            )
        final_resp = out.responses[-1]
        counterfactual = self.accountant.counterfactual(final_resp.usage.prompt_tokens)

        # LLM timings come from the responses (real in live mode, recorded in replay mode)
        add_stage("wait", wait_ms)
        add_stage("llm_total", sum(r.latency_ms for r in out.responses))
        if final_resp.ttft_ms is not None:
            add_stage("llm_ttft", final_resp.ttft_ms)

        cache_meta = CacheMeta(rejected=st.lookup.rejected)
        written, reason = False, "bypass"
        if self._cache_write_enabled(st.options):
            written, reason = self.write_policy.decide(
                path=out.path,
                response=final_resp,
                answer=answer,
                sources=sources,
                refusal=refusal,
                options=st.options,
                query=st.query,
            )
            if written:
                written = await self._safe_store(st, answer, sources, out, usage, est_total, counterfactual)
                if not written:
                    reason = "cache_error"
            self.metrics.record_cache_write(written, reason)
        cache_meta.written, cache_meta.write_reason = written, reason

        latency = self._latencies(stages, t0)
        meta = QueryMeta(
            request_id=st.request_id,
            path=out.path,
            tier=out.tier.id,
            model=final_resp.model,
            reasoning_effort=final_resp.reasoning_effort,
            route=st.decision,
            cache=cache_meta,
            tokens=TokenCounts(
                prompt=usage.prompt_tokens,
                reasoning=usage.reasoning_tokens,
                output=usage.output_tokens,
                estimated=usage.estimated,
            ),
            estimated_usd=est_total,
            counterfactual_usd=counterfactual,
            cost_complete=est_total is not None,
            quota=final_resp.ratelimit or self._safe_snapshot(final_resp.model),
            ratelimit_wait_ms=wait_ms,
            latency_ms=latency,
            attempts=attempts,
            refusal=refusal,
            corpus_version=self.corpus_version,
            prompt_version=self.prompt_version,
            replay=any(r.from_replay for r in out.responses),
        )
        return QueryResult(answer=answer, sources=sources, meta=meta)

    def _result_from_hit(self, st: _State, stages: dict[str, float], t0: float) -> QueryResult:
        hit = st.lookup.hit
        assert hit is not None
        entry = hit.entry
        path: ServePath = "cache_exact" if hit.layer == "exact" else "cache_semantic"
        meta = QueryMeta(
            request_id=st.request_id,
            path=path,
            tier=None,
            model=None,
            cache=CacheMeta(
                layer=hit.layer,
                similarity=hit.similarity,
                verifier_score=hit.verifier_score,
                matched_query=entry.query,
                matched_intent_id=entry.intent_id,
                matched_model=entry.model,
                matched_tier=entry.tier,
                rejected=st.lookup.rejected,
            ),
            tokens=TokenCounts(),
            estimated_usd=0.0,
            counterfactual_usd=entry.counterfactual_usd,
            cost_complete=True,
            latency_ms=self._latencies(stages, t0),
            corpus_version=self.corpus_version,
            prompt_version=self.prompt_version,
        )
        return QueryResult(answer=entry.answer, sources=entry.sources, meta=meta)

    def _latencies(self, stages: dict[str, float], t0: float) -> dict[str, float]:
        lat = {k: round(v, 3) for k, v in stages.items()}
        if self.clock.is_virtual:
            lat["total"] = round(sum(stages.get(k, 0.0) for k in _STAGE_ORDER), 3)
        else:
            lat["total"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return lat

    async def _finish(self, result: QueryResult, query: str) -> None:
        try:
            self.metrics.record_query(result)
        except Exception:  # noqa: BLE001 — metrics must never break a request
            log.exception("metrics.record_query failed")
        try:
            await self.request_log.write(
                RequestLogRow.from_result(result, query=query, ts=self.clock.wall().timestamp())
            )
        except Exception:  # noqa: BLE001
            log.exception("request_log.write failed")

    async def _record_error(self, st: _State, e: Exception, stages: dict[str, float], t0: float) -> None:
        meta = QueryMeta(
            request_id=st.request_id,
            path="error",
            tier=st.decision.tier if st.decision else None,
            model=st.decision.model if st.decision else None,
            route=st.decision,
            attempts=getattr(e, "attempts", []) or [],
            latency_ms=self._latencies(stages, t0),
            corpus_version=self.corpus_version,
            prompt_version=self.prompt_version,
        )
        result = QueryResult(answer="", sources=[], meta=meta)
        try:
            self.metrics.record_query(result)
            await self.request_log.write(
                RequestLogRow.from_result(
                    result, query=st.query, ts=self.clock.wall().timestamp(), error=f"{type(e).__name__}: {e}"
                )
            )
        except Exception:  # noqa: BLE001
            log.exception("failed to record error")
        if not isinstance(e, AllModelsFailed | LLMError):
            log.exception("pipeline error", extra={"request_id": st.request_id})

    # ------------------------------------------------------------------ cache helpers
    def _cache_read_enabled(self, options: QueryOptions) -> bool:
        return self.settings.cache.enabled and not options.bypass_cache

    def _cache_write_enabled(self, options: QueryOptions) -> bool:
        return self.settings.cache.enabled and not options.bypass_cache and not options.no_cache_write

    async def _safe_lookup(self, query: str, svec: np.ndarray) -> CacheLookup:
        try:
            return await self.cache.lookup(query, svec, self.corpus_version, self.prompt_version)
        except CacheError:
            log.warning("cache lookup failed; treating as miss", exc_info=True)
            self.metrics.record_cache("lookup", "error")
            return CacheLookup()

    async def _safe_store(
        self,
        st: _State,
        answer: str,
        sources: list[SourceRef],
        out: _GenOutcome,
        usage: Usage,
        est: float | None,
        counterfactual: float | None,
    ) -> bool:
        assert st.svec is not None
        norm = normalize_query(st.query)
        entry = CacheEntry(
            entry_id=cache_entry_id(norm, self.corpus_version, self.prompt_version),
            query=st.query,
            normalized_query=norm,
            answer=answer,
            sources=sources,
            model=out.responses[-1].model,
            tier=out.tier.id,
            corpus_version=self.corpus_version,
            prompt_version=self.prompt_version,
            created_at=self.clock.wall().timestamp(),
            usage=usage,
            estimated_usd=est,
            counterfactual_usd=counterfactual,
            intent_id=self._current_intent(),
        )
        try:
            await self.cache.store(entry, st.svec)
            return True
        except CacheError:
            log.warning("cache store failed", exc_info=True)
            self.metrics.record_cache("store", "error")
            return False

    @staticmethod
    def _current_intent() -> str | None:
        """Benchmarks set eval.recording.current_intent; attach it to cache entries to detect false hits."""
        try:
            from eval.recording import current_intent  # local import: eval is optional at runtime
        except Exception:  # noqa: BLE001
            return None
        return current_intent.get()

    # ------------------------------------------------------------------ misc
    def _similarity_text(self, query: str) -> str:
        return expand_abbreviations(query) if self.settings.cache.expand_for_similarity else query

    def _estimate_prompt_tokens(self, req: LLMRequest) -> int:
        return sum(self.count_tokens(m.content) for m in req.messages)

    def _safe_snapshot(self, model: str):  # noqa: ANN202
        try:
            return self.quota.snapshot(model)
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def _route_event(meta: QueryMeta) -> dict[str, Any]:
        return {
            "path": meta.path,
            "tier": meta.tier,
            "model": meta.model,
            "cache": meta.cache.model_dump(mode="json"),
            "router": None,
        }


@dataclass
class _GenOutcome:
    text: str
    responses: list[LLMResponse]
    answer_request: LLMRequest
    path: ServePath
    tier: TierCfg
    fitted: list[RetrievedChunk] | None = None
    cited_override: list[int] | None = None
