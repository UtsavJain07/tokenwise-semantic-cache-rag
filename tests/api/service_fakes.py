"""Fake QueryService + canned results for API tests (no pipeline import)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from tokenwise.core.models import (
    AttemptRecord,
    CacheMeta,
    QueryMeta,
    QueryOptions,
    QueryResult,
    RateLimitSnapshot,
    RouteDecision,
    SourceRef,
    StreamEvent,
    TokenCounts,
)
from tokenwise.observability.context import current


def make_result(
    *,
    request_id: str = "rid-test",
    path: str = "llm",
    tier: str | None = "t0",
    model: str | None = "gpt-oss-20b",
    answer: str = "A Pod is the smallest deployable unit [1]. It can hold **several** containers [2].",
    total_ms: float = 420.0,
    estimated_usd: float | None = 0.0002,
    counterfactual_usd: float | None = 0.0011,
) -> QueryResult:
    sources = [
        SourceRef(
            n=1,
            chunk_id="c1",
            title="Pods",
            url="https://kubernetes.io/docs/concepts/workloads/pods/",
            heading_path=["Pods"],
            score=0.83,
            cited=True,
        ),
        SourceRef(
            n=2,
            chunk_id="c2",
            title="Pod Lifecycle",
            url="https://kubernetes.io/docs/concepts/workloads/pods/pod-lifecycle/",
            heading_path=["Pod lifetime"],
            score=0.71,
            cited=True,
        ),
    ]
    is_llm = path.startswith("llm")
    meta = QueryMeta(
        request_id=request_id,
        path=path,  # type: ignore[arg-type]
        tier=tier,
        model=model,
        reasoning_effort="low" if is_llm else None,
        route=RouteDecision(
            tier=tier or "t0",
            model=model or "gpt-oss-20b",
            reasoning_effort="low",
            router="heuristic",
            score=0.21,
            reasons=["short definitional question"],
        )
        if is_llm
        else None,
        cache=CacheMeta(written=True, write_reason="ok")
        if is_llm
        else CacheMeta(layer="semantic", similarity=0.95, verifier_score=0.9, matched_query="what is a pod"),
        tokens=TokenCounts(prompt=1200, reasoning=40, output=90) if is_llm else TokenCounts(),
        estimated_usd=estimated_usd if is_llm else 0.0,
        counterfactual_usd=counterfactual_usd,
        quota=RateLimitSnapshot(
            model=model or "x", at=0.0, source="headers", tpm_remaining=6400, rpd_remaining=990
        ),
        ratelimit_wait_ms=12.0 if is_llm else 0.0,
        latency_ms={
            "embed": 10.0,
            "cache": 3.0,
            "retrieve": 25.0,
            "route": 1.0,
            "llm_ttft": 150.0,
            "llm_total": 370.0,
            "total": total_ms,
        }
        if is_llm
        else {"embed": 10.0, "cache": 4.0, "verify": 6.0, "total": 22.0},
        attempts=[AttemptRecord(model=model or "x", outcome="ok", latency_ms=370.0)] if is_llm else [],
        corpus_version="cv-test",
        prompt_version="v1",
    )
    return QueryResult(answer=answer, sources=sources, meta=meta)


class FakeQueryService:
    corpus_version = "cv-test"

    def __init__(
        self,
        result: QueryResult | None = None,
        *,
        raise_exc: Exception | None = None,
        stream_raise_after: int | None = None,
        health: dict[str, Any] | None = None,
        health_exc: Exception | None = None,
    ):
        self.result = result
        self.raise_exc = raise_exc
        self.stream_raise_after = stream_raise_after
        self.health_value = health if health is not None else {"status": "ok", "checks": {"qdrant": True}}
        self.health_exc = health_exc
        self.calls: list[tuple[str, QueryOptions]] = []
        self.seen_request_ids: list[str | None] = []

    def _result(self) -> QueryResult:
        ctx = current()
        rid = ctx.request_id if ctx else "no-ctx"
        self.seen_request_ids.append(ctx.request_id if ctx else None)
        base = self.result or make_result()
        return base.model_copy(update={"meta": base.meta.model_copy(update={"request_id": rid})})

    async def run(self, query: str, options: QueryOptions) -> QueryResult:
        self.calls.append((query, options))
        if self.raise_exc is not None:
            raise self.raise_exc
        return self._result()

    async def stream(self, query: str, options: QueryOptions) -> AsyncIterator[StreamEvent]:
        self.calls.append((query, options))
        res = self._result()
        m = res.meta
        events = [
            StreamEvent(event="start", data={"request_id": m.request_id}),
            StreamEvent(
                event="route", data={"path": m.path, "tier": m.tier, "model": m.model, "cache": None}
            ),
        ]
        for i, w in enumerate(res.answer.split(" ")):
            events.append(StreamEvent(event="token", data={"delta": w if i == 0 else " " + w}))
        events.append(StreamEvent(event="final", data=res.model_dump(mode="json")))
        for i, ev in enumerate(events):
            if self.stream_raise_after is not None and i >= self.stream_raise_after:
                raise self.raise_exc or RuntimeError("boom mid-stream")
            yield ev

    async def health(self) -> dict[str, Any]:
        if self.health_exc is not None:
            raise self.health_exc
        return self.health_value
