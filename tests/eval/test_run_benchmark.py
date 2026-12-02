"""End-to-end replay benchmark with a small fake service (cache + fixed tier) over a ReplayLLMClient."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from eval.datasets import TrafficRequest
from eval.judge import JudgeVerdict
from eval.recording import RecordingStore, current_intent
from eval.run_benchmark import BenchmarkConfig, RequestRow, builtin_configs, run_benchmark, write_report
from tests.eval.conftest import make_request
from tokenwise.core.models import (
    CacheEntry,
    CacheMeta,
    LLMResponse,
    QueryMeta,
    QueryOptions,
    QueryResult,
    TokenCounts,
    Usage,
)
from tokenwise.core.protocols import Clock, LLMClient
from tokenwise.core.textutil import normalize_query
from tokenwise.testing.fakes import FakeEmbedder, FakeLLMClient

TIERS = {"t0": ("gpt-oss-20b", "low"), "t2": ("gpt-oss-120b", "medium")}
CREATE = "how do i create a persistent volume claim"
CREATE_PARA = "create a persistent volume claim how do i"  # same bag of words → cosine 1.0
DELETE = "how do i delete a persistent volume claim"  # hard negative: high word overlap
SCALE = "how can a deployment be scaled up"
MISSING = "what is the meaning of kubelet garbage"


class FakeService:
    """Mimics the pipeline contract: L1 exact + L2 cosine ≥ τ, fixed tier, cache entries tagged with intent."""

    def __init__(self, cfg: BenchmarkConfig, llm: LLMClient, clock: Clock):
        self.cfg, self.llm, self.clock = cfg, llm, clock
        self.emb = FakeEmbedder()
        self.entries: list[tuple[np.ndarray, CacheEntry]] = []
        self.closed = False

    async def run(self, query: str, options: QueryOptions) -> QueryResult:
        vec = (await self.emb.embed([query], "similarity"))[0]
        norm = normalize_query(query)
        if self.cfg.cache_enabled:
            for layer in ("exact", "semantic"):
                for v, e in self.entries:
                    sim = float(v @ vec)
                    if (layer == "exact" and e.normalized_query == norm) or (
                        layer == "semantic" and sim >= (self.cfg.tau or 0.9)
                    ):
                        meta = QueryMeta(request_id="r", path=f"cache_{layer}", cache=CacheMeta(layer=layer, similarity=sim, matched_query=e.query),  # type: ignore[arg-type]
                                         estimated_usd=0.0, counterfactual_usd=0.002, latency_ms={"total": 12.0})  # fmt: skip
                        return QueryResult(answer=e.answer, sources=[], meta=meta)
        tier = self.cfg.fixed_tier or "t2"
        model, effort = TIERS[tier]
        resp = await self.llm.complete(make_request(query, model=model, effort=effort))
        entry = CacheEntry(entry_id=norm, query=query, normalized_query=norm, answer=resp.text, sources=[], model=model,
                           tier=tier, corpus_version="cv", prompt_version="v1", created_at=self.clock.now(),
                           usage=resp.usage, intent_id=current_intent.get())  # fmt: skip
        self.entries.append((vec, entry))
        meta = QueryMeta(
            request_id="r", path="llm", tier=tier, model=model, reasoning_effort=effort,
            cache=CacheMeta(written=True, write_reason="ok"),
            tokens=TokenCounts(prompt=resp.usage.prompt_tokens, reasoning=resp.usage.reasoning_tokens, output=resp.usage.output_tokens),
            estimated_usd=0.001, counterfactual_usd=0.002, latency_ms={"total": resp.latency_ms + 30.0},
            ratelimit_wait_ms=resp.wait_ms, replay=resp.from_replay,
        )  # fmt: skip
        return QueryResult(answer=resp.text, sources=[], meta=meta)

    async def aclose(self) -> None:
        self.closed = True


def _record(store: RecordingStore) -> None:
    for text, intent in ((CREATE, "q1"), (DELETE, "hn:hn_1"), (SCALE, "q2")):
        for model, effort in TIERS.values():
            store.record(
                make_request(text, model=model, effort=effort),
                LLMResponse(
                    text=f"answer for {intent} by {model}",
                    model=model,
                    provider="groq",
                    reasoning_effort=effort,
                    usage=Usage(prompt_tokens=1000, completion_tokens=200, reasoning_tokens=50),
                    latency_ms=1200.0 if model == "gpt-oss-120b" else 400.0,
                    wait_ms=900.0,
                ),  # fmt: skip
                intent,
            )


def _traffic() -> list[TrafficRequest]:
    seq = [
        (CREATE, "q1", "canonical"),
        (CREATE_PARA, "q1", "paraphrase"),  # semantic hit (correct) / proxy replay without cache
        (DELETE, "hn:hn_1", "hard_negative"),  # semantic hit on CREATE's entry → FALSE hit
        (SCALE, "q2", "canonical"),
        (CREATE, "q1", "canonical"),  # exact hit
        (MISSING, "q3", "canonical"),  # no recording → replay miss
    ]
    return [
        TrafficRequest(seq=i, t_arrival_s=6.0 * i, intent_id=it, text=t, variant=v)
        for i, (t, it, v) in enumerate(seq)
    ]  # type: ignore[arg-type]


VERDICTS = {
    ("q1", "gpt-oss-120b", "medium"): JudgeVerdict(correctness=5, faithfulness=5),
    ("q2", "gpt-oss-120b", "medium"): JudgeVerdict(correctness=3, faithfulness=4),
    ("q1", "gpt-oss-20b", "low"): JudgeVerdict(correctness=4, faithfulness=4),
}


async def make_service(cfg: BenchmarkConfig, llm: LLMClient, clock: Clock) -> FakeService:
    return FakeService(cfg, llm, clock)


async def test_benchmark_with_cache_detects_false_hit(store: RecordingStore, tmp_path: Path) -> None:
    _record(store)
    cfg = BenchmarkConfig(name="C1", fixed_tier="t2", cache_enabled=True, tau=0.6)
    rows: list[RequestRow] = []
    rep = await run_benchmark(cfg, make_service, store, _traffic(), VERDICTS, rows_out=rows)
    assert rep.live_api_calls == 0
    assert rep.n == 6 and rep.n_errors == 1 and rep.replay_misses == 1
    assert rep.path_counts == {"llm": 2, "cache_semantic": 2, "cache_exact": 1, "error": 1}
    by_seq = {r.seq: r for r in rows}
    assert by_seq[1].path == "cache_semantic" and not by_seq[1].false_hit and by_seq[1].matched_intent == "q1"
    assert by_seq[2].path == "cache_semantic" and by_seq[2].false_hit and by_seq[2].matched_intent == "q1"
    assert by_seq[4].path == "cache_exact" and not by_seq[4].false_hit
    assert "ReplayMiss" in (by_seq[5].error or "")
    assert rep.false_hits == 1 and rep.false_hit_rate.point == pytest.approx(1 / 3)
    assert rep.hit_rate["total"] == pytest.approx(3 / 6) and rep.hit_rate["exact"] == pytest.approx(1 / 6)
    assert rep.route_share == {"t2": 1.0}
    # judge: q1 llm 5, q1 semantic hit 5, false hit 1, q2 3, exact hit 5
    assert rep.judge_mean.point == pytest.approx((5 + 5 + 1 + 3 + 5) / 5)
    assert rep.judge_coverage == pytest.approx(5 / 6)
    assert rep.tokens_per_1k == pytest.approx(2 * 1200 * 1000 / 6)
    assert rep.usd_per_1k == pytest.approx(0.002 * 1000 / 6)
    assert rep.p50_ms.lo <= rep.p50_ms.point <= rep.p50_ms.hi
    assert rep.ratelimit_wait_ms_total == 0.0  # recording-time waits are not replayed
    assert rep.run_id.startswith("C1-") and rep.config.cache_namespace == f"bench-{rep.run_id}"

    md = write_report([rep], tmp_path, rows={"C1": rows})
    data = json.loads((tmp_path / "C1.json").read_text())
    assert data["live_api_calls"] == 0 and data["false_hits"] == 1
    assert len((tmp_path / "C1.rows.jsonl").read_text().splitlines()) == 6
    assert "| C1 | 6 |" in md.read_text()


async def test_baseline_without_cache_uses_proxy_and_is_free(store: RecordingStore) -> None:
    _record(store)
    t = _traffic()[:5]
    b2 = await run_benchmark(BenchmarkConfig(name="B2", fixed_tier="t0"), make_service, store, t, VERDICTS)
    assert b2.live_api_calls == 0 and b2.replay_misses == 0
    assert b2.proxy_replays == 1  # the paraphrase reuses q1's canonical recording
    assert b2.hit_rate["total"] == 0.0 and b2.route_share == {"t0": 1.0}
    strict = await run_benchmark(
        BenchmarkConfig(name="B2s", fixed_tier="t0", allow_proxy=False), make_service, store, t
    )
    assert strict.replay_misses == 1 and strict.n_errors == 1 and strict.judge_coverage == 0.0
    # rerunning is deterministic
    again = await run_benchmark(BenchmarkConfig(name="B2", fixed_tier="t0"), make_service, store, t, VERDICTS)
    assert again.tokens_per_1k == b2.tokens_per_1k and again.judge_mean == b2.judge_mean


async def test_live_calls_are_detected(store: RecordingStore) -> None:
    async def leaky(cfg: BenchmarkConfig, llm: LLMClient, clock: Clock) -> FakeService:
        return FakeService(cfg, FakeLLMClient(latency_ms=0), clock)  # ignores the replay client

    rep = await run_benchmark(BenchmarkConfig(name="leak"), leaky, store, _traffic()[:2])
    assert rep.live_api_calls == 2


def test_builtin_configs() -> None:
    groups = builtin_configs(Path("t.jsonl"))
    assert [c.name for c in groups["baseline"]] == ["B1", "B2", "B3"]
    assert [c.fixed_tier for c in groups["baseline"]] == ["t2", "t0", "t1"]
    assert all(not c.cache_enabled for c in groups["baseline"])
    assert groups["B1"][0].traffic_path == Path("t.jsonl")
