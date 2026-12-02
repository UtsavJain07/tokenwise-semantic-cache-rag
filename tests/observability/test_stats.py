from __future__ import annotations

import numpy as np
import pytest

from tokenwise.core.models import AttemptRecord, RequestLogRow
from tokenwise.observability.stats import compute_stats, summarize
from tokenwise.testing.fakes import InMemoryRequestLog, StaticQuotaView

NOW = 1_800_000_000.0  # on a minute boundary (1.8e9 / 60 = 30_000_000)


def row(
    i: int, path: str, *, ts: float, total: float, est: float | None = None, cf: float | None = None, **kw
) -> RequestLogRow:
    return RequestLogRow(
        request_id=f"r{i}",
        ts=ts,
        query=f"q{i}",
        path=path,  # type: ignore[arg-type]
        estimated_usd=est,
        counterfactual_usd=cf,
        latency_ms={"total": total},
        **kw,
    )


@pytest.fixture
def rows() -> list[RequestLogRow]:
    return [
        row(0, "cache_exact", ts=NOW - 50, total=10, est=0.0, cf=0.001),
        row(1, "cache_semantic", ts=NOW - 40, total=30, est=0.0, cf=0.001),
        row(
            2,
            "llm",
            ts=NOW - 130,
            total=800,
            est=0.0002,
            cf=0.001,
            tier="t0",
            model="gpt-oss-20b",
            prompt_tokens=1000,
            reasoning_tokens=20,
            output_tokens=100,
            wait_ms=0.0,
        ),
        row(
            3,
            "llm",
            ts=NOW - 125,
            total=1600,
            est=0.0008,
            cf=0.001,
            tier="t2",
            model="gpt-oss-120b",
            prompt_tokens=1000,
            reasoning_tokens=200,
            output_tokens=150,
            wait_ms=500.0,
        ),
        row(
            4,
            "llm_fallback",
            ts=NOW - 10,
            total=2400,
            est=0.0001,
            cf=0.001,
            tier="t2",
            model="qwen3.8-27b",
            wait_ms=2000.0,
            attempts=[
                AttemptRecord(model="gpt-oss-120b", outcome="quota_exhausted"),
                AttemptRecord(model="qwen3.8-27b", outcome="ok"),
            ],
        ),
        row(5, "error", ts=NOW - 5, total=50),
        row(6, "llm", ts=NOW - 7200, total=999, est=1.0, cf=1.0),  # outside the window
    ]


def test_summary_counts_and_rates(rows: list[RequestLogRow]) -> None:
    s = summarize(rows, now=NOW, window_s=3600)
    assert s.requests == 6
    assert s.by_path == {"cache_exact": 1, "cache_semantic": 1, "llm": 2, "llm_fallback": 1, "error": 1}
    assert s.by_tier == {"t0": 1, "t2": 2}
    assert s.by_model == {"gpt-oss-20b": 1, "gpt-oss-120b": 1, "qwen3.8-27b": 1}
    assert s.hit_rate_exact == pytest.approx(1 / 6)
    assert s.hit_rate_semantic == pytest.approx(1 / 6)
    assert s.hit_rate == pytest.approx(2 / 6)
    assert s.errors == 1 and s.failovers == 1
    assert (s.tokens.prompt, s.tokens.reasoning, s.tokens.output) == (2000, 220, 250)


def test_summary_costs(rows: list[RequestLogRow]) -> None:
    s = summarize(rows, now=NOW, window_s=3600)
    assert s.estimated_usd == pytest.approx(0.0011)
    assert s.counterfactual_usd == pytest.approx(0.005)
    assert s.saved_usd == pytest.approx(0.005 - 0.0011)
    assert s.saved_pct == pytest.approx((0.005 - 0.0011) / 0.005 * 100)


def test_summary_percentiles(rows: list[RequestLogRow]) -> None:
    s = summarize(rows, now=NOW, window_s=3600)
    totals = [10, 30, 800, 1600, 2400, 50]
    assert s.p50_ms["overall"] == pytest.approx(np.percentile(totals, 50))
    assert s.p95_ms["overall"] == pytest.approx(np.percentile(totals, 95))
    assert s.p50_ms["llm"] == pytest.approx(1200)
    assert s.p95_ms["cache_exact"] == pytest.approx(10)
    assert s.ratelimit_wait_ms_p95 == pytest.approx(np.percentile([0.0, 500.0, 2000.0], 95))


def test_summary_series(rows: list[RequestLogRow]) -> None:
    s = summarize(rows, now=NOW, window_s=3600)
    assert len(s.series) == 61  # one bucket per minute, inclusive of the current minute
    ts = [p.t for p in s.series]
    assert ts == sorted(ts) and all(b - a == 60 for a, b in zip(ts, ts[1:], strict=False))
    by_t = {p.t: p for p in s.series}
    last_min = by_t[NOW - 60]  # rows at NOW-50, -40, -10, -5
    assert (last_min.requests, last_min.hits, last_min.llm, last_min.errors) == (4, 2, 1, 1)
    assert last_min.p95_ms == pytest.approx(np.percentile([10, 30, 2400, 50], 95))
    two_ago = by_t[NOW - 180]  # rows at NOW-130, NOW-125
    assert (
        two_ago.requests == 2
        and two_ago.usd == pytest.approx(0.001)
        and two_ago.counterfactual_usd == pytest.approx(0.002)
    )
    assert by_t[NOW - 600].requests == 0 and by_t[NOW - 600].p95_ms is None
    assert sum(p.requests for p in s.series) == 6


def test_empty() -> None:
    s = summarize([], now=NOW, window_s=900)
    assert s.requests == 0 and s.hit_rate == 0 and s.saved_pct == 0 and s.p95_ms == {}
    assert len(s.series) == 16


async def test_compute_stats_with_quota(rows: list[RequestLogRow]) -> None:
    log = InMemoryRequestLog()
    log.rows.extend(rows)
    quota = StaticQuotaView(headroom={"gpt-oss-20b": 0.75}, exhausted={"gpt-oss-120b"})
    s = await compute_stats(log, quota, ["gpt-oss-20b", "gpt-oss-120b"], window_s=3600, now=NOW)
    assert s.requests == 6
    assert [q.model for q in s.quota] == ["gpt-oss-20b", "gpt-oss-120b"]
    assert s.headroom == {"gpt-oss-20b": 0.75, "gpt-oss-120b": 0.0}
    assert s.exhausted == ["gpt-oss-120b"]
    # JSON-serialisable for the API
    assert s.model_dump(mode="json")["series"][0]["t"] == s.series[0].t


async def test_compute_stats_tolerates_broken_quota(rows: list[RequestLogRow]) -> None:
    class Broken(StaticQuotaView):
        def snapshot(self, model: str):  # noqa: ANN201
            raise RuntimeError("nope")

    log = InMemoryRequestLog()
    log.rows.extend(rows)
    s = await compute_stats(log, Broken(), ["m"], now=NOW)
    assert s.quota == [] and s.requests == 6
