"""Live stats over the request log (GET /v1/stats, the web "Live stats" page).

Row timestamps (`RequestLogRow.ts`) are unix wall-clock seconds; `now` defaults to `time.time()`.
"""

from __future__ import annotations

import math
import time
from collections import Counter
from collections.abc import Iterable, Sequence

import numpy as np
from pydantic import BaseModel

from tokenwise.core.models import RateLimitSnapshot, RequestLogRow, TokenCounts
from tokenwise.core.protocols import QuotaView, RequestLog

CACHE_PATHS = frozenset({"cache_exact", "cache_semantic"})
LLM_PATHS = frozenset({"llm", "llm_escalated", "llm_fallback"})
BUCKET_S = 60


class SeriesPoint(BaseModel):
    t: float  # bucket start, unix seconds
    requests: int = 0
    hits: int = 0
    llm: int = 0
    errors: int = 0
    usd: float = 0.0
    counterfactual_usd: float = 0.0
    p95_ms: float | None = None


class LiveStats(BaseModel):
    now: float
    window_s: int
    requests: int = 0
    by_path: dict[str, int] = {}
    by_tier: dict[str, int] = {}  # LLM-served requests only
    by_model: dict[str, int] = {}  # LLM-served requests only
    hit_rate_exact: float = 0.0
    hit_rate_semantic: float = 0.0
    hit_rate: float = 0.0
    tokens: TokenCounts = TokenCounts()
    estimated_usd: float = 0.0
    counterfactual_usd: float = 0.0
    saved_usd: float = 0.0
    saved_pct: float = 0.0  # 0..100 (can be negative when routing costs more than the counterfactual)
    p50_ms: dict[str, float] = {}  # per path + "overall"
    p95_ms: dict[str, float] = {}
    ratelimit_wait_ms_p95: float = 0.0
    failovers: int = 0
    errors: int = 0
    quota: list[RateLimitSnapshot] = []
    headroom: dict[str, float] = {}  # model -> 0..1
    exhausted: list[str] = []
    series: list[SeriesPoint] = []


def _pct(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def _had_failover(r: RequestLogRow) -> bool:
    if r.path == "llm_fallback":
        return True
    return len({a.model for a in r.attempts}) > 1


def summarize(rows: Iterable[RequestLogRow], now: float, window_s: int) -> LiveStats:
    rows = [r for r in rows if now - window_s <= r.ts <= now]
    n = len(rows)
    by_path = Counter(r.path for r in rows)
    llm_rows = [r for r in rows if r.path in LLM_PATHS]
    by_tier = Counter(r.tier or "none" for r in llm_rows)
    by_model = Counter(r.model or "none" for r in llm_rows)

    est = sum(r.estimated_usd or 0.0 for r in rows)
    cf = sum(r.counterfactual_usd or 0.0 for r in rows)
    saved = sum(
        r.counterfactual_usd - (r.estimated_usd or 0.0) for r in rows if r.counterfactual_usd is not None
    )

    lat_by_path: dict[str, list[float]] = {}
    lat_all: list[float] = []
    for r in rows:
        t = r.latency_ms.get("total")
        if t is not None:
            lat_by_path.setdefault(r.path, []).append(t)
            lat_all.append(t)
    p50 = {p: _pct(v, 50) or 0.0 for p, v in lat_by_path.items()}
    p95 = {p: _pct(v, 95) or 0.0 for p, v in lat_by_path.items()}
    if lat_all:
        p50["overall"] = _pct(lat_all, 50) or 0.0
        p95["overall"] = _pct(lat_all, 95) or 0.0

    # per-minute series covering the whole window (empty buckets included so charts are continuous)
    first = math.floor((now - window_s) / BUCKET_S) * BUCKET_S
    last = math.floor(now / BUCKET_S) * BUCKET_S
    buckets = {t: SeriesPoint(t=float(t)) for t in range(int(first), int(last) + 1, BUCKET_S)}
    bucket_lat: dict[int, list[float]] = {}
    for r in rows:
        b = int(math.floor(r.ts / BUCKET_S) * BUCKET_S)
        sp = buckets.get(b)
        if sp is None:
            continue
        sp.requests += 1
        sp.hits += r.path in CACHE_PATHS
        sp.llm += r.path in LLM_PATHS
        sp.errors += r.path == "error"
        sp.usd += r.estimated_usd or 0.0
        sp.counterfactual_usd += r.counterfactual_usd or 0.0
        if (t := r.latency_ms.get("total")) is not None:
            bucket_lat.setdefault(b, []).append(t)
    for b, v in bucket_lat.items():
        buckets[b].p95_ms = _pct(v, 95)

    return LiveStats(
        now=now,
        window_s=window_s,
        requests=n,
        by_path=dict(by_path),
        by_tier=dict(by_tier),
        by_model=dict(by_model),
        hit_rate_exact=by_path["cache_exact"] / n if n else 0.0,
        hit_rate_semantic=by_path["cache_semantic"] / n if n else 0.0,
        hit_rate=(by_path["cache_exact"] + by_path["cache_semantic"]) / n if n else 0.0,
        tokens=TokenCounts(
            prompt=sum(r.prompt_tokens for r in rows),
            reasoning=sum(r.reasoning_tokens for r in rows),
            output=sum(r.output_tokens for r in rows),
        ),
        estimated_usd=est,
        counterfactual_usd=cf,
        saved_usd=saved,
        saved_pct=(saved / cf * 100.0) if cf > 0 else 0.0,
        p50_ms=p50,
        p95_ms=p95,
        ratelimit_wait_ms_p95=_pct([r.wait_ms for r in llm_rows], 95) or 0.0,
        failovers=sum(_had_failover(r) for r in rows),
        errors=by_path["error"],
        series=[buckets[k] for k in sorted(buckets)],
    )


async def compute_stats(
    log: RequestLog,
    quota: QuotaView,
    models: Sequence[str],
    window_s: int = 3600,
    now: float | None = None,
) -> LiveStats:
    now = time.time() if now is None else now
    rows = await log.since(now - window_s)
    stats = summarize(rows, now, window_s)
    for m in models:
        try:
            stats.quota.append(quota.snapshot(m))
            stats.headroom[m] = float(quota.headroom_ratio(m))
            if quota.is_exhausted(m):
                stats.exhausted.append(m)
        except Exception:  # quota view problems must never break the stats page
            continue
    return stats
