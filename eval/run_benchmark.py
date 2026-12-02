"""Replay benchmark: simulated traffic through the REAL pipeline (cache + router) over recorded LLM calls.

Zero live API calls by construction: the service gets a `ReplayLLMClient`, time is a `FakeClock` set to each
arrival, and `current_intent` is set per request so (a) proxy replay can serve paraphrases from the
canonical recording and (b) cache entries are tagged with the intent that wrote them (false-hit detection).

  uv run python -m eval.run_benchmark --config baseline      # B1/B2/B3
  uv run python -m eval.run_benchmark --all
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import uuid
from collections import Counter
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
from pydantic import BaseModel

from eval.datasets import TrafficRequest
from eval.judge import JudgeVerdict, load_verdicts
from eval.recording import RecordingStore, ReplayLLMClient, current_intent
from eval.stats import bootstrap_ci, p50, p95
from eval.traffic import load_traffic
from tokenwise.core.clock import FakeClock
from tokenwise.core.errors import ReplayMiss
from tokenwise.core.models import QueryOptions, QueryResult
from tokenwise.core.protocols import Clock, LLMClient
from tokenwise.core.textutil import normalize_query

log = logging.getLogger(__name__)

LLM_PATHS = ("llm", "llm_escalated", "llm_fallback")
CACHE_PATHS = ("cache_exact", "cache_semantic")
VerdictKey = tuple[str, str, str | None]


class QueryServiceLike(Protocol):
    async def run(self, query: str, options: QueryOptions) -> QueryResult: ...


class BenchmarkConfig(BaseModel):
    name: str
    router_mode: Literal["fixed", "heuristic", "learned", "cascade"] = "fixed"
    fixed_tier: str | None = "t2"
    cache_enabled: bool = False
    tau: float | None = None  # None → settings.cache.tau
    verifier_enabled: bool = True
    traffic_path: Path = Path("data/eval/traffic_0.jsonl")
    allow_proxy: bool = True
    seed: int = 0
    run_id: str = ""  # filled by run_benchmark; cache namespace = f"bench-{run_id}"
    description: str = ""

    @property
    def cache_namespace(self) -> str:
        return f"bench-{self.run_id or self.name}"


class CI3(BaseModel):
    point: float
    lo: float
    hi: float

    @classmethod
    def of(cls, values: Sequence[float], stat: Any = np.mean, seed: int = 0) -> CI3:
        p, lo, hi = bootstrap_ci(values, stat=stat, n=5000, seed=seed)
        return cls(point=p, lo=lo, hi=hi)

    def fmt(self, digits: int = 2) -> str:
        if math.isnan(self.point):
            return "–"
        return f"{self.point:.{digits}f} [{self.lo:.{digits}f}, {self.hi:.{digits}f}]"


class RequestRow(BaseModel):
    seq: int
    intent_id: str
    variant: str
    path: str
    tier: str | None = None
    model: str | None = None
    effort: str | None = None
    cache_layer: str | None = None
    matched_intent: str | None = None
    false_hit: bool = False
    tokens: int = 0
    usd: float = 0.0
    counterfactual_usd: float = 0.0
    latency_ms: float = 0.0
    wait_ms: float = 0.0
    replay: bool = False
    judge_correctness: float | None = None
    error: str | None = None


class BenchmarkReport(BaseModel):
    name: str
    run_id: str
    config: BenchmarkConfig
    n: int
    n_errors: int
    tokens_per_1k: float
    usd_per_1k: float
    counterfactual_usd_per_1k: float
    p50_ms: CI3
    p95_ms: CI3
    ratelimit_wait_ms_total: float
    judge_mean: CI3
    judge_pass_rate: CI3  # share of judged requests with correctness ≥ 4
    judge_coverage: float  # share of requests with a verdict
    false_hit_rate: CI3  # false hits / cache hits
    false_hits: int
    hit_rate: dict[str, float]  # exact / semantic / total (share of all requests)
    route_share: dict[str, float]  # tier → share of LLM-served requests
    path_counts: dict[str, int]
    proxy_replays: int
    replay_misses: int
    live_api_calls: int


def _verdict_for(verdicts: dict[VerdictKey, JudgeVerdict] | None, key: VerdictKey) -> float | None:
    if not verdicts:
        return None
    v = verdicts.get(key)
    if v is None or not v.parse_ok or v.correctness is None:
        return None
    return float(v.correctness)


async def run_benchmark(
    cfg: BenchmarkConfig,
    make_service: Callable[[BenchmarkConfig, LLMClient, Clock], Awaitable[QueryServiceLike]],
    store: RecordingStore,
    traffic: Sequence[TrafficRequest],
    verdicts: dict[VerdictKey, JudgeVerdict] | None = None,
    rows_out: list[RequestRow] | None = None,
) -> BenchmarkReport:
    """Replay `traffic` through `make_service(cfg, replay_llm, fake_clock)`. Never touches the network."""
    if not cfg.run_id:
        cfg = cfg.model_copy(update={"run_id": f"{cfg.name}-{uuid.uuid4().hex[:8]}"})
    clock = FakeClock(start=0.0)
    llm = ReplayLLMClient(store, allow_proxy=cfg.allow_proxy, clock=clock)
    service = await make_service(cfg, llm, clock)

    # who wrote each cache entry: normalized query → (intent, model, effort)
    writers: dict[str, tuple[str, str | None, str | None]] = {}
    text_intent = {normalize_query(r.text): r.intent_id for r in traffic}
    rows: list[RequestRow] = []
    try:
        for req in sorted(traffic, key=lambda r: (r.t_arrival_s, r.seq)):
            clock.set(req.t_arrival_s)
            token = current_intent.set(req.intent_id)
            try:
                res = await service.run(req.text, QueryOptions())
            except ReplayMiss as e:
                rows.append(RequestRow(seq=req.seq, intent_id=req.intent_id, variant=req.variant, path="error",
                                       error=f"ReplayMiss: {e}"))  # fmt: skip
                continue
            except Exception as e:  # noqa: BLE001 — a failed request is a data point, not a crash
                rows.append(RequestRow(seq=req.seq, intent_id=req.intent_id, variant=req.variant, path="error",
                                       error=f"{type(e).__name__}: {e}"))  # fmt: skip
                continue
            finally:
                current_intent.reset(token)
            rows.append(_row(req, res, writers, text_intent, verdicts))
    finally:
        closer = getattr(service, "aclose", None)
        if closer is not None:
            await closer()

    if rows_out is not None:
        rows_out.extend(rows)
    return _report(cfg, rows, llm)


def _row(
    req: TrafficRequest,
    res: QueryResult,
    writers: dict[str, tuple[str, str | None, str | None]],
    text_intent: dict[str, str],
    verdicts: dict[VerdictKey, JudgeVerdict] | None,
) -> RequestRow:
    m = res.meta
    row = RequestRow(
        seq=req.seq,
        intent_id=req.intent_id,
        variant=req.variant,
        path=m.path,
        tier=m.tier,
        model=m.model,
        effort=m.reasoning_effort,
        cache_layer=m.cache.layer,
        tokens=m.tokens.prompt + m.tokens.reasoning + m.tokens.output,
        usd=m.estimated_usd or 0.0,
        counterfactual_usd=m.counterfactual_usd or 0.0,
        latency_ms=float(m.latency_ms.get("total", sum(m.latency_ms.values()))),
        wait_ms=m.ratelimit_wait_ms,
        replay=m.replay,
    )
    if m.path in CACHE_PATHS:
        key = normalize_query(m.cache.matched_query or "")
        matched = getattr(m.cache, "matched_intent_id", None)
        writer = writers.get(key)
        if matched is None and writer is not None:
            matched = writer[0]
        if matched is None:
            matched = text_intent.get(key)
        row.matched_intent = matched
        row.false_hit = matched is not None and matched != req.intent_id
        if row.false_hit:
            row.judge_correctness = 1.0  # served another intent's answer
        elif writer is not None:
            row.judge_correctness = _verdict_for(verdicts, (req.intent_id, writer[1] or "", writer[2]))
    elif m.path in LLM_PATHS:
        if m.cache.written:
            writers[normalize_query(req.text)] = (req.intent_id, m.model, m.reasoning_effort)
        if m.model:
            row.judge_correctness = _verdict_for(verdicts, (req.intent_id, m.model, m.reasoning_effort))
    return row


def _report(cfg: BenchmarkConfig, rows: list[RequestRow], llm: ReplayLLMClient) -> BenchmarkReport:
    n = len(rows)
    ok = [r for r in rows if r.path != "error"]
    per_1k = 1000.0 / n if n else 0.0
    lat = [r.latency_ms for r in ok]
    hits = [r for r in ok if r.path in CACHE_PATHS]
    llm_rows = [r for r in ok if r.path in LLM_PATHS]
    judged = [r.judge_correctness for r in rows if r.judge_correctness is not None]
    tiers = Counter(r.tier or "?" for r in llm_rows)
    layers = Counter(r.cache_layer for r in hits)
    return BenchmarkReport(
        name=cfg.name,
        run_id=cfg.run_id,
        config=cfg,
        n=n,
        n_errors=n - len(ok),
        tokens_per_1k=sum(r.tokens for r in ok) * per_1k,
        usd_per_1k=sum(r.usd for r in ok) * per_1k,
        counterfactual_usd_per_1k=sum(r.counterfactual_usd for r in ok) * per_1k,
        p50_ms=CI3.of(lat, stat=p50, seed=cfg.seed),
        p95_ms=CI3.of(lat, stat=p95, seed=cfg.seed),
        ratelimit_wait_ms_total=sum(r.wait_ms for r in ok),
        judge_mean=CI3.of(judged, seed=cfg.seed),
        judge_pass_rate=CI3.of([1.0 if j >= 4 else 0.0 for j in judged], seed=cfg.seed),
        judge_coverage=len(judged) / n if n else 0.0,
        false_hit_rate=CI3.of([1.0 if r.false_hit else 0.0 for r in hits], seed=cfg.seed),
        false_hits=sum(r.false_hit for r in hits),
        hit_rate={
            "exact": layers.get("exact", 0) / n if n else 0.0,
            "semantic": layers.get("semantic", 0) / n if n else 0.0,
            "total": len(hits) / n if n else 0.0,
        },
        route_share={t: c / len(llm_rows) for t, c in sorted(tiers.items())} if llm_rows else {},
        path_counts=dict(Counter(r.path for r in rows)),
        proxy_replays=llm.proxy_count,
        replay_misses=llm.miss_count,
        live_api_calls=sum(1 for r in llm_rows if not r.replay),
    )


# --------------------------------------------------------------------------- reporting
def markdown_table(reports: Sequence[BenchmarkReport]) -> str:
    head = (
        "| config | n | tokens/1k | $/1k (est.) | $/1k counterfactual | p50 ms | p95 ms | judge (1-5) | pass≥4 "
        "| hit rate (exact/sem) | false-hit rate | routes | proxy | misses | live calls |"
    )
    sep = "|" + "---|" * 15
    lines = [head, sep]
    for r in reports:
        routes = ", ".join(f"{t} {s:.0%}" for t, s in r.route_share.items()) or "–"
        lines.append(
            f"| {r.name} | {r.n} | {r.tokens_per_1k:,.0f} | {r.usd_per_1k:.4f} | {r.counterfactual_usd_per_1k:.4f} "
            f"| {r.p50_ms.fmt(0)} | {r.p95_ms.fmt(0)} | {r.judge_mean.fmt(2)} | {r.judge_pass_rate.fmt(2)} "
            f"| {r.hit_rate['total']:.1%} ({r.hit_rate['exact']:.1%}/{r.hit_rate['semantic']:.1%}) "
            f"| {r.false_hit_rate.fmt(3)} | {routes} | {r.proxy_replays} | {r.replay_misses} | {r.live_api_calls} |"
        )
    lines.append("")
    lines.append(
        "Brackets = 95% bootstrap CI. $ figures are estimates at paid-tier list prices (free tier = $0)."
    )
    return "\n".join(lines)


def write_report(
    reports: Sequence[BenchmarkReport],
    out_dir: Path | str = Path("results/benchmarks"),
    rows: dict[str, list[RequestRow]] | None = None,
    summary_name: str = "summary",
) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for r in reports:
        (out / f"{r.name}.json").write_text(json.dumps(r.model_dump(mode="json"), indent=2))
        if rows and r.name in rows:
            with (out / f"{r.name}.rows.jsonl").open("w") as f:
                for row in rows[r.name]:
                    f.write(row.model_dump_json() + "\n")
    md = out / f"{summary_name}.md"
    md.write_text(markdown_table(reports) + "\n")
    return md


# --------------------------------------------------------------------------- built-in configs
def builtin_configs(traffic_path: Path) -> dict[str, list[BenchmarkConfig]]:
    def c(name: str, desc: str, **kw: Any) -> BenchmarkConfig:
        return BenchmarkConfig(name=name, description=desc, traffic_path=traffic_path, **kw)

    baseline = [
        c("B1", "always t2 (gpt-oss-120b/medium), no cache", fixed_tier="t2"),
        c("B2", "always t0 (gpt-oss-20b/low), no cache", fixed_tier="t0"),
        c("B3", "always t1 (gpt-oss-120b/low), no cache", fixed_tier="t1"),
    ]
    cache = [
        c("C1", "t2 + cache (L1+L2+verifier)", fixed_tier="t2", cache_enabled=True),
        c("C2", "t2 + cache without verifier", fixed_tier="t2", cache_enabled=True, verifier_enabled=False),
    ]
    router = [
        c("R1", "heuristic router, no cache", router_mode="heuristic", fixed_tier=None),
        c("R2", "learned router, no cache", router_mode="learned", fixed_tier=None),
        c("R3", "cascade t0→t2, no cache", router_mode="cascade", fixed_tier=None),
    ]
    full = [
        c("F1", "heuristic router + cache", router_mode="heuristic", fixed_tier=None, cache_enabled=True),
        c("F2", "learned router + cache", router_mode="learned", fixed_tier=None, cache_enabled=True),
    ]
    groups = {"baseline": baseline, "cache": cache, "router": router, "full": full}
    groups["all"] = [x for g in groups.values() for x in g]
    for x in groups["all"]:
        groups[x.name] = [x]
    return groups


def _resolve_configs(arg: str, traffic: Path) -> list[BenchmarkConfig]:
    groups = builtin_configs(traffic)
    if arg in groups:
        return groups[arg]
    p = Path(arg)
    if p.exists():
        data = (
            json.loads(p.read_text()) if p.suffix == ".json" else __import__("yaml").safe_load(p.read_text())
        )
        items = data if isinstance(data, list) else [data]
        return [BenchmarkConfig(**({"traffic_path": traffic} | it)) for it in items]
    raise SystemExit(
        f"unknown config {arg!r}; built-ins: {', '.join(sorted(groups))} (or a .yaml/.json file)"
    )


def _maybe_verdicts(path: Path | None) -> dict[VerdictKey, JudgeVerdict] | None:
    return load_verdicts(path) if path and Path(path).exists() else None


async def _amain(args: argparse.Namespace) -> int:
    from eval._wiring import WiringError, benchmark_service_factory

    try:
        make_service = benchmark_service_factory()
    except WiringError as e:
        raise SystemExit(str(e)) from e
    cfgs = _resolve_configs("all" if args.all else args.config, args.traffic)
    store = RecordingStore(args.recordings)
    verdicts = _maybe_verdicts(args.verdicts)
    reports, all_rows = [], {}
    for cfg in cfgs:
        traffic = load_traffic(cfg.traffic_path)
        if not traffic:
            raise SystemExit(f"no traffic at {cfg.traffic_path}; run `python -m eval.traffic` first")
        rows: list[RequestRow] = []
        rep = await run_benchmark(cfg, make_service, store, traffic, verdicts, rows_out=rows)
        reports.append(rep)
        all_rows[cfg.name] = rows
        print(
            f"{rep.name}: n={rep.n} errors={rep.n_errors} misses={rep.replay_misses} live={rep.live_api_calls}"
        )
    md = write_report(reports, args.out, all_rows, summary_name="all" if args.all else args.config)
    print(md.read_text())
    return 0 if all(r.live_api_calls == 0 for r in reports) else 2


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eval.run_benchmark")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--config", help="built-in config or group (baseline, cache, router, full, B1…) or a file")
    g.add_argument("--all", action="store_true")
    ap.add_argument("--traffic", type=Path, default=Path("data/eval/traffic_0.jsonl"))
    ap.add_argument("--recordings", type=Path, default=Path("results/recordings.sqlite"))
    ap.add_argument("--verdicts", type=Path, default=Path("results/judge/verdicts.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("results/benchmarks"))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    return asyncio.run(_amain(args))


if __name__ == "__main__":
    raise SystemExit(main())
