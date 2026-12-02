"""Run a matrix of headless Locust load tests and write results/loadtest/report.md.

It does NOT start the services. Before running:
  1. docker compose up -d                                   # qdrant, redis, prometheus, grafana
  2. uv run python -m loadtest.mock_llm --port 9100          # Groq-like mock LLM (no real API calls)
  3. TW_PROFILE=loadtest uv run python -m tokenwise serve          # API on :8000, providers -> mock
  4. uv run python -m loadtest.run_matrix --users 10,50,100 --duration 60

For each user count N it runs
  uv run locust -f loadtest/locustfile.py --headless -u N -r N/10 -t T --host H --csv results/loadtest/<label>_<N>
and scrapes the API's /metrics and the mock's /stats before/after to report cache hit rate, 429s and failovers.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shlex
import subprocess
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

OUT_DIR = Path("results/loadtest")
LOCUSTFILE = Path("loadtest/locustfile.py")
MetricKey = tuple[str, tuple[tuple[str, str], ...]]


# --------------------------------------------------------------------------- parsing helpers
def parse_prom_text(text: str) -> dict[MetricKey, float]:
    """Prometheus text exposition -> {(sample_name, sorted label items): value}."""
    from prometheus_client.parser import text_string_to_metric_families

    out: dict[MetricKey, float] = {}
    for fam in text_string_to_metric_families(text):
        for s in fam.samples:
            out[(s.name, tuple(sorted(s.labels.items())))] = float(s.value)
    return out


def metric_delta(
    before: dict[MetricKey, float], after: dict[MetricKey, float], name: str, **match: str
) -> dict[tuple[tuple[str, str], ...], float]:
    """Per-label-set increase of sample `name` (only label sets matching `match`)."""
    out: dict[tuple[tuple[str, str], ...], float] = {}
    for (n, labels), v in after.items():
        if n != name:
            continue
        ld = dict(labels)
        if any(ld.get(k) != val for k, val in match.items()):
            continue
        d = v - before.get((n, labels), 0.0)
        if d < 0:  # counter reset (API restarted)
            d = v
        out[labels] = d
    return out


def sum_delta(
    before: dict[MetricKey, float], after: dict[MetricKey, float], name: str, **match: str
) -> float:
    return sum(metric_delta(before, after, name, **match).values())


def parse_stats_csv(path: Path) -> dict[str, dict[str, str]]:
    """Locust `<prefix>_stats.csv` -> {"<Type> <Name>" or "Aggregated": row}."""
    rows: dict[str, dict[str, str]] = {}
    with Path(path).open(newline="") as f:
        for r in csv.DictReader(f):
            key = (
                "Aggregated" if r.get("Name") == "Aggregated" else f"{r.get('Type', '')} {r.get('Name', '')}"
            )
            rows[key] = r
    return rows


def _f(v: Any) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) else x


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    xs = sorted(values)
    k = (len(xs) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def summarize_samples(path: Path) -> dict[str, Any] | None:
    """Summarise the raw per-request JSON written by the locustfile (LOAD_RESULTS_OUT)."""
    p = Path(path)
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    reqs = d.get("requests") or []
    if not reqs:
        return {"n": 0}
    started = d["started"] if d.get("started") is not None else min(r["t"] for r in reqs)
    stopped = d["stopped"] if d.get("stopped") is not None else max(r["t"] for r in reqs)
    dur = max(1e-6, stopped - started)
    ms = [float(r["ms"]) for r in reqs]
    ttft = [float(r["ttft_ms"]) for r in reqs if r.get("kind") == "stream" and r.get("ttft_ms") is not None]
    paths = Counter(str(r.get("path")) for r in reqs if r.get("ok"))
    ok_n = sum(1 for r in reqs if r.get("ok"))
    by_path: dict[str, dict[str, float | None]] = {}
    for pth in paths:
        lat = [float(r["ms"]) for r in reqs if r.get("ok") and str(r.get("path")) == pth]
        by_path[pth] = {"n": len(lat), "p50": percentile(lat, 0.5), "p95": percentile(lat, 0.95)}
    cache_n = paths.get("cache_exact", 0) + paths.get("cache_semantic", 0)
    return {
        "n": len(reqs),
        "duration_s": dur,
        "rps": len(reqs) / dur,
        "p50": percentile(ms, 0.5),
        "p95": percentile(ms, 0.95),
        "p99": percentile(ms, 0.99),
        "failure_pct": 100.0 * (len(reqs) - ok_n) / len(reqs),
        "cache_hit_pct": 100.0 * cache_n / ok_n if ok_n else None,
        "exact_pct": 100.0 * paths.get("cache_exact", 0) / ok_n if ok_n else None,
        "semantic_pct": 100.0 * paths.get("cache_semantic", 0) / ok_n if ok_n else None,
        "ttft_p50": percentile(ttft, 0.5),
        "ttft_p95": percentile(ttft, 0.95),
        "paths": dict(paths),
        "by_path": by_path,
        "status": dict(Counter(str(r.get("status")) for r in reqs)),
    }


# --------------------------------------------------------------------------- results
@dataclass
class LevelResult:
    users: int
    rps: float | None = None
    p50: float | None = None
    p95: float | None = None
    p99: float | None = None
    failure_pct: float | None = None
    cache_hit_pct: float | None = None
    exact_pct: float | None = None
    semantic_pct: float | None = None
    mock_429s: float | None = None
    api_rate_limited: float | None = None
    failovers: float | None = None
    ttft_p50: float | None = None
    ttft_p95: float | None = None
    paths: dict[str, int] = field(default_factory=dict)
    by_path: dict[str, Any] = field(default_factory=dict)
    source: str = ""
    exit_code: int | None = None


def build_level_result(
    users: int,
    stats_csv: Path | None,
    samples_json: Path | None,
    metrics_before: dict[MetricKey, float] | None,
    metrics_after: dict[MetricKey, float] | None,
    mock_before: dict[str, Any] | None,
    mock_after: dict[str, Any] | None,
) -> LevelResult:
    res = LevelResult(users=users)
    summ = summarize_samples(samples_json) if samples_json else None
    if summ and summ.get("n"):
        for k in ("rps", "p50", "p95", "p99", "failure_pct", "cache_hit_pct", "exact_pct", "semantic_pct"):
            setattr(res, k, summ.get(k))
        res.ttft_p50, res.ttft_p95 = summ.get("ttft_p50"), summ.get("ttft_p95")
        res.paths, res.by_path = summ["paths"], summ["by_path"]
        res.source = "samples"
    elif stats_csv and Path(stats_csv).exists():
        agg = parse_stats_csv(stats_csv).get("Aggregated", {})
        n = _f(agg.get("Request Count")) or 0
        fails = _f(agg.get("Failure Count")) or 0
        res.rps = _f(agg.get("Requests/s"))
        res.p50, res.p95, res.p99 = _f(agg.get("50%")), _f(agg.get("95%")), _f(agg.get("99%"))
        res.failure_pct = 100.0 * fails / n if n else None
        res.source = "locust csv"
    if metrics_before is not None and metrics_after is not None:
        if res.cache_hit_pct is None:
            by_path = metric_delta(metrics_before, metrics_after, "tw_requests_total")
            tot = sum(by_path.values())
            hits = sum(
                v for lab, v in by_path.items() if dict(lab).get("path") in ("cache_exact", "cache_semantic")
            )
            res.cache_hit_pct = 100.0 * hits / tot if tot else None
        res.api_rate_limited = sum_delta(
            metrics_before, metrics_after, "tw_llm_attempts_total", outcome="rate_limited"
        ) + sum_delta(metrics_before, metrics_after, "tw_llm_attempts_total", outcome="quota_exhausted")
        res.failovers = sum_delta(metrics_before, metrics_after, "tw_failovers_total")
    if mock_before is not None and mock_after is not None:
        total = 0.0
        for model, st in mock_after.items():
            b = mock_before.get(model, {})
            for k in ("rate_limited", "quota_exhausted"):
                total += max(0, st.get(k, 0) - b.get(k, 0))
        res.mock_429s = total
    return res


def _fmt(v: float | None, nd: int = 0, suffix: str = "") -> str:
    if v is None:
        return "–"
    return f"{v:.{nd}f}{suffix}"


def render_report(results: list[LevelResult], meta: dict[str, Any]) -> str:
    lines = [
        "# TokenWise load test report",
        "",
        f"- generated: {meta.get('generated', '')}",
        f"- host: `{meta.get('host', '')}`  duration per level: {meta.get('duration_s', '')} s  "
        f"think time: {meta.get('wait', '1–3 s')}",
        f"- mock: `{meta.get('mock_url') or 'not scraped'}`  metrics: `{meta.get('metrics_url') or 'not scraped'}`",
        "- LLM providers = local Groq-like mock (`TW_PROFILE=loadtest`), so 429s/failovers reflect the "
        "free-tier limits the mock enforces (8k TPM / 30 RPM / 1k RPD per Groq model).",
        "",
        "| users | rps | p50 ms | p95 ms | p99 ms | failure % | cache hit % (exact/sem) | 429s (mock) "
        "| rate-limited attempts (API) | failovers | stream TTFT p50/p95 ms |",
        "|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|",
    ]
    for r in results:
        hit = _fmt(r.cache_hit_pct, 1)
        if r.exact_pct is not None:
            hit += f" ({_fmt(r.exact_pct, 1)}/{_fmt(r.semantic_pct, 1)})"
        lines.append(
            f"| {r.users} | {_fmt(r.rps, 2)} | {_fmt(r.p50)} | {_fmt(r.p95)} | {_fmt(r.p99)} | "
            f"{_fmt(r.failure_pct, 1)} | {hit} | {_fmt(r.mock_429s)} | {_fmt(r.api_rate_limited)} | "
            f"{_fmt(r.failovers)} | {_fmt(r.ttft_p50)}/{_fmt(r.ttft_p95)} |"
        )
    lines += ["", "## Served-path breakdown (successful requests)", ""]
    for r in results:
        if not r.by_path:
            continue
        lines.append(f"**{r.users} users**")
        lines.append("")
        lines.append("| path | n | p50 ms | p95 ms |")
        lines.append("|---|---:|---:|---:|")
        for pth, d in sorted(r.by_path.items(), key=lambda kv: -(kv[1].get("n") or 0)):
            lines.append(f"| {pth} | {d.get('n')} | {_fmt(d.get('p50'))} | {_fmt(d.get('p95'))} |")
        lines.append("")
    lines += [
        "## Notes",
        "",
        "- Percentiles are exact over raw per-request samples when available (`source=samples`), "
        "otherwise taken from Locust's aggregated CSV row.",
        "- The semantic/exact cache stays warm across levels, so later levels see higher hit rates.",
        "- `429s (mock)` counts rejections by the mock (RPM/TPM/RPD); `rate-limited attempts (API)` is "
        '`tw_llm_attempts_total{outcome=~"rate_limited|quota_exhausted"}` — lower than mock 429s when the '
        "limiter queues requests locally before they reach the provider.",
        "",
        "Reproduce:",
        "",
        "```bash",
        "docker compose up -d",
        "uv run python -m loadtest.mock_llm --port 9100 &",
        "TW_PROFILE=loadtest uv run python -m tokenwise serve &",
        f"uv run python -m loadtest.run_matrix {meta.get('argv', '')}",
        "```",
        "",
        "<details><summary>raw</summary>",
        "",
        "```json",
        json.dumps([asdict(r) for r in results], indent=1, default=str),
        "```",
        "</details>",
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- runner
def _scrape_metrics(url: str | None) -> dict[MetricKey, float] | None:
    if not url:
        return None
    try:
        r = httpx.get(url, timeout=5.0)
        r.raise_for_status()
        return parse_prom_text(r.text)
    except Exception as e:
        print(f"  ! could not scrape {url}: {e}", file=sys.stderr)
        return None


def _mock_call(base: str | None, method: str, path: str) -> dict[str, Any] | None:
    if not base:
        return None
    try:
        r = httpx.request(method, base.rstrip("/") + path, timeout=5.0)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        print(f"  ! mock {path} failed: {e}", file=sys.stderr)
        return None


def run_level(
    users: int,
    *,
    duration_s: int,
    host: str,
    label: str,
    out_dir: Path,
    locust_cmd: list[str],
    extra_args: list[str],
    env: dict[str, str],
) -> tuple[int, Path, Path]:
    prefix = out_dir / f"{label}_{users}"
    samples = out_dir / f"{label}_{users}_samples.json"
    rate = max(1, round(users / 10))
    cmd = [
        *locust_cmd,
        "-f",
        str(LOCUSTFILE),
        "--headless",
        "-u",
        str(users),
        "-r",
        str(rate),
        "-t",
        f"{duration_s}s",
        "--host",
        host,
        "--csv",
        str(prefix),
        "--only-summary",
        *extra_args,
    ]
    print(f"$ {shlex.join(cmd)}")
    proc = subprocess.run(
        cmd,
        env={**os.environ, **env, "LOAD_RESULTS_OUT": str(samples)},
        timeout=duration_s + 180,
        check=False,
    )
    return proc.returncode, Path(f"{prefix}_stats.csv"), samples


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run the TokenWise load-test matrix (services must be running)")
    ap.add_argument("--users", default="10,50,100", help="comma-separated user counts")
    ap.add_argument("--duration", type=int, default=60, help="seconds per level")
    ap.add_argument("--host", default="http://127.0.0.1:8000")
    ap.add_argument("--label", default="run")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--metrics-url", default=None, help="default: <host>/metrics; 'none' to skip")
    ap.add_argument("--mock-url", default="http://127.0.0.1:9100", help="'none' to skip mock stats")
    ap.add_argument(
        "--no-reset-mock", action="store_true", help="keep mock rate-limit buckets between levels"
    )
    ap.add_argument("--pause", type=float, default=5.0, help="seconds between levels")
    ap.add_argument("--locust-cmd", default="uv run locust")
    ap.add_argument("--wait-min", type=float, default=None, help="sets LOAD_WAIT_MIN")
    ap.add_argument("--wait-max", type=float, default=None, help="sets LOAD_WAIT_MAX")
    ap.add_argument("--extra", default="", help="extra locust args, e.g. 'TokenwiseUser'")
    a = ap.parse_args(argv)

    users = [int(x) for x in a.users.split(",") if x.strip()]
    metrics_url = None if a.metrics_url == "none" else (a.metrics_url or a.host.rstrip("/") + "/metrics")
    mock_url = None if a.mock_url == "none" else a.mock_url
    env: dict[str, str] = {}
    if a.wait_min is not None:
        env["LOAD_WAIT_MIN"] = str(a.wait_min)
    if a.wait_max is not None:
        env["LOAD_WAIT_MAX"] = str(a.wait_max)
    a.out_dir.mkdir(parents=True, exist_ok=True)

    try:
        httpx.get(a.host.rstrip("/") + "/healthz", timeout=5.0)
    except Exception as e:
        print(
            f"API at {a.host} is not reachable ({e}). Start it with: TW_PROFILE=loadtest uv run python -m tokenwise serve"
        )
        return 2

    results: list[LevelResult] = []
    for i, n in enumerate(users):
        if i and a.pause:
            time.sleep(a.pause)
        if mock_url and not a.no_reset_mock:
            _mock_call(mock_url, "POST", "/admin/reset")
        m0, s0 = _scrape_metrics(metrics_url), _mock_call(mock_url, "GET", "/stats")
        code, stats_csv, samples = run_level(
            n,
            duration_s=a.duration,
            host=a.host,
            label=a.label,
            out_dir=a.out_dir,
            locust_cmd=shlex.split(a.locust_cmd),
            extra_args=shlex.split(a.extra),
            env=env,
        )
        time.sleep(6)  # let Prometheus scrape the tail (scrape_interval 5 s) and in-flight requests finish
        m1, s1 = _scrape_metrics(metrics_url), _mock_call(mock_url, "GET", "/stats")
        res = build_level_result(n, stats_csv, samples, m0, m1, s0, s1)
        res.exit_code = code
        results.append(res)
        print(
            f"  users={n} rps={_fmt(res.rps, 2)} p50={_fmt(res.p50)} p95={_fmt(res.p95)} "
            f"fail={_fmt(res.failure_pct, 1)}% hit={_fmt(res.cache_hit_pct, 1)}% 429s={_fmt(res.mock_429s)}"
        )

    meta = {
        "generated": datetime.now(UTC).isoformat(timespec="seconds"),
        "host": a.host,
        "duration_s": a.duration,
        "mock_url": mock_url,
        "metrics_url": metrics_url,
        "wait": f"{env.get('LOAD_WAIT_MIN', '1')}–{env.get('LOAD_WAIT_MAX', '3')} s",
        "argv": shlex.join(argv if argv is not None else sys.argv[1:]),
    }
    report = a.out_dir / "report.md"
    report.write_text(render_report(results, meta))
    print(f"wrote {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
