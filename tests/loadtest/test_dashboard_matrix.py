from __future__ import annotations

import json
import re
from pathlib import Path

from loadtest.build_dashboard import build
from loadtest.run_matrix import build_level_result, parse_prom_text, render_report, summarize_samples

ROOT = Path(__file__).resolve().parents[2]
DASH = ROOT / "dashboards/grafana/json/tokenwise.json"


def _contract_metrics() -> set[str]:
    text = (ROOT / "CONTRACTS.md").read_text()
    sec = text.split("## 8.", 1)[1].split("## 9.", 1)[0]
    return set(re.findall(r"\btw_[a-z_]+", sec))


def _all_panels(d: dict) -> list[dict]:
    out = []
    for p in d["panels"]:
        out.append(p)
        out.extend(p.get("panels", []))
    return out


def test_dashboard_json_valid_and_in_sync() -> None:
    d = json.loads(DASH.read_text())
    assert d["uid"] == "tokenwise"
    assert d["title"] == "TokenWise — cost & quota-aware RAG"
    assert d["refresh"] == "5s" and d["time"]["from"] == "now-30m"
    assert d["schemaVersion"] >= 39
    assert d == json.loads(json.dumps(build())), "regenerate: uv run python -m loadtest.build_dashboard"


def test_dashboard_panels_use_prometheus_and_contract_metrics() -> None:
    d = json.loads(DASH.read_text())
    known = _contract_metrics()
    assert "tw_requests_total" in known and len(known) >= 15
    used: set[str] = set()
    ids = []
    for p in _all_panels(d):
        ids.append(p["id"])
        assert {"x", "y", "w", "h"} <= set(p["gridPos"])
        if p["type"] == "row":
            continue
        assert p["datasource"] == {"type": "prometheus", "uid": "prometheus"}, p["title"]
        assert p["targets"], p["title"]
        for t in p["targets"]:
            assert t["datasource"]["uid"] == "prometheus"
            names = set(re.findall(r"\btw_[a-z_]+", t["expr"]))
            assert names, t["expr"]
            for n in names:
                base = re.sub(r"_(bucket|sum|count)$", "", n)
                assert base in known, f"{n} not in CONTRACTS §8"
                used.add(base)
    assert len(ids) == len(set(ids))
    # every contract metric is shown somewhere
    assert known <= used, known - used


PROM_BEFORE = """
# TYPE tw_requests_total counter
tw_requests_total{path="llm",tier="t0"} 10
tw_requests_total{path="cache_exact",tier=""} 5
# TYPE tw_llm_attempts_total counter
tw_llm_attempts_total{model="gpt-oss-20b",outcome="rate_limited"} 1
# TYPE tw_failovers_total counter
tw_failovers_total{from_model="gpt-oss-20b",to_model="qwen3.8-27b"} 0
"""
PROM_AFTER = """
# TYPE tw_requests_total counter
tw_requests_total{path="llm",tier="t0"} 20
tw_requests_total{path="cache_exact",tier=""} 15
tw_requests_total{path="cache_semantic",tier=""} 10
# TYPE tw_llm_attempts_total counter
tw_llm_attempts_total{model="gpt-oss-20b",outcome="rate_limited"} 4
tw_llm_attempts_total{model="gpt-oss-20b",outcome="ok"} 30
# TYPE tw_failovers_total counter
tw_failovers_total{from_model="gpt-oss-20b",to_model="qwen3.8-27b"} 2
"""


def test_level_result_from_metrics_and_csv(tmp_path: Path) -> None:
    csv_path = tmp_path / "run_10_stats.csv"
    csv_path.write_text(
        "Type,Name,Request Count,Failure Count,Median Response Time,Requests/s,50%,95%,99%\n"
        "POST,/v1/query [popular],90,9,100,1.5,100,900,1500\n"
        ",Aggregated,100,10,110,1.7,110,950,1600\n"
    )
    r = build_level_result(
        10,
        csv_path,
        tmp_path / "missing.json",
        parse_prom_text(PROM_BEFORE),
        parse_prom_text(PROM_AFTER),
        {"m": {"rate_limited": 1, "quota_exhausted": 0}},
        {"m": {"rate_limited": 6, "quota_exhausted": 1}},
    )
    assert r.source == "locust csv"
    assert r.rps == 1.7 and r.p95 == 950 and r.failure_pct == 10.0
    assert r.cache_hit_pct == 100.0 * 20 / 30
    assert r.api_rate_limited == 3 and r.failovers == 2 and r.mock_429s == 6
    md = render_report([r], {"host": "h"})
    assert "| 10 | 1.70 | 110 | 950 | 1600 | 10.0 |" in md


def test_level_result_from_samples(tmp_path: Path) -> None:
    reqs = [
        {"kind": "query", "ms": float(i), "path": "llm", "ok": True, "status": 200, "t": 1.0}
        for i in range(1, 11)
    ]
    reqs += [{"kind": "query", "ms": 5.0, "path": "cache_exact", "ok": True, "status": 200, "t": 1.0}] * 5
    reqs += [
        {
            "kind": "stream",
            "ms": 50.0,
            "ttft_ms": 20.0,
            "path": "cache_semantic",
            "ok": True,
            "status": 200,
            "t": 1,
        }
    ]
    reqs += [{"kind": "query", "ms": 1000.0, "path": None, "ok": False, "status": 503, "t": 1.0}]
    f = tmp_path / "s.json"
    f.write_text(json.dumps({"started": 0.0, "stopped": 17.0, "requests": reqs}))
    s = summarize_samples(f)
    assert s["n"] == 17 and s["rps"] == 1.0
    assert s["failure_pct"] == 100 / 17
    assert s["cache_hit_pct"] == 100.0 * 6 / 16
    assert s["ttft_p50"] == 20.0 and s["paths"]["llm"] == 10
    r = build_level_result(50, None, f, None, None, None, None)
    assert r.source == "samples" and r.p50 is not None and r.by_path["llm"]["n"] == 10
    md = render_report([r], {})
    assert "**50 users**" in md and "| llm | 10 |" in md
