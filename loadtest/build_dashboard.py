"""Generate dashboards/grafana/json/tokenwise.json (Grafana provisioned dashboard).

  uv run python -m loadtest.build_dashboard

Edit panels here, not in the JSON. Only CONTRACTS §8 metric names are used.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

OUT = Path("dashboards/grafana/json/tokenwise.json")
DS = {"type": "prometheus", "uid": "prometheus"}
RI = "$__rate_interval"

_next_id = 0


def _id() -> int:
    global _next_id
    _next_id += 1
    return _next_id


def target(expr: str, legend: str = "", ref: str = "A", instant: bool = False) -> dict[str, Any]:
    t: dict[str, Any] = {"datasource": DS, "expr": expr, "legendFormat": legend or "__auto", "refId": ref}
    if instant:
        t["instant"] = True
        t["range"] = False
    else:
        t["range"] = True
    return t


def _targets(exprs: list[tuple[str, str]], instant: bool = False) -> list[dict[str, Any]]:
    return [target(e, lg, chr(ord("A") + i), instant) for i, (e, lg) in enumerate(exprs)]


def row(title: str, y: int) -> dict[str, Any]:
    return {
        "type": "row",
        "id": _id(),
        "title": title,
        "collapsed": False,
        "gridPos": {"h": 1, "w": 24, "x": 0, "y": y},
        "panels": [],
    }


def timeseries(
    title: str,
    exprs: list[tuple[str, str]],
    pos: tuple[int, int, int, int],
    unit: str = "short",
    desc: str = "",
    stack: bool = False,
    draw: str = "line",
    decimals: int | None = None,
) -> dict[str, Any]:
    x, y, w, h = pos
    custom: dict[str, Any] = {
        "drawStyle": draw,
        "lineWidth": 2,
        "fillOpacity": 25 if stack else 8,
        "showPoints": "never",
        "spanNulls": True,
        "stacking": {"mode": "normal" if stack else "none", "group": "A"},
        "axisSoftMin": 0,
    }
    defaults: dict[str, Any] = {"unit": unit, "custom": custom, "color": {"mode": "palette-classic"}}
    if decimals is not None:
        defaults["decimals"] = decimals
    return {
        "type": "timeseries",
        "id": _id(),
        "title": title,
        "description": desc,
        "datasource": DS,
        "gridPos": {"h": h, "w": w, "x": x, "y": y},
        "targets": _targets(exprs),
        "fieldConfig": {"defaults": defaults, "overrides": []},
        "options": {
            "legend": {
                "displayMode": "table",
                "placement": "bottom",
                "showLegend": True,
                "calcs": ["lastNotNull", "max"],
            },
            "tooltip": {"mode": "multi", "sort": "desc"},
        },
    }


def stat(
    title: str,
    exprs: list[tuple[str, str]],
    pos: tuple[int, int, int, int],
    unit: str = "short",
    desc: str = "",
    decimals: int | None = None,
    thresholds: list[tuple[float | None, str]] | None = None,
) -> dict[str, Any]:
    x, y, w, h = pos
    steps = [{"color": c, "value": v} for v, c in (thresholds or [(None, "blue")])]
    defaults: dict[str, Any] = {
        "unit": unit,
        "color": {"mode": "thresholds"},
        "thresholds": {"mode": "absolute", "steps": steps},
    }
    if decimals is not None:
        defaults["decimals"] = decimals
    return {
        "type": "stat",
        "id": _id(),
        "title": title,
        "description": desc,
        "datasource": DS,
        "gridPos": {"h": h, "w": w, "x": x, "y": y},
        "targets": _targets(exprs, instant=True),
        "fieldConfig": {"defaults": defaults, "overrides": []},
        "options": {
            "reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
            "colorMode": "value",
            "graphMode": "none",
            "justifyMode": "auto",
            "textMode": "auto",
            "orientation": "auto",
        },
    }


def piechart(
    title: str, exprs: list[tuple[str, str]], pos: tuple[int, int, int, int], desc: str = ""
) -> dict[str, Any]:
    x, y, w, h = pos
    return {
        "type": "piechart",
        "id": _id(),
        "title": title,
        "description": desc,
        "datasource": DS,
        "gridPos": {"h": h, "w": w, "x": x, "y": y},
        "targets": _targets(exprs, instant=True),
        "fieldConfig": {"defaults": {"unit": "short", "color": {"mode": "palette-classic"}}, "overrides": []},
        "options": {
            "pieType": "donut",
            "reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
            "legend": {
                "displayMode": "table",
                "placement": "right",
                "showLegend": True,
                "values": ["value", "percent"],
            },
            "tooltip": {"mode": "single"},
        },
    }


def bargauge(
    title: str,
    exprs: list[tuple[str, str]],
    pos: tuple[int, int, int, int],
    unit: str = "short",
    desc: str = "",
) -> dict[str, Any]:
    x, y, w, h = pos
    return {
        "type": "bargauge",
        "id": _id(),
        "title": title,
        "description": desc,
        "datasource": DS,
        "gridPos": {"h": h, "w": w, "x": x, "y": y},
        "targets": _targets(exprs, instant=True),
        "fieldConfig": {
            "defaults": {
                "unit": unit,
                "min": 0,
                "color": {"mode": "thresholds"},
                "thresholds": {
                    "mode": "percentage",
                    "steps": [
                        {"color": "red", "value": None},
                        {"color": "orange", "value": 20},
                        {"color": "green", "value": 50},
                    ],
                },
            },
            "overrides": [],
        },
        "options": {
            "displayMode": "gradient",
            "orientation": "horizontal",
            "showUnfilled": True,
            "reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
        },
    }


def q(p: float, metric: str, by: str) -> str:
    return f"histogram_quantile({p}, sum by (le, {by}) (rate({metric}_bucket[{RI}])))"


HITS = 'sum(rate(tw_cache_lookups_total{{layer="{layer}",outcome="hit"}}[{w}]))'
LOOKUPS = 'sum(rate(tw_cache_lookups_total{{layer="{layer}"}}[{w}]))'


def build() -> dict[str, Any]:
    global _next_id
    _next_id = 0
    panels: list[dict[str, Any]] = []
    y = 0

    # ---------------- overview
    panels.append(row("Overview", y))
    y += 1
    hit_any = (
        '(sum(increase(tw_cache_lookups_total{layer=~"exact|semantic",outcome="hit"}[$__range])))'
        ' / clamp_min(sum(increase(tw_cache_lookups_total{layer="exact"}[$__range])), 1)'
    )
    panels += [
        stat(
            "Requests (range)",
            [("sum(increase(tw_requests_total[$__range]))", "requests")],
            (0, y, 4, 4),
            decimals=0,
            desc="Total queries answered in the selected time range (all paths).",
        ),
        stat(
            "Cache hit rate (range)",
            [(hit_any, "hit rate")],
            (4, y, 4, 4),
            unit="percentunit",
            decimals=1,
            thresholds=[(None, "orange"), (0.2, "yellow"), (0.4, "green")],
            desc="(exact hits + semantic hits) / exact lookups. Every request does one exact lookup.",
        ),
        stat(
            "Estimated $ (range)",
            [("sum(increase(tw_estimated_usd_total[$__range]))", "spent")],
            (8, y, 4, 4),
            unit="currencyUSD",
            decimals=4,
            desc="What the LLM calls would cost at list prices (free tier: we pay $0).",
        ),
        stat(
            "Counterfactual $ (range)",
            [("sum(increase(tw_counterfactual_usd_total[$__range]))", "always-t2, no cache")],
            (12, y, 4, 4),
            unit="currencyUSD",
            decimals=4,
            desc="Cost if every request went to the counterfactual tier (t2) without caching.",
        ),
        stat(
            "Saved $ (range)",
            [
                (
                    "sum(increase(tw_counterfactual_usd_total[$__range])) - sum(increase(tw_estimated_usd_total[$__range]))",
                    "saved",
                )
            ],
            (16, y, 4, 4),
            unit="currencyUSD",
            decimals=4,
            thresholds=[(None, "red"), (0, "green")],
        ),
        stat(
            "Failovers (range)",
            [("sum(increase(tw_failovers_total[$__range]))", "failovers")],
            (20, y, 4, 4),
            decimals=0,
            thresholds=[(None, "green"), (1, "orange"), (20, "red")],
        ),
    ]
    y += 4

    # ---------------- traffic & cache
    panels.append(row("Traffic & cache", y))
    y += 1
    panels += [
        timeseries(
            "Requests/s by path",
            [(f"sum by (path) (rate(tw_requests_total[{RI}]))", "{{path}}")],
            (0, y, 12, 8),
            unit="reqps",
            stack=True,
            desc="Served path: cache_exact | cache_semantic | llm | llm_escalated | llm_fallback | error.",
        ),
        timeseries(
            "Cache hit rate: exact / semantic",
            [
                (
                    f"{HITS.format(layer='exact', w=RI)} / {LOOKUPS.format(layer='exact', w=RI)}",
                    "exact (of all lookups)",
                ),
                (
                    f"{HITS.format(layer='semantic', w=RI)} / {LOOKUPS.format(layer='semantic', w=RI)}",
                    "semantic (of exact misses)",
                ),
                (
                    f"({HITS.format(layer='exact', w=RI)} + {HITS.format(layer='semantic', w=RI)})"
                    f" / {LOOKUPS.format(layer='exact', w=RI)}",
                    "overall",
                ),
            ],
            (12, y, 8, 8),
            unit="percentunit",
            desc="From tw_cache_lookups_total{layer,outcome}. Semantic rate is relative to semantic lookups.",
        ),
        stat(
            "Hit rate now (5m)",
            [
                (
                    f"{HITS.format(layer='exact', w='5m')} / {LOOKUPS.format(layer='exact', w='5m')}",
                    "exact",
                ),
                (
                    f"{HITS.format(layer='semantic', w='5m')} / {LOOKUPS.format(layer='exact', w='5m')}",
                    "semantic",
                ),
            ],
            (20, y, 4, 8),
            unit="percentunit",
            decimals=1,
            desc="Share of all requests served by each cache layer over the last 5 minutes.",
        ),
    ]
    y += 8
    panels += [
        piechart(
            "Route share by tier (LLM-served, range)",
            [('sum by (tier) (increase(tw_requests_total{path=~"llm.*"}[$__range]))', "{{tier}}")],
            (0, y, 8, 8),
            desc="Which tier answered requests that reached an LLM (t0=20b/low, t1=120b/low, t2=120b/medium).",
        ),
        timeseries(
            "Route decisions/s by router & tier",
            [(f"sum by (router, tier) (rate(tw_route_decisions_total[{RI}]))", "{{router}} → {{tier}}")],
            (8, y, 8, 8),
            unit="reqps",
            stack=True,
        ),
        timeseries(
            "Cache writes/s by outcome",
            [
                (
                    f"sum by (written, reason) (rate(tw_cache_writes_total[{RI}]))",
                    "written={{written}} {{reason}}",
                )
            ],
            (16, y, 8, 8),
            unit="reqps",
            stack=True,
            desc="Why answers were / were not written to the cache (write policy).",
        ),
    ]
    y += 8

    # ---------------- latency
    panels.append(row("Latency", y))
    y += 1
    panels += [
        timeseries(
            "Request latency p50 / p95 / p99 by path",
            [
                (q(0.5, "tw_request_latency_seconds", "path"), "p50 {{path}}"),
                (q(0.95, "tw_request_latency_seconds", "path"), "p95 {{path}}"),
                (q(0.99, "tw_request_latency_seconds", "path"), "p99 {{path}}"),
            ],
            (0, y, 12, 9),
            unit="s",
        ),
        timeseries(
            "Stage latency p95",
            [(q(0.95, "tw_stage_latency_seconds", "stage"), "{{stage}}")],
            (12, y, 12, 9),
            unit="s",
            desc="embed, cache, verify, retrieve, route, wait, llm_ttft, llm_total, total.",
        ),
    ]
    y += 9

    # ---------------- tokens & cost
    panels.append(row("Tokens & cost", y))
    y += 1
    panels += [
        timeseries(
            "Tokens/min by model & kind",
            [(f"sum by (model, kind) (rate(tw_llm_tokens_total[{RI}])) * 60", "{{model}} {{kind}}")],
            (0, y, 12, 8),
            unit="short",
            stack=True,
            desc="kind = prompt | reasoning | output. Groq free tier: 8k TPM per model.",
        ),
        timeseries(
            "Cumulative $: estimated vs counterfactual",
            [
                ("sum(tw_estimated_usd_total)", "estimated (actual routing + cache)"),
                ("sum(tw_counterfactual_usd_total)", "counterfactual (always t2, no cache)"),
                ("sum(tw_counterfactual_usd_total) - sum(tw_estimated_usd_total)", "saved"),
            ],
            (12, y, 12, 8),
            unit="currencyUSD",
            decimals=4,
            desc="Counters since API start (reset on restart).",
        ),
    ]
    y += 8
    panels.append(
        timeseries(
            "Estimated $/h by model",
            [(f"sum by (model) (rate(tw_estimated_usd_total[{RI}])) * 3600", "{{model}}")],
            (0, y, 12, 7),
            unit="currencyUSD",
            stack=True,
        )
    )
    panels.append(
        timeseries(
            "Token-estimate error ratio (p50 / p95)",
            [
                (q(0.5, "tw_token_estimate_error_ratio", "model"), "p50 {{model}}"),
                (q(0.95, "tw_token_estimate_error_ratio", "model"), "p95 {{model}}"),
            ],
            (12, y, 12, 7),
            unit="percentunit",
            desc="Pre-call tiktoken estimate vs provider-reported prompt tokens. Drives limiter reservations.",
        )
    )
    y += 7

    # ---------------- quota & resilience
    panels.append(row("Quota & resilience", y))
    y += 1
    panels += [
        timeseries(
            "Quota remaining per model",
            [("sum by (model, kind) (tw_quota_remaining)", "{{model}} {{kind}}")],
            (0, y, 12, 8),
            unit="short",
            desc="kind = tpm (tokens this minute) | rpd (requests today) | tpd (tokens today). From x-ratelimit headers or local accounting.",
        ),
        bargauge(
            "TPM remaining now",
            [('sum by (model) (tw_quota_remaining{kind="tpm"})', "{{model}}")],
            (12, y, 6, 8),
            desc="Groq free tier: 8,000 tokens/min per model.",
        ),
        bargauge(
            "Requests remaining today (RPD)",
            [('sum by (model) (tw_quota_remaining{kind="rpd"})', "{{model}}")],
            (18, y, 6, 8),
            desc="Groq free tier: 1,000 requests/day per model.",
        ),
    ]
    y += 8
    panels += [
        timeseries(
            "Rate-limit wait p95 by model",
            [(q(0.95, "tw_ratelimit_wait_seconds", "model"), "{{model}}")],
            (0, y, 8, 8),
            unit="s",
            desc="Time spent queued in the local limiter + retry backoff before a call.",
        ),
        timeseries(
            "LLM attempts/s by outcome",
            [(f"sum by (model, outcome) (rate(tw_llm_attempts_total[{RI}]))", "{{model}} {{outcome}}")],
            (8, y, 8, 8),
            unit="reqps",
            stack=True,
            desc="ok | rate_limited (429) | quota_exhausted | unavailable | too_large | bad_request | empty.",
        ),
        timeseries(
            "Failovers (per minute)",
            [
                (
                    f"sum by (from_model, to_model) (rate(tw_failovers_total[{RI}])) * 60",
                    "{{from_model}} → {{to_model}}",
                )
            ],
            (16, y, 8, 8),
            unit="short",
            draw="bars",
        ),
    ]
    y += 8
    panels.append(
        timeseries(
            "Errors/s by type",
            [(f"sum by (type) (rate(tw_errors_total[{RI}]))", "{{type}}")],
            (0, y, 24, 7),
            unit="reqps",
            stack=True,
        )
    )

    return {
        "uid": "tokenwise",
        "title": "TokenWise — cost & quota-aware RAG",
        "description": "Semantic cache + model routing on free-tier Groq/Gemini: traffic, cache, latency, tokens, $, quota.",
        "tags": ["tokenwise", "rag", "llm"],
        "timezone": "browser",
        "editable": False,
        "graphTooltip": 1,
        "schemaVersion": 41,
        "version": 1,
        "refresh": "5s",
        "time": {"from": "now-30m", "to": "now"},
        "timepicker": {"refresh_intervals": ["5s", "10s", "30s", "1m", "5m"]},
        "fiscalYearStartMonth": 0,
        "liveNow": False,
        "templating": {"list": []},
        "annotations": {
            "list": [
                {
                    "builtIn": 1,
                    "datasource": {"type": "grafana", "uid": "-- Grafana --"},
                    "enable": True,
                    "hide": True,
                    "iconColor": "rgba(0, 211, 255, 1)",
                    "name": "Annotations & Alerts",
                    "type": "dashboard",
                }
            ]
        },
        "links": [],
        "panels": panels,
    }


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(build(), indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
