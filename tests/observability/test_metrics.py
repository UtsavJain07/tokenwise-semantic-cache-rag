from __future__ import annotations

from prometheus_client.parser import text_string_to_metric_families

from tests.api.service_fakes import make_result
from tokenwise.core.models import RateLimitSnapshot
from tokenwise.core.protocols import MetricsSink
from tokenwise.observability.metrics import PrometheusMetrics

ALL_METRICS = {
    "tw_requests",
    "tw_request_latency_seconds",
    "tw_stage_latency_seconds",
    "tw_llm_tokens",
    "tw_estimated_usd",
    "tw_counterfactual_usd",
    "tw_cache_lookups",
    "tw_cache_writes",
    "tw_llm_attempts",
    "tw_ratelimit_wait_seconds",
    "tw_quota_remaining",
    "tw_failovers",
    "tw_route_decisions",
    "tw_token_estimate_error_ratio",
    "tw_errors",
}


def test_implements_protocol() -> None:
    assert isinstance(PrometheusMetrics(), MetricsSink)


def test_record_query_llm() -> None:
    m = PrometheusMetrics()
    m.record_query(make_result(total_ms=420.0))
    g = m.registry.get_sample_value
    assert g("tw_requests_total", {"path": "llm", "tier": "t0"}) == 1
    assert g("tw_request_latency_seconds_count", {"path": "llm"}) == 1
    assert g("tw_request_latency_seconds_sum", {"path": "llm"}) == 0.42
    assert g("tw_request_latency_seconds_bucket", {"path": "llm", "le": "0.5"}) == 1
    assert g("tw_request_latency_seconds_bucket", {"path": "llm", "le": "0.25"}) == 0
    for stage in ("embed", "cache", "retrieve", "route", "llm_ttft", "llm_total", "total"):
        assert g("tw_stage_latency_seconds_count", {"stage": stage}) == 1, stage
    assert g("tw_llm_tokens_total", {"model": "gpt-oss-20b", "kind": "prompt"}) == 1200
    assert g("tw_llm_tokens_total", {"model": "gpt-oss-20b", "kind": "reasoning"}) == 40
    assert g("tw_llm_tokens_total", {"model": "gpt-oss-20b", "kind": "output"}) == 90
    assert abs(g("tw_estimated_usd_total", {"model": "gpt-oss-20b"}) - 0.0002) < 1e-12
    assert abs(g("tw_counterfactual_usd_total", {}) - 0.0011) < 1e-12
    assert g("tw_route_decisions_total", {"router": "heuristic", "tier": "t0"}) == 1
    assert g("tw_errors_total", {"type": "error_path"}) is None


def test_record_query_cache_hit_and_none_labels() -> None:
    m = PrometheusMetrics()
    m.record_query(make_result(path="cache_semantic", tier=None, model=None))
    g = m.registry.get_sample_value
    assert g("tw_requests_total", {"path": "cache_semantic", "tier": "none"}) == 1
    assert g("tw_stage_latency_seconds_count", {"stage": "verify"}) == 1
    assert g("tw_llm_tokens_total", {"model": "none", "kind": "prompt"}) is None  # zero tokens -> no series
    assert g("tw_route_decisions_total", {"router": "heuristic", "tier": "t0"}) is None


def test_record_query_error_path() -> None:
    m = PrometheusMetrics()
    m.record_query(make_result(path="error", tier=None, model=None))
    assert m.registry.get_sample_value("tw_errors_total", {"type": "error_path"}) == 1
    assert m.registry.get_sample_value("tw_requests_total", {"path": "error", "tier": "none"}) == 1


def test_other_recorders() -> None:
    m = PrometheusMetrics()
    g = m.registry.get_sample_value
    m.record_attempt("gpt-oss-120b", "rate_limited")
    m.record_attempt("gpt-oss-120b", "rate_limited")
    m.record_wait("gpt-oss-120b", 2.5)
    m.record_failover("gpt-oss-120b", "qwen3.8-27b")
    m.record_cache("exact", "miss")
    m.record_cache("semantic", "hit")
    m.record_cache_write(True, "ok")
    m.record_cache_write(False, "refusal")
    m.set_quota(
        RateLimitSnapshot(model="gpt-oss-20b", at=0, source="headers", tpm_remaining=5000, rpd_remaining=900)
    )
    m.record_token_estimate("gpt-oss-20b", estimated=110, actual=100)
    m.record_token_estimate("gpt-oss-20b", estimated=10, actual=0)  # ignored
    m.record_error("AllModelsFailed")
    assert g("tw_llm_attempts_total", {"model": "gpt-oss-120b", "outcome": "rate_limited"}) == 2
    assert g("tw_ratelimit_wait_seconds_sum", {"model": "gpt-oss-120b"}) == 2.5
    assert g("tw_ratelimit_wait_seconds_bucket", {"model": "gpt-oss-120b", "le": "5.0"}) == 1
    assert g("tw_failovers_total", {"from_model": "gpt-oss-120b", "to_model": "qwen3.8-27b"}) == 1
    assert g("tw_cache_lookups_total", {"layer": "exact", "outcome": "miss"}) == 1
    assert g("tw_cache_lookups_total", {"layer": "semantic", "outcome": "hit"}) == 1
    assert g("tw_cache_writes_total", {"written": "true", "reason": "ok"}) == 1
    assert g("tw_cache_writes_total", {"written": "false", "reason": "refusal"}) == 1
    assert g("tw_quota_remaining", {"model": "gpt-oss-20b", "kind": "tpm"}) == 5000
    assert g("tw_quota_remaining", {"model": "gpt-oss-20b", "kind": "rpd"}) == 900
    assert g("tw_quota_remaining", {"model": "gpt-oss-20b", "kind": "tpd"}) is None
    assert g("tw_token_estimate_error_ratio_count", {"model": "gpt-oss-20b"}) == 1
    assert abs(g("tw_token_estimate_error_ratio_sum", {"model": "gpt-oss-20b"}) - 1.1) < 1e-9
    assert g("tw_errors_total", {"type": "AllModelsFailed"}) == 1


def test_render_parses_and_lists_all_metrics() -> None:
    m = PrometheusMetrics()
    m.record_query(make_result())
    body, ctype = m.render()
    assert ctype.startswith("text/plain")
    names = {f.name for f in text_string_to_metric_families(body.decode())}
    assert names >= ALL_METRICS


def test_instances_are_isolated() -> None:
    a, b = PrometheusMetrics(), PrometheusMetrics()
    a.record_cache("exact", "hit")
    assert b.registry.get_sample_value("tw_cache_lookups_total", {"layer": "exact", "outcome": "hit"}) is None
