"""Prometheus implementation of core `MetricsSink` (metric names/labels: CONTRACTS §8).

Never put query text or request ids in labels. Missing tier/model labels are rendered as "none".
"""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram
from prometheus_client.exposition import CONTENT_TYPE_LATEST, generate_latest

from tokenwise.core.models import AttemptOutcome, QueryResult, RateLimitSnapshot

REQUEST_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 30.0, 60.0)
STAGE_BUCKETS = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0)
WAIT_BUCKETS = (0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 60.0)
# estimated / actual tokens: 1.0 = perfect, >1 = over-estimate (safe), <1 = under-estimate (risky)
ESTIMATE_BUCKETS = (0.5, 0.75, 0.9, 0.95, 1.0, 1.05, 1.1, 1.25, 1.5, 2.0, 3.0)


def _lbl(v: str | None) -> str:
    return v if v else "none"


class PrometheusMetrics:
    """MetricsSink backed by a private `CollectorRegistry` (so many instances can coexist in tests)."""

    def __init__(self, registry: CollectorRegistry | None = None):
        self.registry = registry if registry is not None else CollectorRegistry(auto_describe=True)
        r = self.registry
        self.requests = Counter("tw_requests_total", "Requests served", ["path", "tier"], registry=r)
        self.request_latency = Histogram(
            "tw_request_latency_seconds", "End-to-end latency", ["path"], buckets=REQUEST_BUCKETS, registry=r
        )
        self.stage_latency = Histogram(
            "tw_stage_latency_seconds", "Per-stage latency", ["stage"], buckets=STAGE_BUCKETS, registry=r
        )
        self.tokens = Counter("tw_llm_tokens_total", "LLM tokens", ["model", "kind"], registry=r)
        self.estimated_usd = Counter(
            "tw_estimated_usd_total", "Estimated USD at paid-tier prices", ["model"], registry=r
        )
        self.counterfactual_usd = Counter(
            "tw_counterfactual_usd_total", "USD had every request gone to the counterfactual tier", registry=r
        )
        self.cache_lookups = Counter(
            "tw_cache_lookups_total", "Cache lookups", ["layer", "outcome"], registry=r
        )
        self.cache_writes = Counter(
            "tw_cache_writes_total", "Cache write decisions", ["written", "reason"], registry=r
        )
        self.llm_attempts = Counter("tw_llm_attempts_total", "LLM attempts", ["model", "outcome"], registry=r)
        self.ratelimit_wait = Histogram(
            "tw_ratelimit_wait_seconds", "Limiter + backoff wait", ["model"], buckets=WAIT_BUCKETS, registry=r
        )
        self.quota_remaining = Gauge(
            "tw_quota_remaining", "Remaining quota (tpm|rpd|tpd)", ["model", "kind"], registry=r
        )
        self.failovers = Counter("tw_failovers_total", "Failovers", ["from_model", "to_model"], registry=r)
        self.route_decisions = Counter(
            "tw_route_decisions_total", "Routing decisions", ["router", "tier"], registry=r
        )
        self.token_estimate = Histogram(
            "tw_token_estimate_error_ratio",
            "Estimated / actual prompt tokens",
            ["model"],
            buckets=ESTIMATE_BUCKETS,
            registry=r,
        )
        self.errors = Counter("tw_errors_total", "Errors", ["type"], registry=r)

    # ------------------------------------------------------------------ MetricsSink
    def record_query(self, result: QueryResult) -> None:
        m = result.meta
        self.requests.labels(path=m.path, tier=_lbl(m.tier)).inc()
        total = m.latency_ms.get("total")
        if total is not None:
            self.request_latency.labels(path=m.path).observe(max(0.0, total) / 1000.0)
        for stage, ms in m.latency_ms.items():
            self.stage_latency.labels(stage=stage).observe(max(0.0, ms) / 1000.0)
        model = _lbl(m.model)
        for kind, n in (
            ("prompt", m.tokens.prompt),
            ("reasoning", m.tokens.reasoning),
            ("output", m.tokens.output),
        ):
            if n > 0:
                self.tokens.labels(model=model, kind=kind).inc(n)
        if m.estimated_usd is not None and m.estimated_usd > 0:
            self.estimated_usd.labels(model=model).inc(m.estimated_usd)
        if m.counterfactual_usd is not None and m.counterfactual_usd > 0:
            self.counterfactual_usd.inc(m.counterfactual_usd)
        if m.route is not None:
            self.route_decisions.labels(router=m.route.router, tier=_lbl(m.route.tier)).inc()
        if m.path == "error":
            self.errors.labels(type="error_path").inc()

    def record_attempt(self, model: str, outcome: AttemptOutcome) -> None:
        self.llm_attempts.labels(model=_lbl(model), outcome=outcome).inc()

    def record_wait(self, model: str, seconds: float) -> None:
        self.ratelimit_wait.labels(model=_lbl(model)).observe(max(0.0, seconds))

    def record_failover(self, from_model: str, to_model: str) -> None:
        self.failovers.labels(from_model=_lbl(from_model), to_model=_lbl(to_model)).inc()

    def record_cache(self, layer: str, outcome: str) -> None:
        self.cache_lookups.labels(layer=layer, outcome=outcome).inc()

    def record_cache_write(self, written: bool, reason: str) -> None:
        self.cache_writes.labels(written="true" if written else "false", reason=reason).inc()

    def set_quota(self, snap: RateLimitSnapshot) -> None:
        for kind, v in (
            ("tpm", snap.tpm_remaining),
            ("rpd", snap.rpd_remaining),
            ("tpd", snap.tpd_remaining),
        ):
            if v is not None:
                self.quota_remaining.labels(model=_lbl(snap.model), kind=kind).set(v)

    def record_token_estimate(self, model: str, estimated: int, actual: int) -> None:
        if actual > 0:
            self.token_estimate.labels(model=_lbl(model)).observe(estimated / actual)

    # ------------------------------------------------------------------ extras
    def record_error(self, type_: str) -> None:
        """Errors that escape the service (seen by the API layer)."""
        self.errors.labels(type=type_).inc()

    def render(self) -> tuple[bytes, str]:
        return generate_latest(self.registry), CONTENT_TYPE_LATEST
