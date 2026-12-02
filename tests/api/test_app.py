from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from typing import Any

import pytest
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families

from tests.api.service_fakes import FakeQueryService, make_result
from tokenwise.api.app import create_app
from tokenwise.api.sse import encode_event
from tokenwise.core.config import Settings
from tokenwise.core.errors import AllModelsFailed
from tokenwise.core.models import QueryResult, RequestLogRow, StreamEvent
from tokenwise.observability.metrics import PrometheusMetrics
from tokenwise.observability.stats import LiveStats
from tokenwise.testing.fakes import InMemoryRequestLog, StaticQuotaView

FRAME = re.compile(r"event: (?P<event>[a-z]+)\ndata: (?P<data>[^\n]*)\n\n")

AppFactory = Callable[..., tuple[TestClient, dict[str, Any]]]


@pytest.fixture
def make_client(settings: Settings) -> AppFactory:
    clients: list[TestClient] = []

    def factory(service: FakeQueryService | None = None, **kw: Any) -> tuple[TestClient, dict[str, Any]]:
        parts: dict[str, Any] = {
            "service": service or FakeQueryService(),
            "metrics": PrometheusMetrics(),
            "request_log": InMemoryRequestLog(),
            "quota": StaticQuotaView(headroom={"gpt-oss-120b": 0.5}),
        }
        app = create_app(
            settings,
            parts["service"],
            metrics=parts["metrics"],
            request_log=parts["request_log"],
            quota=parts["quota"],
            **kw,
        )
        c = TestClient(app)
        c.__enter__()
        clients.append(c)
        return c, parts

    yield factory
    for c in clients:
        c.__exit__(None, None, None)


def parse_frames(body: str) -> list[tuple[str, dict[str, Any]]]:
    frames = list(FRAME.finditer(body))
    assert "".join(f.group(0) for f in frames) == body, "body must consist only of well-formed SSE frames"
    return [(f.group("event"), json.loads(f.group("data"))) for f in frames]


# ------------------------------------------------------------------ /v1/query
def test_query_happy_path(make_client: AppFactory) -> None:
    c, parts = make_client()
    r = c.post(
        "/v1/query",
        json={"query": "  What is a Pod?  ", "options": {"bypass_cache": True, "force_tier": "t1"}},
    )
    assert r.status_code == 200
    res = QueryResult.model_validate(r.json())
    assert res.meta.path == "llm" and res.sources[0].n == 1
    q, opts = parts["service"].calls[0]
    assert q == "What is a Pod?"  # stripped
    assert opts.bypass_cache and opts.force_tier == "t1"
    rid = r.headers["X-Request-ID"]
    assert rid and res.meta.request_id == rid  # service sees the middleware's request context


def test_query_defaults_options(make_client: AppFactory) -> None:
    c, parts = make_client()
    assert c.post("/v1/query", json={"query": "What is a Pod?"}).status_code == 200
    assert parts["service"].calls[0][1].bypass_cache is False


@pytest.mark.parametrize(
    "body",
    [
        {"query": ""},
        {"query": "   "},
        {},
        {"query": "x" * 501},
        {"query": "ok", "options": {"router": "nope"}},
    ],
)
def test_query_validation_422_envelope(make_client: AppFactory, body: dict[str, Any]) -> None:
    c, parts = make_client()
    r = c.post("/v1/query", json=body)
    assert r.status_code == 422
    err = r.json()["error"]
    assert err["type"] == "validation_error"
    assert err["message"]
    assert err["request_id"] == r.headers["X-Request-ID"]
    assert set(err) == {"type", "message", "request_id", "retry_after_s"}
    assert parts["service"].calls == []


def test_query_max_length_uses_settings(make_client: AppFactory, settings: Settings) -> None:
    c, _ = make_client()
    n = settings.api.max_query_chars
    assert c.post("/v1/query", json={"query": "x" * n}).status_code == 200
    r = c.post("/v1/query", json={"query": "x" * (n + 1)})
    assert r.status_code == 422 and str(n) in r.json()["error"]["message"]


def test_all_models_failed_503_retry_after(make_client: AppFactory) -> None:
    exc = AllModelsFailed("every model in the chain failed", model="gpt-oss-120b", retry_after_s=11.2)
    c, parts = make_client(FakeQueryService(raise_exc=exc))
    r = c.post("/v1/query", json={"query": "What is a Pod?"})
    assert r.status_code == 503
    assert r.headers["Retry-After"] == "12"
    err = r.json()["error"]
    assert err["type"] == "all_models_failed" and err["retry_after_s"] == pytest.approx(11.2)
    assert err["request_id"] == r.headers["X-Request-ID"]
    assert parts["metrics"].registry.get_sample_value("tw_errors_total", {"type": "AllModelsFailed"}) == 1.0


def test_all_models_failed_default_retry_after(make_client: AppFactory) -> None:
    c, _ = make_client(FakeQueryService(raise_exc=AllModelsFailed("x", model="m")))
    r = c.post("/v1/query", json={"query": "What is a Pod?"})
    assert r.status_code == 503 and int(r.headers["Retry-After"]) > 0


def test_unexpected_error_500_envelope(make_client: AppFactory) -> None:
    c, parts = make_client(FakeQueryService(raise_exc=KeyError("secret detail")))
    r = c.post("/v1/query", json={"query": "What is a Pod?"})
    assert r.status_code == 500
    err = r.json()["error"]
    assert err["type"] == "internal_error" and "secret detail" not in err["message"]
    assert err["request_id"] == r.headers["X-Request-ID"]
    assert parts["metrics"].registry.get_sample_value("tw_errors_total", {"type": "KeyError"}) == 1.0


def test_unknown_route_404_envelope(make_client: AppFactory) -> None:
    c, _ = make_client()
    r = c.get("/v1/nope")
    assert r.status_code == 404 and r.json()["error"]["type"] == "http_404"


# ------------------------------------------------------------------ streaming
def test_stream_frames(make_client: AppFactory) -> None:
    c, _ = make_client()
    with c.stream("POST", "/v1/query/stream", json={"query": "What is a Pod?"}) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        rid = r.headers["X-Request-ID"]
        body = "".join(r.iter_text())
    frames = parse_frames(body)
    names = [e for e, _ in frames]
    assert names[0] == "start" and names[1] == "route" and names[-1] == "final"
    assert set(names[2:-1]) == {"token"}
    assert frames[0][1]["request_id"] == rid
    final = QueryResult.model_validate(frames[-1][1])
    assert "".join(d["delta"] for e, d in frames if e == "token") == final.answer


def test_stream_validation_is_json_422(make_client: AppFactory) -> None:
    c, _ = make_client()
    r = c.post("/v1/query/stream", json={"query": ""})
    assert r.status_code == 422 and r.json()["error"]["type"] == "validation_error"


def test_stream_error_event_on_exception(make_client: AppFactory) -> None:
    c, parts = make_client(FakeQueryService(stream_raise_after=3))
    r = c.post("/v1/query/stream", json={"query": "What is a Pod?"})
    assert r.status_code == 200
    frames = parse_frames(r.text)
    assert [e for e, _ in frames][:3] == ["start", "route", "token"]
    ev, data = frames[-1]
    assert ev == "error" and len([f for f in frames if f[0] == "error"]) == 1
    assert data["type"] == "internal_error"
    assert data["request_id"] == r.headers["X-Request-ID"]
    assert set(data) == {"type", "message", "request_id", "retry_after_s"}
    assert parts["metrics"].registry.get_sample_value("tw_errors_total", {"type": "RuntimeError"}) == 1.0


def test_stream_all_models_failed_event(make_client: AppFactory) -> None:
    svc = FakeQueryService(
        raise_exc=AllModelsFailed("down", model="m", retry_after_s=5), stream_raise_after=2
    )
    c, _ = make_client(svc)
    frames = parse_frames(c.post("/v1/query/stream", json={"query": "What is a Pod?"}).text)
    ev, data = frames[-1]
    assert ev == "error" and data["type"] == "all_models_failed" and data["retry_after_s"] == 5


def test_encode_event_exact_wire_format() -> None:
    raw = encode_event(StreamEvent(event="token", data={"delta": "a\nb"}))
    assert raw == b'event: token\ndata: {"delta":"a\\nb"}\n\n'


# ------------------------------------------------------------------ health / metrics / stats
def test_healthz_ok_and_degraded(make_client: AppFactory) -> None:
    c, _ = make_client()
    r = c.get("/healthz")
    assert r.status_code == 200 and r.json()["status"] == "ok" and r.json()["checks"] == {"qdrant": True}
    c2, _ = make_client(FakeQueryService(health={"status": "degraded", "checks": {"redis": False}}))
    r2 = c2.get("/healthz")
    assert r2.status_code == 503 and r2.json()["status"] == "degraded"


def test_healthz_exception_is_503(make_client: AppFactory) -> None:
    c, _ = make_client(FakeQueryService(health_exc=RuntimeError("x")))
    r = c.get("/healthz")
    assert r.status_code == 503 and r.json()["status"] == "degraded"


def test_metrics_endpoint_after_query(make_client: AppFactory) -> None:
    c, _ = make_client(record_requests=True)
    assert c.post("/v1/query", json={"query": "What is a Pod?"}).status_code == 200
    r = c.get("/metrics")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/plain")
    samples = {
        (s.name, tuple(sorted(s.labels.items()))): s.value
        for fam in text_string_to_metric_families(r.text)
        for s in fam.samples
    }
    assert samples[("tw_requests_total", (("path", "llm"), ("tier", "t0")))] == 1.0
    assert ("tw_request_latency_seconds_count", (("path", "llm"),)) in samples


def test_api_does_not_double_record_by_default(make_client: AppFactory) -> None:
    c, parts = make_client()
    c.post("/v1/query", json={"query": "What is a Pod?"})
    assert (
        parts["metrics"].registry.get_sample_value("tw_requests_total", {"path": "llm", "tier": "t0"}) is None
    )
    assert parts["request_log"].rows == []


def test_record_requests_writes_log_for_query_and_stream(make_client: AppFactory) -> None:
    c, parts = make_client(record_requests=True)
    c.post("/v1/query", json={"query": "What is a Pod?"})
    c.post("/v1/query/stream", json={"query": "Explain pods"})
    rows: list[RequestLogRow] = parts["request_log"].rows
    assert [r.query for r in rows] == ["What is a Pod?", "Explain pods"]
    assert rows[0].prompt_tokens == 1200


def test_stats_shape(make_client: AppFactory) -> None:
    c, parts = make_client(models_for_stats=["gpt-oss-20b", "gpt-oss-120b"])
    log: InMemoryRequestLog = parts["request_log"]
    now = time.time()
    log.rows.append(RequestLogRow.from_result(make_result(), query="q1", ts=now - 30))
    log.rows.append(RequestLogRow.from_result(make_result(path="cache_semantic"), query="q2", ts=now - 20))
    r = c.get("/v1/stats")
    assert r.status_code == 200
    s = LiveStats.model_validate(r.json())
    assert s.requests == 2 and s.window_s == 3600
    assert s.hit_rate_semantic == pytest.approx(0.5)
    assert [q.model for q in s.quota] == ["gpt-oss-20b", "gpt-oss-120b"]
    assert s.headroom["gpt-oss-120b"] == 0.5
    assert len(s.series) >= 60
    assert c.get("/v1/stats", params={"window_s": 5}).status_code == 422


def test_stats_default_models_from_settings(make_client: AppFactory) -> None:
    c, _ = make_client()
    models = [q["model"] for q in c.get("/v1/stats").json()["quota"]]
    assert models[:2] == ["gpt-oss-20b", "qwen3.8-27b"] and "gpt-oss-120b" in models


# ------------------------------------------------------------------ web + headers
@pytest.mark.parametrize(
    "path, needle",
    [
        ("/", "TokenWise"),
        ("/stats", "Live stats"),
        ("/static/app.js", "/v1/query/stream"),
        ("/static/stats.js", "/v1/stats"),
        ("/static/style.css", "prefers-color-scheme"),
    ],
)
def test_static_pages(make_client: AppFactory, path: str, needle: str) -> None:
    c, _ = make_client()
    r = c.get(path)
    assert r.status_code == 200 and needle in r.text


def test_request_id_passthrough_and_generation(make_client: AppFactory) -> None:
    c, parts = make_client()
    r = c.post("/v1/query", json={"query": "What is a Pod?"}, headers={"X-Request-ID": "abc-123"})
    assert r.headers["X-Request-ID"] == "abc-123" and r.json()["meta"]["request_id"] == "abc-123"
    bad = c.get("/healthz", headers={"X-Request-ID": "has spaces and <script>"})
    assert bad.headers["X-Request-ID"] != "has spaces and <script>" and re.fullmatch(
        r"[0-9a-f]{16}", bad.headers["X-Request-ID"]
    )
    assert c.get("/metrics").headers["X-Request-ID"]


def test_on_shutdown_called(settings: Settings) -> None:
    called: list[bool] = []

    async def bye() -> None:
        called.append(True)

    app = create_app(
        settings,
        FakeQueryService(),
        metrics=PrometheusMetrics(),
        request_log=InMemoryRequestLog(),
        quota=StaticQuotaView(),
        on_shutdown=bye,
    )
    with TestClient(app) as c:
        c.get("/healthz")
    assert called == [True]


def test_record_requests_logs_escaped_errors(make_client: AppFactory) -> None:
    exc = AllModelsFailed("down", model="m", retry_after_s=3)
    c, parts = make_client(FakeQueryService(raise_exc=exc, stream_raise_after=1), record_requests=True)
    r = c.post("/v1/query", json={"query": "What is a Pod?"})
    assert r.status_code == 503
    c.post("/v1/query/stream", json={"query": "Explain pods"})
    rows: list[RequestLogRow] = parts["request_log"].rows
    assert [(x.path, x.error, x.query) for x in rows] == [
        ("error", "AllModelsFailed", "What is a Pod?"),
        ("error", "AllModelsFailed", "Explain pods"),
    ]
    assert rows[0].request_id == r.headers["X-Request-ID"]
    assert c.get("/v1/stats").json()["errors"] == 2
