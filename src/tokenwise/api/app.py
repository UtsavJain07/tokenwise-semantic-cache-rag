"""FastAPI app (CONTRACTS §9). The query service is injected, never constructed here, so tests can pass a fake."""

from __future__ import annotations

import logging
import math
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import MutableHeaders
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from tokenwise.api.schemas import ErrorBody, ErrorResponse, HealthResponse, QueryRequest
from tokenwise.api.sse import SSE_HEADERS, encode_event, error_event
from tokenwise.core.config import Settings
from tokenwise.core.errors import AllModelsFailed
from tokenwise.core.models import QueryResult, RequestLogRow
from tokenwise.core.protocols import QueryService, QuotaView, RequestLog
from tokenwise.observability.context import new_request_id, request_context
from tokenwise.observability.metrics import PrometheusMetrics
from tokenwise.observability.stats import LiveStats, compute_stats

log = logging.getLogger(__name__)

REQUEST_ID_HEADER = "X-Request-ID"
DEFAULT_RETRY_AFTER_S = 30.0
_RID_OK = re.compile(r"^[A-Za-z0-9._:-]{1,64}$")
_PROJECT_ROOT = Path(__file__).resolve().parents[3]


# --------------------------------------------------------------------------- helpers
def _request_id(request: Request) -> str | None:
    return getattr(request.state, "request_id", None)


def _error_json(
    status: int,
    type_: str,
    message: str,
    request_id: str | None,
    retry_after_s: float | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    body = ErrorResponse(
        error=ErrorBody(type=type_, message=message, request_id=request_id, retry_after_s=retry_after_s)
    )
    return JSONResponse(body.model_dump(mode="json"), status_code=status, headers=headers)


def _retry_after(exc: AllModelsFailed) -> float:
    return (
        exc.retry_after_s
        if exc.retry_after_s is not None and exc.retry_after_s > 0
        else DEFAULT_RETRY_AFTER_S
    )


def _resolve_web_dir(p: Path) -> Path:
    if p.is_absolute() or p.exists():
        return p
    return _PROJECT_ROOT / p


def _default_stats_models(settings: Settings) -> list[str]:
    seen: dict[str, None] = {}
    for t in settings.router.tiers:
        seen.setdefault(t.model, None)
        for m in settings.failover.chains.get(t.model, []):
            seen.setdefault(m, None)
    return list(seen)


class RequestIdMiddleware:
    """Pure ASGI (streaming-safe): sets the request context + `X-Request-ID` response header and turns
    unexpected exceptions into the 500 error envelope (so even 500s carry the request id)."""

    def __init__(self, app: ASGIApp, metrics: PrometheusMetrics | None = None):
        self.app = app
        self.metrics = metrics

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        incoming = None
        for k, v in scope.get("headers", []):
            if k == b"x-request-id":
                incoming = v.decode("latin-1").strip()
                break
        rid = incoming if incoming and _RID_OK.match(incoming) else new_request_id()
        scope.setdefault("state", {})["request_id"] = rid
        started = False

        async def send_wrapper(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
                MutableHeaders(scope=message)[REQUEST_ID_HEADER] = rid
            await send(message)

        with request_context(rid):
            try:
                await self.app(scope, receive, send_wrapper)
            except Exception as exc:
                log.exception("unhandled error", extra={"path": scope.get("path")})
                if self.metrics is not None:
                    self.metrics.record_error(type(exc).__name__)
                if started:  # mid-response: nothing sensible left to send
                    return
                resp = _error_json(
                    500, "internal_error", f"Internal server error ({type(exc).__name__})", rid
                )
                await resp(scope, receive, send_wrapper)


# --------------------------------------------------------------------------- factory
def create_app(
    settings: Settings,
    service: QueryService,
    *,
    metrics: PrometheusMetrics,
    request_log: RequestLog,
    quota: QuotaView,
    models_for_stats: list[str] | None = None,
    on_shutdown: Callable[[], Awaitable[None]] | None = None,
    record_requests: bool = False,
) -> FastAPI:
    """Build the HTTP app.

    `record_requests=True` makes the API itself call `metrics.record_query` and `request_log.write` for
    every result; leave it False when the service (pipeline) already does that, to avoid double counting.
    """
    web_dir = _resolve_web_dir(settings.api.web_dir)
    stats_models = models_for_stats if models_for_stats is not None else _default_stats_models(settings)
    max_chars = settings.api.max_query_chars

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            if on_shutdown is not None:
                await on_shutdown()

    app = FastAPI(
        title="TokenWise",
        description="Cost- and quota-aware RAG gateway over the Kubernetes docs",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.service = service
    app.state.metrics = metrics
    app.state.request_log = request_log
    app.state.quota = quota
    app.add_middleware(RequestIdMiddleware, metrics=metrics)

    # ------------------------------------------------------------------ errors
    @app.exception_handler(AllModelsFailed)
    async def _all_failed(request: Request, exc: AllModelsFailed) -> JSONResponse:
        metrics.record_error("AllModelsFailed")
        ra = _retry_after(exc)
        return _error_json(
            503,
            "all_models_failed",
            str(exc) or "All models failed",
            _request_id(request),
            retry_after_s=ra,
            headers={"Retry-After": str(math.ceil(ra))},
        )

    @app.exception_handler(RequestValidationError)
    async def _invalid(request: Request, exc: RequestValidationError) -> JSONResponse:
        parts = []
        for e in exc.errors():
            loc = ".".join(str(p) for p in e.get("loc", ()) if p != "body")
            parts.append(f"{loc}: {e.get('msg', 'invalid')}" if loc else str(e.get("msg", "invalid")))
        return _error_json(
            422, "validation_error", "; ".join(parts) or "invalid request", _request_id(request)
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return _error_json(
            exc.status_code,
            f"http_{exc.status_code}",
            str(exc.detail),
            _request_id(request),
            headers=exc.headers,
        )

    # ------------------------------------------------------------------ helpers bound to settings
    def validate_query(q: str) -> str:
        if not q:
            raise RequestValidationError(
                [{"type": "string_too_short", "loc": ("body", "query"), "msg": "query must not be empty"}]
            )
        if len(q) > max_chars:
            raise RequestValidationError(
                [
                    {
                        "type": "string_too_long",
                        "loc": ("body", "query"),
                        "msg": f"query must be at most {max_chars} characters (got {len(q)})",
                    }
                ]
            )
        return q

    async def record(result: QueryResult, query: str) -> None:
        if not record_requests:
            return
        metrics.record_query(result)
        try:
            await request_log.write(RequestLogRow.from_result(result, query=query, ts=time.time()))
        except Exception:
            log.exception("request log write failed")

    async def record_failure(exc: Exception, query: str, rid: str | None) -> None:
        """Exceptions that escape the service become `path="error"` rows (record mode only)."""
        if not record_requests:
            return
        row = RequestLogRow(
            request_id=rid or new_request_id(),
            ts=time.time(),
            query=query,
            path="error",
            error=type(exc).__name__,
            corpus_version=getattr(service, "corpus_version", "") or "",
            prompt_version=settings.prompt_version,
        )
        try:
            await request_log.write(row)
        except Exception:
            log.exception("request log write failed")

    error_responses: dict[int | str, dict[str, Any]] = {
        422: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    }

    # ------------------------------------------------------------------ API
    @app.post("/v1/query", response_model=QueryResult, responses=error_responses)
    async def query(body: QueryRequest, request: Request) -> QueryResult:
        q = validate_query(body.query)
        try:
            result = await service.run(q, body.options)
        except Exception as exc:
            await record_failure(exc, q, _request_id(request))
            raise
        await record(result, q)
        return result

    @app.post(
        "/v1/query/stream",
        response_class=StreamingResponse,
        responses={200: {"content": {"text/event-stream": {}}}, **error_responses},
    )
    async def query_stream(body: QueryRequest, request: Request) -> StreamingResponse:
        q = validate_query(body.query)
        rid = _request_id(request)

        async def events() -> AsyncIterator[bytes]:
            try:
                async for ev in service.stream(q, body.options):
                    if ev.event == "final" and record_requests:
                        try:
                            await record(QueryResult.model_validate(ev.data), q)
                        except Exception:
                            log.exception("could not record streamed result")
                    yield encode_event(ev)
            except AllModelsFailed as exc:
                metrics.record_error("AllModelsFailed")
                await record_failure(exc, q, rid)
                yield error_event(
                    "all_models_failed", str(exc) or "All models failed", rid, _retry_after(exc)
                )
            except Exception as exc:
                log.exception("stream failed")
                metrics.record_error(type(exc).__name__)
                await record_failure(exc, q, rid)
                yield error_event("internal_error", f"Internal server error ({type(exc).__name__})", rid)

        return StreamingResponse(events(), media_type="text/event-stream", headers=SSE_HEADERS)

    @app.get("/v1/stats", response_model=LiveStats)
    async def stats(window_s: int = Query(3600, ge=60, le=7 * 86400)) -> LiveStats:
        return await compute_stats(request_log, quota, stats_models, window_s=window_s)

    @app.get("/healthz", response_model=HealthResponse, responses={503: {"model": HealthResponse}})
    async def healthz() -> JSONResponse:
        try:
            h = await service.health()
        except Exception as exc:
            log.exception("health check failed")
            h = {"status": "degraded", "checks": {"service": f"error: {type(exc).__name__}"}}
        checks = h.get("checks")
        if not isinstance(checks, dict):
            checks = {k: v for k, v in h.items() if k != "status"}
        status = h.get("status")
        if status not in ("ok", "degraded"):
            status = "ok" if all(v is not False for v in checks.values()) else "degraded"
        body = HealthResponse(
            status=status, checks=checks, corpus_version=getattr(service, "corpus_version", None)
        )
        return JSONResponse(body.model_dump(mode="json"), status_code=200 if status == "ok" else 503)

    @app.get("/metrics", include_in_schema=False)
    async def metrics_endpoint() -> Response:
        payload, ctype = metrics.render()
        return Response(content=payload, headers={"Content-Type": ctype})

    # ------------------------------------------------------------------ web UI
    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(web_dir / "index.html", media_type="text/html")

    @app.get("/stats", include_in_schema=False)
    async def stats_page() -> FileResponse:
        return FileResponse(web_dir / "stats.html", media_type="text/html")

    if web_dir.is_dir():
        app.mount("/static", StaticFiles(directory=web_dir), name="static")
    else:
        log.warning("web dir %s not found; UI disabled", web_dir)

    return app
