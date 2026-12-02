"""Request/response bodies for the HTTP API (CONTRACTS §9). Responses reuse core models (QueryResult)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, field_validator

from tokenwise.core.models import QueryOptions


class QueryRequest(BaseModel):
    # Length bounds (1..settings.api.max_query_chars) are checked in the route, where settings are known.
    query: str
    options: QueryOptions = QueryOptions()

    @field_validator("query")
    @classmethod
    def _strip(cls, v: str) -> str:
        return v.strip()


class ErrorBody(BaseModel):
    type: str
    message: str
    request_id: str | None = None
    retry_after_s: float | None = None


class ErrorResponse(BaseModel):
    error: ErrorBody


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    checks: dict[str, Any] = {}
    corpus_version: str | None = None
