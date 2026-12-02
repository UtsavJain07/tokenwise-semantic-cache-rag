"""Interfaces. Real implementations live in their packages; fakes live in tokenwise.testing.fakes."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from datetime import datetime
from typing import Any, Protocol, runtime_checkable

import numpy as np

from tokenwise.core.config import TierCfg
from tokenwise.core.models import (
    AttemptOutcome,
    CacheEntry,
    CacheLookup,
    CascadeAssessment,
    Chunk,
    EmbedKind,
    LLMRequest,
    LLMResponse,
    QueryOptions,
    QueryResult,
    RateLimitSnapshot,
    RequestLogRow,
    RetrievedChunk,
    RouteDecision,
    RoutingContext,
    ServePath,
    SourceRef,
    StreamChunk,
    StreamEvent,
)


@runtime_checkable
class Clock(Protocol):
    is_virtual: bool

    def now(self) -> float: ...  # monotonic seconds

    def wall(self) -> datetime: ...

    async def sleep(self, seconds: float) -> None: ...


@runtime_checkable
class LLMClient(Protocol):
    async def complete(self, req: LLMRequest) -> LLMResponse: ...

    def stream(self, req: LLMRequest) -> AsyncIterator[StreamChunk]:
        """Async generator: yields StreamChunk(delta=...)*, then exactly one StreamChunk(final=LLMResponse)."""
        ...

    async def aclose(self) -> None: ...


@runtime_checkable
class QuotaView(Protocol):
    def snapshot(self, model: str) -> RateLimitSnapshot: ...

    def estimate_wait_s(self, model: str, tokens: int) -> float: ...

    def is_exhausted(self, model: str) -> bool: ...

    def headroom_ratio(self, model: str) -> float:
        """0..1 — min over the model's tpm / rpm / daily budgets of remaining/capacity."""
        ...


@runtime_checkable
class Embedder(Protocol):
    model_id: str
    dim: int

    async def embed(self, texts: Sequence[str], kind: EmbedKind) -> np.ndarray:
        """(n, dim) float32, L2-normalized. kind='query' adds the retrieval query prefix;
        kind='similarity' embeds the raw text (used for query↔query cache similarity);
        kind='passage' embeds documents."""
        ...


@runtime_checkable
class VectorStore(Protocol):
    async def ensure_collection(self, name: str, dim: int) -> None: ...

    async def upsert(self, name: str, chunks: Sequence[Chunk], vectors: np.ndarray) -> int: ...

    async def search(self, name: str, vector: np.ndarray, k: int) -> list[RetrievedChunk]: ...

    async def count(self, name: str) -> int: ...

    async def healthy(self) -> bool: ...

    async def aclose(self) -> None: ...


@runtime_checkable
class Verifier(Protocol):
    model_id: str

    async def score(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        """0..1 per pair, higher = same intent."""
        ...


@runtime_checkable
class Cache(Protocol):
    async def lookup(
        self, query: str, vector: np.ndarray, corpus_version: str, prompt_version: str
    ) -> CacheLookup: ...

    async def store(self, entry: CacheEntry, vector: np.ndarray) -> None: ...

    async def invalidate_version(self, corpus_version: str) -> int: ...

    async def clear(self) -> None: ...

    async def healthy(self) -> bool: ...


@runtime_checkable
class WritePolicy(Protocol):
    def decide(
        self,
        *,
        path: ServePath,
        response: LLMResponse,
        answer: str,
        sources: list[SourceRef],
        refusal: bool,
        options: QueryOptions,
        query: str,
    ) -> tuple[bool, str]:
        """Returns (should_write, reason)."""
        ...


@runtime_checkable
class Router(Protocol):
    async def route(self, ctx: RoutingContext) -> RouteDecision: ...


@runtime_checkable
class Escalator(Protocol):
    """Cascade support: small model answers with a JSON self-assessment; maybe escalate."""

    def build_request(self, query: str, chunks: list[RetrievedChunk], tier: TierCfg) -> LLMRequest: ...

    def assess(self, resp: LLMResponse) -> CascadeAssessment: ...

    def should_escalate(self, a: CascadeAssessment) -> bool: ...


@runtime_checkable
class RequestLog(Protocol):
    async def write(self, row: RequestLogRow) -> None: ...

    async def recent(self, n: int = 100) -> list[RequestLogRow]: ...

    async def since(self, ts: float) -> list[RequestLogRow]: ...

    async def aclose(self) -> None: ...


@runtime_checkable
class MetricsSink(Protocol):
    def record_query(self, result: QueryResult) -> None: ...

    def record_attempt(self, model: str, outcome: AttemptOutcome) -> None: ...

    def record_wait(self, model: str, seconds: float) -> None: ...

    def record_failover(self, from_model: str, to_model: str) -> None: ...

    def record_cache(self, layer: str, outcome: str) -> None: ...

    def record_cache_write(self, written: bool, reason: str) -> None: ...

    def set_quota(self, snap: RateLimitSnapshot) -> None: ...

    def record_token_estimate(self, model: str, estimated: int, actual: int) -> None: ...


@runtime_checkable
class QueryService(Protocol):
    """What the API depends on. tokenwise.pipeline.Pipeline implements it."""

    corpus_version: str

    async def run(self, query: str, options: QueryOptions) -> QueryResult: ...

    def stream(self, query: str, options: QueryOptions) -> AsyncIterator[StreamEvent]: ...

    async def health(self) -> dict[str, Any]: ...
