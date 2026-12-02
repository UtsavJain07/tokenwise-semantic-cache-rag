"""Shared data contracts (pydantic v2). Every module codes against these; changes ripple everywhere."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict

from tokenwise.core.hashing import canonical_json, sha256_hex

ServePath = Literal["cache_exact", "cache_semantic", "llm", "llm_escalated", "llm_fallback", "error"]
EmbedKind = Literal["query", "passage", "similarity"]
Effort = Literal["low", "medium", "high"]


# --------------------------------------------------------------------------- corpus / retrieval
class Chunk(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str  # uuid5(source_path, position)
    doc_id: str  # stable id of the source document (sha256 of source_path)[:16]
    source_path: str  # path relative to repo root, e.g. content/en/docs/concepts/x.md
    url: str
    title: str
    heading_path: list[str]
    text: str
    position: int  # index of chunk within the document
    char_start: int  # offsets into the *cleaned* document text
    char_end: int
    n_tokens: int
    corpus_version: str

    def embed_text(self) -> str:
        """Text that gets embedded: '<title> > <h2> > <h3>\\n\\n<text>'."""
        path = " > ".join([self.title, *self.heading_path]) if self.heading_path else self.title
        return f"{path}\n\n{self.text}"


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float  # cosine similarity
    rank: int  # 1-based


class IndexManifest(BaseModel):
    corpus_version: str
    collection: str
    commit: str
    chunking: dict[str, Any]
    embed_model: str
    n_docs: int
    n_chunks: int
    created_at: datetime


# --------------------------------------------------------------------------- LLM
class ChatMessage(BaseModel):
    model_config = ConfigDict(frozen=True)

    role: Literal["system", "user", "assistant"]
    content: str


class LLMRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    model: str  # model alias (see config.models)
    messages: tuple[ChatMessage, ...]
    reasoning_effort: Effort | None = None
    max_tokens: int = 1024
    temperature: float = 0.0
    response_format: Literal["text", "json"] = "text"
    json_schema: dict[str, Any] | None = None  # used when response_format == "json" and model supports it
    purpose: Literal["answer", "cascade", "judge", "datagen", "bench", "smoke", "other"] = "answer"

    def fingerprint(self) -> str:
        """Stable hash of everything that affects the model output (excludes `purpose`)."""
        payload = self.model_dump(mode="json", exclude={"purpose"})
        return sha256_hex(canonical_json(payload))


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0  # billed completion tokens, INCLUDING reasoning
    reasoning_tokens: int = 0
    cached_prompt_tokens: int = 0
    estimated: bool = False  # True when any field had to be estimated

    @property
    def output_tokens(self) -> int:
        return max(0, self.completion_tokens - self.reasoning_tokens)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            reasoning_tokens=self.reasoning_tokens + other.reasoning_tokens,
            cached_prompt_tokens=self.cached_prompt_tokens + other.cached_prompt_tokens,
            estimated=self.estimated or other.estimated,
        )


class RateLimitSnapshot(BaseModel):
    model: str
    at: float  # clock.now() when taken
    source: Literal["headers", "local"]
    rpm_remaining: float | None = None
    tpm_remaining: float | None = None
    rpd_remaining: float | None = None
    tpd_remaining: float | None = None
    reset_tokens_s: float | None = None
    reset_requests_s: float | None = None
    exhausted_until: datetime | None = None


AttemptOutcome = Literal[
    "ok", "rate_limited", "quota_exhausted", "unavailable", "too_large", "bad_request", "empty", "replay_miss"
]


class AttemptRecord(BaseModel):
    model: str
    outcome: AttemptOutcome
    status_code: int | None = None
    wait_ms: float = 0.0
    latency_ms: float = 0.0


class LLMResponse(BaseModel):
    text: str
    reasoning_text: str | None = None
    finish_reason: str = "stop"
    model: str  # alias of the model that actually answered
    provider: str
    reasoning_effort: str | None = None
    usage: Usage = Usage()
    latency_ms: float = 0.0
    ttft_ms: float | None = None
    wait_ms: float = 0.0  # limiter + backoff over all attempts
    ratelimit: RateLimitSnapshot | None = None
    attempts: list[AttemptRecord] = []
    from_replay: bool = False


class StreamChunk(BaseModel):
    """Streaming unit: zero or more deltas, then exactly one chunk with `final` set (last)."""

    delta: str = ""
    final: LLMResponse | None = None


# --------------------------------------------------------------------------- answers / cache
class SourceRef(BaseModel):
    n: int  # 1-based citation number as shown to the model
    chunk_id: str
    title: str
    url: str
    heading_path: list[str]
    score: float
    cited: bool


class CacheEntry(BaseModel):
    entry_id: str
    query: str
    normalized_query: str
    answer: str
    sources: list[SourceRef]
    model: str
    tier: str | None
    corpus_version: str
    prompt_version: str
    created_at: float  # unix seconds
    usage: Usage
    estimated_usd: float | None = None
    counterfactual_usd: float | None = None
    intent_id: str | None = None  # eval only: lets benchmarks detect false hits


class RejectedCandidate(BaseModel):
    entry_id: str
    query: str
    similarity: float
    reason: Literal["below_tau", "verifier", "version"]
    verifier_score: float | None = None


class CacheHit(BaseModel):
    layer: Literal["exact", "semantic"]
    entry: CacheEntry
    similarity: float | None = None
    verifier_score: float | None = None


class CacheLookup(BaseModel):
    hit: CacheHit | None = None
    candidates: int = 0
    rejected: list[RejectedCandidate] = []
    lookup_ms: float = 0.0
    verify_ms: float = 0.0


# --------------------------------------------------------------------------- routing
class QueryOptions(BaseModel):
    bypass_cache: bool = False
    no_cache_write: bool = False
    top_k: int | None = None
    force_tier: str | None = None
    router: Literal["fixed", "heuristic", "learned", "cascade"] | None = None


class RoutingContext(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    query: str
    query_vec: np.ndarray
    retrieved: list[RetrievedChunk]
    options: QueryOptions = QueryOptions()


class RouteDecision(BaseModel):
    tier: str
    model: str
    reasoning_effort: str | None = None
    router: Literal["fixed", "heuristic", "learned", "cascade", "forced"]
    score: float | None = None  # p(small_ok) or heuristic difficulty score
    threshold: float | None = None  # decision threshold the score was compared against
    reasons: list[str] = []
    quota_adjusted: bool = False
    features: dict[str, float] = {}
    escalate_to: str | None = None  # cascade: tier id to escalate to


class CascadeAssessment(BaseModel):
    answer: str
    citations: list[int] = []
    answerable_from_context: bool = True
    confidence: float = 0.0
    parse_ok: bool = True


# --------------------------------------------------------------------------- results / meta
class TokenCounts(BaseModel):
    prompt: int = 0
    reasoning: int = 0
    output: int = 0
    estimated: bool = False


class CacheMeta(BaseModel):
    layer: Literal["exact", "semantic"] | None = None
    similarity: float | None = None
    verifier_score: float | None = None
    matched_query: str | None = None
    matched_intent_id: str | None = None  # eval only (false-hit detection)
    matched_model: str | None = None
    matched_tier: str | None = None
    rejected: list[RejectedCandidate] = []
    written: bool = False
    write_reason: str | None = None


class QueryMeta(BaseModel):
    request_id: str
    path: ServePath
    tier: str | None = None
    model: str | None = None
    reasoning_effort: str | None = None
    route: RouteDecision | None = None
    cache: CacheMeta = CacheMeta()
    tokens: TokenCounts = TokenCounts()
    estimated_usd: float | None = None
    counterfactual_usd: float | None = None
    cost_complete: bool = True
    quota: RateLimitSnapshot | None = None
    ratelimit_wait_ms: float = 0.0
    # stages: embed, cache, verify, retrieve, route, wait, llm_ttft, llm_total, total
    latency_ms: dict[str, float] = {}
    attempts: list[AttemptRecord] = []
    refusal: bool = False
    corpus_version: str = ""
    prompt_version: str = ""
    replay: bool = False


class QueryResult(BaseModel):
    answer: str
    sources: list[SourceRef]
    meta: QueryMeta


class StreamEvent(BaseModel):
    """SSE event. event=start{request_id} → route{path,tier,model,cache} → token{delta}* → final{QueryResult}
    or error{type,message,request_id,retry_after_s}."""

    event: Literal["start", "route", "token", "final", "error"]
    data: dict[str, Any] = {}


class RequestLogRow(BaseModel):
    request_id: str
    ts: float
    query: str
    path: ServePath
    tier: str | None = None
    model: str | None = None
    reasoning_effort: str | None = None
    router_score: float | None = None
    cache_layer: str | None = None
    similarity: float | None = None
    prompt_tokens: int = 0
    reasoning_tokens: int = 0
    output_tokens: int = 0
    estimated_usd: float | None = None
    counterfactual_usd: float | None = None
    wait_ms: float = 0.0
    latency_ms: dict[str, float] = {}
    attempts: list[AttemptRecord] = []
    corpus_version: str = ""
    prompt_version: str = ""
    error: str | None = None
    replay: bool = False

    @classmethod
    def from_result(cls, r: QueryResult, query: str, ts: float, error: str | None = None) -> RequestLogRow:
        m = r.meta
        return cls(
            request_id=m.request_id,
            ts=ts,
            query=query,
            path=m.path,
            tier=m.tier,
            model=m.model,
            reasoning_effort=m.reasoning_effort,
            router_score=m.route.score if m.route else None,
            cache_layer=m.cache.layer,
            similarity=m.cache.similarity,
            prompt_tokens=m.tokens.prompt,
            reasoning_tokens=m.tokens.reasoning,
            output_tokens=m.tokens.output,
            estimated_usd=m.estimated_usd,
            counterfactual_usd=m.counterfactual_usd,
            wait_ms=m.ratelimit_wait_ms,
            latency_ms=m.latency_ms,
            attempts=m.attempts,
            corpus_version=m.corpus_version,
            prompt_version=m.prompt_version,
            error=error,
            replay=m.replay,
        )
