"""In-memory fakes for every Protocol. Deterministic, no network, no docker."""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import AsyncIterator, Callable, Sequence

import numpy as np

from tokenwise.core.models import (
    AttemptOutcome,
    AttemptRecord,
    CacheEntry,
    CacheLookup,
    Chunk,
    EmbedKind,
    LLMRequest,
    LLMResponse,
    QueryResult,
    RateLimitSnapshot,
    RequestLogRow,
    RetrievedChunk,
    StreamChunk,
    Usage,
)


# --------------------------------------------------------------------------- LLM
class FakeLLMClient:
    """Answers with `answer_fn(req)` (default: echo with a citation). `fail_plan` is a list of
    exceptions raised (in order) before successful answers resume. Records every request."""

    def __init__(
        self,
        answer_fn: Callable[[LLMRequest], str] | None = None,
        latency_ms: float = 5.0,
        usage: Usage | None = None,
        fail_plan: list[Exception] | None = None,
        provider: str = "fake",
    ):
        self.answer_fn = answer_fn or (lambda req: "Fake answer based on the docs [1].")
        self.latency_ms = latency_ms
        self.usage = usage
        self.fail_plan = list(fail_plan or [])
        self.provider = provider
        self.requests: list[LLMRequest] = []

    def _usage_for(self, req: LLMRequest, text: str) -> Usage:
        if self.usage is not None:
            return self.usage
        prompt = sum(len(m.content) for m in req.messages) // 4 + 10
        out = max(1, len(text) // 4)
        reasoning = 8 if req.reasoning_effort else 0
        return Usage(prompt_tokens=prompt, completion_tokens=out + reasoning, reasoning_tokens=reasoning)

    async def complete(self, req: LLMRequest) -> LLMResponse:
        self.requests.append(req)
        if self.fail_plan:
            raise self.fail_plan.pop(0)
        if self.latency_ms:
            await asyncio.sleep(self.latency_ms / 1000.0)
        text = self.answer_fn(req)
        return LLMResponse(
            text=text,
            model=req.model,
            provider=self.provider,
            reasoning_effort=req.reasoning_effort,
            usage=self._usage_for(req, text),
            latency_ms=self.latency_ms,
            ttft_ms=self.latency_ms / 2,
            attempts=[AttemptRecord(model=req.model, outcome="ok", latency_ms=self.latency_ms)],
        )

    async def stream(self, req: LLMRequest) -> AsyncIterator[StreamChunk]:
        resp = await self.complete(req)
        words = resp.text.split(" ")
        for i, w in enumerate(words):
            yield StreamChunk(delta=w if i == 0 else " " + w)
        yield StreamChunk(final=resp)

    async def aclose(self) -> None:
        return None


# --------------------------------------------------------------------------- embeddings / vectors
class FakeEmbedder:
    """Deterministic bag-of-words hashing embedder: texts sharing words get similar vectors."""

    def __init__(self, dim: int = 384, model_id: str = "fake-embedder"):
        self.dim = dim
        self.model_id = model_id
        self.calls: list[tuple[int, EmbedKind]] = []

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in text.lower().split():
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0 if (h >> 8) % 2 else -1.0
        n = float(np.linalg.norm(v))
        if n == 0:
            v[0] = 1.0
            n = 1.0
        return v / n

    async def embed(self, texts: Sequence[str], kind: EmbedKind) -> np.ndarray:
        self.calls.append((len(texts), kind))
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self._vec(t) for t in texts]).astype(np.float32)


class InMemoryVectorStore:
    def __init__(self) -> None:
        self._data: dict[str, dict[str, tuple[Chunk, np.ndarray]]] = {}

    async def ensure_collection(self, name: str, dim: int) -> None:
        self._data.setdefault(name, {})

    async def upsert(self, name: str, chunks: Sequence[Chunk], vectors: np.ndarray) -> int:
        coll = self._data.setdefault(name, {})
        for c, v in zip(chunks, vectors, strict=True):
            coll[c.id] = (c, np.asarray(v, dtype=np.float32))
        return len(chunks)

    async def search(self, name: str, vector: np.ndarray, k: int) -> list[RetrievedChunk]:
        coll = self._data.get(name, {})
        if not coll:
            return []
        items = list(coll.values())
        mat = np.stack([v for _, v in items])
        scores = mat @ np.asarray(vector, dtype=np.float32)
        order = np.argsort(-scores)[:k]
        return [
            RetrievedChunk(chunk=items[i][0], score=float(scores[i]), rank=r + 1) for r, i in enumerate(order)
        ]

    async def count(self, name: str) -> int:
        return len(self._data.get(name, {}))

    async def healthy(self) -> bool:
        return True

    async def aclose(self) -> None:
        return None


class FakeVerifier:
    def __init__(self, default: float = 0.9, mapping: dict[tuple[str, str], float] | None = None):
        self.model_id = "fake-verifier"
        self.default = default
        self.mapping = mapping or {}

    async def score(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        return [self.mapping.get((a, b), self.mapping.get((b, a), self.default)) for a, b in pairs]


# --------------------------------------------------------------------------- cache
class NullCache:
    """Always misses, never stores."""

    def __init__(self) -> None:
        self.stored: list[CacheEntry] = []

    async def lookup(self, query, vector, corpus_version, prompt_version) -> CacheLookup:  # noqa: ANN001
        return CacheLookup()

    async def store(self, entry: CacheEntry, vector: np.ndarray) -> None:
        self.stored.append(entry)

    async def invalidate_version(self, corpus_version: str) -> int:
        return 0

    async def clear(self) -> None:
        self.stored.clear()

    async def healthy(self) -> bool:
        return True


# --------------------------------------------------------------------------- quota / logs / metrics
class StaticQuotaView:
    def __init__(
        self,
        headroom: dict[str, float] | None = None,
        exhausted: set[str] | None = None,
        default_headroom: float = 1.0,
    ):
        self.headroom = headroom or {}
        self.exhausted = exhausted or set()
        self.default_headroom = default_headroom

    def snapshot(self, model: str) -> RateLimitSnapshot:
        return RateLimitSnapshot(model=model, at=0.0, source="local")

    def estimate_wait_s(self, model: str, tokens: int) -> float:
        return 0.0 if self.headroom_ratio(model) > 0 else 60.0

    def is_exhausted(self, model: str) -> bool:
        return model in self.exhausted

    def headroom_ratio(self, model: str) -> float:
        if model in self.exhausted:
            return 0.0
        return self.headroom.get(model, self.default_headroom)


class InMemoryRequestLog:
    def __init__(self) -> None:
        self.rows: list[RequestLogRow] = []

    async def write(self, row: RequestLogRow) -> None:
        self.rows.append(row)

    async def recent(self, n: int = 100) -> list[RequestLogRow]:
        return list(reversed(self.rows[-n:]))

    async def since(self, ts: float) -> list[RequestLogRow]:
        return [r for r in self.rows if r.ts >= ts]

    async def aclose(self) -> None:
        return None


class NullMetrics:
    """Records calls in lists so tests can assert on them."""

    def __init__(self) -> None:
        self.queries: list[QueryResult] = []
        self.attempts: list[tuple[str, AttemptOutcome]] = []
        self.waits: list[tuple[str, float]] = []
        self.failovers: list[tuple[str, str]] = []
        self.cache_events: list[tuple[str, str]] = []
        self.cache_writes: list[tuple[bool, str]] = []

    def record_query(self, result: QueryResult) -> None:
        self.queries.append(result)

    def record_attempt(self, model: str, outcome: AttemptOutcome) -> None:
        self.attempts.append((model, outcome))

    def record_wait(self, model: str, seconds: float) -> None:
        self.waits.append((model, seconds))

    def record_failover(self, from_model: str, to_model: str) -> None:
        self.failovers.append((from_model, to_model))

    def record_cache(self, layer: str, outcome: str) -> None:
        self.cache_events.append((layer, outcome))

    def record_cache_write(self, written: bool, reason: str) -> None:
        self.cache_writes.append((written, reason))

    def set_quota(self, snap: RateLimitSnapshot) -> None:
        return None

    def record_token_estimate(self, model: str, estimated: int, actual: int) -> None:
        return None


# --------------------------------------------------------------------------- helpers for tests
def make_chunk(
    i: int,
    text: str,
    title: str = "Doc",
    source_path: str | None = None,
    corpus_version: str = "cv-test",
    heading_path: list[str] | None = None,
) -> Chunk:
    from tokenwise.core.hashing import doc_id_for, uuid5_chunk

    sp = source_path or f"content/en/docs/test/doc{i}.md"
    return Chunk(
        id=uuid5_chunk(sp, i),
        doc_id=doc_id_for(sp),
        source_path=sp,
        url=f"https://kubernetes.io/docs/test/doc{i}/",
        title=title,
        heading_path=heading_path or [],
        text=text,
        position=i,
        char_start=0,
        char_end=len(text),
        n_tokens=max(1, len(text) // 4),
        corpus_version=corpus_version,
    )
