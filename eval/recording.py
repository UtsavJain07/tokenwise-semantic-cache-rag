"""Record & replay for LLM calls (contract §10).

* `RecordingStore` — SQLite table keyed by `LLMRequest.fingerprint()` (which excludes `purpose`).
* `RecordingLLMClient(inner, store)` — get-or-call-and-put. Used by recording jobs and datagen so a
  re-run never spends quota twice.
* `ReplayLLMClient(store, allow_proxy=False)` — strict replay, zero network. With `allow_proxy`,
  a fingerprint miss falls back to *any* recording with the same (model, effort, intent, purpose),
  where intent comes from the `current_intent` ContextVar (set by the benchmark per request).
  This is how paraphrase traffic (different prompt text → different fingerprint) is served from
  the canonical question's recording.
"""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import AsyncIterator, Iterator
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

from tokenwise.core.errors import ReplayMiss
from tokenwise.core.models import AttemptRecord, LLMRequest, LLMResponse, StreamChunk
from tokenwise.core.protocols import Clock, LLMClient

current_intent: ContextVar[str | None] = ContextVar("tw_eval_current_intent", default=None)

_NONE = ""  # sqlite stand-in for None in indexed columns (NULL never equals NULL)


class RecordedCall(BaseModel):
    fingerprint: str
    request: LLMRequest
    response: LLMResponse
    recorded_at: datetime
    intent_id: str | None = None


_SCHEMA = """
CREATE TABLE IF NOT EXISTS recordings (
    fingerprint TEXT PRIMARY KEY,
    model       TEXT NOT NULL,
    effort      TEXT NOT NULL,
    intent_id   TEXT NOT NULL,
    purpose     TEXT NOT NULL,
    request     TEXT NOT NULL,
    response    TEXT NOT NULL,
    recorded_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_recordings_proxy ON recordings (model, effort, intent_id, purpose);
"""


class RecordingStore:
    """SQLite-backed store. Thread-safe (one connection guarded by a lock); calls are ~sub-ms."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        if str(path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    @staticmethod
    def _row_to_call(row: tuple[str, str, str, str, str]) -> RecordedCall:
        fp, intent, req, resp, at = row
        return RecordedCall(
            fingerprint=fp,
            request=LLMRequest.model_validate_json(req),
            response=LLMResponse.model_validate_json(resp),
            recorded_at=datetime.fromisoformat(at),
            intent_id=intent or None,
        )

    _COLS = "fingerprint, intent_id, request, response, recorded_at"

    def get(self, fingerprint: str) -> RecordedCall | None:
        with self._lock:
            row = self._conn.execute(
                f"SELECT {self._COLS} FROM recordings WHERE fingerprint = ?", (fingerprint,)
            ).fetchone()
        return self._row_to_call(row) if row else None

    def has(self, fingerprint: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM recordings WHERE fingerprint = ?", (fingerprint,)
            ).fetchone()
        return row is not None

    def put(self, call: RecordedCall) -> None:
        req = call.request
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO recordings VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    call.fingerprint,
                    req.model,
                    req.reasoning_effort or _NONE,
                    call.intent_id or _NONE,
                    req.purpose,
                    req.model_dump_json(),
                    call.response.model_dump_json(),
                    call.recorded_at.isoformat(),
                ),
            )
            self._conn.commit()

    def record(self, req: LLMRequest, resp: LLMResponse, intent_id: str | None = None) -> RecordedCall:
        call = RecordedCall(
            fingerprint=req.fingerprint(),
            request=req,
            response=resp,
            recorded_at=datetime.now(UTC),
            intent_id=intent_id,
        )
        self.put(call)
        return call

    def find_proxy(
        self, model: str, effort: str | None, intent_id: str, purpose: str | None = None
    ) -> RecordedCall | None:
        """Earliest recording for (model, effort, intent[, purpose]) — deterministic choice."""
        sql = f"SELECT {self._COLS} FROM recordings WHERE model = ? AND effort = ? AND intent_id = ?"
        args: list[str] = [model, effort or _NONE, intent_id]
        if purpose is not None:
            sql += " AND purpose = ?"
            args.append(purpose)
        sql += " ORDER BY recorded_at, fingerprint LIMIT 1"
        with self._lock:
            row = self._conn.execute(sql, args).fetchone()
        return self._row_to_call(row) if row else None

    def count(
        self,
        model: str | None = None,
        effort: str | None = None,
        purpose: str | None = None,
        intent_id: str | None = None,
    ) -> int:
        where, args = self._where(model, effort, purpose, intent_id)
        with self._lock:
            (n,) = self._conn.execute(f"SELECT COUNT(*) FROM recordings{where}", args).fetchone()
        return int(n)

    def iterate(
        self,
        model: str | None = None,
        effort: str | None = None,
        purpose: str | None = None,
        intent_id: str | None = None,
    ) -> Iterator[RecordedCall]:
        where, args = self._where(model, effort, purpose, intent_id)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT {self._COLS} FROM recordings{where} ORDER BY recorded_at, fingerprint", args
            ).fetchall()
        for row in rows:
            yield self._row_to_call(row)

    __iter__ = iterate

    def __len__(self) -> int:
        return self.count()

    @staticmethod
    def _where(
        model: str | None, effort: str | None, purpose: str | None, intent_id: str | None
    ) -> tuple[str, list[str]]:
        conds: list[str] = []
        args: list[str] = []
        for col, val in (
            ("model", model),
            ("effort", effort),
            ("purpose", purpose),
            ("intent_id", intent_id),
        ):
            if val is not None:
                conds.append(f"{col} = ?")
                args.append(val)
        return (" WHERE " + " AND ".join(conds)) if conds else "", args

    def close(self) -> None:
        with self._lock:
            self._conn.close()


def _word_deltas(text: str) -> Iterator[str]:
    words = text.split(" ")
    for i, w in enumerate(words):
        yield w if i == 0 else " " + w


def _as_replayed(resp: LLMResponse) -> LLMResponse:
    """Replayed copy: flagged, no rate-limit wait (recording-time waits were job pacing artefacts)."""
    attempts = resp.attempts or [AttemptRecord(model=resp.model, outcome="ok", latency_ms=resp.latency_ms)]
    ok = [a for a in attempts if a.outcome == "ok"] or attempts[-1:]
    return resp.model_copy(update={"from_replay": True, "wait_ms": 0.0, "attempts": ok, "ratelimit": None})


class RecordingLLMClient:
    """Serve from the store if this exact request was recorded, else call `inner` and record.
    Stores the intent from `current_intent`. Only successful responses are recorded."""

    def __init__(self, inner: LLMClient, store: RecordingStore):
        self.inner = inner
        self.store = store
        self.hit_count = 0
        self.recorded_count = 0

    async def complete(self, req: LLMRequest) -> LLMResponse:
        rec = self.store.get(req.fingerprint())
        if rec is not None:
            self.hit_count += 1
            return _as_replayed(rec.response)
        resp = await self.inner.complete(req)
        self.store.record(req, resp, current_intent.get())
        self.recorded_count += 1
        return resp

    async def stream(self, req: LLMRequest) -> AsyncIterator[StreamChunk]:
        rec = self.store.get(req.fingerprint())
        if rec is not None:
            self.hit_count += 1
            resp = _as_replayed(rec.response)
            for d in _word_deltas(resp.text):
                yield StreamChunk(delta=d)
            yield StreamChunk(final=resp)
            return
        intent = current_intent.get()
        async for chunk in self.inner.stream(req):
            if chunk.final is not None:
                self.store.record(req, chunk.final, intent)
                self.recorded_count += 1
            yield chunk

    async def aclose(self) -> None:
        await self.inner.aclose()


class ReplayLLMClient:
    """Zero-network LLM client over a RecordingStore. Strict by default (miss → ReplayMiss).

    With `clock` set, each replayed call `await clock.sleep(recorded latency)` so virtual time
    (FakeClock) advances like the real call would have.
    """

    def __init__(self, store: RecordingStore, allow_proxy: bool = False, clock: Clock | None = None):
        self.store = store
        self.allow_proxy = allow_proxy
        self.clock = clock
        self.hit_count = 0
        self.proxy_count = 0
        self.miss_count = 0
        self.misses: list[tuple[str, str, str | None]] = []  # (model, fingerprint, intent)

    def _lookup(self, req: LLMRequest) -> LLMResponse:
        fp = req.fingerprint()
        rec = self.store.get(fp)
        if rec is not None:
            self.hit_count += 1
            return _as_replayed(rec.response)
        intent = current_intent.get()
        if self.allow_proxy and intent:
            proxy = self.store.find_proxy(req.model, req.reasoning_effort, intent, req.purpose)
            if proxy is not None:
                self.proxy_count += 1
                return _as_replayed(proxy.response)
        self.miss_count += 1
        self.misses.append((req.model, fp, intent))
        raise ReplayMiss(
            f"no recording for model={req.model} effort={req.reasoning_effort} intent={intent} fp={fp[:12]}",
            model=req.model,
            fingerprint=fp,
        )

    async def complete(self, req: LLMRequest) -> LLMResponse:
        resp = self._lookup(req)
        if self.clock is not None and resp.latency_ms > 0:
            await self.clock.sleep(resp.latency_ms / 1000.0)
        return resp

    async def stream(self, req: LLMRequest) -> AsyncIterator[StreamChunk]:
        resp = self._lookup(req)
        if self.clock is not None and resp.ttft_ms:
            await self.clock.sleep(resp.ttft_ms / 1000.0)
        for d in _word_deltas(resp.text):
            yield StreamChunk(delta=d)
        if self.clock is not None and resp.latency_ms > (resp.ttft_ms or 0.0):
            await self.clock.sleep((resp.latency_ms - (resp.ttft_ms or 0.0)) / 1000.0)
        yield StreamChunk(final=resp)

    @property
    def calls(self) -> int:
        return self.hit_count + self.proxy_count + self.miss_count

    async def aclose(self) -> None:
        return None
