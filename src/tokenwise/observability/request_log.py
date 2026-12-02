"""SQLite request log (core `RequestLog`).

Writes are queued in memory and flushed in batches by a background task (`asyncio.to_thread`), so the
request path never blocks on disk. Reads flush pending rows first, so a row is always visible to
`recent()` / `since()` once `write()` has returned. WAL mode lets other processes (stats scripts,
notebooks) read while the server writes.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import sqlite3
import threading
from pathlib import Path
from typing import Any

from tokenwise.core.models import RequestLogRow

log = logging.getLogger(__name__)

_JSON_FIELDS = frozenset({"latency_ms", "attempts"})
_REAL_FIELDS = frozenset(
    {"ts", "router_score", "similarity", "estimated_usd", "counterfactual_usd", "wait_ms"}
)
_INT_FIELDS = frozenset({"prompt_tokens", "reasoning_tokens", "output_tokens", "replay"})
COLUMNS: tuple[str, ...] = tuple(RequestLogRow.model_fields)


def _sql_type(name: str) -> str:
    if name in _REAL_FIELDS:
        return "REAL"
    if name in _INT_FIELDS:
        return "INTEGER"
    return "TEXT"


_DDL = (
    "CREATE TABLE IF NOT EXISTS request_log (id INTEGER PRIMARY KEY AUTOINCREMENT, "
    + ", ".join(f"{c} {_sql_type(c)}" for c in COLUMNS)
    + ")"
)
_INSERT = f"INSERT INTO request_log ({', '.join(COLUMNS)}) VALUES ({', '.join('?' for _ in COLUMNS)})"
_SELECT = f"SELECT {', '.join(COLUMNS)} FROM request_log"


def _encode(row: RequestLogRow) -> tuple[Any, ...]:
    d = row.model_dump(mode="json")
    out: list[Any] = []
    for c in COLUMNS:
        v = d[c]
        if c in _JSON_FIELDS:
            v = json.dumps(v, separators=(",", ":"))
        elif c == "replay":
            v = int(bool(v))
        out.append(v)
    return tuple(out)


def _decode(values: tuple[Any, ...]) -> RequestLogRow:
    d: dict[str, Any] = {}
    for c, v in zip(COLUMNS, values, strict=True):
        if c in _JSON_FIELDS:
            v = json.loads(v) if v else ({} if c == "latency_ms" else [])
        elif c == "replay":
            v = bool(v)
        d[c] = v
    return RequestLogRow.model_validate(d)


class SqliteRequestLog:
    def __init__(self, path: str | Path, batch_size: int = 50, flush_s: float = 1.0):
        self.path = Path(path)
        self.batch_size = max(1, batch_size)
        self.flush_s = flush_s
        self._conn: sqlite3.Connection | None = None
        self._db_lock = threading.Lock()  # one connection, used from worker threads
        self._pending: list[RequestLogRow] = []
        self._loop: asyncio.AbstractEventLoop | None = None
        self._flush_lock: asyncio.Lock | None = None
        self._wake: asyncio.Event | None = None
        self._task: asyncio.Task[None] | None = None
        self._closed = False

    # ------------------------------------------------------------------ lifecycle
    def _open_sync(self) -> None:
        with self._db_lock:
            if self._conn is not None:
                return
            if str(self.path) != ":memory:":
                self.path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(self.path), check_same_thread=False, isolation_level=None)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA busy_timeout=5000")
            conn.execute(_DDL)
            conn.execute("CREATE INDEX IF NOT EXISTS request_log_ts ON request_log (ts)")
            conn.execute("CREATE INDEX IF NOT EXISTS request_log_rid ON request_log (request_id)")
            self._conn = conn

    async def start(self) -> None:
        """Open the database and start the background flusher (also done lazily on first use)."""
        await self._ensure_started()

    async def _ensure_started(self) -> None:
        if self._closed:
            raise RuntimeError("SqliteRequestLog is closed")
        if self._conn is None:
            await asyncio.to_thread(self._open_sync)
        loop = asyncio.get_running_loop()
        if self._loop is not loop or self._task is None or self._task.done():
            # (Re)bind loop-bound primitives: a log may be shared across event loops in tests.
            self._loop = loop
            self._flush_lock = asyncio.Lock()
            self._wake = asyncio.Event()
            self._task = loop.create_task(self._flusher(), name="tw-request-log-flusher")

    async def aclose(self) -> None:
        if self._closed:
            return
        if self._task is not None and self._loop is asyncio.get_running_loop():
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._task
        self._task = None
        if self._conn is not None:
            await self._flush()
            with self._db_lock:
                self._conn.close()
                self._conn = None
        self._closed = True

    # ------------------------------------------------------------------ writes
    async def write(self, row: RequestLogRow) -> None:
        await self._ensure_started()
        self._pending.append(row)
        if len(self._pending) >= self.batch_size and self._wake is not None:
            self._wake.set()

    async def _flusher(self) -> None:
        assert self._wake is not None
        while True:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._wake.wait(), timeout=self.flush_s)
            self._wake.clear()
            try:
                await self._flush()
            except Exception:  # never let the flusher die; rows stay queued for the next try
                log.exception("request log flush failed")

    async def _flush(self) -> None:
        lock = self._flush_lock
        if lock is None:
            await self._flush_now()
            return
        async with lock:
            await self._flush_now()

    async def _flush_now(self) -> None:
        if not self._pending:
            return
        batch, self._pending = self._pending, []
        try:
            await asyncio.to_thread(self._insert_sync, [_encode(r) for r in batch])
        except Exception:
            self._pending[:0] = batch  # put back, keep order
            raise

    def _insert_sync(self, rows: list[tuple[Any, ...]]) -> None:
        with self._db_lock:
            assert self._conn is not None
            self._conn.execute("BEGIN")
            try:
                self._conn.executemany(_INSERT, rows)
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    # ------------------------------------------------------------------ reads
    def _query_sync(self, sql: str, params: tuple[Any, ...]) -> list[RequestLogRow]:
        with self._db_lock:
            assert self._conn is not None
            cur = self._conn.execute(sql, params)
            return [_decode(tuple(v)) for v in cur.fetchall()]

    async def recent(self, n: int = 100) -> list[RequestLogRow]:
        await self._ensure_started()
        await self._flush()
        return await asyncio.to_thread(
            self._query_sync, f"{_SELECT} ORDER BY ts DESC, id DESC LIMIT ?", (max(0, n),)
        )

    async def since(self, ts: float) -> list[RequestLogRow]:
        await self._ensure_started()
        await self._flush()
        return await asyncio.to_thread(
            self._query_sync, f"{_SELECT} WHERE ts >= ? ORDER BY ts ASC, id ASC", (ts,)
        )

    @property
    def pending(self) -> int:
        return len(self._pending)
