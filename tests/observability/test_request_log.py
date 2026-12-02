from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path

from tests.api.service_fakes import make_result
from tests.contracts.suites import request_log_contract
from tokenwise.core.models import AttemptRecord, RequestLogRow
from tokenwise.core.protocols import RequestLog
from tokenwise.observability.request_log import SqliteRequestLog


def _count(path: Path) -> int:
    with sqlite3.connect(path) as c:
        return c.execute("SELECT COUNT(*) FROM request_log").fetchone()[0]


async def test_contract(tmp_path: Path) -> None:
    log = SqliteRequestLog(tmp_path / "rl.sqlite")
    assert isinstance(log, RequestLog)
    await request_log_contract(log)
    await log.aclose()


async def test_contract_with_explicit_start(tmp_path: Path) -> None:
    log = SqliteRequestLog(tmp_path / "rl.sqlite", batch_size=1)
    await log.start()
    await request_log_contract(log)
    await log.aclose()


async def test_roundtrip_all_fields_and_reopen(tmp_path: Path) -> None:
    p = tmp_path / "sub" / "rl.sqlite"  # parent dirs are created
    row = RequestLogRow.from_result(make_result(), query="What is a Pod?", ts=1234.5)
    row = row.model_copy(
        update={
            "attempts": [
                AttemptRecord(model="gpt-oss-120b", outcome="rate_limited", status_code=429, wait_ms=900.0),
                AttemptRecord(model="qwen3.8-27b", outcome="ok", latency_ms=300.0),
            ],
            "replay": True,
            "error": None,
        }
    )
    log = SqliteRequestLog(p)
    await log.write(row)
    await log.aclose()

    log2 = SqliteRequestLog(p)
    got = await log2.recent(10)
    assert got == [row]
    assert got[0].latency_ms["llm_total"] == 370.0
    assert got[0].attempts[0].status_code == 429
    await log2.write(
        RequestLogRow(request_id="r2", ts=2000.0, query="q", path="error", error="AllModelsFailed")
    )
    assert [r.request_id for r in await log2.since(0)] == [row.request_id, "r2"]  # ascending
    await log2.aclose()


async def test_background_flush_without_reads(tmp_path: Path) -> None:
    p = tmp_path / "rl.sqlite"
    log = SqliteRequestLog(p, batch_size=1000, flush_s=0.05)
    for i in range(3):
        await log.write(RequestLogRow(request_id=f"r{i}", ts=float(i), query="q", path="llm"))
    assert log.pending == 3
    for _ in range(100):
        await asyncio.sleep(0.02)
        if log.pending == 0:
            break
    assert log.pending == 0
    assert _count(p) == 3  # visible to another connection (WAL)
    await log.aclose()


async def test_batch_size_triggers_flush(tmp_path: Path) -> None:
    p = tmp_path / "rl.sqlite"
    log = SqliteRequestLog(p, batch_size=5, flush_s=60.0)
    for i in range(5):
        await log.write(RequestLogRow(request_id=f"r{i}", ts=float(i), query="q", path="llm"))
    for _ in range(100):
        await asyncio.sleep(0.01)
        if log.pending == 0:
            break
    assert _count(p) == 5
    await log.aclose()


async def test_close_flushes_and_wal_mode(tmp_path: Path) -> None:
    p = tmp_path / "rl.sqlite"
    log = SqliteRequestLog(p, batch_size=1000, flush_s=60.0)
    await log.write(RequestLogRow(request_id="r", ts=1.0, query="q", path="cache_exact"))
    await log.aclose()
    await log.aclose()  # idempotent
    assert _count(p) == 1
    with sqlite3.connect(p) as c:
        assert c.execute("PRAGMA journal_mode").fetchone()[0] == "wal"


async def test_recent_newest_first_with_equal_ts(tmp_path: Path) -> None:
    log = SqliteRequestLog(tmp_path / "rl.sqlite")
    for i in range(4):
        await log.write(RequestLogRow(request_id=f"r{i}", ts=5.0, query="q", path="llm"))
    assert [r.request_id for r in await log.recent(3)] == ["r3", "r2", "r1"]
    assert await log.since(6.0) == []
    await log.aclose()
