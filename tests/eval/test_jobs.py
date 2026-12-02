from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from eval import jobs
from eval.jobs import JobItem, JobRunner, load_status
from eval.recording import RecordingStore
from tests.eval.conftest import make_request
from tokenwise.core.clock import FakeClock
from tokenwise.core.errors import ProviderBadRequest, QuotaExhausted, RateLimited
from tokenwise.testing.fakes import FakeLLMClient


def _items(n: int) -> list[JobItem]:
    return [JobItem(key=f"k{i}", request=make_request(f"question {i}"), intent_id=f"q{i}") for i in range(n)]


async def test_resume_after_quota_exhausted(store: RecordingStore, tmp_path: Path) -> None:
    resets = datetime(2026, 1, 2, tzinfo=UTC)
    llm = FakeLLMClient(latency_ms=0)
    clock = FakeClock()
    runner = JobRunner(llm, store, tmp_path / "jobs", clock)
    items = _items(5)

    # 2 succeed, then the daily quota runs out
    calls = {"n": 0}
    orig = llm.complete

    async def flaky(req):  # noqa: ANN001, ANN202
        calls["n"] += 1
        if calls["n"] == 3:
            raise QuotaExhausted("tpd", model=req.model, resets_at=resets)
        return await orig(req)

    llm.complete = flaky  # type: ignore[method-assign]
    st = await runner.run("b2", items)
    assert st.state == "paused" and st.done == 2 and st.paused_until == resets
    assert store.count() == 2
    on_disk = load_status(tmp_path / "jobs" / "b2.json")
    assert on_disk.state == "paused" and on_disk.done == 2 and on_disk.total == 5
    assert "QuotaExhausted" in (on_disk.last_error or "")

    # resume: already-recorded items are skipped, nothing is called twice
    st2 = await runner.run("b2", items)
    assert st2.state == "done" and st2.done == 5 and st2.skipped_existing == 2 and st2.recorded_now == 3
    assert store.count() == 5
    assert calls["n"] == 6  # 2 ok + 1 exhausted + 3 on resume
    assert {c.intent_id for c in store.iterate()} == {f"q{i}" for i in range(5)}

    # third run: no calls at all
    st3 = await runner.run("b2", items)
    assert st3.state == "done" and st3.recorded_now == 0 and calls["n"] == 6


async def test_fail_plan_quota_then_resume(store: RecordingStore, tmp_path: Path) -> None:
    llm = FakeLLMClient(latency_ms=0, fail_plan=[QuotaExhausted("rpd", model="gpt-oss-20b", scope="rpd")])
    runner = JobRunner(llm, store, tmp_path, FakeClock())
    st = await runner.run("j", _items(3))
    assert st.state == "paused" and st.done == 0
    st = await runner.run("j", _items(3))
    assert st.state == "done" and st.done == 3


async def test_rate_limited_backs_off_and_continues(store: RecordingStore, tmp_path: Path) -> None:
    clock = FakeClock()
    llm = FakeLLMClient(
        latency_ms=0,
        fail_plan=[
            RateLimited("tpm", model="gpt-oss-20b", retry_after_s=7.0),
            RateLimited("tpm", model="gpt-oss-20b"),
        ],
    )
    runner = JobRunner(llm, store, tmp_path, clock, base_backoff_s=2.0)
    st = await runner.run("j", _items(2))
    assert st.state == "done" and st.done == 2 and st.retries == 2
    assert clock.now() == pytest.approx(7.0 + 2.0 * 2)  # retry-after honoured, then exponential


async def test_bad_request_marks_failed(store: RecordingStore, tmp_path: Path) -> None:
    llm = FakeLLMClient(latency_ms=0, fail_plan=[ProviderBadRequest("bad", model="gpt-oss-20b")])
    runner = JobRunner(llm, store, tmp_path, FakeClock())
    st = await runner.run("j", _items(3))
    assert st.state == "failed" and st.failed == 1 and st.done == 2 and st.failed_keys == ["k0"]
    st = await runner.run("j", _items(3))  # retried on re-run
    assert st.state == "done" and st.done == 3


async def test_concurrency_and_dedup(store: RecordingStore, tmp_path: Path) -> None:
    llm = FakeLLMClient(latency_ms=1)
    runner = JobRunner(llm, store, tmp_path, FakeClock())
    items = _items(6) + [JobItem(key="dup", request=make_request("question 0"), intent_id="q0")]
    st = await runner.run("j", items, concurrency=3)
    assert st.total == 6 and st.done == 6 and len(llm.requests) == 6


async def test_status_cli(store: RecordingStore, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    await JobRunner(FakeLLMClient(latency_ms=0), store, tmp_path, FakeClock()).run("alpha", _items(2))
    assert jobs.main(["status", "--dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "alpha | done | 2/2" in out
    assert jobs.main(["status", "--dir", str(tmp_path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["name"] == "alpha"
