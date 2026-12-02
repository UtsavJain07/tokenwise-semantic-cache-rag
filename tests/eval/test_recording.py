from __future__ import annotations

from pathlib import Path

import pytest

from eval.recording import RecordingLLMClient, RecordingStore, ReplayLLMClient, current_intent
from tests.contracts.suites import llm_client_contract
from tests.eval.conftest import make_request
from tokenwise.core.clock import FakeClock
from tokenwise.core.errors import ReplayMiss
from tokenwise.core.models import ChatMessage, LLMRequest, LLMResponse, Usage
from tokenwise.testing.fakes import FakeLLMClient


def _resp(text: str = "hello world [1]", model: str = "gpt-oss-20b", latency: float = 1500.0) -> LLMResponse:
    return LLMResponse(
        text=text,
        model=model,
        provider="fake",
        reasoning_effort="low",
        usage=Usage(prompt_tokens=10, completion_tokens=5),
        latency_ms=latency,
        ttft_ms=300.0,
        wait_ms=2500.0,
    )


def test_store_round_trip_and_queries(tmp_path: Path) -> None:
    path = tmp_path / "r.sqlite"
    s = RecordingStore(path)
    req = make_request("What is a Pod?")
    s.record(req, _resp(), intent_id="q1")
    s.record(make_request("What is a Node?"), _resp("node"), intent_id="q2")
    s.record(make_request("Judge me", model="gemma-4-31b-it", effort=None, purpose="judge"), _resp("j"), "q1")
    s.close()

    s2 = RecordingStore(path)  # persisted
    got = s2.get(req.fingerprint())
    assert got is not None
    assert got.request == req and got.response.text == "hello world [1]" and got.intent_id == "q1"
    assert s2.has(req.fingerprint()) and not s2.has("nope")
    assert s2.count() == 3 == len(s2)
    assert s2.count(model="gpt-oss-20b") == 2
    assert s2.count(purpose="judge") == 1
    assert [c.intent_id for c in s2.iterate(model="gpt-oss-20b")] == ["q1", "q2"]
    proxy = s2.find_proxy("gpt-oss-20b", "low", "q2", "answer")
    assert proxy is not None and proxy.response.text == "node"
    assert s2.find_proxy("gpt-oss-20b", "medium", "q2", "answer") is None
    assert s2.find_proxy("gemma-4-31b-it", None, "q1") is not None  # None effort round-trips
    assert s2.find_proxy("gpt-oss-20b", "low", "q2", "judge") is None
    s2.close()


async def test_recording_client_records_once_then_serves(store: RecordingStore) -> None:
    inner = FakeLLMClient(answer_fn=lambda r: "live answer")
    rec = RecordingLLMClient(inner, store)
    req = make_request("How do I scale a Deployment?")
    token = current_intent.set("q9")
    try:
        r1 = await rec.complete(req)
        r2 = await rec.complete(req)
    finally:
        current_intent.reset(token)
    assert r1.text == r2.text == "live answer"
    assert len(inner.requests) == 1 and rec.recorded_count == 1 and rec.hit_count == 1
    assert not r1.from_replay and r2.from_replay
    assert store.get(req.fingerprint()).intent_id == "q9"  # type: ignore[union-attr]
    # purpose is not part of the fingerprint
    same = req.model_copy(update={"purpose": "bench"})
    await rec.complete(same)
    assert len(inner.requests) == 1


async def test_recording_client_stream_records_final(store: RecordingStore) -> None:
    inner = FakeLLMClient(answer_fn=lambda r: "streamed words here")
    rec = RecordingLLMClient(inner, store)
    req = make_request("stream me")
    chunks = [c async for c in rec.stream(req)]
    assert chunks[-1].final is not None and "".join(c.delta for c in chunks) == "streamed words here"
    assert store.count() == 1
    chunks2 = [c async for c in rec.stream(req)]
    assert "".join(c.delta for c in chunks2) == "streamed words here" and chunks2[-1].final.from_replay  # type: ignore[union-attr]
    assert len(inner.requests) == 1


async def test_recording_client_passes_contract(store: RecordingStore) -> None:
    await llm_client_contract(RecordingLLMClient(FakeLLMClient(), store), "gpt-oss-20b")


async def test_replay_strict_miss(store: RecordingStore) -> None:
    rp = ReplayLLMClient(store)
    with pytest.raises(ReplayMiss) as ei:
        await rp.complete(make_request("never recorded"))
    assert ei.value.fingerprint == make_request("never recorded").fingerprint()
    assert rp.miss_count == 1 and rp.hit_count == 0


async def test_replay_hit_and_flags(store: RecordingStore) -> None:
    req = make_request("What is a Service?")
    store.record(req, _resp("svc answer"), "q1")
    rp = ReplayLLMClient(store)
    r = await rp.complete(req)
    assert r.text == "svc answer" and r.from_replay and r.wait_ms == 0.0
    assert rp.hit_count == 1


async def test_replay_proxy_path(store: RecordingStore) -> None:
    store.record(make_request("How do I create a PVC?"), _resp("pvc answer"), "q1")
    paraphrase = make_request("pvc creation steps?")
    strict = ReplayLLMClient(store, allow_proxy=False)
    proxy = ReplayLLMClient(store, allow_proxy=True)
    token = current_intent.set("q1")
    try:
        with pytest.raises(ReplayMiss):
            await strict.complete(paraphrase)
        r = await proxy.complete(paraphrase)
        assert r.text == "pvc answer" and proxy.proxy_count == 1
        # different effort → no proxy
        with pytest.raises(ReplayMiss):
            await proxy.complete(make_request("pvc creation steps?", effort="medium"))
    finally:
        current_intent.reset(token)
    # no intent set → no proxy
    with pytest.raises(ReplayMiss):
        await proxy.complete(paraphrase)
    assert proxy.miss_count == 2


async def test_replay_stream_and_clock(store: RecordingStore) -> None:
    req = make_request("explain HPA")
    store.record(req, _resp("the HPA scales pods", latency=2000.0), "q1")
    clock = FakeClock()
    rp = ReplayLLMClient(store, clock=clock)
    chunks = [c async for c in rp.stream(req)]
    assert [c.delta for c in chunks[:-1]] == ["the", " HPA", " scales", " pods"]
    assert chunks[-1].final is not None and chunks[-1].final.from_replay
    assert clock.now() == pytest.approx(2.0)
    await rp.complete(req)
    assert clock.now() == pytest.approx(4.0)


async def test_replay_client_passes_contract(store: RecordingStore) -> None:
    req = LLMRequest(model="m", messages=(ChatMessage(role="user", content="Say hi"),), max_tokens=32)
    store.record(req, _resp("hi there", model="m"))
    await llm_client_contract(ReplayLLMClient(store), "m")
