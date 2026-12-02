from __future__ import annotations

import httpx
import pytest
import respx

from tests.conftest import ROOT
from tests.llm.helpers import (
    GEMMA_RESPONSE,
    GEMMA_STREAM_URL,
    GEMMA_URL,
    gemini_429,
    gemma_stream_events,
    request_json,
    sse,
)
from tokenwise.core.clock import FakeClock
from tokenwise.core.config import Settings, load_settings
from tokenwise.core.errors import ProviderBadRequest, ProviderUnavailable, QuotaExhausted
from tokenwise.core.models import ChatMessage, LLMRequest
from tokenwise.core.textutil import extract_json
from tokenwise.llm.gemini_native import GeminiNativeClient


def _req(**kw) -> LLMRequest:
    return LLMRequest(
        model="gemma-4-31b-it",
        messages=(
            ChatMessage(role="system", content="You are a strict grader."),
            ChatMessage(role="user", content="Rate it."),
            ChatMessage(role="assistant", content="Sure."),
            ChatMessage(role="user", content="Now JSON."),
        ),
        **kw,
    )


@pytest.fixture
async def gemma(settings: Settings):
    c = GeminiNativeClient(settings, "gemini_native", FakeClock())
    yield c
    await c.aclose()


@respx.mock
async def test_complete_drops_thought_parts_and_counts_thoughts(gemma: GeminiNativeClient) -> None:
    route = respx.post(GEMMA_URL).mock(return_value=httpx.Response(200, json=GEMMA_RESPONSE))
    resp = await gemma.complete(_req(max_tokens=300, temperature=0.1, reasoning_effort="high"))
    req = route.calls.last.request
    assert req.headers["x-goog-api-key"] == "test-key-gemini"
    body = request_json(route.calls.last)
    # no system role → merged into first user turn; assistant → "model"
    assert "systemInstruction" not in body
    assert body["contents"][0] == {
        "role": "user",
        "parts": [{"text": "You are a strict grader.\n\nRate it."}],
    }
    assert [c["role"] for c in body["contents"]] == ["user", "model", "user"]
    assert body["generationConfig"] == {"temperature": 0.1, "maxOutputTokens": 300}
    assert "Passage" not in resp.text and resp.reasoning_text and "Passage" in resp.reasoning_text
    assert extract_json(resp.text) == {"score": 5, "reason": "Pods run containers."}
    assert (
        resp.usage.prompt_tokens == 47
        and resp.usage.completion_tokens == 216
        and resp.usage.reasoning_tokens == 175
    )
    assert resp.finish_reason == "stop" and resp.provider == "gemini_native" and resp.reasoning_effort is None
    assert resp.ratelimit is None


@respx.mock
async def test_json_prompt_mode_sends_no_mime_type(gemma: GeminiNativeClient) -> None:
    route = respx.post(GEMMA_URL).mock(return_value=httpx.Response(200, json=GEMMA_RESPONSE))
    await gemma.complete(_req(response_format="json", json_schema={"type": "object"}))
    assert "responseMimeType" not in request_json(route.calls.last)["generationConfig"]


@respx.mock
async def test_system_instruction_and_json_schema_when_supported() -> None:
    s = load_settings(
        "test",
        config_dir=ROOT / "config",
        overrides={"models": {"gemma-4-31b-it": {"supports_system_role": True, "json_mode": "json_schema"}}},
    )
    route = respx.post(GEMMA_URL).mock(return_value=httpx.Response(200, json=GEMMA_RESPONSE))
    c = GeminiNativeClient(s, "gemini_native", FakeClock())
    try:
        await c.complete(_req(response_format="json", json_schema={"type": "object"}))
    finally:
        await c.aclose()
    body = request_json(route.calls.last)
    assert body["systemInstruction"] == {"parts": [{"text": "You are a strict grader."}]}
    assert body["generationConfig"]["responseMimeType"] == "application/json"
    assert body["generationConfig"]["responseJsonSchema"] == {"type": "object"}


@respx.mock
async def test_max_tokens_finish_maps_to_length(gemma: GeminiNativeClient) -> None:
    payload = {
        "candidates": [
            {"content": {"parts": [{"text": "long thought", "thought": True}]}, "finishReason": "MAX_TOKENS"}
        ],
        "usageMetadata": {"promptTokenCount": 10, "thoughtsTokenCount": 64, "totalTokenCount": 74},
    }
    respx.post(GEMMA_URL).mock(return_value=httpx.Response(200, json=payload))
    resp = await gemma.complete(_req(max_tokens=64))
    assert resp.finish_reason == "length" and resp.text == ""
    assert resp.usage.completion_tokens == 64 and resp.usage.reasoning_tokens == 64


@respx.mock
async def test_stream(gemma: GeminiNativeClient) -> None:
    route = respx.post(url__startswith=GEMMA_STREAM_URL).mock(
        return_value=httpx.Response(
            200, headers={"content-type": "text/event-stream"}, text=sse(gemma_stream_events(), done=False)
        )
    )
    chunks = [c async for c in gemma.stream(_req())]
    assert route.calls.last.request.url.params["alt"] == "sse"
    deltas = [c.delta for c in chunks if c.final is None]
    assert deltas == ["Pods ", "run containers."]
    final = chunks[-1].final
    assert final.text == "Pods run containers." and final.reasoning_text == "thinking..."
    assert (
        final.usage.prompt_tokens == 47
        and final.usage.completion_tokens == 180
        and final.usage.reasoning_tokens == 175
    )
    assert final.finish_reason == "stop" and final.ttft_ms is not None


@respx.mock
async def test_errors(gemma: GeminiNativeClient) -> None:
    respx.post(GEMMA_URL).mock(return_value=httpx.Response(429, json=gemini_429("Day")))
    with pytest.raises(QuotaExhausted):
        await gemma.complete(_req())
    respx.post(GEMMA_URL).mock(
        return_value=httpx.Response(
            500, json={"error": {"code": 500, "message": "Internal", "status": "INTERNAL"}}
        )
    )
    with pytest.raises(ProviderUnavailable):
        await gemma.complete(_req())
    respx.post(GEMMA_URL).mock(side_effect=httpx.ReadTimeout("slow"))
    with pytest.raises(ProviderUnavailable):
        await gemma.complete(_req())


@respx.mock
async def test_stream_errors(gemma: GeminiNativeClient) -> None:
    respx.post(url__startswith=GEMMA_STREAM_URL).mock(
        return_value=httpx.Response(
            404, json={"error": {"code": 404, "message": "not found", "status": "NOT_FOUND"}}
        )
    )
    with pytest.raises(ProviderBadRequest):
        _ = [c async for c in gemma.stream(_req())]
    respx.post(url__startswith=GEMMA_STREAM_URL).mock(side_effect=httpx.ConnectError("refused"))
    with pytest.raises(ProviderUnavailable):
        _ = [c async for c in gemma.stream(_req())]
