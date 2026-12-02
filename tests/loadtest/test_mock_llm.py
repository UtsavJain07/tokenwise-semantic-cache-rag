from __future__ import annotations

import json
import re

import httpx
import pytest
from openai import AsyncOpenAI, RateLimitError

import tokenwise  # noqa: F401  (cache dirs)
from loadtest.mock_llm import TokenBucket, create_mock_app, extract_question, go_duration
from loadtest.profile import LatencyProfile, ModelProfile, default_profile

BASE = "http://mock/openai/v1"
GO_DUR = re.compile(r"^(\d+h)?(\d+m)?(\d+(\.\d+)?(ms|s))$")


def _client(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://mock")


def _msgs(q: str = "How do I scale a deployment?") -> list[dict[str, str]]:
    return [
        {"role": "system", "content": "Answer only from the docs and cite [n]."},
        {
            "role": "user",
            "content": f'<doc n="1" title="Deployments" url="u">Scaling text</doc>\n\nQuestion: {q}',
        },
    ]


def _tiny_profile(tpm: int = 600, rpm: int = 30, rpd: int = 1000) -> LatencyProfile:
    prof = default_profile()
    per = dict(prof.per_model)
    per["openai/gpt-oss-20b"] = ModelProfile(
        ttft_ms=[10.0],
        total_ms=[20.0],
        completion_tokens=[120],
        reasoning_tokens=[40],
        tpm=tpm,
        rpm=rpm,
        rpd=rpd,
    )
    return LatencyProfile(per_model=per, source="tiny")


async def test_non_stream_shape_and_headers() -> None:
    app = create_mock_app(default_profile(), seed=1, time_scale=0.0)
    async with _client(app) as c:
        r = await c.post(
            "/openai/v1/chat/completions",
            json={"model": "openai/gpt-oss-120b", "messages": _msgs(), "max_tokens": 768},
        )
    assert r.status_code == 200
    d = r.json()
    assert d["object"] == "chat.completion"
    assert d["model"] == "openai/gpt-oss-120b"
    ch = d["choices"][0]
    assert ch["finish_reason"] == "stop"
    content = ch["message"]["content"]
    assert "[1]" in content and "scale a deployment" in content
    u = d["usage"]
    assert u["total_tokens"] == u["prompt_tokens"] + u["completion_tokens"]
    text_len = sum(len(m["content"]) for m in _msgs())
    assert u["prompt_tokens"] == text_len // 4 + 71
    assert 0 <= u["completion_tokens_details"]["reasoning_tokens"] <= u["completion_tokens"] <= 768
    h = r.headers
    assert h["x-ratelimit-limit-requests"] == "1000"
    assert h["x-ratelimit-limit-tokens"] == "8000"
    assert int(h["x-ratelimit-remaining-requests"]) == 999
    assert int(h["x-ratelimit-remaining-tokens"]) < 8000
    assert GO_DUR.match(h["x-ratelimit-reset-requests"]), h["x-ratelimit-reset-requests"]
    assert GO_DUR.match(h["x-ratelimit-reset-tokens"]), h["x-ratelimit-reset-tokens"]


async def test_answer_is_deterministic() -> None:
    a1 = create_mock_app(default_profile(), seed=3, time_scale=0.0)
    a2 = create_mock_app(default_profile(), seed=3, time_scale=0.0)
    body = {"model": "openai/gpt-oss-20b", "messages": _msgs()}
    async with _client(a1) as c1, _client(a2) as c2:
        r1 = (await c1.post("/openai/v1/chat/completions", json=body)).json()
        r2 = (await c2.post("/openai/v1/chat/completions", json=body)).json()
    assert r1["choices"][0]["message"]["content"] == r2["choices"][0]["message"]["content"]
    assert r1["usage"] == r2["usage"]


async def test_json_mode_returns_json() -> None:
    app = create_mock_app(time_scale=0.0)
    async with _client(app) as c:
        r = await c.post(
            "/openai/v1/chat/completions",
            json={
                "model": "openai/gpt-oss-20b",
                "messages": _msgs(),
                "response_format": {"type": "json_object"},
            },
        )
    d = json.loads(r.json()["choices"][0]["message"]["content"])
    assert d["citations"] == [1] and d["answerable_from_context"] is True and 0 < d["confidence"] <= 1


async def test_stream_sse_framing_with_usage() -> None:
    app = create_mock_app(default_profile(), time_scale=0.0)
    async with _client(app) as c:
        r = await c.post(
            "/openai/v1/chat/completions",
            json={
                "model": "openai/gpt-oss-20b",
                "messages": _msgs(),
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        )
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    assert "x-ratelimit-remaining-tokens" in r.headers
    frames = [f for f in r.text.split("\n\n") if f]
    assert all(f.startswith("data: ") for f in frames)
    assert frames[-1] == "data: [DONE]"
    chunks = [json.loads(f[6:]) for f in frames[:-1]]
    assert all(ch["object"] == "chat.completion.chunk" for ch in chunks)
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    text = "".join(ch["choices"][0]["delta"].get("content", "") for ch in chunks if ch["choices"])
    assert "[1]" in text
    finish = [ch for ch in chunks if ch["choices"] and ch["choices"][0]["finish_reason"]]
    assert len(finish) == 1 and finish[0]["choices"][0]["finish_reason"] == "stop"
    assert finish[0]["x_groq"]["usage"]["completion_tokens"] > 0
    last = chunks[-1]
    assert last["choices"] == [] and last["usage"]["total_tokens"] > 0


async def test_stream_without_include_usage_has_no_usage_chunk() -> None:
    app = create_mock_app(time_scale=0.0)
    async with _client(app) as c:
        r = await c.post(
            "/openai/v1/chat/completions",
            json={"model": "qwen/qwen3.8-27b", "messages": _msgs(), "stream": True},
        )
    chunks = [json.loads(f[6:]) for f in r.text.split("\n\n") if f and f != "data: [DONE]"]
    assert all(ch["choices"] for ch in chunks)
    assert r.text.rstrip().endswith("data: [DONE]")


async def test_unknown_model_404() -> None:
    app = create_mock_app(time_scale=0.0)
    async with _client(app) as c:
        r = await c.post("/openai/v1/chat/completions", json={"model": "nope/model", "messages": _msgs()})
    assert r.status_code == 404
    err = r.json()["error"]
    assert err["type"] == "invalid_request_error" and err["code"] == "model_not_found" and err["message"]


async def test_tpm_exceeded_returns_429_with_retry_after() -> None:
    now = [1000.0]
    app = create_mock_app(_tiny_profile(tpm=600), time_scale=0.0, clock=lambda: now[0])
    body = {"model": "openai/gpt-oss-20b", "messages": _msgs(), "max_tokens": 300}
    async with _client(app) as c:
        r1 = await c.post("/openai/v1/chat/completions", json=body)
        assert r1.status_code == 200
        r2 = await c.post("/openai/v1/chat/completions", json=body)
        assert r2.status_code == 429
        assert int(r2.headers["retry-after"]) >= 1
        err = r2.json()["error"]
        assert err["code"] == "rate_limit_exceeded" and err["type"] == "tokens"
        assert "tokens per minute (TPM): Limit 600" in err["message"]
        assert "x-ratelimit-reset-tokens" in r2.headers
        # after the bucket refills, requests succeed again
        now[0] += 60.0
        r3 = await c.post("/openai/v1/chat/completions", json=body)
        assert r3.status_code == 200
        stats = (await c.get("/stats")).json()["openai/gpt-oss-20b"]
    assert stats["rate_limited"] == 1 and stats["ok"] == 2


async def test_request_too_large_413() -> None:
    app = create_mock_app(_tiny_profile(tpm=600), time_scale=0.0)
    async with _client(app) as c:
        r = await c.post(
            "/openai/v1/chat/completions",
            json={"model": "openai/gpt-oss-20b", "messages": _msgs(), "max_tokens": 5000},
        )
    assert r.status_code == 413
    assert "Request too large" in r.json()["error"]["message"]


async def test_rpd_exhaustion_mentions_per_day() -> None:
    app = create_mock_app(_tiny_profile(tpm=100000, rpd=1), time_scale=0.0, clock=lambda: 0.0)
    body = {"model": "openai/gpt-oss-20b", "messages": _msgs()}
    async with _client(app) as c:
        assert (await c.post("/openai/v1/chat/completions", json=body)).status_code == 200
        r = await c.post("/openai/v1/chat/completions", json=body)
        assert r.status_code == 429
        assert "requests per day (RPD)" in r.json()["error"]["message"]
        assert r.headers["x-ratelimit-remaining-requests"] == "0"
        await c.post("/admin/reset")
        assert (await c.post("/openai/v1/chat/completions", json=body)).status_code == 200


async def test_gemini_429_body_is_list() -> None:
    prof = default_profile()
    per = dict(prof.per_model)
    per["gemini-3.5-flash-lite"] = per["gemini-3.5-flash-lite"].model_copy(update={"rpm": 1})
    app = create_mock_app(LatencyProfile(per_model=per, source="x"), time_scale=0.0, clock=lambda: 0.0)
    body = {"model": "gemini-3.5-flash-lite", "messages": _msgs()}
    async with _client(app) as c:
        ok = await c.post("/openai/v1/chat/completions", json=body)
        assert "completion_tokens_details" not in ok.json()["usage"]
        r = await c.post("/openai/v1/chat/completions", json=body)
    assert r.status_code == 429
    assert isinstance(r.json(), list) and r.json()[0]["error"]["code"] == 429


async def test_health_and_models() -> None:
    app = create_mock_app(time_scale=0.0)
    async with _client(app) as c:
        assert (await c.get("/health")).json()["status"] == "ok"
        ids = {m["id"] for m in (await c.get("/openai/v1/models")).json()["data"]}
    assert {"openai/gpt-oss-20b", "openai/gpt-oss-120b", "qwen/qwen3.8-27b", "gemini-3.5-flash-lite"} <= ids


async def test_latency_is_simulated_with_time_scale() -> None:
    import time

    prof = _tiny_profile(tpm=100_000)
    per = dict(prof.per_model)
    per["openai/gpt-oss-20b"] = per["openai/gpt-oss-20b"].model_copy(
        update={"ttft_ms": [100.0], "total_ms": [200.0]}
    )
    app = create_mock_app(LatencyProfile(per_model=per, source="x"), time_scale=0.5)
    async with _client(app) as c:
        t0 = time.perf_counter()
        r = await c.post(
            "/openai/v1/chat/completions", json={"model": "openai/gpt-oss-20b", "messages": _msgs()}
        )
        dt = time.perf_counter() - t0
    assert r.status_code == 200
    assert 0.09 <= dt < 1.0


# --------------------------------------------------------------------------- real openai SDK compatibility
def _sdk(app) -> AsyncOpenAI:
    return AsyncOpenAI(
        base_url=BASE,
        api_key="x",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.ASGITransport(app=app)),
    )


async def test_openai_sdk_non_stream() -> None:
    client = _sdk(create_mock_app(time_scale=0.0))
    raw = await client.chat.completions.with_raw_response.create(
        model="openai/gpt-oss-120b", messages=_msgs(), max_tokens=768, reasoning_effort="low"
    )
    assert raw.headers["x-ratelimit-limit-tokens"] == "8000"
    resp = raw.parse()
    assert "[1]" in resp.choices[0].message.content
    assert resp.usage.completion_tokens_details.reasoning_tokens >= 0
    assert resp.usage.total_tokens == resp.usage.prompt_tokens + resp.usage.completion_tokens
    await client.close()


async def test_openai_sdk_stream_with_usage() -> None:
    client = _sdk(create_mock_app(time_scale=0.0))
    stream = await client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=_msgs(),
        stream=True,
        stream_options={"include_usage": True},
    )
    text, usage, finish = "", None, None
    async for ch in stream:
        if ch.choices:
            text += ch.choices[0].delta.content or ""
            finish = ch.choices[0].finish_reason or finish
        if ch.usage is not None:
            usage = ch.usage
    assert "[1]" in text and finish == "stop"
    assert usage is not None and usage.completion_tokens > 0
    await client.close()


async def test_openai_sdk_raises_rate_limit_error() -> None:
    client = _sdk(create_mock_app(_tiny_profile(tpm=600), time_scale=0.0, clock=lambda: 0.0))
    await client.chat.completions.create(model="openai/gpt-oss-20b", messages=_msgs(), max_tokens=300)
    with pytest.raises(RateLimitError) as ei:
        await client.chat.completions.create(model="openai/gpt-oss-20b", messages=_msgs(), max_tokens=300)
    assert ei.value.response.headers["retry-after"]
    await client.close()


# --------------------------------------------------------------------------- helpers
@pytest.mark.parametrize(
    ("s", "want"),
    [
        (0, "0s"),
        (0.457, "457ms"),
        (2.5, "2.5s"),
        (7.66, "7.66s"),
        (86.4, "1m26.4s"),
        (179.56, "2m59.56s"),
        (3600, "1h0m0s"),
    ],
)
def test_go_duration(s: float, want: str) -> None:
    assert go_duration(s) == want


def test_token_bucket_refill() -> None:
    now = [0.0]
    b = TokenBucket(600, 60.0, lambda: now[0])
    b.take(600)
    assert b.wait_for(100) == pytest.approx(10.0)
    now[0] = 30.0
    assert b.remaining() == pytest.approx(300.0)
    assert b.reset_s() == pytest.approx(30.0)


def test_extract_question() -> None:
    assert extract_question(_msgs("What is a Pod?")) == "What is a Pod?"
    assert (
        extract_question([{"role": "user", "content": '<doc n="1">x</doc>\nplain question'}])
        == "plain question"
    )
