"""Mock OpenAI-compatible LLM server that mimics Groq's free tier (latency, usage, rate-limit headers, 429s).

Run:  uv run python -m loadtest.mock_llm --port 9100 [--profile results/latency_profile.json] [--time-scale 1.0]

The `loadtest` config profile points the groq + gemini providers at http://127.0.0.1:9100/openai/v1, so the
real gateway (limiter, retries, failover, cache, router) runs unchanged while no real API is touched.

Rate limiting follows Groq's model: continuously-refilling token buckets for TPM (reserving
`prompt + max_tokens` up front, unused reservation refunded when the response completes), RPM and RPD.
Every response carries `x-ratelimit-{limit,remaining,reset}-{requests,tokens}` headers where *requests* is the
per-day bucket and *tokens* the per-minute bucket; resets are Go durations ("7.66s", "1m26.4s", "457ms").
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import re
import time
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from loadtest.profile import MODEL_IDS, LatencyProfile, ModelProfile, default_profile

GEMINI_PREFIX = "gemini"


# --------------------------------------------------------------------------- helpers
def go_duration(seconds: float) -> str:
    """Format seconds like Go's time.Duration as Groq does: '457ms', '7.66s', '1m26.4s', '2h3m4s'."""
    if seconds <= 0:
        return "0s"
    if seconds < 1:
        ms = round(seconds * 1000, 2)
        return f"{ms:g}ms"
    total = round(seconds, 2)
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    s = round(s, 2)
    out = ""
    if h >= 1:
        out += f"{int(h)}h"
    if h >= 1 or m >= 1:
        out += f"{int(m)}m"
    out += f"{s:g}s"
    return out


class TokenBucket:
    """Continuously refilling bucket: `capacity` units per `period_s`."""

    def __init__(self, capacity: float, period_s: float, clock: Callable[[], float]) -> None:
        self.capacity = float(capacity)
        self.rate = float(capacity) / period_s
        self.clock = clock
        self.level = float(capacity)
        self.t = clock()

    def _refill(self) -> None:
        now = self.clock()
        if now > self.t:
            self.level = min(self.capacity, self.level + (now - self.t) * self.rate)
        self.t = now

    def remaining(self) -> float:
        self._refill()
        return self.level

    def wait_for(self, n: float) -> float:
        """Seconds until `n` units are available (0 if available now)."""
        self._refill()
        if self.level >= n:
            return 0.0
        return (n - self.level) / self.rate

    def take(self, n: float) -> None:
        self._refill()
        self.level -= n

    def give_back(self, n: float) -> None:
        self._refill()
        self.level = min(self.capacity, self.level + max(0.0, n))

    def reset_s(self) -> float:
        """Seconds until the bucket is full again."""
        self._refill()
        return max(0.0, (self.capacity - self.level) / self.rate)


@dataclass
class ModelState:
    model_id: str
    profile: ModelProfile
    tokens: TokenBucket
    minute_requests: TokenBucket
    day_requests: TokenBucket
    stats: dict[str, int] = field(
        default_factory=lambda: {
            "requests": 0,
            "ok": 0,
            "rate_limited": 0,
            "quota_exhausted": 0,
            "too_large": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
        }
    )

    @classmethod
    def new(cls, model_id: str, prof: ModelProfile, clock: Callable[[], float]) -> ModelState:
        return cls(
            model_id=model_id,
            profile=prof,
            tokens=TokenBucket(prof.tpm, 60.0, clock),
            minute_requests=TokenBucket(prof.rpm, 60.0, clock),
            day_requests=TokenBucket(prof.rpd, 86400.0, clock),
        )

    def headers(self) -> dict[str, str]:
        p = self.profile
        return {
            "x-ratelimit-limit-requests": str(p.rpd),
            "x-ratelimit-limit-tokens": str(p.tpm),
            "x-ratelimit-remaining-requests": str(max(0, int(self.day_requests.remaining()))),
            "x-ratelimit-remaining-tokens": str(max(0, int(self.tokens.remaining()))),
            "x-ratelimit-reset-requests": go_duration(self.day_requests.reset_s()),
            "x-ratelimit-reset-tokens": go_duration(self.tokens.reset_s()),
        }


def _message_text(messages: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, str):
            parts.append(c)
        elif isinstance(c, list):
            parts.extend(str(p.get("text", "")) for p in c if isinstance(p, dict))
    return "\n".join(parts)


def _last_user_text(messages: list[dict[str, Any]]) -> str:
    for m in reversed(messages):
        if m.get("role") == "user":
            return _message_text([m])
    return _message_text(messages[-1:]) if messages else ""


_DOC_RE = re.compile(r"<doc\b[^>]*>.*?</doc>", re.S)


def extract_question(messages: list[dict[str, Any]]) -> str:
    text = _last_user_text(messages)
    m = list(re.finditer(r"question\s*:\s*", text, re.I))
    text = text[m[-1].end() :] if m else _DOC_RE.sub(" ", text)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[0] if m and lines else (lines[-1] if lines else "")


def grounded_answer(question: str, n_words: int = 8) -> str:
    words = re.sub(r"[\"<>`]", "", question).split()[:n_words]
    topic = " ".join(words).rstrip("?.!,;:") or "this topic"
    return (
        f'Regarding "{topic}": the Kubernetes documentation describes the relevant resources, the required '
        f"configuration and the kubectl commands to apply and verify it [1]. Follow the documented steps in order "
        f"and check the resulting status before relying on it [1]."
    )


def _error(
    status: int, message: str, type_: str, code: str, headers: dict[str, str] | None = None
) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"error": {"message": message, "type": type_, "code": code}},
        headers=headers,
    )


def _gemini_error(status: int, message: str, headers: dict[str, str] | None = None) -> JSONResponse:
    # Gemini's OpenAI-compat endpoint returns a *list* of error objects.
    body = [{"error": {"code": status, "message": message, "status": "RESOURCE_EXHAUSTED"}}]
    return JSONResponse(status_code=status, content=body, headers=headers)


# --------------------------------------------------------------------------- app factory
def create_mock_app(
    profile: LatencyProfile | None = None,
    seed: int = 0,
    time_scale: float = 1.0,
    *,
    clock: Callable[[], float] = time.monotonic,
    refund_unused: bool = True,
) -> FastAPI:
    profile = profile or default_profile(seed)
    rng = random.Random(seed)
    defaults = default_profile(seed)
    app = FastAPI(title="TokenWise mock LLM (Groq-like)")

    def _new_states() -> dict[str, ModelState]:
        return {
            mid: ModelState.new(mid, profile.get(mid) or defaults.per_model[mid], clock) for mid in MODEL_IDS
        }

    states = _new_states()
    app.state.states = states
    app.state.profile = profile

    async def _sleep(ms: float) -> None:
        if time_scale > 0 and ms > 0:
            await asyncio.sleep(ms * time_scale / 1000.0)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "models": list(MODEL_IDS),
            "profile": profile.source,
            "time_scale": time_scale,
        }

    @app.get("/stats")
    async def stats() -> dict[str, Any]:
        return {
            mid: {
                **st.stats,
                "remaining_tokens": int(st.tokens.remaining()),
                "remaining_requests_day": int(st.day_requests.remaining()),
            }
            for mid, st in states.items()
        }

    @app.post("/admin/reset")
    async def reset() -> dict[str, str]:
        states.clear()
        states.update(_new_states())
        return {"status": "reset"}

    @app.get("/openai/v1/models")
    async def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [{"id": m, "object": "model", "created": 0, "owned_by": "mock"} for m in MODEL_IDS],
        }

    @app.post("/openai/v1/chat/completions")
    async def chat_completions(request: Request) -> Any:
        try:
            body = await request.json()
        except ValueError:
            return _error(400, "invalid JSON body", "invalid_request_error", "invalid_json")
        model = body.get("model")
        st = states.get(model) if isinstance(model, str) else None
        if st is None:
            return _error(
                404,
                f"The model `{model}` does not exist or you do not have access to it.",
                "invalid_request_error",
                "model_not_found",
            )
        is_gemini = model.startswith(GEMINI_PREFIX)
        messages = body.get("messages") or []
        prompt_tokens = len(_message_text(messages)) // 4 + 71
        max_tokens = int(body.get("max_completion_tokens") or body.get("max_tokens") or 1024)
        reserve = prompt_tokens + max_tokens
        p = st.profile
        st.stats["requests"] += 1

        # ---- limits (checked before anything is consumed, like Groq)
        if reserve > p.tpm:
            st.stats["too_large"] += 1
            return _error(
                413,
                f"Request too large for model `{model}` in organization `org_mock` service tier `on_demand` on "
                f"tokens per minute (TPM): Limit {p.tpm}, Requested {reserve}, please reduce your message size "
                f"and try again.",
                "tokens",
                "rate_limit_exceeded",
                headers=st.headers(),
            )
        checks = [
            (st.day_requests, 1, "requests per day (RPD)", p.rpd, "requests"),
            (st.minute_requests, 1, "requests per minute (RPM)", p.rpm, "requests"),
            (st.tokens, reserve, "tokens per minute (TPM)", p.tpm, "tokens"),
        ]
        for bucket, need, label, limit, type_ in checks:
            wait = bucket.wait_for(need)
            if wait > 0:
                daily = "per day" in label
                st.stats["quota_exhausted" if daily else "rate_limited"] += 1
                used = int(limit - max(0.0, bucket.remaining()))
                msg = (
                    f"Rate limit reached for model `{model}` in organization `org_mock` service tier `on_demand` "
                    f"on {label}: Limit {limit}, Used {used}, Requested {int(need)}. "
                    f"Please try again in {go_duration(wait)}. Need more tokens? Upgrade to Dev Tier today."
                )
                headers = {**st.headers(), "retry-after": str(max(1, math.ceil(wait)))}
                if is_gemini:
                    return _gemini_error(429, msg, headers=headers)
                return _error(429, msg, type_, "rate_limit_exceeded", headers=headers)
        st.day_requests.take(1)
        st.minute_requests.take(1)
        st.tokens.take(reserve)

        # ---- sample timings + usage
        i = rng.randrange(len(p.total_ms))
        total_ms = float(p.total_ms[i])
        ttft_ms = min(float(p.ttft_ms[i % len(p.ttft_ms)]), total_ms)
        j = rng.randrange(len(p.completion_tokens))
        sampled_completion = int(p.completion_tokens[j])
        reasoning = int(p.reasoning_tokens[j % len(p.reasoning_tokens)]) if p.reasoning_tokens else 0

        question = extract_question(messages)
        answer = grounded_answer(question)
        rf = body.get("response_format") or {}
        if isinstance(rf, dict) and rf.get("type") in ("json_object", "json_schema"):
            answer = json.dumps(
                {"answer": answer, "citations": [1], "answerable_from_context": True, "confidence": 0.85}
            )
        answer_tokens = max(1, len(answer) // 4)
        finish_reason = "stop"
        completion = max(sampled_completion, reasoning + answer_tokens)
        if completion > max_tokens:
            completion = max_tokens
            if reasoning + answer_tokens > max_tokens:
                finish_reason = "length"
                reasoning = min(reasoning, max_tokens // 2)
                keep = max(0, max_tokens - reasoning) * 4
                answer = answer[:keep]
        reasoning = min(reasoning, completion)

        req_id = f"req_{uuid.UUID(int=rng.getrandbits(128)).hex[:26]}"
        cmpl_id = f"chatcmpl-{uuid.UUID(int=rng.getrandbits(128))}"
        created = int(time.time())
        usage: dict[str, Any] = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion,
            "total_tokens": prompt_tokens + completion,
        }
        if not is_gemini:
            usage["completion_tokens_details"] = {"reasoning_tokens": reasoning}
            usage.update(
                {
                    "queue_time": 0.01,
                    "prompt_time": round(ttft_ms / 4000, 4),
                    "completion_time": round(max(0.0, total_ms - ttft_ms) / 1000, 4),
                    "total_time": round(total_ms / 1000, 4),
                }
            )
        is_reasoner = model.startswith("openai/gpt-oss")

        def _finish() -> None:
            st.stats["ok"] += 1
            st.stats["prompt_tokens"] += prompt_tokens
            st.stats["completion_tokens"] += completion
            if refund_unused:
                st.tokens.give_back(reserve - (prompt_tokens + completion))

        if not body.get("stream"):
            await _sleep(total_ms)
            _finish()
            message: dict[str, Any] = {"role": "assistant", "content": answer}
            if is_reasoner and reasoning > 0:
                message["reasoning"] = "The context covers this; answer concisely and cite [1]."
            payload: dict[str, Any] = {
                "id": cmpl_id,
                "object": "chat.completion",
                "created": created,
                "model": model,
                "choices": [
                    {"index": 0, "message": message, "logprobs": None, "finish_reason": finish_reason}
                ],
                "usage": usage,
                "system_fingerprint": "fp_mock",
            }
            if not is_gemini:
                payload["x_groq"] = {"id": req_id}
            return JSONResponse(payload, headers={**st.headers(), "x-request-id": req_id})

        include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
        headers = {**st.headers(), "x-request-id": req_id, "cache-control": "no-cache"}

        def _chunk(delta: dict[str, Any], finish: str | None = None, **extra: Any) -> str:
            obj: dict[str, Any] = {
                "id": cmpl_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "system_fingerprint": "fp_mock",
                "choices": [{"index": 0, "delta": delta, "logprobs": None, "finish_reason": finish}],
                **extra,
            }
            return f"data: {json.dumps(obj)}\n\n"

        async def gen() -> AsyncIterator[str]:
            done = False
            try:
                await _sleep(ttft_ms)
                yield _chunk({"role": "assistant", "content": ""})
                pieces = re.findall(r"\S+\s*", answer) or [answer]
                per_piece = max(0.0, total_ms - ttft_ms) / len(pieces)
                for k, piece in enumerate(pieces):
                    yield _chunk({"content": piece})
                    if k < len(pieces) - 1:
                        await _sleep(per_piece)
                extra: dict[str, Any] = {}
                if not is_gemini:
                    extra["x_groq"] = {"id": req_id, "usage": usage}
                elif include_usage:
                    extra["usage"] = usage
                yield _chunk({}, finish_reason, **extra)
                if include_usage:
                    obj = {
                        "id": cmpl_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "system_fingerprint": "fp_mock",
                        "choices": [],
                        "usage": usage,
                    }
                    if not is_gemini:
                        obj["x_groq"] = {"id": req_id, "usage": usage}
                    yield f"data: {json.dumps(obj)}\n\n"
                yield "data: [DONE]\n\n"
                done = True
            finally:
                if done:
                    _finish()
                elif refund_unused:  # client went away: refund what was not generated
                    st.tokens.give_back(max_tokens)

        return StreamingResponse(gen(), media_type="text/event-stream", headers=headers)

    return app


def main(argv: list[str] | None = None) -> None:
    import uvicorn

    ap = argparse.ArgumentParser(description="Groq-like mock LLM server for load tests")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9100)
    ap.add_argument("--profile", type=Path, default=None, help="latency profile JSON (default: synthetic)")
    ap.add_argument("--time-scale", type=float, default=1.0, help="multiply all sleeps (0 = no latency)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    prof = LatencyProfile.load(a.profile) if a.profile else default_profile(a.seed)
    print(
        f"mock LLM on http://{a.host}:{a.port}/openai/v1  profile: {prof.source}  time_scale={a.time_scale}"
    )
    uvicorn.run(
        create_mock_app(prof, seed=a.seed, time_scale=a.time_scale),
        host=a.host,
        port=a.port,
        log_level="warning",
    )


if __name__ == "__main__":
    main()
