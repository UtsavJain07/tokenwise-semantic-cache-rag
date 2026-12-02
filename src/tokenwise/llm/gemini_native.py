"""LLMClient for the Gemini NATIVE API (`kind: gemini_native`) — used for Gemma, whose OpenAI-compat endpoint 500s.

POST {base}/models/{id}:generateContent           (non-stream)
POST {base}/models/{id}:streamGenerateContent?alt=sse   (stream; each SSE event is a GenerateContentResponse)
Parts flagged ``"thought": true`` are reasoning and never reach the answer text.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from tokenwise.core.clock import SystemClock
from tokenwise.core.config import ModelCfg, Settings, deep_merge
from tokenwise.core.errors import LLMError, ProviderBadRequest, ProviderUnavailable
from tokenwise.core.models import LLMRequest, LLMResponse, StreamChunk
from tokenwise.core.protocols import Clock
from tokenwise.core.textutil import strip_thinking
from tokenwise.llm._common import (
    ThinkFilter,
    api_key_for_provider,
    gemini_finish,
    merged_messages,
    thinking_text,
)
from tokenwise.llm.headers import classify_error
from tokenwise.llm.usage import usage_from_gemini_native


def _split_parts(payload: dict[str, Any]) -> tuple[str, str, str | None]:
    """→ (answer text, thought text, finish reason) of the first candidate."""
    cands = payload.get("candidates") or []
    if not cands:
        return "", "", None
    cand = cands[0] or {}
    text, thought = [], []
    for p in (cand.get("content") or {}).get("parts") or []:
        t = p.get("text")
        if not isinstance(t, str):
            continue
        (thought if p.get("thought") else text).append(t)
    return "".join(text), "".join(thought), gemini_finish(cand.get("finishReason"))


def _body_of(resp: httpx.Response) -> Any:
    try:
        return resp.json()
    except (json.JSONDecodeError, ValueError):
        return resp.text


class GeminiNativeClient:
    def __init__(
        self,
        settings: Settings,
        provider_name: str,
        clock: Clock | None = None,
        *,
        http_client: httpx.AsyncClient | None = None,
    ):
        self.settings = settings
        self.provider = settings.providers[provider_name]
        if self.provider.kind != "gemini_native":
            raise ValueError(f"provider {provider_name!r} is not gemini_native")
        self.clock: Clock = clock or SystemClock()
        timeouts = [m.timeout_s for m in settings.models.values() if m.provider == provider_name]
        self._http = http_client or httpx.AsyncClient(
            timeout=httpx.Timeout(max(timeouts, default=120.0), connect=self.provider.connect_timeout_s)
        )
        self._key = api_key_for_provider(settings, self.provider) or "missing-api-key"

    def _cfg(self, req: LLMRequest) -> ModelCfg:
        cfg = self.settings.models.get(req.model)
        if cfg is None or cfg.provider != self.provider.name:
            raise ProviderBadRequest(
                f"model {req.model!r} is not served by provider {self.provider.name!r}", model=req.model
            )
        return cfg

    def build_body(self, req: LLMRequest, cfg: ModelCfg) -> dict[str, Any]:
        msgs = merged_messages(req, cfg.supports_system_role)
        system = [m.content for m in msgs if m.role == "system"]
        contents = [
            {"role": "model" if m.role == "assistant" else "user", "parts": [{"text": m.content}]}
            for m in msgs
            if m.role != "system"
        ]
        gen: dict[str, Any] = {"temperature": req.temperature, "maxOutputTokens": req.max_tokens}
        if req.response_format == "json" and cfg.json_mode != "prompt":
            gen["responseMimeType"] = "application/json"
            if cfg.json_mode == "json_schema" and req.json_schema:
                js = req.json_schema
                gen["responseJsonSchema"] = js["schema"] if isinstance(js.get("schema"), dict) else js
        body: dict[str, Any] = {"contents": contents, "generationConfig": gen}
        if system:
            body["systemInstruction"] = {"parts": [{"text": "\n\n".join(system)}]}
        if cfg.extra_body:
            body = deep_merge(body, cfg.extra_body)
        return body

    def _url(self, cfg: ModelCfg, stream: bool) -> str:
        base = self.provider.base_url.rstrip("/")
        if stream:
            return f"{base}/models/{cfg.id}:streamGenerateContent?alt=sse"
        return f"{base}/models/{cfg.id}:generateContent"

    def _timeout(self, cfg: ModelCfg) -> httpx.Timeout:
        return httpx.Timeout(cfg.timeout_s, connect=self.provider.connect_timeout_s)

    def _map(self, e: Exception, model: str) -> LLMError:
        if isinstance(e, LLMError):
            return e
        if isinstance(e, httpx.TimeoutException):
            return ProviderUnavailable(f"{model}: timeout", model=model, status_code=None)
        return ProviderUnavailable(f"{model}: {type(e).__name__}: {e}", model=model, status_code=None)

    def _finish(
        self,
        req: LLMRequest,
        cfg: ModelCfg,
        text: str,
        thought: str,
        finish: str | None,
        meta: dict[str, Any] | None,
        latency_ms: float,
        ttft_ms: float | None,
    ) -> LLMResponse:
        return LLMResponse(
            text=text,
            reasoning_text=thought or None,
            finish_reason=finish or "stop",
            model=req.model,
            provider=self.provider.name,
            reasoning_effort=None,
            usage=usage_from_gemini_native(meta),
            latency_ms=latency_ms,
            ttft_ms=ttft_ms,
            ratelimit=None,
        )

    async def complete(self, req: LLMRequest) -> LLMResponse:
        cfg = self._cfg(req)
        body = self.build_body(req, cfg)
        t0 = self.clock.now()
        try:
            resp = await self._http.post(
                self._url(cfg, stream=False),
                json=body,
                headers={"x-goog-api-key": self._key},
                timeout=self._timeout(cfg),
            )
        except Exception as e:  # noqa: BLE001
            raise self._map(e, req.model) from e
        if resp.status_code >= 400:
            raise classify_error(
                resp.status_code, _body_of(resp), resp.headers, req.model, wall=self.clock.wall()
            )
        payload = _body_of(resp)
        if not isinstance(payload, dict):
            raise ProviderUnavailable(f"{req.model}: non-JSON response", model=req.model, status_code=200)
        text, thought, finish = _split_parts(payload)
        if cfg.strip_thinking:
            thought = thought or (thinking_text(text) or "")
            text = strip_thinking(text)
        return self._finish(
            req,
            cfg,
            text,
            thought,
            finish,
            payload.get("usageMetadata"),
            (self.clock.now() - t0) * 1000.0,
            None,
        )

    async def stream(self, req: LLMRequest) -> AsyncIterator[StreamChunk]:
        cfg = self._cfg(req)
        body = self.build_body(req, cfg)
        t0 = self.clock.now()
        filt = ThinkFilter() if cfg.strip_thinking else None
        parts: list[str] = []
        thoughts: list[str] = []
        finish: str | None = None
        meta: dict[str, Any] | None = None
        ttft_ms: float | None = None
        try:
            async with self._http.stream(
                "POST",
                self._url(cfg, stream=True),
                json=body,
                headers={"x-goog-api-key": self._key},
                timeout=self._timeout(cfg),
            ) as resp:
                if resp.status_code >= 400:
                    await resp.aread()
                    raise classify_error(
                        resp.status_code, _body_of(resp), resp.headers, req.model, wall=self.clock.wall()
                    )
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if not data or data == "[DONE]":
                        continue
                    payload = json.loads(data)
                    if isinstance(payload, dict) and "error" in payload:
                        raise classify_error(
                            int(payload["error"].get("code") or 0) or None,
                            payload,
                            {},
                            req.model,
                            wall=self.clock.wall(),
                        )
                    if payload.get("usageMetadata"):
                        meta = payload["usageMetadata"]  # cumulative → keep last
                    text, thought, fr = _split_parts(payload)
                    if thought:
                        thoughts.append(thought)
                    if fr:
                        finish = fr
                    if text:
                        out = filt.feed(text) if filt else text
                        if out:
                            if ttft_ms is None:
                                ttft_ms = (self.clock.now() - t0) * 1000.0
                            parts.append(out)
                            yield StreamChunk(delta=out)
            if filt:
                tail = filt.flush()
                if tail:
                    parts.append(tail)
                    yield StreamChunk(delta=tail)
        except Exception as e:  # noqa: BLE001
            raise self._map(e, req.model) from e
        thought_text = "".join(thoughts) or ((filt.thinking or "") if filt else "")
        yield StreamChunk(
            final=self._finish(
                req,
                cfg,
                "".join(parts),
                thought_text,
                finish,
                meta,
                (self.clock.now() - t0) * 1000.0,
                ttft_ms,
            )
        )

    async def aclose(self) -> None:
        await self._http.aclose()
