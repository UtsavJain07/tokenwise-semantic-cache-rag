"""Payload builders + captured provider samples (shapes observed in the live spike, 2026-10-23)."""

from __future__ import annotations

import json
from typing import Any

import httpx

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GEMINI_COMPAT_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
GEMMA_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemma-4-31b-it:generateContent"
GEMMA_STREAM_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/gemma-4-31b-it:streamGenerateContent"
)

# Captured from a real gpt-oss-20b response (t1.log)
GROQ_HEADERS = {
    "x-groq-region": "bom",
    "x-ratelimit-limit-requests": "1000",
    "x-ratelimit-limit-tokens": "8000",
    "x-ratelimit-remaining-requests": "999",
    "x-ratelimit-remaining-tokens": "7660",
    "x-ratelimit-reset-requests": "1m26.4s",
    "x-ratelimit-reset-tokens": "2.55s",
    "x-request-id": "req_01m5mc8verecytjb8vmf99gvny",
}

GROQ_429_TPM = {
    "error": {
        "message": "Rate limit reached for model `openai/gpt-oss-20b` in organization `org_x` service tier "
        "`on_demand` on tokens per minute (TPM): Limit 8000, Used 7406, Requested 1638. Please try again in "
        "7.83s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing",
        "type": "tokens",
        "code": "rate_limit_exceeded",
    }
}
GROQ_429_TPD = {
    "error": {
        "message": "Rate limit reached for model `openai/gpt-oss-20b` in organization `org_x` service tier "
        "`on_demand` on tokens per day (TPD): Limit 200000, Used 199500, Requested 1638. Please try again in "
        "9m48.2s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing",
        "type": "tokens",
        "code": "rate_limit_exceeded",
    }
}
GROQ_429_RPD = {
    "error": {
        "message": "Rate limit reached for model `openai/gpt-oss-120b` in organization `org_x` service tier "
        "`on_demand` on requests per day (RPD): Limit 1000, Used 1000, Requested 1. Please try again in 1m26.4s.",
        "type": "requests",
        "code": "rate_limit_exceeded",
    }
}
GROQ_413 = {
    "error": {
        "message": "Request too large for model `openai/gpt-oss-20b` in organization `org_x` service tier "
        "`on_demand` on tokens per minute (TPM): Limit 8000, Requested 9201, please reduce your message size "
        "and try again.",
        "type": "tokens",
        "code": "rate_limit_exceeded",
    }
}
GROQ_404 = {
    "error": {
        "message": "The model `no-such-model-xyz` does not exist or you do not have access to it.",
        "type": "invalid_request_error",
        "code": "model_not_found",
    }
}
GEMINI_404_LIST = [
    {
        "error": {
            "code": 404,
            "message": "models/no-such-model-xyz is not found for API version v1main, or is not supported for "
            "generateContent.",
            "status": "NOT_FOUND",
        }
    }
]


def gemini_429(per: str = "Day", retry: str = "36s") -> dict[str, Any]:
    return {
        "error": {
            "code": 429,
            "message": "You exceeded your current quota, please check your plan and billing details.",
            "status": "RESOURCE_EXHAUSTED",
            "details": [
                {
                    "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                    "violations": [
                        {
                            "quotaMetric": "generativelanguage.googleapis.com/generate_content_free_tier_requests",
                            "quotaId": f"GenerateRequestsPer{per}PerProjectPerModel-FreeTier",
                        }
                    ],
                },
                {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": retry},
            ],
        }
    }


def chat_completion(
    content: str = "391",
    *,
    reasoning: str | None = "Compute 17*23 = 391.",
    finish: str = "stop",
    usage: dict[str, Any] | None = None,
    model: str = "openai/gpt-oss-20b",
) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning is not None:
        msg["reasoning"] = reasoning
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1792759066,
        "model": model,
        "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
        "usage": usage
        if usage is not None
        else {
            "completion_tokens": 20,
            "prompt_tokens": 84,
            "total_tokens": 104,
            "completion_tokens_details": {"reasoning_tokens": 10},
            "queue_time": 0.31,
            "prompt_time": 0.004,
            "completion_time": 0.02,
            "total_time": 0.026,
        },
        "x_groq": {"id": "req_1"},
    }


def _chunk(delta: dict[str, Any] | None, finish: str | None = None, **extra: Any) -> dict[str, Any]:
    c: dict[str, Any] = {
        "id": "chatcmpl-s",
        "object": "chat.completion.chunk",
        "created": 1792759084,
        "model": "openai/gpt-oss-20b",
        "choices": [] if delta is None else [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    c.update(extra)
    return c


def sse(events: list[dict[str, Any]], done: bool = True) -> str:
    body = "".join(f"data: {json.dumps(e)}\n\n" for e in events)
    return body + ("data: [DONE]\n\n" if done else "")


def groq_stream_events(contents: list[str] | None = None) -> list[dict[str, Any]]:
    """Mirrors t2.log: role chunk, reasoning deltas, content deltas, finish chunk with usage + x_groq.usage,
    then a final choices=[] chunk whose usage LACKS completion_tokens_details."""
    contents = contents if contents is not None else ["ConfigMap", ", Service", ", Deployment"]
    usage = {
        "completion_tokens": 22,
        "prompt_tokens": 79,
        "total_tokens": 101,
        "completion_tokens_details": {"reasoning_tokens": 7},
        "queue_time": 0.39,
    }
    ev = [
        _chunk({"role": "assistant", "content": ""}, x_groq={"id": "req_s"}),
        _chunk({"reasoning": "Need to give", "channel": "analysis"}),
        _chunk({"reasoning": " three names.", "channel": "analysis"}),
    ]
    ev += [_chunk({"content": c}) for c in contents]
    ev.append(_chunk({}, "stop", usage=usage, x_groq={"id": "req_s", "usage": usage}))
    ev.append(_chunk(None, usage={"completion_tokens": 22, "prompt_tokens": 79, "total_tokens": 101}))
    return ev


def stream_response(events: list[dict[str, Any]], headers: dict[str, str] | None = None) -> httpx.Response:
    return httpx.Response(
        200, headers={"content-type": "text/event-stream", **(headers or {})}, text=sse(events)
    )


GEMMA_RESPONSE = {
    "candidates": [
        {
            "content": {
                "parts": [
                    {"text": "*   Passage: ... Score: 5 (Highly relevant).", "thought": True},
                    {"text": '```json\n{\n  "score": 5,\n  "reason": "Pods run containers."\n}\n```'},
                ],
                "role": "model",
            },
            "finishReason": "STOP",
            "index": 0,
        }
    ],
    "usageMetadata": {
        "promptTokenCount": 47,
        "candidatesTokenCount": 41,
        "totalTokenCount": 263,
        "thoughtsTokenCount": 175,
        "serviceTier": "standard",
    },
    "modelVersion": "gemma-4-31b-it",
}


def gemma_stream_events() -> list[dict[str, Any]]:
    return [
        {
            "candidates": [
                {"content": {"parts": [{"text": "thinking...", "thought": True}], "role": "model"}}
            ],
            "usageMetadata": {"promptTokenCount": 47, "thoughtsTokenCount": 100, "totalTokenCount": 147},
        },
        {
            "candidates": [{"content": {"parts": [{"text": "Pods "}], "role": "model"}}],
            "usageMetadata": {
                "promptTokenCount": 47,
                "candidatesTokenCount": 2,
                "thoughtsTokenCount": 175,
                "totalTokenCount": 224,
            },
        },
        {
            "candidates": [
                {"content": {"parts": [{"text": "run containers."}], "role": "model"}, "finishReason": "STOP"}
            ],
            "usageMetadata": {
                "promptTokenCount": 47,
                "candidatesTokenCount": 5,
                "thoughtsTokenCount": 175,
                "totalTokenCount": 227,
            },
        },
    ]


def request_json(call: Any) -> dict[str, Any]:
    return json.loads(call.request.content)
