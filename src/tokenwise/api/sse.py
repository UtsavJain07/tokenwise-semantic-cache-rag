"""Server-sent events framing: exactly `event: <name>\ndata: <json>\n\n` (CONTRACTS §9)."""

from __future__ import annotations

import json
from typing import Any

from tokenwise.core.models import StreamEvent

SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"}


def encode_event(e: StreamEvent) -> bytes:
    # json.dumps escapes newlines inside strings, so `data:` is always a single line.
    data = json.dumps(e.data, separators=(",", ":"), ensure_ascii=False, default=str)
    return f"event: {e.event}\ndata: {data}\n\n".encode()


def error_event(
    type_: str, message: str, request_id: str | None, retry_after_s: float | None = None
) -> bytes:
    payload: dict[str, Any] = {
        "type": type_,
        "message": message,
        "request_id": request_id,
        "retry_after_s": retry_after_s,
    }
    return encode_event(StreamEvent(event="error", data=payload))
