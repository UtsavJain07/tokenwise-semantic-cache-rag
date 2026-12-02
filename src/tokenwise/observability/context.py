"""Per-request context carried through async code via contextvars (request id + stage timings)."""

from __future__ import annotations

import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any


@dataclass
class RequestContext:
    request_id: str
    started: float
    stages: dict[str, float] = field(default_factory=dict)  # stage name -> milliseconds (summed)
    extra: dict[str, Any] = field(default_factory=dict)


_current: ContextVar[RequestContext | None] = ContextVar("tw_request_context", default=None)


def new_request_id() -> str:
    return uuid.uuid4().hex[:16]


def current() -> RequestContext | None:
    return _current.get()


@contextmanager
def request_context(request_id: str | None = None) -> Iterator[RequestContext]:
    ctx = RequestContext(request_id=request_id or new_request_id(), started=time.perf_counter())
    token = _current.set(ctx)
    try:
        yield ctx
    finally:
        _current.reset(token)


def add_stage(name: str, ms: float) -> None:
    """Add a timing directly (used for replayed / virtual timings)."""
    ctx = _current.get()
    if ctx is not None:
        ctx.stages[name] = ctx.stages.get(name, 0.0) + ms


@contextmanager
def stage(name: str) -> Iterator[None]:
    t0 = time.perf_counter()
    try:
        yield
    finally:
        add_stage(name, (time.perf_counter() - t0) * 1000.0)
