from __future__ import annotations

import io
import json
import logging
from collections.abc import Callable, Iterator

import pytest

from tokenwise.observability.context import request_context
from tokenwise.observability.logging import configure_logging


@pytest.fixture
def capture() -> Iterator[tuple[io.StringIO, Callable[[bool], None]]]:
    root = logging.getLogger()
    saved_handlers, saved_level = list(root.handlers), root.level
    buf = io.StringIO()

    def install(json_mode: bool) -> None:
        h = configure_logging(json=json_mode, level="DEBUG")
        h.setStream(buf)  # type: ignore[attr-defined]

    yield buf, install
    for h in list(root.handlers):
        if h not in saved_handlers:
            root.removeHandler(h)
    root.setLevel(saved_level)


def test_json_lines_with_request_id_and_extras(capture) -> None:  # noqa: ANN001
    buf, install = capture
    install(True)
    lg = logging.getLogger("tokenwise.test")
    with request_context("rid-42"):
        lg.info("served %s", "query", extra={"path": "cache_exact", "latency_ms": 12.5})
    lg.warning("outside")
    lines = [json.loads(x) for x in buf.getvalue().strip().splitlines()]
    assert lines[0]["msg"] == "served query"
    assert lines[0]["level"] == "INFO" and lines[0]["logger"] == "tokenwise.test"
    assert lines[0]["request_id"] == "rid-42"
    assert lines[0]["path"] == "cache_exact" and lines[0]["latency_ms"] == 12.5
    assert "ts" in lines[0]
    assert lines[1]["request_id"] is None


def test_json_exception(capture) -> None:  # noqa: ANN001
    buf, install = capture
    install(True)
    try:
        raise ValueError("bad")
    except ValueError:
        logging.getLogger("x").exception("failed")
    rec = json.loads(buf.getvalue().strip())
    assert "ValueError: bad" in rec["exc"]


def test_plain_format_and_idempotent(capture) -> None:  # noqa: ANN001
    buf, install = capture
    install(True)
    install(False)  # replaces, does not stack
    ours = [h for h in logging.getLogger().handlers if getattr(h, "_tokenwise_handler", False)]
    assert len(ours) == 1
    with request_context("rid-7"):
        logging.getLogger("tokenwise.plain").info("hello", extra={"k": 1})
    out = buf.getvalue()
    assert "hello" in out and "[rid-7]" in out and "k=1" in out and not out.lstrip().startswith("{")
