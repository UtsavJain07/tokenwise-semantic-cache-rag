import pytest

from tokenwise.core.clock import FakeClock
from tokenwise.core.errors import ParseError
from tokenwise.core.hashing import sha256_hex, uuid5_chunk
from tokenwise.core.models import ChatMessage, LLMRequest, Usage
from tokenwise.core.textutil import extract_json, normalize_query, strip_thinking
from tokenwise.testing.fakes import make_chunk


def test_normalize_keeps_meaning_words():
    assert normalize_query('  "How do I DELETE a  Pod?"  ') == "how do i delete a pod"
    assert normalize_query("Why isn't my pod running?!") == "why isn't my pod running"
    assert normalize_query("create a pod") != normalize_query("delete a pod")


def test_strip_thinking_and_extract_json():
    raw = '<thought>let me think {"x": 1}</thought>\n```json\n{"score": 4, "reason": "ok"}\n```'
    assert strip_thinking("<think>a</think> answer") == "answer"
    assert extract_json(raw) == {"score": 4, "reason": "ok"}
    assert extract_json('Sure! Here: {"a": {"b": "}"}} done') == {"a": {"b": "}"}}
    with pytest.raises(ParseError):
        extract_json("no json here")


def test_fingerprint_ignores_purpose_only():
    m = (ChatMessage(role="user", content="hi"),)
    a = LLMRequest(model="gpt-oss-20b", messages=m, purpose="answer")
    b = LLMRequest(model="gpt-oss-20b", messages=m, purpose="bench")
    c = LLMRequest(model="gpt-oss-20b", messages=m, reasoning_effort="low")
    assert a.fingerprint() == b.fingerprint() != c.fingerprint()


def test_usage_math():
    u = Usage(prompt_tokens=100, completion_tokens=50, reasoning_tokens=20)
    assert u.output_tokens == 30 and u.total_tokens == 150
    assert (u + u).completion_tokens == 100


def test_ids_deterministic():
    assert uuid5_chunk("a.md", 1) == uuid5_chunk("a.md", 1) != uuid5_chunk("a.md", 2)
    assert sha256_hex("ab", "c") != sha256_hex("a", "bc")
    c = make_chunk(0, "body", title="Pods", heading_path=["Lifecycle", "Phases"])
    assert c.embed_text().startswith("Pods > Lifecycle > Phases\n\n")


async def test_fake_clock():
    c = FakeClock()
    await c.sleep(5)
    assert c.now() == 5 and c.is_virtual
