from __future__ import annotations

import json

import pytest

from tests.router.helpers import EASY_Q, confident, ctx, word_tokens
from tokenwise.core.config import Settings
from tokenwise.core.models import CascadeAssessment, LLMResponse
from tokenwise.core.protocols import Escalator, Router
from tokenwise.router.cascade import (
    CASCADE_JSON_SCHEMA,
    REFUSAL_SENTINEL,
    CascadeEscalator,
    CascadeRouter,
    build_cascade_messages,
    is_refusal,
)


def _resp(text: str) -> LLMResponse:
    return LLMResponse(text=text, model="gpt-oss-20b", provider="fake")


def _good(**over: object) -> str:
    obj = {
        "answer": "A Pod is the smallest deployable unit [1].",
        "citations": [1],
        "answerable_from_context": True,
        "confidence": 0.9,
    }
    obj.update(over)
    return json.dumps(obj)


def test_messages_format(settings: Settings) -> None:
    chunks = confident()
    msgs = build_cascade_messages(EASY_Q, chunks, settings.prompt_version)
    assert [m.role for m in msgs] == ["system", "user"]
    assert "JSON" in msgs[0].content and REFUSAL_SENTINEL in msgs[0].content
    c = chunks[0].chunk
    assert f'<doc n="1" title="{c.title}" url="{c.url}">\n{c.text}\n</doc>' in msgs[1].content
    assert '<doc n="4"' in msgs[1].content and EASY_Q in msgs[1].content
    # unknown prompt version → latest prompt, still valid
    assert build_cascade_messages(EASY_Q, chunks, "v999")[0].content == msgs[0].content


def test_build_request(settings: Settings) -> None:
    esc = CascadeEscalator(settings)
    assert isinstance(esc, Escalator)
    tier = settings.tier("t0")
    req = esc.build_request(EASY_Q, confident(), tier)
    assert req.purpose == "cascade" and req.response_format == "json"
    assert req.json_schema == CASCADE_JSON_SCHEMA
    assert req.model == "gpt-oss-20b" and req.reasoning_effort == "low" and req.max_tokens == tier.max_tokens
    assert set(CASCADE_JSON_SCHEMA["required"]) == {
        "answer",
        "citations",
        "answerable_from_context",
        "confidence",
    }
    assert req.fingerprint() == esc.build_request(EASY_Q, confident(), tier).fingerprint()


def test_assess_valid_json(settings: Settings) -> None:
    a = CascadeEscalator(settings).assess(_resp(_good()))
    assert a.parse_ok and a.answerable_from_context and a.confidence == pytest.approx(0.9)
    assert a.citations == [1] and a.answer.startswith("A Pod")


def test_assess_fenced_and_thinking(settings: Settings) -> None:
    esc = CascadeEscalator(settings)
    a = esc.assess(_resp(f"<think>hmm</think>Here you go:\n```json\n{_good(confidence=0.8)}\n```"))
    assert a.parse_ok and a.confidence == pytest.approx(0.8)


def test_assess_coercions(settings: Settings) -> None:
    esc = CascadeEscalator(settings)
    a = esc.assess(
        _resp(_good(confidence="85", answerable_from_context="true", citations=["1", "[2]", 2, -3]))
    )
    assert a.parse_ok and a.confidence == pytest.approx(0.85) and a.answerable_from_context is True
    assert a.citations == [1, 2]
    assert esc.assess(_resp(_good(confidence=7.5))).confidence == pytest.approx(0.075)
    assert esc.assess(_resp(_good(confidence=-1))).confidence == 0.0


@pytest.mark.parametrize(
    "text",
    [
        "",
        "not json at all",
        "{broken",
        '{"answer": "x"}',
        _good(confidence="high"),
        '["a list"]',
        _good(answer=None),
    ],
)
def test_assess_garbage(settings: Settings, text: str) -> None:
    a = CascadeEscalator(settings).assess(_resp(text))
    assert a.parse_ok is False and a.answerable_from_context is False and a.confidence == 0.0
    assert CascadeEscalator(settings).should_escalate(a)


def test_refusal_detection(settings: Settings) -> None:
    esc = CascadeEscalator(settings)
    a = esc.assess(_resp(_good(answer=REFUSAL_SENTINEL, answerable_from_context=True, confidence=0.99)))
    assert a.parse_ok and esc.should_escalate(a)
    assert esc.escalation_reason(a) == "small model refused"
    assert is_refusal("I don’t know based on the provided documentation")
    assert is_refusal("I don't know.")
    assert not is_refusal("Pods are scheduled by the kube-scheduler [1].")


def test_should_escalate_thresholds(settings: Settings) -> None:
    esc = CascadeEscalator(settings)
    th = settings.router.cascade_confidence_threshold
    ok = CascadeAssessment(answer="Fine [1].", citations=[1], answerable_from_context=True, confidence=th)
    assert not esc.should_escalate(ok)  # exactly at threshold → keep
    assert esc.should_escalate(ok.model_copy(update={"confidence": th - 0.01}))
    assert esc.should_escalate(ok.model_copy(update={"answerable_from_context": False}))
    assert esc.should_escalate(ok.model_copy(update={"parse_ok": False}))
    assert esc.should_escalate(ok.model_copy(update={"answer": "  "}))
    strict = CascadeEscalator(settings, confidence_threshold=0.95)
    assert strict.should_escalate(ok.model_copy(update={"confidence": 0.9}))


async def test_cascade_router(settings: Settings) -> None:
    r = CascadeRouter(settings, word_tokens)
    assert isinstance(r, Router)
    d = await r.route(ctx(EASY_Q, confident()))
    assert d.router == "cascade" and d.tier == "t0" and d.model == "gpt-oss-20b"
    assert d.escalate_to == "t2" and d.reasons and d.features
    d2 = await CascadeRouter(settings).route(ctx(EASY_Q))
    assert d2.features == {}
