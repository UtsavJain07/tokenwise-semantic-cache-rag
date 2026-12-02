from __future__ import annotations

import math

import pytest

from tests.conftest import ROOT
from tests.llm.helpers import GEMMA_RESPONSE
from tokenwise.core.config import Settings, load_settings
from tokenwise.core.models import ChatMessage, LLMRequest
from tokenwise.llm._common import ThinkFilter, merged_messages
from tokenwise.llm.tokens import TokenEstimator, count_tokens
from tokenwise.llm.usage import merge_stream_usage, usage_from_gemini_native, usage_from_openai


def _req(model: str = "gpt-oss-20b", **kw) -> LLMRequest:
    msgs = kw.pop(
        "messages",
        (
            ChatMessage(role="system", content="You are a precise assistant."),
            ChatMessage(role="user", content="What is 17*23? Answer with just the number."),
        ),
    )
    return LLMRequest(model=model, messages=msgs, **kw)


# --------------------------------------------------------------------------- usage
def test_usage_details_field(settings: Settings) -> None:
    u = usage_from_openai(
        {
            "prompt_tokens": 84,
            "completion_tokens": 20,
            "total_tokens": 104,
            "completion_tokens_details": {"reasoning_tokens": 10},
        },
        settings.model("gpt-oss-20b"),
        "ignored",
    )
    assert (u.prompt_tokens, u.completion_tokens, u.reasoning_tokens, u.output_tokens) == (84, 20, 10, 10)
    assert not u.estimated


def test_usage_total_gap_means_uncounted_reasoning(settings: Settings) -> None:
    u = usage_from_openai(
        {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 40}, settings.model("gpt-oss-20b"), None
    )
    assert u.reasoning_tokens == 25 and u.completion_tokens == 30 and not u.estimated


def test_usage_tiktoken_fallback_for_reasoning_text(settings: Settings) -> None:
    text = "Compute 17 times 23 which is 391."
    u = usage_from_openai(
        {"prompt_tokens": 10, "completion_tokens": 30, "total_tokens": 40},
        settings.model("gpt-oss-20b"),
        text,
    )
    assert u.reasoning_tokens == count_tokens(text) and u.estimated


def test_usage_zero_reasoning(settings: Settings) -> None:
    # Gemini compat: no details, no gap, not a reasoning-effort model → exact 0
    u = usage_from_openai(
        {"prompt_tokens": 46, "completion_tokens": 33, "total_tokens": 79},
        settings.model("gemini-3.5-flash-lite"),
        None,
    )
    assert u.reasoning_tokens == 0 and not u.estimated
    # reasoning model that reported nothing → flagged estimated
    u = usage_from_openai(
        {"prompt_tokens": 46, "completion_tokens": 33, "total_tokens": 79},
        settings.model("gpt-oss-20b"),
        None,
    )
    assert u.reasoning_tokens == 0 and u.estimated


def test_usage_missing_is_estimated(settings: Settings) -> None:
    assert usage_from_openai(None, settings.model("gpt-oss-20b"), None).estimated


def test_merge_stream_usage_keeps_reasoning_from_earlier_chunk() -> None:
    first = {
        "prompt_tokens": 79,
        "completion_tokens": 22,
        "completion_tokens_details": {"reasoning_tokens": 7},
    }
    merged = merge_stream_usage(first, {"prompt_tokens": 79, "completion_tokens": 22, "total_tokens": 101})
    assert merged["completion_tokens_details"]["reasoning_tokens"] == 7
    assert merged["total_tokens"] == 101


def test_usage_from_gemini_native() -> None:
    u = usage_from_gemini_native(GEMMA_RESPONSE["usageMetadata"])
    assert u.prompt_tokens == 47 and u.completion_tokens == 41 + 175 and u.reasoning_tokens == 175
    assert u.output_tokens == 41 and not u.estimated
    assert usage_from_gemini_native(None).estimated


# --------------------------------------------------------------------------- estimator
def test_count_tokens_matches_spike() -> None:
    assert count_tokens("What is 17*23? Answer with just the number.") == 13
    assert count_tokens("") == 0
    assert count_tokens("<|endoftext|>") > 0  # special tokens never raise


def test_estimate_prompt_formula(settings: Settings) -> None:
    est = TokenEstimator(settings)
    req = _req()
    content = sum(count_tokens(m.content) for m in req.messages)
    raw = content + 71 + 3 * 1  # gpt-oss overheads from config
    assert est.estimate_prompt_raw(req) == raw
    assert est.estimate_prompt(req) == math.ceil(raw * settings.limiter.safety_factor)


def test_estimate_prompt_ratio_and_system_merge(settings: Settings) -> None:
    est = TokenEstimator(settings)
    req = _req("gemma-4-31b-it")
    content = sum(count_tokens(m.content) for m in req.messages)
    # gemma has no system role → 1 effective message; ratio 1.05
    assert est.estimate_prompt_raw(req) == math.ceil((content + 3) * 1.05)


def test_estimate_includes_json_schema(settings: Settings) -> None:
    est = TokenEstimator(settings)
    schema = {"type": "object", "properties": {"score": {"type": "integer"}}, "required": ["score"]}
    plain = est.estimate_prompt_raw(_req())
    with_schema = est.estimate_prompt_raw(_req(response_format="json", json_schema=schema))
    assert with_schema > plain


def test_reserve_output_max_tokens_and_p90() -> None:
    s = load_settings(
        "test",
        config_dir=ROOT / "config",
        overrides={"limiter": {"output_reservation": "p90", "p90_completion_tokens": {"t0": 300, "t2": 900}}},
    )
    est = TokenEstimator(s)
    t0_req = _req("gpt-oss-20b", reasoning_effort="low", max_tokens=768)
    assert est.reserve_output(t0_req) == 300  # tier inferred from (model, effort, max_tokens)
    assert est.reserve_output(t0_req, "t2") == 768  # p90 never exceeds max_tokens
    assert est.reserve_output(_req(max_tokens=50)) == 50  # unknown tier → max_tokens
    assert est.estimate_request(t0_req) == est.estimate_prompt(t0_req) + 300


def test_reserve_output_default_is_max_tokens(settings: Settings) -> None:
    assert TokenEstimator(settings).reserve_output(_req(max_tokens=768, reasoning_effort="low")) == 768


# --------------------------------------------------------------------------- helpers
def test_merged_messages() -> None:
    req = _req()
    assert merged_messages(req, True) == list(req.messages)
    merged = merged_messages(req, False)
    assert len(merged) == 1 and merged[0].role == "user"
    assert merged[0].content.startswith("You are a precise assistant.\n\nWhat is 17*23?")
    only_sys = _req(messages=(ChatMessage(role="system", content="S"),))
    assert merged_messages(only_sys, False) == [ChatMessage(role="user", content="S")]


@pytest.mark.parametrize(
    "chunks",
    [
        ["<think>plan</think>\n\nHello", " world"],
        ["<thi", "nk>pl", "an</th", "ink>", "\n\nHel", "lo world"],
        ["<", "t", "h", "o", "u", "g", "h", "t", ">", "plan", "<", "/thought>Hello world"],
    ],
)
def test_think_filter_streaming(chunks: list[str]) -> None:
    f = ThinkFilter()
    out = "".join(f.feed(c) for c in chunks) + f.flush()
    assert out == "Hello world"
    assert f.thinking == "plan"


def test_think_filter_passthrough_and_lt() -> None:
    f = ThinkFilter()
    out = "".join(f.feed(c) for c in ["a < b", " and <b>bold</b>", " <"]) + f.flush()
    assert out == "a < b and <b>bold</b> <"
    assert f.thinking is None
