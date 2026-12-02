from __future__ import annotations

import pytest

from tests.conftest import ROOT
from tokenwise.core.clock import FakeClock
from tokenwise.core.config import Settings, load_settings
from tokenwise.core.models import Usage
from tokenwise.llm.accounting import Accountant
from tokenwise.llm.factory import build_llm_stack
from tokenwise.llm.provider_client import ProviderRouterClient
from tokenwise.llm.ratelimit import MemoryDailyCounter, RedisDailyCounter
from tokenwise.llm.resilient import ResilientLLMClient
from tokenwise.testing.fakes import NullMetrics


def test_cost(settings: Settings) -> None:
    acc = Accountant(settings)
    u = Usage(prompt_tokens=1_000_000, completion_tokens=2_000_000, reasoning_tokens=500_000)
    assert acc.cost("gpt-oss-120b", u) == pytest.approx(0.15 + 2 * 0.75)
    assert acc.cost("gpt-oss-20b", Usage(prompt_tokens=1500, completion_tokens=200)) == pytest.approx(
        (1500 * 0.10 + 200 * 0.50) / 1e6
    )
    assert acc.cost("qwen3.8-27b", u) is None  # unknown price
    assert acc.cost("not-a-model", u) is None


def test_cost_cached_prompt_pricing() -> None:
    s = load_settings(
        "test",
        config_dir=ROOT / "config",
        overrides={"pricing": {"gpt-oss-20b": {"cached_input_per_mtok": 0.05}}},
    )
    acc = Accountant(s)
    u = Usage(prompt_tokens=1_000_000, completion_tokens=0, cached_prompt_tokens=400_000)
    assert acc.cost("gpt-oss-20b", u) == pytest.approx(0.6 * 0.10 + 0.4 * 0.05)


def test_counterfactual(settings: Settings) -> None:
    acc = Accountant(settings)
    # t2 = gpt-oss-120b: 0.15 in / 0.75 out per Mtok; completion fixed at 600
    assert acc.counterfactual(1500) == pytest.approx((1500 * 0.15 + 600 * 0.75) / 1e6)
    s = load_settings(
        "test", config_dir=ROOT / "config", overrides={"accounting": {"counterfactual_tier": "nope"}}
    )
    assert Accountant(s).counterfactual(100) is None


async def test_build_llm_stack(settings: Settings) -> None:
    client, reg, est = build_llm_stack(settings, FakeClock(), NullMetrics())
    try:
        assert isinstance(client, ResilientLLMClient) and isinstance(client.inner, ProviderRouterClient)
        assert client.limiter is reg and client.estimator is est
        assert isinstance(reg.daily, MemoryDailyCounter)
    finally:
        await client.aclose()
    client2, reg2, _ = build_llm_stack(settings, FakeClock(), None, redis=object())
    assert isinstance(reg2.daily, RedisDailyCounter)
    await client2.aclose()
