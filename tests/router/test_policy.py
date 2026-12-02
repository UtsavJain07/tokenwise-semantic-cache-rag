from __future__ import annotations

from pathlib import Path

import pytest

from eval.train_router import train
from tests.router.helpers import (
    EASY_Q,
    HARD_Q,
    confident,
    ctx,
    diffuse,
    synthetic_training_frame,
    word_tokens,
)
from tokenwise.core.config import Settings
from tokenwise.core.errors import ConfigError
from tokenwise.core.models import RouteDecision, RoutingContext
from tokenwise.core.protocols import Router
from tokenwise.router.base import decision_for_tier
from tokenwise.router.cascade import CascadeRouter
from tokenwise.router.heuristic import HeuristicRouter
from tokenwise.router.policy import FixedRouter, QuotaAwareRouter, RouterFacade, build_router
from tokenwise.testing.fakes import StaticQuotaView

SMALL, LARGE = "gpt-oss-20b", "gpt-oss-120b"


class ScriptedRouter:
    """Returns a preset decision; exposes threshold like the scored routers."""

    score_means_small = False

    def __init__(
        self,
        settings: Settings,
        tier: str,
        score: float | None,
        threshold: float = 0.5,
        escalate_to: str | None = None,
    ):
        self.settings, self.tier, self._score, self.threshold, self.escalate_to = (
            settings,
            tier,
            score,
            threshold,
            escalate_to,
        )

    async def route(self, ctx: RoutingContext) -> RouteDecision:
        return decision_for_tier(
            self.settings,
            self.tier,
            router="heuristic",
            score=self._score,
            reasons=["scripted"],
            escalate_to=self.escalate_to,
        )


async def test_fixed_router(settings: Settings) -> None:
    d = await FixedRouter(settings, "t1").route(ctx(HARD_Q))
    assert (d.tier, d.model, d.reasoning_effort, d.router) == ("t1", LARGE, "low", "fixed")
    with pytest.raises(ConfigError):
        FixedRouter(settings, "t9")


async def test_quota_no_change_with_plenty(settings: Settings) -> None:
    q = QuotaAwareRouter(HeuristicRouter(settings, word_tokens), StaticQuotaView(), settings)
    d = await q.route(ctx(HARD_Q, diffuse()))
    assert d.tier == "t2" and not d.quota_adjusted


async def test_exhausted_large_goes_small(settings: Settings) -> None:
    q = QuotaAwareRouter(HeuristicRouter(settings, word_tokens), StaticQuotaView(exhausted={LARGE}), settings)
    d = await q.route(ctx(HARD_Q, diffuse()))
    assert d.tier == "t0" and d.model == SMALL and d.reasoning_effort == "low"
    assert d.quota_adjusted and "exhausted" in d.reasons[-1]
    assert d.router == "heuristic" and d.score is not None and d.score > 0.9  # original score kept


async def test_exhausted_small_goes_large(settings: Settings) -> None:
    q = QuotaAwareRouter(HeuristicRouter(settings, word_tokens), StaticQuotaView(exhausted={SMALL}), settings)
    d = await q.route(ctx(EASY_Q, confident()))
    assert d.tier == "t2" and d.quota_adjusted


async def test_both_exhausted_keeps_choice(settings: Settings) -> None:
    q = QuotaAwareRouter(
        HeuristicRouter(settings, word_tokens), StaticQuotaView(exhausted={SMALL, LARGE}), settings
    )
    d = await q.route(ctx(HARD_Q, diffuse()))
    assert d.tier == "t2" and not d.quota_adjusted  # pipeline failover chain handles it


async def test_low_headroom_switch_requires_other_headroom(settings: Settings) -> None:
    inner = HeuristicRouter(settings, word_tokens)
    low = await QuotaAwareRouter(inner, StaticQuotaView(headroom={LARGE: 0.1}), settings).route(
        ctx(HARD_Q, diffuse())
    )
    assert low.tier == "t0" and low.quota_adjusted and "headroom" in low.reasons[-1]
    both_low = StaticQuotaView(headroom={LARGE: 0.1, SMALL: 0.05})
    d = await QuotaAwareRouter(inner, both_low, settings).route(ctx(HARD_Q, diffuse()))
    assert d.tier == "t2" and not d.quota_adjusted


async def test_borderline_low_headroom_prefers_small(settings: Settings) -> None:
    quota = StaticQuotaView(headroom={LARGE: 0.3})  # ≥ min (0.2) but < 2×min (0.4)
    border = await QuotaAwareRouter(ScriptedRouter(settings, "t2", 0.55), quota, settings).route(ctx(HARD_Q))
    assert border.tier == "t0" and border.quota_adjusted and "borderline" in border.reasons[-1]
    clear = await QuotaAwareRouter(ScriptedRouter(settings, "t2", 0.95), quota, settings).route(ctx(HARD_Q))
    assert clear.tier == "t2" and not clear.quota_adjusted
    plenty = await QuotaAwareRouter(ScriptedRouter(settings, "t2", 0.55), StaticQuotaView(), settings).route(
        ctx(HARD_Q)
    )
    assert plenty.tier == "t2" and not plenty.quota_adjusted
    small_side = await QuotaAwareRouter(ScriptedRouter(settings, "t0", 0.45), quota, settings).route(
        ctx(HARD_Q)
    )
    assert small_side.tier == "t0" and not small_side.quota_adjusted


async def test_cascade_quota(settings: Settings) -> None:
    esc_gone = await QuotaAwareRouter(
        CascadeRouter(settings), StaticQuotaView(exhausted={LARGE}), settings
    ).route(ctx(EASY_Q))
    assert esc_gone.tier == "t0" and esc_gone.escalate_to is None and esc_gone.quota_adjusted
    small_gone = await QuotaAwareRouter(
        CascadeRouter(settings), StaticQuotaView(exhausted={SMALL}), settings
    ).route(ctx(EASY_Q))
    assert small_gone.tier == "t2" and small_gone.escalate_to is None and small_gone.router == "cascade"


async def test_facade_default_mode_and_protocol(settings: Settings) -> None:
    f = build_router(settings, StaticQuotaView(), word_tokens)
    assert isinstance(f, Router)
    assert (await f.route(ctx(EASY_Q, confident()))).router == "heuristic"
    assert (await f.route(ctx(HARD_Q, diffuse()))).tier == "t2"


async def test_facade_force_tier(settings: Settings) -> None:
    f = build_router(settings, StaticQuotaView(exhausted={LARGE}), word_tokens)
    d = await f.route(ctx(EASY_Q, confident(), force_tier="t1"))
    assert (d.router, d.tier, d.model, d.reasoning_effort) == ("forced", "t1", LARGE, "low")
    assert not d.quota_adjusted  # forced is never quota-adjusted
    with pytest.raises(ConfigError):
        await f.route(ctx(EASY_Q, force_tier="nope"))


async def test_facade_per_request_override(settings: Settings) -> None:
    f = build_router(settings, StaticQuotaView(exhausted={LARGE}), word_tokens)
    fixed = await f.route(ctx(EASY_Q, router="fixed"))
    assert fixed.router == "fixed" and fixed.tier == settings.router.fixed_tier and not fixed.quota_adjusted
    casc = await f.route(ctx(EASY_Q, router="cascade"))
    assert casc.router == "cascade" and casc.escalate_to is None  # large exhausted → wrapped
    heur = await f.route(ctx(HARD_Q, diffuse(), router="heuristic"))
    assert heur.tier == "t0" and heur.quota_adjusted


async def test_facade_settings_mode(settings: Settings) -> None:
    s = settings.model_copy(update={"router": settings.router.model_copy(update={"mode": "cascade"})})
    assert (await build_router(s, None, word_tokens).route(ctx(EASY_Q))).router == "cascade"


async def test_facade_quota_aware_off(settings: Settings) -> None:
    s = settings.model_copy(update={"router": settings.router.model_copy(update={"quota_aware": False})})
    d = await build_router(s, StaticQuotaView(exhausted={LARGE}), word_tokens).route(ctx(HARD_Q, diffuse()))
    assert d.tier == "t2" and not d.quota_adjusted


async def test_facade_learned_falls_back_to_heuristic(settings: Settings, tmp_path: Path) -> None:
    f = RouterFacade(settings, StaticQuotaView(), word_tokens, learned_path=tmp_path / "missing.joblib")
    d = await f.route(ctx(HARD_Q, diffuse(), router="learned"))
    assert d.router == "heuristic" and d.tier == "t2"
    assert "missing" in d.reasons[0] and "heuristic" in d.reasons[0]
    corrupt = tmp_path / "corrupt.joblib"
    corrupt.write_bytes(b"xx")
    d2 = await RouterFacade(settings, None, word_tokens, learned_path=corrupt).route(
        ctx(EASY_Q, router="learned")
    )
    assert d2.router == "heuristic" and "unavailable" in d2.reasons[0]


async def test_facade_learned_with_artifact(settings: Settings, tmp_path: Path) -> None:
    path = tmp_path / "router.joblib"
    train(synthetic_training_frame(100), out_path=path)
    f = RouterFacade(settings, StaticQuotaView(exhausted={LARGE}), word_tokens, learned_path=path)
    easy = await f.route(ctx(EASY_Q, confident(), router="learned"))
    assert easy.router == "learned" and easy.tier == "t0" and not easy.quota_adjusted
    hard = await f.route(ctx(HARD_Q, diffuse(), router="learned"))
    assert hard.router == "learned" and hard.tier == "t0" and hard.quota_adjusted  # large exhausted


async def test_facade_learned_borderline_uses_learned_threshold(settings: Settings, tmp_path: Path) -> None:
    """For the learned router the score is P(small_ok); borderline logic must use its threshold."""
    path = tmp_path / "router.joblib"
    train(synthetic_training_frame(100), out_path=path)
    f = RouterFacade(settings, StaticQuotaView(headroom={LARGE: 0.3}), word_tokens, learned_path=path)
    hard = await f.route(ctx(HARD_Q, diffuse(), router="learned"))
    assert hard.tier == "t2" and not hard.quota_adjusted  # clearly hard (p ≪ threshold), not borderline
