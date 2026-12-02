"""Shared helpers for all routers."""

from __future__ import annotations

from typing import Literal, Protocol, runtime_checkable

from tokenwise.core.config import Settings
from tokenwise.core.models import RouteDecision, RoutingContext

RouterName = Literal["fixed", "heuristic", "learned", "cascade", "forced"]


@runtime_checkable
class ScoredRouter(Protocol):
    """A router whose decision is `score` compared against `threshold` (used by QuotaAwareRouter to detect
    borderline decisions). `score_means_small` tells which side of the threshold picks the small tier."""

    threshold: float
    score_means_small: bool

    async def route(self, ctx: RoutingContext) -> RouteDecision: ...


def decision_for_tier(
    settings: Settings,
    tier_id: str,
    *,
    router: RouterName,
    score: float | None = None,
    reasons: list[str] | None = None,
    features: dict[str, float] | None = None,
    escalate_to: str | None = None,
    quota_adjusted: bool = False,
) -> RouteDecision:
    """Build a RouteDecision with model / reasoning_effort filled from the tier config (ConfigError if unknown)."""
    tier = settings.tier(tier_id)
    return RouteDecision(
        tier=tier.id,
        model=tier.model,
        reasoning_effort=tier.reasoning_effort,
        router=router,
        score=score,
        reasons=list(reasons or []),
        quota_adjusted=quota_adjusted,
        features=dict(features or {}),
        escalate_to=escalate_to,
    )


def retier(settings: Settings, decision: RouteDecision, tier_id: str) -> RouteDecision:
    """Copy of `decision` moved to another tier (model / effort refreshed)."""
    tier = settings.tier(tier_id)
    return decision.model_copy(
        update={"tier": tier.id, "model": tier.model, "reasoning_effort": tier.reasoning_effort}
    )
