"""Routing policy: fixed router, quota-aware wrapper, and the RouterFacade the pipeline uses."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from tokenwise.core.config import Settings
from tokenwise.core.errors import ConfigError
from tokenwise.core.models import RouteDecision, RoutingContext
from tokenwise.core.protocols import QuotaView, Router
from tokenwise.router.base import decision_for_tier, retier
from tokenwise.router.cascade import CascadeRouter
from tokenwise.router.heuristic import HeuristicRouter
from tokenwise.router.learned import LearnedRouter

Mode = str  # "fixed" | "heuristic" | "learned" | "cascade"


class FixedRouter:
    """Always the same tier (baselines B1/B2/B3). Never quota-adjusted."""

    def __init__(self, settings: Settings, tier_id: str):
        settings.tier(tier_id)  # validate early (ConfigError)
        self.settings = settings
        self.tier_id = tier_id

    async def route(self, ctx: RoutingContext) -> RouteDecision:
        return decision_for_tier(
            self.settings, self.tier_id, router="fixed", reasons=[f"fixed tier {self.tier_id}"]
        )


class QuotaAwareRouter:
    """Adjusts an inner router's decision using live quota headroom.

    1. If the chosen tier's model is exhausted, or its headroom < min_headroom_ratio, switch to the other
       tier (small ↔ large) when that one is not exhausted and either has ≥ min headroom or the chosen one is
       exhausted outright (any headroom beats a guaranteed 429).
    2. Borderline decisions (|score − threshold| < borderline_margin) that picked the large tier while the large
       model's headroom < 2 × min_headroom_ratio are moved to the small tier (save the scarce model for
       clearly-hard questions).
    3. Cascade: if the escalation target's model is exhausted, drop `escalate_to`; if the small model is
       constrained, go straight to the large tier (no escalation).
    """

    def __init__(self, inner: Router, quota: QuotaView, settings: Settings):
        self.inner = inner
        self.quota = quota
        self.settings = settings

    def _headroom(self, tier_id: str) -> tuple[str, bool, float]:
        model = self.settings.tier(tier_id).model
        exhausted = bool(self.quota.is_exhausted(model))
        return model, exhausted, 0.0 if exhausted else float(self.quota.headroom_ratio(model))

    def _other(self, tier_id: str) -> str | None:
        rc = self.settings.router
        if tier_id == rc.small_tier:
            return rc.large_tier
        if tier_id == rc.large_tier:
            return rc.small_tier
        return None

    async def route(self, ctx: RoutingContext) -> RouteDecision:
        d = await self.inner.route(ctx)
        rc = self.settings.router
        min_h = rc.min_headroom_ratio

        # cascade: escalation target unusable → keep small answer, no escalation
        if d.escalate_to is not None:
            esc_model, esc_exh, _ = self._headroom(d.escalate_to)
            if esc_exh:
                d = d.model_copy(
                    update={
                        "escalate_to": None,
                        "quota_adjusted": True,
                        "reasons": [*d.reasons, f"quota: {esc_model} exhausted → escalation disabled"],
                    }
                )

        # rule 1: chosen tier constrained → switch
        model, exhausted, head = self._headroom(d.tier)
        other = self._other(d.tier)
        if (exhausted or head < min_h) and other is not None:
            o_model, o_exh, o_head = self._headroom(other)
            if o_model != model and not o_exh and (exhausted or o_head >= min_h):
                why = "exhausted" if exhausted else f"headroom {head:.2f} < {min_h:.2f}"
                switched = retier(self.settings, d, other)
                update: dict[str, object] = {
                    "quota_adjusted": True,
                    "reasons": [
                        *d.reasons,
                        f"quota: {model} {why} → {other} ({o_model}, headroom {o_head:.2f})",
                    ],
                }
                if d.escalate_to is not None:
                    update["escalate_to"] = None  # we are now on (or past) the escalation target
                return switched.model_copy(update=update)

        # rule 2: borderline + large model getting scarce → prefer small
        threshold = getattr(self.inner, "threshold", None)
        if (
            d.tier == rc.large_tier
            and d.score is not None
            and threshold is not None
            and abs(d.score - float(threshold)) < rc.borderline_margin
        ):
            l_model, _, l_head = self._headroom(rc.large_tier)
            s_model, s_exh, s_head = self._headroom(rc.small_tier)
            if l_head < 2 * min_h and not s_exh and s_model != l_model:
                return retier(self.settings, d, rc.small_tier).model_copy(
                    update={
                        "quota_adjusted": True,
                        "reasons": [
                            *d.reasons,
                            f"quota: borderline score {d.score:.2f}≈{float(threshold):.2f} and {l_model} headroom "
                            f"{l_head:.2f} < {2 * min_h:.2f} → {rc.small_tier}",
                        ],
                    }
                )
        return d


class RouterFacade:
    """Implements core Router. Per request: force_tier > options.router > settings.router.mode."""

    def __init__(
        self,
        settings: Settings,
        quota: QuotaView | None,
        count_tokens: Callable[[str], int],
        learned_path: Path | str | None = None,
    ):
        self.settings = settings
        self.quota = quota
        self.count_tokens = count_tokens
        self.learned_path = Path(learned_path or settings.router.learned_model_path)
        self._routers: dict[str, Router] = {}

    def _wrap(self, r: Router) -> Router:
        if self.settings.router.quota_aware and self.quota is not None:
            return QuotaAwareRouter(r, self.quota, self.settings)
        return r

    def _get(self, mode: Mode) -> tuple[Router, list[str]]:
        """Sub-router for `mode` (cached) plus extra reasons (e.g. learned → heuristic fallback)."""
        extra: list[str] = []
        if mode == "learned" and "learned" not in self._routers:
            if self.learned_path.exists():
                try:
                    self._routers["learned"] = self._wrap(
                        LearnedRouter(self.settings, self.learned_path, self.count_tokens)
                    )
                except ConfigError as e:
                    extra.append(f"learned router unavailable ({e}); fell back to heuristic")
                    mode = "heuristic"
            else:
                extra.append(
                    f"learned router artifact missing at {self.learned_path}; fell back to heuristic"
                )
                mode = "heuristic"
        if mode not in self._routers:
            rc = self.settings.router
            if mode == "fixed":
                self._routers[mode] = FixedRouter(self.settings, rc.fixed_tier)
            elif mode == "heuristic":
                self._routers[mode] = self._wrap(HeuristicRouter(self.settings, self.count_tokens))
            elif mode == "cascade":
                self._routers[mode] = self._wrap(CascadeRouter(self.settings, self.count_tokens))
            else:
                raise ConfigError(f"unknown router mode {mode!r}")
        return self._routers[mode], extra

    async def route(self, ctx: RoutingContext) -> RouteDecision:
        forced = ctx.options.force_tier
        if forced:
            return decision_for_tier(
                self.settings, forced, router="forced", reasons=[f"tier {forced} forced by request"]
            )
        mode = ctx.options.router or self.settings.router.mode
        router, extra = self._get(mode)
        d = await router.route(ctx)
        if extra:
            d = d.model_copy(update={"reasons": [*extra, *d.reasons]})
        return d


def build_router(
    settings: Settings, quota: QuotaView | None, count_tokens: Callable[[str], int]
) -> RouterFacade:
    return RouterFacade(settings, quota, count_tokens)
