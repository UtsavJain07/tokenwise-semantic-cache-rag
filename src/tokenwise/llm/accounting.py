"""Estimated USD cost (paid-plan list prices; labelled estimates) and the counterfactual "always t2" cost."""

from __future__ import annotations

from tokenwise.core.config import Settings
from tokenwise.core.errors import ConfigError
from tokenwise.core.models import Usage


class Accountant:
    def __init__(self, settings: Settings):
        self.settings = settings

    def cost(self, model: str, usage: Usage) -> float | None:
        """USD for `usage` on `model`; None when the price is unknown. Completion includes reasoning tokens."""
        p = self.settings.price(model)
        if p.input_per_mtok is None or p.output_per_mtok is None:
            return None
        cached = min(max(0, usage.cached_prompt_tokens), usage.prompt_tokens)
        cached_price = p.cached_input_per_mtok if p.cached_input_per_mtok is not None else p.input_per_mtok
        uncached = usage.prompt_tokens - cached
        return (
            uncached * p.input_per_mtok + cached * cached_price + usage.completion_tokens * p.output_per_mtok
        ) / 1_000_000

    def counterfactual(self, prompt_tokens: int) -> float | None:
        """What the request would have cost on the counterfactual tier's model (default t2) with a fixed
        completion length (accounting.counterfactual_completion_tokens)."""
        acc = self.settings.accounting
        try:
            tier = self.settings.tier(acc.counterfactual_tier)
        except ConfigError:
            return None
        return self.cost(
            tier.model,
            Usage(
                prompt_tokens=max(0, prompt_tokens), completion_tokens=acc.counterfactual_completion_tokens
            ),
        )
