"""Hand-weighted difficulty router: logistic(bias + Σ wᵢ·signalᵢ) ≥ threshold → large tier.

Raw features (router/features.py) are first mapped to bounded *signals* so each hand-set weight has an
intuitive scale ("one extra entity adds 0.5 logits"). The signal table is the only place to tune.
"""

from __future__ import annotations

import math
from collections.abc import Callable

from tokenwise.core.config import Settings
from tokenwise.core.models import RouteDecision, RoutingContext
from tokenwise.router.base import decision_for_tier
from tokenwise.router.features import extract_features

# Positive weight → harder (pushes toward the large tier). Units: logits per unit of signal.
DEFAULT_WEIGHTS: dict[str, float] = {
    "bias": -1.0,
    "troubleshoot": 1.6,  # error / stuck / pending / crash ... → diagnosis needs reasoning
    "compare": 1.2,  # vs / difference / better → must synthesise two topics
    "why": 0.9,  # causal explanation rather than lookup
    "extra_entities": 0.5,  # per distinct K8s kind beyond the first (cap 3)
    "length": 0.05,  # per query token beyond 15 (cap 30)
    "extra_clauses": 0.4,  # per extra clause (and / , / ;) (cap 3)
    "extra_questions": 0.5,  # per extra '?' (cap 2)
    "code": 0.5,  # yaml / kubectl / backticks
    "howto": 0.3,  # procedural, usually one doc page
    "what_is": -1.2,  # definitional lookup → small model is fine
    "retrieval_confidence": -3.0,  # (top1 − 0.7): a strong single match is an easy lookup
    "retrieval_gap": -4.0,  # top1 − top2: one clearly-best chunk → easier
    "doc_spread": 0.25,  # per distinct source doc beyond the first in top-k (cap 3)
}

_HARDER_WORDS: dict[str, str] = {
    "troubleshoot": "troubleshooting question (error/stuck/failing)",
    "compare": "comparison between concepts",
    "why": "asks for a causal explanation ('why')",
    "extra_entities": "mentions several Kubernetes kinds",
    "length": "long query",
    "extra_clauses": "multi-part question",
    "extra_questions": "several questions in one",
    "code": "contains code/YAML/kubectl",
    "howto": "procedural how-to",
    "doc_spread": "evidence spread across several docs",
    "retrieval_confidence": "weak retrieval match",
    "retrieval_gap": "no clearly-best retrieved chunk",
    "what_is": "definitional question",
}
_EASIER_WORDS: dict[str, str] = {
    "what_is": "simple definitional question",
    "retrieval_confidence": "strong retrieval match",
    "retrieval_gap": "one clearly-best retrieved chunk",
}


def _clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def signals(features: dict[str, float]) -> dict[str, float]:
    """Map raw features to bounded signals (keys match DEFAULT_WEIGHTS, minus 'bias')."""
    f = features.get
    has_retrieval = f("n_distinct_docs", 0.0) > 0
    return {
        "troubleshoot": f("cue_troubleshoot", 0.0),
        "compare": f("cue_compare", 0.0),
        "why": f("cue_why", 0.0),
        "extra_entities": _clip(f("multi_entity", 0.0) - 1, 0, 3),
        "length": _clip(f("q_tokens", 0.0) - 15, 0, 30),
        "extra_clauses": _clip(f("n_clauses", 1.0) - 1, 0, 3),
        "extra_questions": _clip(f("n_qmarks", 0.0) - 1, 0, 2),
        "code": f("has_code", 0.0),
        "howto": f("cue_howto", 0.0),
        "what_is": f("cue_what_is", 0.0),
        "retrieval_confidence": _clip(f("top1", 0.0) - 0.7, -0.3, 0.3) if has_retrieval else 0.0,
        "retrieval_gap": _clip(f("gap12", 0.0), 0, 0.2),
        "doc_spread": _clip(f("n_distinct_docs", 0.0) - 1, 0, 3),
    }


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


class HeuristicRouter:
    """Difficulty score in [0, 1]; score ≥ threshold → large tier, else small tier."""

    score_means_small = False

    def __init__(
        self,
        settings: Settings,
        count_tokens: Callable[[str], int],
        weights: dict[str, float] | None = None,
        threshold: float = 0.5,
    ):
        self.settings = settings
        self.count_tokens = count_tokens
        self.weights = {**DEFAULT_WEIGHTS, **(weights or {})}
        self.threshold = threshold

    def score(self, features: dict[str, float]) -> tuple[float, dict[str, float]]:
        """(difficulty in [0,1], per-signal logit contributions)."""
        contrib = {k: self.weights.get(k, 0.0) * v for k, v in signals(features).items()}
        z = self.weights.get("bias", 0.0) + sum(contrib.values())
        return _sigmoid(z), contrib

    @staticmethod
    def explain(contrib: dict[str, float], n: int = 3) -> list[str]:
        top = sorted((kv for kv in contrib.items() if abs(kv[1]) > 1e-9), key=lambda kv: -abs(kv[1]))[:n]
        out: list[str] = []
        for name, c in top:
            if c > 0:
                out.append(f"harder: {_HARDER_WORDS.get(name, name)} ({c:+.2f})")
            else:
                out.append(f"easier: {_EASIER_WORDS.get(name, _HARDER_WORDS.get(name, name))} ({c:+.2f})")
        return out

    async def route(self, ctx: RoutingContext) -> RouteDecision:
        feats = extract_features(ctx.query, ctx.retrieved, self.count_tokens)
        return self.decide(feats)

    def decide(self, feats: dict[str, float]) -> RouteDecision:
        score, contrib = self.score(feats)
        rc = self.settings.router
        large = score >= self.threshold
        tier_id = rc.large_tier if large else rc.small_tier
        reasons = self.explain(contrib) or ["no difficulty cues"]
        reasons.insert(0, f"difficulty {score:.2f} {'≥' if large else '<'} {self.threshold:.2f} → {tier_id}")
        return decision_for_tier(
            self.settings, tier_id, router="heuristic", score=score, reasons=reasons, features=feats
        )
