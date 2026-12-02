"""Learned router: a small sklearn classifier predicting P(small_ok) from routing features
(+ optionally a PCA projection of the query embedding). Trained offline by eval/train_router.py.

Artifact (joblib dict):
    {feature_names, scaler, model, threshold, use_embedding, pca, trained_at, train_fingerprint, metrics, kind}
Design matrix layout (train and predict MUST agree): [features in feature_names order] ++ [pca(query_vec)],
then `scaler.transform`, then `model.predict_proba(...)[:, class 1]` where class 1 == small_ok.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from threadpoolctl import threadpool_limits  # sklearn dependency

from tokenwise.core.config import Settings
from tokenwise.core.errors import ConfigError
from tokenwise.core.models import RouteDecision, RoutingContext
from tokenwise.router.base import decision_for_tier
from tokenwise.router.features import extract_features

ARTIFACT_KEYS: tuple[str, ...] = (
    "feature_names",
    "scaler",
    "model",
    "threshold",
    "use_embedding",
    "pca",
    "trained_at",
    "train_fingerprint",
    "metrics",
)


def save_artifact(
    path: Path | str,
    *,
    feature_names: Sequence[str],
    scaler: Any,
    model: Any,
    threshold: float = 0.5,
    use_embedding: bool = False,
    pca: Any | None = None,
    train_fingerprint: str = "",
    metrics: dict[str, Any] | None = None,
    kind: str = "lr",
    trained_at: str | None = None,
) -> Path:
    """Write the router artifact with joblib (creates parent dirs). Returns the path."""
    if use_embedding and pca is None:
        raise ConfigError("use_embedding=True requires a fitted PCA")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "feature_names": list(feature_names),
        "scaler": scaler,
        "model": model,
        "threshold": float(threshold),
        "use_embedding": bool(use_embedding),
        "pca": pca,
        "trained_at": trained_at or datetime.now(UTC).isoformat(),
        "train_fingerprint": train_fingerprint,
        "metrics": dict(metrics or {}),
        "kind": kind,
    }
    joblib.dump(artifact, p)
    return p


def load_artifact(path: Path | str) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise ConfigError(
            f"learned router artifact not found at {p} (train it with `python -m eval.train_router`)"
        )
    try:
        art = joblib.load(p)
    except Exception as e:  # corrupt / incompatible pickle
        raise ConfigError(f"cannot load learned router artifact {p}: {e}") from e
    if not isinstance(art, dict) or (missing := [k for k in ARTIFACT_KEYS if k not in art]):
        raise ConfigError(
            f"learned router artifact {p} is malformed (missing {missing if isinstance(art, dict) else 'all'})"
        )
    return art


def design_row(
    artifact: dict[str, Any], features: dict[str, float], query_vec: np.ndarray | None
) -> tuple[np.ndarray, bool]:
    """Unscaled design row (1, d) and whether the embedding part had to be zero-filled."""
    x = np.array([[float(features.get(n, 0.0)) for n in artifact["feature_names"]]], dtype=np.float64)
    if not artifact["use_embedding"]:
        return x, False
    pca = artifact["pca"]
    n_in = int(pca.n_features_in_)
    v = None if query_vec is None else np.asarray(query_vec, dtype=np.float64).reshape(-1)
    if v is None or v.shape[0] != n_in:
        return np.hstack([x, np.zeros((1, int(pca.n_components_)))]), True
    return np.hstack([x, pca.transform(v[None, :])]), False


class LearnedRouter:
    """P(small_ok) ≥ threshold → small tier, else large tier.

    Threshold precedence: explicit `threshold` argument > settings.router.learned_threshold (the operator knob;
    the artifact's own threshold is kept as metadata and reported in reasons only when they differ)."""

    score_means_small = True

    def __init__(
        self,
        settings: Settings,
        artifact_path: Path | str,
        count_tokens: Callable[[str], int],
        threshold: float | None = None,
    ):
        self.settings = settings
        self.count_tokens = count_tokens
        self.artifact_path = Path(artifact_path)
        self.artifact = load_artifact(self.artifact_path)
        self.threshold = float(threshold if threshold is not None else settings.router.learned_threshold)
        model = self.artifact["model"]
        classes = list(getattr(model, "classes_", [0, 1]))
        if 1 not in classes:
            raise ConfigError(f"learned router model has no positive class (classes={classes})")
        self._pos = classes.index(1)

    @property
    def feature_names(self) -> list[str]:
        return list(self.artifact["feature_names"])

    def _proba(self, xs: np.ndarray) -> float:
        model = self.artifact["model"]
        if hasattr(model, "coef_"):  # linear: no thread pool involved
            return float(model.predict_proba(xs)[0, self._pos])
        with threadpool_limits(limits=1):  # one row: OpenMP fan-out only adds latency
            return float(model.predict_proba(xs)[0, self._pos])

    def predict_proba(self, features: dict[str, float], query_vec: np.ndarray | None = None) -> float:
        x, _ = design_row(self.artifact, features, query_vec)
        return self._proba(self.artifact["scaler"].transform(x))

    def _contributions(self, xs: np.ndarray) -> dict[str, float]:
        coef = getattr(self.artifact["model"], "coef_", None)
        if coef is None:
            return {}
        names = self.feature_names
        c = np.asarray(coef).reshape(-1)
        return {n: float(c[i] * xs[0, i]) for i, n in enumerate(names)}

    async def route(self, ctx: RoutingContext) -> RouteDecision:
        feats = extract_features(ctx.query, ctx.retrieved, self.count_tokens)
        x, zero_filled = design_row(self.artifact, feats, ctx.query_vec)
        xs = self.artifact["scaler"].transform(x)
        p = self._proba(xs)
        rc = self.settings.router
        small = p >= self.threshold
        tier_id = rc.small_tier if small else rc.large_tier
        reasons = [f"P(small_ok) {p:.2f} {'≥' if small else '<'} {self.threshold:.2f} → {tier_id}"]
        contrib = self._contributions(xs)
        for name, c in sorted(contrib.items(), key=lambda kv: -abs(kv[1]))[:3]:
            if abs(c) > 1e-9:
                reasons.append(
                    f"{name}={feats.get(name, 0.0):g} {'favours small' if c > 0 else 'favours large'} ({c:+.2f})"
                )
        if zero_filled:
            reasons.append("query embedding unavailable or wrong dim → embedding features zero-filled")
        return decision_for_tier(
            self.settings, tier_id, router="learned", score=p, reasons=reasons, features=feats
        )
