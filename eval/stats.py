"""Small-sample statistics: bootstrap CIs, paired bootstrap differences, Cohen's kappa, percentiles."""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Mapping, Sequence
from typing import Any, Literal, NamedTuple

import numpy as np

Stat = Callable[..., Any]


class CI(NamedTuple):
    point: float
    lo: float
    hi: float


class DiffCI(NamedTuple):
    point: float  # stat(a) - stat(b) on the paired ids
    lo: float
    hi: float
    n: int
    p_value: float  # two-sided bootstrap p for "difference == 0"


def _apply(stat: Stat, samples: np.ndarray) -> np.ndarray:
    """stat over each row of `samples` (vectorized when stat accepts axis=)."""
    try:
        out = np.asarray(stat(samples, axis=1), dtype=float)
        if out.shape == (samples.shape[0],):
            return out
    except TypeError:
        pass
    return np.array([float(stat(row)) for row in samples])


def _boot_stats(
    values: np.ndarray, stat: Stat, n: int, rng: np.random.Generator, batch: int = 2000
) -> np.ndarray:
    m = len(values)
    res = []
    done = 0
    while done < n:
        b = min(batch, n - done)
        idx = rng.integers(0, m, size=(b, m))
        res.append(_apply(stat, values[idx]))
        done += b
    return np.concatenate(res)


def bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    stat: Stat = np.mean,
    n: int = 10000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Percentile bootstrap: (point, lo, hi). NaN triple for empty input."""
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return CI(math.nan, math.nan, math.nan)
    point = float(stat(v))
    if v.size == 1:
        return CI(point, point, point)
    boots = _boot_stats(v, stat, n, np.random.default_rng(seed))
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return CI(point, float(lo), float(hi))


def paired_bootstrap_diff(
    a: Mapping[Hashable, float],
    b: Mapping[Hashable, float],
    stat: Stat = np.mean,
    n: int = 10000,
    alpha: float = 0.05,
    seed: int = 0,
) -> DiffCI:
    """CI of stat(a) - stat(b), resampling the shared ids jointly (paired design)."""
    ids = sorted(set(a) & set(b), key=repr)
    if not ids:
        return DiffCI(math.nan, math.nan, math.nan, 0, math.nan)
    av = np.array([a[i] for i in ids], dtype=float)
    bv = np.array([b[i] for i in ids], dtype=float)
    point = float(stat(av)) - float(stat(bv))
    rng = np.random.default_rng(seed)
    m = len(ids)
    diffs = []
    done = 0
    while done < n:
        k = min(2000, n - done)
        idx = rng.integers(0, m, size=(k, m))
        diffs.append(_apply(stat, av[idx]) - _apply(stat, bv[idx]))
        done += k
    d = np.concatenate(diffs)
    lo, hi = np.quantile(d, [alpha / 2, 1 - alpha / 2])
    p = 2.0 * min(float(np.mean(d <= 0)), float(np.mean(d >= 0)))
    return DiffCI(point, float(lo), float(hi), m, min(1.0, p))


def cohen_kappa(
    a: Sequence[Hashable],
    b: Sequence[Hashable],
    weights: Literal["linear", "quadratic"] | None = None,
    labels: Sequence[Hashable] | None = None,
) -> float:
    """Cohen's kappa (matches sklearn.metrics.cohen_kappa_score). Weighted variants use label index distance."""
    if len(a) != len(b):
        raise ValueError("a and b must have the same length")
    if not a:
        return math.nan
    labs = list(labels) if labels is not None else sorted(set(a) | set(b))
    pos = {lab: i for i, lab in enumerate(labs)}
    k = len(labs)
    obs = np.zeros((k, k), dtype=float)
    for x, y in zip(a, b, strict=True):
        if x in pos and y in pos:
            obs[pos[x], pos[y]] += 1
    total = obs.sum()
    if total == 0:
        return math.nan
    expected = np.outer(obs.sum(axis=1), obs.sum(axis=0)) / total
    if weights is None:
        w = 1.0 - np.eye(k)
    else:
        diff = np.abs(np.arange(k)[:, None] - np.arange(k)[None, :]).astype(float)
        w = diff if weights == "linear" else diff**2
    den = float((w * expected).sum())
    if den == 0:
        return math.nan
    return 1.0 - float((w * obs).sum()) / den


def percentile(values: Sequence[float] | np.ndarray, q: float) -> float:
    """q in [0, 100]; NaN for empty input."""
    v = np.asarray(values, dtype=float)
    return float(np.percentile(v, q)) if v.size else math.nan


def p50(x: np.ndarray, axis: int | None = None) -> Any:
    return np.percentile(x, 50, axis=axis)


def p95(x: np.ndarray, axis: int | None = None) -> Any:
    return np.percentile(x, 95, axis=axis)
