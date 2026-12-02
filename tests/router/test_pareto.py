from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eval.pareto import fixed_point, pareto_front, plot_pareto, sweep


def _per_q(n: int = 50, seed: int = 0) -> tuple[dict[str, float], pd.DataFrame]:
    rng = np.random.default_rng(seed)
    qids = [f"q{i}" for i in range(n)]
    p = {q: float(v) for q, v in zip(qids, rng.uniform(0, 1, n), strict=True)}
    # higher p → small model does as well as large
    small = np.array([5 if p[q] > 0.5 else 2 for q in qids], dtype=float)
    per_q = pd.DataFrame(
        {"qid": qids, "small_score": small, "large_score": 5.0, "small_cost": 1.0, "large_cost": 4.0}
    )
    return p, per_q


def test_sweep_monotonic_and_endpoints() -> None:
    p, per_q = _per_q()
    df = sweep(p, per_q, thresholds=np.linspace(0, 1, 11))
    assert list(df.columns) == ["threshold", "share_small", "mean_quality", "mean_cost", "n"]
    assert df["threshold"].is_monotonic_increasing
    assert df["share_small"].is_monotonic_decreasing
    assert df["mean_cost"].is_monotonic_increasing
    assert df.iloc[0]["share_small"] == 1.0  # t=0 → always small
    assert df.iloc[0]["mean_cost"] == pytest.approx(fixed_point(per_q, "small")[0])
    assert df.iloc[0]["mean_quality"] == pytest.approx(fixed_point(per_q, "small")[1])
    # t just above max p → always large
    top = sweep(p, per_q, [1.01]).iloc[0]
    assert top["share_small"] == 0.0 and top["mean_quality"] == 5.0 and top["mean_cost"] == 4.0


def test_sweep_hand_computed() -> None:
    p = {"a": 0.9, "b": 0.6, "c": 0.2, "zz": 0.5}  # zz not in per_q → ignored
    per_q = pd.DataFrame(
        {
            "qid": ["a", "b", "c", "d"],
            "small_score": [5, 3, 1, 4],
            "large_score": [5, 5, 5, 5],
            "small_cost": [1, 1, 1, 1],
            "large_cost": [3, 3, 3, 3],
        }
    )
    df = sweep(p, per_q, [0.5]).iloc[0]
    assert df["n"] == 3 and df["share_small"] == pytest.approx(2 / 3)
    assert df["mean_quality"] == pytest.approx((5 + 3 + 5) / 3)
    assert df["mean_cost"] == pytest.approx((1 + 1 + 3) / 3)
    assert sweep({}, per_q, [0.5]).empty
    with pytest.raises(ValueError):
        sweep(p, per_q.drop(columns=["small_cost"]), [0.5])


def test_pareto_front_correctness() -> None:
    df = pd.DataFrame(
        {
            "mean_cost": [1.0, 2.0, 2.0, 3.0, 4.0, 1.5, 4.0],
            "mean_quality": [3.0, 4.0, 3.5, 3.9, 4.8, 2.9, 4.8],
            "tag": list("abcdefg"),
        }
    )
    front = pareto_front(df)
    assert list(front["tag"]) == ["a", "b", "e"]  # c dominated by b, d by b, f by a, g duplicate of e
    assert front["mean_cost"].is_monotonic_increasing and front["mean_quality"].is_monotonic_increasing
    # brute-force check: nothing in the front is dominated
    for _, r in front.iterrows():
        dominated = (
            (df["mean_cost"] <= r["mean_cost"])
            & (df["mean_quality"] >= r["mean_quality"])
            & ((df["mean_cost"] < r["mean_cost"]) | (df["mean_quality"] > r["mean_quality"]))
        )
        assert not dominated.any()
    assert pareto_front(df.iloc[0:0]).empty


def test_pareto_front_of_sweep() -> None:
    p, per_q = _per_q()
    df = sweep(p, per_q, np.linspace(0, 1, 21))
    front = pareto_front(df)
    assert 1 <= len(front) <= len(df)
    assert front["mean_quality"].is_monotonic_increasing


def test_plot_created(tmp_path: Path) -> None:
    p, per_q = _per_q()
    df = sweep(p, per_q, np.linspace(0, 1, 21))
    baselines = {
        "B1 always t2": fixed_point(per_q, "large"),
        "B2 always t0": fixed_point(per_q, "small"),
        "B3 always t1": (2.5, 4.4),
    }
    out = plot_pareto(df, baselines, tmp_path / "plots" / "pareto.png")
    assert out.exists() and out.stat().st_size > 5_000
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    empty = plot_pareto(df.iloc[0:0], {}, tmp_path / "empty.png")
    assert empty.exists()
