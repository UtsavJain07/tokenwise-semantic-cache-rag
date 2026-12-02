"""Cost/quality trade-off of a two-tier router as its threshold sweeps.

For threshold t, question q goes to the small tier iff P(small_ok | q) ≥ t; its quality and cost are then the
small-tier (or large-tier) judge score and cost recorded for q. Sweeping t from 0 → 1 traces the curve from
"always small" to "always large".
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd

SWEEP_COLUMNS = ["threshold", "share_small", "mean_quality", "mean_cost", "n"]


def sweep(
    p_small_ok: Mapping[str, float],
    per_q: pd.DataFrame,
    thresholds: Iterable[float] | None = None,
) -> pd.DataFrame:
    """per_q: qid, small_score, large_score, small_cost, large_cost (tokens or $). Only qids present in
    both `per_q` and `p_small_ok` are used. Returns one row per threshold (ascending)."""
    need = {"qid", "small_score", "large_score", "small_cost", "large_cost"}
    if missing := need - set(per_q.columns):
        raise ValueError(f"per_q is missing columns {sorted(missing)}")
    df = per_q[per_q["qid"].isin(set(p_small_ok))].copy()
    if df.empty:
        return pd.DataFrame(columns=SWEEP_COLUMNS)
    p = df["qid"].map(p_small_ok).to_numpy(dtype=float)
    ss, ls = df["small_score"].to_numpy(float), df["large_score"].to_numpy(float)
    sc, lc = df["small_cost"].to_numpy(float), df["large_cost"].to_numpy(float)
    ts = sorted({float(t) for t in (thresholds if thresholds is not None else np.linspace(0, 1, 21))})
    rows = []
    for t in ts:
        small = p >= t
        rows.append(
            {
                "threshold": t,
                "share_small": float(small.mean()),
                "mean_quality": float(np.where(small, ss, ls).mean()),
                "mean_cost": float(np.where(small, sc, lc).mean()),
                "n": int(len(df)),
            }
        )
    return pd.DataFrame(rows, columns=SWEEP_COLUMNS)


def fixed_point(per_q: pd.DataFrame, which: str) -> tuple[float, float]:
    """(mean cost, mean quality) of always using `which` ∈ {"small", "large"} — e.g. baselines B2 / B1."""
    return float(per_q[f"{which}_cost"].mean()), float(per_q[f"{which}_score"].mean())


def pareto_front(
    df: pd.DataFrame, cost_col: str = "mean_cost", quality_col: str = "mean_quality"
) -> pd.DataFrame:
    """Non-dominated rows (no other row has cost ≤ and quality ≥ with one strict), sorted by cost ascending.
    Duplicate (cost, quality) points are collapsed to the first occurrence."""
    if df.empty:
        return df.copy()
    d = df.sort_values([cost_col, quality_col], ascending=[True, False], kind="mergesort")
    keep = []
    best_q = -np.inf
    for idx, row in d.iterrows():
        q = float(row[quality_col])
        if q > best_q:
            keep.append(idx)
            best_q = q
    return d.loc[keep].reset_index(drop=True)


# Reference categorical slots (dataviz palette, light mode): fixed order, never cycled.
_SERIES = ["#2a78d6"]  # slot 1 = the router; baselines are ink-coloured, identified by marker + label
_INK, _INK_MUTED, _GRID = "#0b0b0b", "#52514e", "#e4e3df"
_BASELINE_MARKERS = ["s", "^", "D", "v", "P", "X"]


def plot_pareto(
    df: pd.DataFrame,
    baselines: Mapping[str, tuple[float, float]],
    out_path: Path | str,
    title: str = "Router cost vs quality",
) -> Path:
    """Scatter the sweep, draw the Pareto front, add baselines {name: (cost, quality)} as distinct markers."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    fig.patch.set_facecolor("#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    if not df.empty:
        ax.scatter(
            df["mean_cost"],
            df["mean_quality"],
            s=22,
            color=_SERIES[0],
            alpha=0.35,
            label="threshold sweep",
            zorder=2,
            linewidths=0,
        )
        front = pareto_front(df)
        ax.plot(
            front["mean_cost"],
            front["mean_quality"],
            color=_SERIES[0],
            linewidth=2,
            marker="o",
            markersize=5,
            label="Pareto front",
            zorder=3,
        )
    for i, (name, (cost, quality)) in enumerate(baselines.items()):
        ax.scatter(
            [cost],
            [quality],
            s=80,
            marker=_BASELINE_MARKERS[i % len(_BASELINE_MARKERS)],
            color=_INK,
            edgecolors="#fcfcfb",
            linewidths=2,
            label=name,
            zorder=4,
        )
        ax.annotate(
            name, (cost, quality), textcoords="offset points", xytext=(7, 5), fontsize=8, color=_INK_MUTED
        )
    ax.margins(x=0.12, y=0.08)
    ax.set_xlabel("cost per query", color=_INK)
    ax.set_ylabel("mean judge score", color=_INK)
    ax.set_title(title, color=_INK, fontsize=11, loc="left")
    ax.grid(True, color=_GRID, linewidth=0.8)
    ax.tick_params(colors=_INK_MUTED, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_GRID)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False, fontsize=8, labelcolor=_INK_MUTED)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out
