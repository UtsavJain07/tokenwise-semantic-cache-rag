"""Semantic-cache threshold tuning: precision / recall vs τ on QQP and on the domain pairs.

Pick τ (and optionally the verifier threshold) for precision ≥ 0.98 — a wrong cached answer costs far more
than a miss. Then check whether a τ tuned on QQP transfers to Kubernetes questions.

  uv run python -m eval.tune_threshold [--min-precision 0.98] [--no-verifier] [--out results/threshold]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from eval.datasets import CachePair, read_jsonl
from tokenwise.core.protocols import Verifier

# Reference categorical palette (fixed order, never cycled) + neutral ink / grid.
SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
_INK, _INK_2, _GRID, _SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def pr_curve(
    scores: Sequence[float] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    taus: Sequence[float] | None = None,
) -> pd.DataFrame:
    """Predict positive iff score ≥ τ. One row per τ (default: every distinct score), ascending τ.
    precision is NaN where nothing is predicted positive."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    grid = np.unique(s) if taus is None else np.asarray(sorted(set(float(t) for t in taus)), dtype=float)
    n_pos = int(y.sum())
    # vectorized via sorting: for each τ, count scores ≥ τ and positives among them
    order = np.argsort(s)
    s_sorted, y_sorted = s[order], y[order]
    pos_suffix = np.concatenate([np.cumsum(y_sorted[::-1])[::-1], [0]])
    idx = np.searchsorted(s_sorted, grid, side="left")
    n_pred = len(s) - idx
    tp = pos_suffix[idx]
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(n_pred > 0, tp / np.maximum(n_pred, 1), np.nan)
        recall = tp / n_pos if n_pos else np.zeros_like(grid)
        f1 = np.where((precision + recall) > 0, 2 * precision * recall / (precision + recall), 0.0)
    return pd.DataFrame(
        {"tau": grid, "precision": precision, "recall": recall, "f1": np.nan_to_num(f1), "n_pred_pos": n_pred}
    )


def choose_tau(curve: pd.DataFrame, min_precision: float = 0.98) -> float:
    """Highest-recall τ with precision ≥ min_precision (ties → the larger, safer τ).
    If no τ qualifies, returns a τ just above the max score (= never hit)."""
    ok = curve[(curve["n_pred_pos"] > 0) & (curve["precision"] >= min_precision)]
    if ok.empty:
        return float(np.nextafter(float(curve["tau"].max()), math.inf)) if len(curve) else 1.0
    best_recall = ok["recall"].max()
    return float(ok[ok["recall"] == best_recall]["tau"].max())


def curve_at(curve: pd.DataFrame, tau: float) -> dict[str, float]:
    """Operating point of `curve` at an arbitrary τ (e.g. a τ tuned on another dataset)."""
    rows = curve[curve["tau"] >= tau]
    if rows.empty:
        return {"tau": tau, "precision": float("nan"), "recall": 0.0, "f1": 0.0, "n_pred_pos": 0}
    r = rows.iloc[0]
    return {"tau": tau, **{k: float(r[k]) for k in ("precision", "recall", "f1", "n_pred_pos")}}


async def score_pairs(
    pairs: Sequence[CachePair],
    embed_similarity: Callable[[list[str]], Awaitable[np.ndarray]],
    verifier: Verifier | None = None,
    batch_size: int = 64,
) -> pd.DataFrame:
    """Cosine (of `embed_similarity` vectors, i.e. Embedder kind='similarity') and verifier score per pair."""
    texts = sorted({t for p in pairs for t in (p.a, p.b)})
    vecs: dict[str, np.ndarray] = {}
    for i in range(0, len(texts), batch_size):
        chunk = texts[i : i + batch_size]
        mat = np.asarray(await embed_similarity(chunk), dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        mat = mat / np.where(norms == 0, 1.0, norms)
        vecs.update(zip(chunk, mat, strict=True))
    cos = [float(vecs[p.a] @ vecs[p.b]) for p in pairs]
    ver: list[float | None] = [None] * len(pairs)
    if verifier is not None:
        ver = []
        for i in range(0, len(pairs), batch_size):
            ver.extend(await verifier.score([(p.a, p.b) for p in pairs[i : i + batch_size]]))
    return pd.DataFrame(
        {
            "pair_id": [p.pair_id for p in pairs],
            "kind": [p.kind for p in pairs],
            "split": [p.split for p in pairs],
            "label": [int(p.label) for p in pairs],
            "cosine": cos,
            "verifier": ver,
        }
    )


def joint_grid(
    df: pd.DataFrame, taus: Sequence[float] | None = None, vthresholds: Sequence[float] | None = None
) -> pd.DataFrame:
    """Precision / recall for predicted-positive = cosine ≥ τ AND verifier ≥ v over a grid."""
    taus = np.round(np.arange(0.70, 1.0001, 0.01), 2) if taus is None else taus
    vthresholds = np.round(np.arange(0.0, 1.0001, 0.05), 2) if vthresholds is None else vthresholds
    y = df["label"].to_numpy(dtype=int)
    cos = df["cosine"].to_numpy(dtype=float)
    ver = df["verifier"].astype(float).to_numpy()
    n_pos = max(1, int(y.sum()))
    rows = []
    for t in taus:
        for v in vthresholds:
            pred = (cos >= t) & (ver >= v)
            npp = int(pred.sum())
            tp = int((pred & (y == 1)).sum())
            prec = tp / npp if npp else float("nan")
            rec = tp / n_pos
            f1 = 2 * prec * rec / (prec + rec) if npp and (prec + rec) > 0 else 0.0
            rows.append(
                {
                    "tau": float(t),
                    "verifier_threshold": float(v),
                    "precision": prec,
                    "recall": rec,
                    "f1": f1,
                    "n_pred_pos": npp,
                }  # fmt: skip
            )
    return pd.DataFrame(rows)


def joint_choice(
    df: pd.DataFrame,
    min_precision: float = 0.98,
    taus: Sequence[float] | None = None,
    vthresholds: Sequence[float] | None = None,
) -> dict[str, float]:
    """Max-recall (τ, verifier_threshold) with precision ≥ min_precision; ties → larger τ, then larger v.
    Returns {} keys tau/verifier_threshold/precision/recall/f1/n_pred_pos (precision NaN if infeasible)."""
    g = joint_grid(df, taus, vthresholds)
    ok = g[(g["n_pred_pos"] > 0) & (g["precision"] >= min_precision)]
    if ok.empty:
        best = g.sort_values(["precision", "recall"], ascending=False, na_position="last").iloc[0].to_dict()
        best["feasible"] = 0.0
        return {k: float(v) for k, v in best.items()}
    best = ok.sort_values(["recall", "tau", "verifier_threshold"], ascending=[False, False, False]).iloc[0]
    out = {
        k: float(best[k]) for k in ("tau", "verifier_threshold", "precision", "recall", "f1", "n_pred_pos")
    }
    out["feasible"] = 1.0
    return out


def plot_pr(
    curves: dict[str, pd.DataFrame],
    out_path: Path | str,
    chosen: dict[str, float] | None = None,
    min_precision: float | None = None,
    title: str = "Semantic cache: precision and recall vs τ",
) -> Path:
    """Two panels (precision, recall) sharing the τ axis; one line per dataset; chosen τ as a dashed rule."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True, facecolor=_SURFACE)
    for ax, metric in zip(axes, ("precision", "recall"), strict=True):
        ax.set_facecolor(_SURFACE)
        for i, (name, c) in enumerate(curves.items()):
            color = SERIES_COLORS[i % len(SERIES_COLORS)] if i < len(SERIES_COLORS) else _INK_2
            ax.plot(c["tau"], c[metric], color=color, linewidth=2, label=name)
            if chosen and name in chosen:
                ax.axvline(chosen[name], color=color, linewidth=1, linestyle="--")
        if metric == "precision" and min_precision is not None:
            ax.axhline(min_precision, color=_INK_2, linewidth=1, linestyle=":")
            ax.annotate(f"target {min_precision:.2f}", xy=(0.02, min_precision), xycoords=("axes fraction", "data"),
                        xytext=(0, 4), textcoords="offset points", color=_INK_2, fontsize=8)  # fmt: skip
        ax.set_title(metric.capitalize(), color=_INK, fontsize=11, loc="left")
        ax.set_xlabel("τ (cosine similarity threshold)", color=_INK_2, fontsize=9)
        ax.set_ylim(0, 1.02)
        ax.grid(True, color=_GRID, linewidth=0.8)
        ax.tick_params(colors=_INK_2, labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(_GRID)
    axes[0].legend(frameon=False, fontsize=9, labelcolor=_INK)
    fig.suptitle(title, color=_INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor=_SURFACE)
    plt.close(fig)
    return out


def _ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


async def _amain(args: argparse.Namespace) -> int:
    from eval._wiring import load_settings_for_cli, make_embedder, make_verifier
    from eval.qqp import load_qqp

    settings = load_settings_for_cli()
    embedder = make_embedder(settings)
    verifier = None if args.no_verifier else make_verifier(settings)

    async def embed_sim(texts: list[str]) -> Any:
        return await embedder.embed(texts, "similarity")

    sets: dict[str, list[CachePair]] = {}
    qqp = load_qqp(args.qqp_n)
    sets["qqp_tune"] = [p for p in qqp if p.split == "qqp_tune"]
    sets["qqp_test"] = [p for p in qqp if p.split == "qqp_test"]
    domain = [p for p in read_jsonl(args.pairs, CachePair) if p.status != "rejected"]
    for split in ("train", "test"):
        ps = [p for p in domain if p.split == split]
        if ps:
            sets[f"k8s_{split}"] = ps

    out_dir = _ensure_dir(Path(args.out))
    scored = {name: await score_pairs(ps, embed_sim, verifier) for name, ps in sets.items()}
    curves = {name: pr_curve(df["cosine"], df["label"]) for name, df in scored.items()}
    taus = {
        name: choose_tau(c, args.min_precision)
        for name, c in curves.items()
        if name in ("qqp_tune", "k8s_train")
    }
    summary: dict[str, Any] = {"min_precision": args.min_precision, "chosen_tau": taus, "transfer": {}}
    for src, tau in taus.items():
        summary["transfer"][src] = {name: curve_at(c, tau) for name, c in curves.items()}
    if verifier is not None:
        summary["joint"] = {
            name: joint_choice(df, args.min_precision)
            for name, df in scored.items()
            if name.endswith(("tune", "train"))
        }
    for name, df in scored.items():
        df.to_csv(out_dir / f"scores_{name}.csv", index=False)
    plot_pr(curves, out_dir / "pr_vs_tau.png", chosen=taus, min_precision=args.min_precision)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eval.tune_threshold")
    ap.add_argument("--pairs", type=Path, default=Path("data/eval/pairs.jsonl"))
    ap.add_argument("--qqp-n", type=int, default=4000)
    ap.add_argument("--min-precision", type=float, default=0.98)
    ap.add_argument("--no-verifier", action="store_true")
    ap.add_argument("--out", default="results/threshold")
    return asyncio.run(_amain(ap.parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
