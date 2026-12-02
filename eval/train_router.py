"""Train the learned router: P(small_ok | routing features [, query embedding]).

Labels come from judged eval runs of the small and large tier on the same questions:
    small_ok = (small_score ≥ 4) or (small_score ≥ large_score)     # judge correctness 1..5

CLI:
    uv run python -m eval.train_router --features data/eval/router_features.parquet \
        --labels results/router_labels.parquet --out models/router_lr.joblib [--kind gb] [--use-embedding]

`--features`: one row per qid with the FEATURE_NAMES columns (and optionally `query_vec`, a list of floats
— embed with kind="query", the same vector the pipeline passes in RoutingContext.query_vec).
`--labels`: rows with qid, split, small_score, large_score (parquet / csv / jsonl).
Only rows with split == "train" are used when a split column exists (dev/test stay held out).
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits  # sklearn dependency

import tokenwise  # noqa: F401  (cache dirs)
from tokenwise.core.hashing import canonical_json, sha256_hex
from tokenwise.core.models import RetrievedChunk
from tokenwise.router.features import FEATURE_NAMES, extract_features
from tokenwise.router.learned import save_artifact

Kind = Literal["lr", "gb"]
PCA_COMPONENTS = 8
SMALL_OK_SCORE = 4.0


class CalibrationBin(BaseModel):
    lo: float
    hi: float
    n: int
    mean_pred: float
    frac_pos: float


class TrainReport(BaseModel):
    kind: Kind
    use_embedding: bool
    n_rows: int
    feature_names: list[str]
    class_balance: dict[str, float]  # n_pos, n_neg, pos_rate
    cv_folds: int
    cv_auc_mean: float | None = None
    cv_auc_std: float | None = None
    cv_brier_mean: float | None = None
    cv_brier_std: float | None = None
    coefficients: dict[str, float] | None = None  # LR, on standardised inputs (+ = favours small)
    intercept: float | None = None
    feature_importances: dict[str, float] | None = None  # GB: permutation importance (AUC drop)
    calibration: list[CalibrationBin] = []  # from out-of-fold predictions
    threshold: float = 0.5
    train_fingerprint: str = ""
    artifact_path: str | None = None


# --------------------------------------------------------------------------- labels / features
def build_labels(per_question: pd.DataFrame) -> pd.DataFrame:
    """qid, split, small_score, large_score → + small_ok (int 0/1). Rows with missing scores are dropped."""
    need = {"qid", "small_score", "large_score"}
    if missing := need - set(per_question.columns):
        raise ValueError(f"per_question is missing columns {sorted(missing)}")
    df = per_question.dropna(subset=["small_score", "large_score"]).copy()
    if "split" not in df.columns:
        df["split"] = "train"
    small = df["small_score"].astype(float)
    large = df["large_score"].astype(float)
    df["small_ok"] = ((small >= SMALL_OK_SCORE) | (small >= large)).astype(int)
    return df[["qid", "split", "small_score", "large_score", "small_ok"]].reset_index(drop=True)


def build_feature_frame(
    items: Iterable[tuple[str, str, list[RetrievedChunk]]],
    count_tokens: Callable[[str], int],
) -> pd.DataFrame:
    """(qid, query, retrieved) → DataFrame[qid, *FEATURE_NAMES]. Same extractor as the online router."""
    rows = []
    for qid, query, retrieved in items:
        rows.append({"qid": qid, **extract_features(query, retrieved, count_tokens)})
    return pd.DataFrame(rows, columns=["qid", *FEATURE_NAMES])


# --------------------------------------------------------------------------- model fitting
def _make_model(kind: Kind, seed: int) -> Any:
    if kind == "lr":
        return LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000, random_state=seed)
    if kind == "gb":
        return HistGradientBoostingClassifier(
            max_depth=3,
            max_iter=150,
            learning_rate=0.05,
            min_samples_leaf=10,
            l2_regularization=1.0,
            class_weight="balanced",
            random_state=seed,
        )
    raise ValueError(f"unknown kind {kind!r}")


def _fit(
    X_feat: np.ndarray, emb: np.ndarray | None, y: np.ndarray, kind: Kind, seed: int
) -> tuple[StandardScaler, Any, PCA | None]:
    pca = None
    X = X_feat
    if emb is not None:
        pca = PCA(n_components=min(PCA_COMPONENTS, emb.shape[0], emb.shape[1]), random_state=seed)
        X = np.hstack([X_feat, pca.fit_transform(emb)])
    scaler = StandardScaler().fit(X)
    model = _make_model(kind, seed).fit(scaler.transform(X), y)
    return scaler, model, pca


def _predict(
    scaler: StandardScaler, model: Any, pca: PCA | None, X_feat: np.ndarray, emb: np.ndarray | None
) -> np.ndarray:
    X = X_feat if pca is None or emb is None else np.hstack([X_feat, pca.transform(emb)])
    pos = list(model.classes_).index(1)
    return model.predict_proba(scaler.transform(X))[:, pos]


def _calibration(y: np.ndarray, p: np.ndarray, n_bins: int = 5) -> list[CalibrationBin]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out = []
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        m = (p >= lo) & ((p < hi) if i < n_bins - 1 else (p <= hi))
        if m.sum():
            out.append(
                CalibrationBin(
                    lo=lo, hi=hi, n=int(m.sum()), mean_pred=float(p[m].mean()), frac_pos=float(y[m].mean())
                )
            )
    return out


def _fingerprint(
    df: pd.DataFrame, feature_names: list[str], kind: str, use_embedding: bool, seed: int
) -> str:
    payload = {
        "qids": [str(q) for q in df["qid"]] if "qid" in df.columns else len(df),
        "y": [int(v) for v in df["small_ok"]],
        "x": np.round(df[feature_names].to_numpy(dtype=float), 6).tolist(),
        "kind": kind,
        "use_embedding": use_embedding,
        "seed": seed,
    }
    return sha256_hex(canonical_json(payload))[:16]


def train_with_artifact(
    df_features_labels: pd.DataFrame,
    kind: Kind = "lr",
    use_embedding: bool = False,
    embeddings: np.ndarray | None = None,
    seed: int = 0,
    threshold: float = 0.5,
    n_splits: int = 5,
) -> tuple[TrainReport, dict[str, Any]]:
    """Cross-validate, then fit on all train rows. Returns (report, artifact kwargs for save_artifact).
    Runs single-threaded: the data is tiny and OpenMP thread pools oversubscribe badly under load."""
    with threadpool_limits(limits=1):
        return _train_with_artifact(
            df_features_labels, kind, use_embedding, embeddings, seed, threshold, n_splits
        )


def _train_with_artifact(
    df_features_labels: pd.DataFrame,
    kind: Kind,
    use_embedding: bool,
    embeddings: np.ndarray | None,
    seed: int,
    threshold: float,
    n_splits: int,
) -> tuple[TrainReport, dict[str, Any]]:
    df = df_features_labels.reset_index(drop=True)
    if "small_ok" not in df.columns:
        raise ValueError("df_features_labels needs a small_ok column (see build_labels)")
    if missing := [n for n in FEATURE_NAMES if n not in df.columns]:
        raise ValueError(f"missing feature columns: {missing}")
    emb_all = None
    if use_embedding:
        if embeddings is None:
            raise ValueError("use_embedding=True requires embeddings")
        emb_all = np.asarray(embeddings, dtype=np.float64)
        if emb_all.shape[0] != len(df):
            raise ValueError(f"embeddings rows {emb_all.shape[0]} != df rows {len(df)}")
    mask = (df["split"] == "train").to_numpy() if "split" in df.columns else np.ones(len(df), dtype=bool)
    df = df[mask].reset_index(drop=True)
    emb = emb_all[mask] if emb_all is not None else None
    feature_names = list(FEATURE_NAMES)
    X = df[feature_names].to_numpy(dtype=np.float64)
    y = df["small_ok"].to_numpy(dtype=int)
    n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError(f"need both classes to train (n_pos={n_pos}, n_neg={n_neg})")

    folds = min(n_splits, n_pos, n_neg)
    aucs: list[float] = []
    briers: list[float] = []
    oof = np.full(len(y), np.nan)
    if folds >= 2:
        skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        for tr, te in skf.split(X, y):
            sc, m, pca = _fit(X[tr], emb[tr] if emb is not None else None, y[tr], kind, seed)
            p = _predict(sc, m, pca, X[te], emb[te] if emb is not None else None)
            oof[te] = p
            if len(set(y[te])) == 2:
                aucs.append(float(roc_auc_score(y[te], p)))
            briers.append(float(brier_score_loss(y[te], p)))

    scaler, model, pca = _fit(X, emb, y, kind, seed)
    in_names = feature_names + ([f"emb_pc{i}" for i in range(pca.n_components_)] if pca is not None else [])
    coefficients = intercept = importances = None
    if kind == "lr":
        coefficients = {n: float(c) for n, c in zip(in_names, model.coef_.reshape(-1), strict=True)}
        intercept = float(model.intercept_[0])
    else:
        Xs = scaler.transform(X if pca is None else np.hstack([X, pca.transform(emb)]))
        pi = permutation_importance(model, Xs, y, scoring="roc_auc", n_repeats=5, random_state=seed)
        importances = {n: float(v) for n, v in zip(in_names, pi.importances_mean, strict=True)}

    def _ms(v: list[float]) -> tuple[float | None, float | None]:
        return (float(np.mean(v)), float(np.std(v))) if v else (None, None)

    auc_m, auc_s = _ms(aucs)
    br_m, br_s = _ms(briers)
    ok = ~np.isnan(oof)
    report = TrainReport(
        kind=kind,
        use_embedding=use_embedding,
        n_rows=len(y),
        feature_names=feature_names,
        class_balance={"n_pos": n_pos, "n_neg": n_neg, "pos_rate": n_pos / len(y)},
        cv_folds=folds if folds >= 2 else 0,
        cv_auc_mean=auc_m,
        cv_auc_std=auc_s,
        cv_brier_mean=br_m,
        cv_brier_std=br_s,
        coefficients=coefficients,
        intercept=intercept,
        feature_importances=importances,
        calibration=_calibration(y[ok], oof[ok]) if ok.any() else [],
        threshold=threshold,
        train_fingerprint=_fingerprint(df, feature_names, kind, use_embedding, seed),
    )
    artifact = {
        "feature_names": feature_names,
        "scaler": scaler,
        "model": model,
        "threshold": threshold,
        "use_embedding": use_embedding,
        "pca": pca,
        "train_fingerprint": report.train_fingerprint,
        "metrics": report.model_dump(exclude={"coefficients", "feature_importances", "calibration"}),
        "kind": kind,
    }
    return report, artifact


def train(
    df_features_labels: pd.DataFrame,
    kind: Kind = "lr",
    use_embedding: bool = False,
    embeddings: np.ndarray | None = None,
    seed: int = 0,
    *,
    out_path: Path | str | None = None,
    threshold: float = 0.5,
) -> TrainReport:
    """Train + (optionally) save the artifact to `out_path`. Returns the report."""
    report, artifact = train_with_artifact(
        df_features_labels,
        kind=kind,
        use_embedding=use_embedding,
        embeddings=embeddings,
        seed=seed,
        threshold=threshold,
    )
    if out_path is not None:
        p = save_artifact(out_path, **artifact)
        report = report.model_copy(update={"artifact_path": str(p)})
    return report


# --------------------------------------------------------------------------- CLI
def _read_table(path: Path) -> pd.DataFrame:
    suf = path.suffix.lower()
    if suf == ".parquet":
        return pd.read_parquet(path)
    if suf == ".csv":
        return pd.read_csv(path)
    if suf in {".jsonl", ".ndjson"}:
        return pd.read_json(path, lines=True)
    if suf == ".json":
        return pd.read_json(path)
    raise ValueError(f"unsupported table format: {path}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train the TokenWise learned router.")
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True, help="qid, split, small_score, large_score")
    ap.add_argument("--out", type=Path, default=Path("models/router_lr.joblib"))
    ap.add_argument("--kind", choices=["lr", "gb"], default="lr")
    ap.add_argument("--use-embedding", action="store_true", help="append PCA(8) of the query_vec column")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    feats = _read_table(args.features)
    labels = build_labels(_read_table(args.labels))
    feat_cols = [c for c in feats.columns if c != "split"]
    df = labels.merge(feats[feat_cols], on="qid", how="inner")
    emb = None
    if args.use_embedding:
        if "query_vec" not in df.columns:
            raise SystemExit("--use-embedding needs a query_vec column in the features table")
        emb = np.stack([np.asarray(v, dtype=np.float64) for v in df["query_vec"]])
    report = train(
        df,
        kind=args.kind,
        use_embedding=args.use_embedding,
        embeddings=emb,
        seed=args.seed,
        out_path=args.out,
        threshold=args.threshold,
    )
    report_path = args.out.with_suffix(".report.json")
    report_path.write_text(json.dumps(report.model_dump(mode="json"), indent=2))

    def _fmt(m: float | None, s: float | None) -> str:
        return "n/a" if m is None or (isinstance(m, float) and math.isnan(m)) else f"{m:.3f} ± {s:.3f}"

    print(
        f"trained {args.kind} on {report.n_rows} rows (pos_rate {report.class_balance['pos_rate']:.2f}); "
        f"CV AUC {_fmt(report.cv_auc_mean, report.cv_auc_std)}, Brier {_fmt(report.cv_brier_mean, report.cv_brier_std)}"
    )
    print(f"artifact → {args.out}\nreport   → {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
