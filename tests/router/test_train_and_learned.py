from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eval.train_router import TrainReport, build_feature_frame, build_labels, main, train, train_with_artifact
from tests.router.helpers import (
    EASY_Q,
    HARD_Q,
    confident,
    ctx,
    diffuse,
    synthetic_training_frame,
    word_tokens,
)
from tokenwise.core.config import Settings
from tokenwise.core.errors import ConfigError
from tokenwise.router.features import FEATURE_NAMES, extract_features
from tokenwise.router.learned import LearnedRouter, load_artifact, save_artifact


def test_build_labels_rule() -> None:
    df = pd.DataFrame(
        {
            "qid": ["a", "b", "c", "d", "e"],
            "split": ["train"] * 5,
            "small_score": [4, 3, 3, 1, None],
            "large_score": [5, 3, 5, 2, 4],
        }
    )
    out = build_labels(df)
    assert list(out["qid"]) == ["a", "b", "c", "d"]  # NaN dropped
    assert list(out["small_ok"]) == [1, 1, 0, 0]  # ≥4 ok; tie ok; worse & <4 not ok


def test_build_labels_defaults_split_and_validates() -> None:
    out = build_labels(pd.DataFrame({"qid": ["a"], "small_score": [5], "large_score": [5]}))
    assert out.loc[0, "split"] == "train"
    with pytest.raises(ValueError):
        build_labels(pd.DataFrame({"qid": ["a"]}))


@pytest.mark.parametrize("kind", ["lr", "gb"])
def test_train_report_on_separable_data(kind: str) -> None:
    df = synthetic_training_frame(120, seed=1)
    report = train(df, kind=kind, use_embedding=False, embeddings=None, seed=0)  # type: ignore[arg-type]
    assert isinstance(report, TrainReport)
    assert report.n_rows == 108  # split == "train" only
    assert report.cv_folds == 5
    assert report.cv_auc_mean is not None and report.cv_auc_mean > 0.95
    assert report.cv_auc_std is not None and report.cv_brier_mean is not None and report.cv_brier_mean < 0.15
    assert report.class_balance["n_pos"] + report.class_balance["n_neg"] == 108
    assert report.calibration and sum(b.n for b in report.calibration) == 108
    if kind == "lr":
        assert report.coefficients is not None and set(FEATURE_NAMES) <= set(report.coefficients)
        assert report.coefficients["cue_troubleshoot"] < 0  # troubleshooting → not small_ok
    else:
        assert report.feature_importances is not None
    assert len(report.train_fingerprint) == 16


def test_train_noisy_data_lower_auc_and_needs_both_classes() -> None:
    noisy = train(synthetic_training_frame(200, seed=2, noise=0.3), seed=0)
    assert noisy.cv_auc_mean is not None and 0.5 < noisy.cv_auc_mean < 0.95
    one_class = synthetic_training_frame(20).assign(small_ok=1)
    with pytest.raises(ValueError):
        train(one_class)


def test_fingerprint_is_deterministic() -> None:
    df = synthetic_training_frame(60)
    a, _ = train_with_artifact(df, seed=0)
    b, _ = train_with_artifact(df, seed=0)
    c, _ = train_with_artifact(df.assign(small_ok=df["small_ok"].iloc[::-1].to_numpy()), seed=0)
    assert a.train_fingerprint == b.train_fingerprint != c.train_fingerprint
    assert a.cv_auc_mean == b.cv_auc_mean


def _artifact(tmp_path: Path, *, use_embedding: bool = False, kind: str = "lr") -> Path:
    df = synthetic_training_frame(120, seed=3)
    emb = None
    if use_embedding:
        rng = np.random.default_rng(0)
        emb = rng.normal(size=(len(df), 384))
        emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    out = tmp_path / "router.joblib"
    report = train(df, kind=kind, use_embedding=use_embedding, embeddings=emb, seed=0, out_path=out)  # type: ignore[arg-type]
    assert report.artifact_path == str(out) and out.exists()
    return out


async def test_learned_router_roundtrip(tmp_path: Path, settings: Settings) -> None:
    path = _artifact(tmp_path)
    art = load_artifact(path)
    assert art["feature_names"] == list(FEATURE_NAMES) and art["use_embedding"] is False
    assert art["train_fingerprint"] and art["trained_at"] and "cv_auc_mean" in art["metrics"]

    r = LearnedRouter(settings, path, word_tokens)
    p_easy = r.predict_proba(extract_features(EASY_Q, confident(), word_tokens), None)
    p_hard = r.predict_proba(extract_features(HARD_Q, diffuse(), word_tokens), None)
    assert 0.0 <= p_hard < 0.5 < p_easy <= 1.0

    d_easy = await r.route(ctx(EASY_Q, confident()))
    d_hard = await r.route(ctx(HARD_Q, diffuse()))
    assert d_easy.router == d_hard.router == "learned"
    assert d_easy.tier == "t0" and d_hard.tier == "t2"
    assert d_easy.score == pytest.approx(p_easy)
    assert d_easy.reasons[0].startswith("P(small_ok)") and len(d_easy.reasons) >= 2
    assert d_hard.features["cue_troubleshoot"] == 1.0


async def test_learned_router_threshold_override(tmp_path: Path, settings: Settings) -> None:
    path = _artifact(tmp_path)
    assert LearnedRouter(settings, path, word_tokens).threshold == settings.router.learned_threshold
    r = LearnedRouter(settings, path, word_tokens, threshold=1.01)
    assert (await r.route(ctx(EASY_Q, confident()))).tier == "t2"


async def test_learned_router_with_embedding(tmp_path: Path, settings: Settings) -> None:
    path = _artifact(tmp_path, use_embedding=True)
    art = load_artifact(path)
    assert art["use_embedding"] and art["pca"].n_components_ == 8
    r = LearnedRouter(settings, path, word_tokens)
    f = extract_features(EASY_Q, confident(), word_tokens)
    v = np.zeros(384, dtype=np.float32)
    v[3] = 1.0
    assert 0.0 <= r.predict_proba(f, v) <= 1.0
    d = await r.route(ctx(EASY_Q, confident()))
    assert d.router == "learned"
    # wrong-dim vector → zero-filled, flagged in reasons
    bad = ctx(EASY_Q, confident()).model_copy(update={"query_vec": np.ones(5, dtype=np.float32)})
    d_bad = await r.route(bad)
    assert any("zero-filled" in x for x in d_bad.reasons)


def test_learned_router_gb_artifact(tmp_path: Path, settings: Settings) -> None:
    r = LearnedRouter(settings, _artifact(tmp_path, kind="gb"), word_tokens)
    assert r.predict_proba(extract_features(EASY_Q, confident(), word_tokens)) > 0.5


def test_missing_or_malformed_artifact(tmp_path: Path, settings: Settings) -> None:
    with pytest.raises(ConfigError, match="not found"):
        LearnedRouter(settings, tmp_path / "nope.joblib", word_tokens)
    import joblib

    bad = tmp_path / "bad.joblib"
    joblib.dump({"model": None}, bad)
    with pytest.raises(ConfigError, match="malformed"):
        load_artifact(bad)
    junk = tmp_path / "junk.joblib"
    junk.write_bytes(b"not a pickle")
    with pytest.raises(ConfigError):
        load_artifact(junk)


def test_save_artifact_requires_pca_for_embedding(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        save_artifact(tmp_path / "x.joblib", feature_names=["a"], scaler=None, model=None, use_embedding=True)


def test_build_feature_frame() -> None:
    df = build_feature_frame([("q1", EASY_Q, confident()), ("q2", HARD_Q, diffuse())], word_tokens)
    assert list(df.columns) == ["qid", *FEATURE_NAMES]
    assert df.loc[1, "cue_troubleshoot"] == 1.0


def test_cli_end_to_end(tmp_path: Path, settings: Settings, capsys: pytest.CaptureFixture[str]) -> None:
    df = synthetic_training_frame(80, seed=4)
    feats = tmp_path / "router_features.parquet"
    df[["qid", *FEATURE_NAMES]].to_parquet(feats)
    labels = tmp_path / "labels.csv"
    # small_ok=1 → small 5 / large 5 ; small_ok=0 → small 2 / large 5
    pd.DataFrame(
        {
            "qid": df["qid"],
            "split": df["split"],
            "small_score": np.where(df["small_ok"] == 1, 5, 2),
            "large_score": 5,
        }
    ).to_csv(labels, index=False)
    out = tmp_path / "models" / "router_lr.joblib"
    assert main(["--features", str(feats), "--labels", str(labels), "--out", str(out)]) == 0
    assert out.exists() and out.with_suffix(".report.json").exists()
    assert "CV AUC" in capsys.readouterr().out
    assert (
        LearnedRouter(settings, out, word_tokens).predict_proba(
            extract_features(EASY_Q, confident(), word_tokens)
        )
        > 0.5
    )
