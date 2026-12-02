from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from eval.traffic import generate_traffic, load_traffic, save_traffic, zipf_weights
from eval.tune_threshold import choose_tau, curve_at, joint_choice, plot_pr, pr_curve, score_pairs
from tests.eval.conftest import make_pair, make_question
from tokenwise.testing.fakes import FakeEmbedder, FakeVerifier


def _dataset() -> tuple[list, list]:
    qs = [make_question(f"t{i}", split="test") for i in range(20)]
    qs += [make_question(f"tr{i}", split="train") for i in range(20)]
    qs.append(make_question("rej", split="test", status="rejected"))
    pairs = []
    for q in qs:
        pairs.append(make_pair(f"pp_{q.qid}", q.qid, f"paraphrase of {q.qid}", 1, a=q.question))
        pairs.append(make_pair(f"hn_{q.qid}", q.qid, f"hard negative of {q.qid}", 0, a=q.question))
    return qs, pairs


def test_zipf_weights() -> None:
    w = zipf_weights(10, 1.1)
    assert w.sum() == pytest.approx(1.0) and np.all(np.diff(w) < 0)
    assert w[0] / w[1] == pytest.approx(2**1.1)
    assert zipf_weights(0, 1.0).size == 0


def test_traffic_only_test_intents_mix_and_skew() -> None:
    qs, pairs = _dataset()
    reqs = generate_traffic(qs, pairs, n=5000, zipf_s=1.1, mix=(0.5, 0.4, 0.1), rate_per_min=10.0, seed=7)
    assert len(reqs) == 5000 and [r.seq for r in reqs] == list(range(5000))
    base_intents = {
        r.intent_id if r.variant != "hard_negative" else r.pair_id.removeprefix("hn_") for r in reqs
    }  # type: ignore[union-attr]
    assert base_intents <= {f"t{i}" for i in range(20)}  # test split only, rejected excluded
    mix = Counter(r.variant for r in reqs)
    assert mix["canonical"] / 5000 == pytest.approx(0.5, abs=0.03)
    assert mix["paraphrase"] / 5000 == pytest.approx(0.4, abs=0.03)
    assert mix["hard_negative"] / 5000 == pytest.approx(0.1, abs=0.02)
    hn = [r for r in reqs if r.variant == "hard_negative"]
    assert all(r.intent_id == f"hn:{r.pair_id}" and r.text.startswith("hard negative of") for r in hn)
    para = [r for r in reqs if r.variant == "paraphrase"]
    assert all(r.text == f"paraphrase of {r.intent_id}" for r in para)
    # Zipf skew: most popular intent ≈ w[0] share, far above uniform
    pop = Counter(r.intent_id if r.variant != "hard_negative" else r.pair_id[3:] for r in reqs)  # type: ignore[index]
    top_share = pop.most_common(1)[0][1] / 5000
    assert top_share == pytest.approx(zipf_weights(20, 1.1)[0], abs=0.03) and top_share > 3 / 20
    # Poisson arrivals: increasing, mean gap ≈ 6 s
    t = np.array([r.t_arrival_s for r in reqs])
    assert np.all(np.diff(t) >= 0)
    assert np.mean(np.diff(t)) == pytest.approx(6.0, rel=0.08)


def test_traffic_deterministic_and_fallback(tmp_path: Path) -> None:
    qs, pairs = _dataset()
    a = generate_traffic(qs, pairs, n=300, seed=3)
    assert a == generate_traffic(qs, pairs, n=300, seed=3)
    assert a != generate_traffic(qs, pairs, n=300, seed=4)
    save_traffic(a, tmp_path / "traffic_3.jsonl")
    assert load_traffic(tmp_path / "traffic_3.jsonl") == a
    no_pairs = generate_traffic(qs, [], n=200, seed=1)
    assert {r.variant for r in no_pairs} == {"canonical"}
    with pytest.raises(ValueError):
        generate_traffic([q for q in qs if q.split == "train"], pairs, n=10)


# --------------------------------------------------------------------------- threshold tuning
def test_pr_curve_and_choose_tau() -> None:
    scores = [0.99, 0.97, 0.95, 0.93, 0.90, 0.85, 0.80]
    labels = [1, 1, 1, 0, 1, 0, 0]
    c = pr_curve(scores, labels)
    assert list(c.columns) == ["tau", "precision", "recall", "f1", "n_pred_pos"]
    row = c[c["tau"] == 0.95].iloc[0]
    assert row["precision"] == 1.0 and row["recall"] == 0.75 and row["n_pred_pos"] == 3
    row = c[c["tau"] == 0.90].iloc[0]
    assert row["precision"] == pytest.approx(0.8) and row["recall"] == 1.0
    assert choose_tau(c, 0.98) == pytest.approx(0.95)
    assert choose_tau(c, 0.75) == pytest.approx(0.90)
    never = choose_tau(pr_curve([0.9, 0.8], [0, 0]), 0.98)
    assert never > 0.9
    grid = pr_curve(scores, labels, taus=[0.5, 1.0])
    assert grid["n_pred_pos"].tolist() == [7, 0] and np.isnan(grid["precision"].iloc[1])
    assert curve_at(c, 0.94)["precision"] == 1.0


async def test_score_pairs_joint_choice_and_plot(tmp_path: Path) -> None:
    pairs = [
        make_pair("p1", "q1", "how do i create a pvc", 1, a="how do i create a pvc please"),
        make_pair("p2", "q1", "how do i delete a pvc", 0, a="how do i create a pvc"),
        make_pair("p3", "q2", "list all pods", 1, a="list all the pods"),
        make_pair("p4", "q2", "something unrelated entirely", 0, a="list pods"),
    ]
    verifier = FakeVerifier(default=0.9, mapping={("how do i create a pvc", "how do i delete a pvc"): 0.05})
    emb = FakeEmbedder()

    async def embed_sim(texts: list[str]) -> np.ndarray:
        return await emb.embed(texts, "similarity")

    df = await score_pairs(pairs, embed_sim, verifier, batch_size=2)
    assert list(df["pair_id"]) == ["p1", "p2", "p3", "p4"]
    assert df["cosine"].between(-1.0001, 1.0001).all()
    assert df.loc[1, "verifier"] == 0.05 and df.loc[0, "verifier"] == 0.9
    # the hard negative is close in cosine; only the verifier separates it
    cos_only = choose_tau(pr_curve(df["cosine"], df["label"]), 0.98)
    assert cos_only > df.loc[1, "cosine"]
    best = joint_choice(df, 0.98, taus=[0.0, 0.5, 0.9], vthresholds=[0.0, 0.5])
    assert best["feasible"] == 1.0 and best["precision"] == 1.0 and best["recall"] == 1.0
    assert best["verifier_threshold"] == 0.5
    no_ver = await score_pairs(pairs, embed_sim, None)
    assert no_ver["verifier"].isna().all()
    out = plot_pr({"qqp": pr_curve(df["cosine"], df["label"]), "k8s": pr_curve(df["cosine"], df["label"])},
                  tmp_path / "pr.png", chosen={"qqp": 0.9}, min_precision=0.98)  # fmt: skip
    assert out.exists() and out.stat().st_size > 1000
