from __future__ import annotations

import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import cohen_kappa_score

from eval.human_labels import HumanLabel, LabelItem, agreement, item_id, items_from_recordings, label_items
from eval.judge import JudgeVerdict
from eval.recording import RecordingStore
from eval.stats import bootstrap_ci, cohen_kappa, p95, paired_bootstrap_diff, percentile
from tests.eval.conftest import make_question, make_request
from tokenwise.core.models import ChatMessage, LLMRequest, LLMResponse


def test_bootstrap_ci_contains_truth() -> None:
    rng = np.random.default_rng(42)
    covered = 0
    for trial in range(40):
        x = rng.normal(loc=3.0, scale=2.0, size=100)
        point, lo, hi = bootstrap_ci(x, n=2000, seed=trial)
        assert lo <= point <= hi
        covered += lo <= 3.0 <= hi
    assert covered >= 34  # ~95% nominal coverage


def test_bootstrap_generic_stat_and_edges() -> None:
    x = np.arange(1000, dtype=float)
    pt, lo, hi = bootstrap_ci(x, stat=p95, n=500)
    assert pt == pytest.approx(np.percentile(x, 95)) and lo < pt < hi
    _, lo2, hi2 = bootstrap_ci(x, stat=lambda v: float(np.median(v)), n=200)  # non-vectorized stat
    assert lo2 < 500 < hi2
    assert all(math.isnan(v) for v in bootstrap_ci([]))
    assert bootstrap_ci([2.0]) == (2.0, 2.0, 2.0)
    assert bootstrap_ci([1.0, 2.0, 3.0], seed=1) == bootstrap_ci([1.0, 2.0, 3.0], seed=1)


def test_paired_bootstrap_diff() -> None:
    rng = np.random.default_rng(0)
    base = rng.normal(size=200)
    a = {i: float(base[i] + 0.5 + rng.normal(scale=0.1)) for i in range(200)}
    b = {i: float(base[i]) for i in range(200)}
    b["extra"] = 100.0  # unpaired ids are ignored
    d = paired_bootstrap_diff(a, b, n=2000)
    assert d.n == 200 and d.lo < 0.5 < d.hi and d.p_value < 0.01
    same = paired_bootstrap_diff(b, b, n=500)
    assert same.point == 0.0 and same.p_value == 1.0


@pytest.mark.parametrize("weights", [None, "linear", "quadratic"])
def test_kappa_matches_sklearn(weights: str | None) -> None:
    rng = np.random.default_rng(1)
    a = rng.integers(1, 6, size=80).tolist()
    b = [min(5, max(1, x + int(rng.integers(-1, 2)))) for x in a]
    assert cohen_kappa(a, b, weights=weights) == pytest.approx(cohen_kappa_score(a, b, weights=weights))  # type: ignore[arg-type]
    bools_a = [x >= 4 for x in a]
    bools_b = [x >= 4 for x in b]
    assert cohen_kappa(bools_a, bools_b) == pytest.approx(cohen_kappa_score(bools_a, bools_b))


def test_percentile() -> None:
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert math.isnan(percentile([], 50))


def _label(iid: str, c: int, f: int = 5) -> HumanLabel:
    return HumanLabel(item_id=iid, correctness=c, faithfulness=f, labeled_at=datetime(2026, 1, 1, tzinfo=UTC))


def test_agreement() -> None:
    human = [_label("a", 5), _label("b", 4), _label("c", 2), _label("d", 1), _label("e", 3), _label("x", 5)]
    judge = {
        "a": JudgeVerdict(correctness=5, faithfulness=5),
        "b": JudgeVerdict(correctness=5, faithfulness=5),
        "c": JudgeVerdict(correctness=2, faithfulness=5),
        "d": JudgeVerdict(correctness=3, faithfulness=5),
        "e": JudgeVerdict(correctness=3, faithfulness=5),
        "x": JudgeVerdict(parse_ok=False),  # excluded
    }
    r = agreement(human, judge)
    assert r["n"] == 5
    assert r["exact_pct"] == pytest.approx(60.0) and r["within1_pct"] == pytest.approx(80.0)
    h, j = [5, 4, 2, 1, 3], [5, 5, 2, 3, 3]
    assert r["kappa_quadratic"] == pytest.approx(
        cohen_kappa_score(h, j, weights="quadratic", labels=[1, 2, 3, 4, 5])
    )
    assert r["kappa_binary"] == pytest.approx(1.0)
    assert agreement([], judge)["n"] == 0


def test_label_items_interactive_and_sampling(tmp_path: Path) -> None:
    items = [
        LabelItem(
            item_id=f"i{k}", qid=f"q{k}", model="m", question="Q?", reference="R", answer="A", sources=["s"]
        )
        for k in range(3)
    ]
    inputs = iter(["5", "4", "", "9", "2", "3", "note", "q"])
    labels = label_items(items, existing=[], input_fn=lambda _p: next(inputs), print_fn=lambda _s: None)
    assert [(lab.item_id, lab.correctness, lab.faithfulness, lab.notes) for lab in labels] == [
        ("i0", 5, 4, ""), ("i1", 2, 3, "note")]  # fmt: skip
    # already-labelled items are skipped
    again = label_items(items, existing=labels, input_fn=lambda _p: "q", print_fn=lambda _s: None)
    assert len(again) == 2

    store = RecordingStore(tmp_path / "r.sqlite")
    q = make_question("q1")
    content = 'Answer.\n<doc n="1" title="T" url="u">\nctx text\n</doc>\nQuestion: ' + q.question
    req = LLMRequest(
        model="gpt-oss-120b", reasoning_effort="medium", messages=(ChatMessage(role="user", content=content),)
    )
    store.record(req, LLMResponse(text="the answer [1]", model="gpt-oss-120b", provider="fake"), "q1")
    store.record(
        make_request("other", model="gpt-oss-120b", effort="low"),
        LLMResponse(text="x", model="m", provider="f"),
        "q1",
    )
    got = items_from_recordings(store, [q], "gpt-oss-120b", "medium")
    assert len(got) == 1 and got[0].answer == "the answer [1]" and got[0].sources == ["ctx text"]
    assert got[0].item_id == item_id("q1", "gpt-oss-120b", "medium")
    store.close()
