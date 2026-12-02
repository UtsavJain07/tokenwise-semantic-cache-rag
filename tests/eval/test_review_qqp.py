from __future__ import annotations

from pathlib import Path

import pytest

from eval import qqp
from eval.datasets import CachePair, read_jsonl
from eval.review import auto_review, auto_review_pairs, review_pairs, review_questions
from tests.eval.conftest import make_pair, make_question


def test_auto_review_flags() -> None:
    qs = [
        make_question("ok", status="pending", question="How do I set a memory limit for a container?"),
        make_question("meta", status="pending", question="According to the passage, what is a Pod?"),
        make_question("short", status="pending", question="Pods?"),
        make_question("nomark", status="pending", question="Explain how kubelet garbage collection works"),
        make_question("dup", status="pending", question="how do I set a memory limit for a container"),
        make_question("kept", status="accepted", question="Above, what is it"),  # reviewed → untouched
    ]
    out, n = auto_review(qs)
    status = {q.qid: q.status for q in out}
    assert status == {"ok": "pending", "meta": "rejected", "short": "rejected", "nomark": "rejected",
                      "dup": "rejected", "kept": "accepted"}  # fmt: skip
    assert n == 4
    notes = {q.qid: q.notes for q in out}
    assert (
        "meta_reference" in notes["meta"]
        and "duplicate" in notes["dup"]
        and "no_question_mark" in notes["nomark"]
    )


def test_interactive_review_questions() -> None:
    qs = [make_question(f"q{i}", status="pending") for i in range(5)]
    inputs = iter(["a", "x", "r", "e", "Better question?", "", "p", "s", "q"])
    saved: list[int] = []
    out = review_questions(qs, input_fn=lambda _p: next(inputs), print_fn=lambda _s: None,
                           save=lambda xs: saved.append(len(xs)))  # fmt: skip
    assert [q.status for q in out] == ["accepted", "rejected", "edited", "pending", "pending"]
    assert out[2].question == "Better question?" and out[2].difficulty == "procedural"
    assert out[2].reference_answer == "Feature q2 works by doing the documented thing."
    assert len(saved) == 3


def test_interactive_review_pairs_flip() -> None:
    ps = [make_pair("p1", "q1", "delete a pvc?", 1), make_pair("p2", "q1", "ok", 0)]
    inputs = iter(["e", "", "y", "a"])
    out = review_pairs(ps, input_fn=lambda _p: next(inputs), print_fn=lambda _s: None)
    assert out[0].label == 0 and out[0].kind == "hard_negative" and out[0].status == "edited"
    assert out[1].status == "accepted"
    ps2, n = auto_review_pairs([make_pair("x", "q", "same", 1, a="same"), make_pair("y", "q", "a b c d", 1)])
    assert n == 1 and ps2[0].status == "rejected"


def _fake_rows(n_pos: int, n_neg: int) -> object:
    from datasets import Dataset

    rows = {"question1": [], "question2": [], "label": [], "idx": []}
    for i in range(n_pos + n_neg):
        rows["question1"].append(f"question one {i}?")
        rows["question2"].append(f"question two {i}?")
        rows["label"].append(1 if i < n_pos else 0)
        rows["idx"].append(i)
    rows["question1"].append("")  # empty rows are dropped
    rows["question2"].append("x")
    rows["label"].append(1)
    rows["idx"].append(9999)
    return Dataset.from_dict(rows)


def test_load_qqp_mocked(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[tuple] = []

    def fake_load_dataset(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        calls.append((args, kwargs))
        return _fake_rows(300, 700)

    monkeypatch.setattr(qqp, "load_dataset", fake_load_dataset)
    cache = tmp_path / "qqp.jsonl"
    pairs = qqp.load_qqp(n=400, seed=0, cache_path=cache)
    assert calls[0][0] == ("parquet",)
    assert (
        calls[0][1]["data_files"] == {"validation": qqp.QQP_PARQUET} and calls[0][1]["split"] == "validation"
    )
    assert len(pairs) == 400 and sum(p.label for p in pairs) == 200
    tune = [p for p in pairs if p.split == "qqp_tune"]
    assert len(tune) == 200 and sum(p.label for p in tune) == 100
    assert all(p.kind == "qqp" and p.qid is None and p.a for p in pairs)
    assert "qqp_9999" not in {p.pair_id for p in pairs}
    assert read_jsonl(cache, CachePair) == pairs
    # cached: no second load
    again = qqp.load_qqp(n=400, seed=0, cache_path=cache)
    assert again == pairs and len(calls) == 1
    # deterministic
    other = qqp.load_qqp(n=400, seed=0, cache_path=None)
    assert [p.pair_id for p in other] == [p.pair_id for p in pairs]


@pytest.mark.integration
def test_load_qqp_real_download(tmp_path: Path) -> None:
    """Downloads the ~9 MB GLUE QQP validation parquet once (cached under .cache/huggingface)."""
    pairs = qqp.load_qqp(n=4000, seed=0, cache_path=tmp_path / "qqp.jsonl")
    assert len(pairs) == 4000
    assert sum(p.label for p in pairs) == 2000
    assert sum(p.split == "qqp_test" for p in pairs) == 2000
