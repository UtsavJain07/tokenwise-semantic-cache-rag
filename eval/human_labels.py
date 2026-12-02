"""Human labels for ~50 answers, and judge↔human agreement (exact %, ±1 %, Cohen's kappa).

  uv run python -m eval.human_labels sample --model gpt-oss-120b --effort medium --n 50   # → label_items.jsonl
  uv run python -m eval.human_labels label                                                 # interactive
  uv run python -m eval.human_labels agree --verdicts results/judge/verdicts.jsonl

You label blind: judge scores are never shown while labelling.
"""

from __future__ import annotations

import argparse
import random
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field

from eval.datasets import EvalQuestion, read_jsonl, write_jsonl
from eval.judge import JudgeVerdict, VerdictRecord, context_from_request
from eval.recording import RecordingStore
from eval.stats import cohen_kappa

DEFAULT_ITEMS = Path("data/eval/label_items.jsonl")
DEFAULT_LABELS = Path("data/eval/human_labels.jsonl")


def item_id(intent_id: str, model: str, effort: str | None) -> str:
    return f"{intent_id}|{model}|{effort or '-'}"


class LabelItem(BaseModel):
    item_id: str
    qid: str
    model: str
    effort: str | None = None
    question: str
    reference: str
    answer: str
    sources: list[str] = []


class HumanLabel(BaseModel):
    item_id: str
    correctness: int = Field(ge=1, le=5)
    faithfulness: int = Field(ge=1, le=5)
    notes: str = ""
    labeled_at: datetime


def items_from_recordings(
    store: RecordingStore,
    questions: Sequence[EvalQuestion],
    model: str,
    effort: str | None,
    n: int = 50,
    seed: int = 0,
    purpose: str = "answer",
) -> list[LabelItem]:
    """Sample recorded answers (one per question intent) for labelling; context parsed from the request."""
    qs = {q.qid: q for q in questions}
    items: list[LabelItem] = []
    seen: set[str] = set()
    for rec in store.iterate(model=model, purpose=purpose):
        if rec.request.reasoning_effort != effort or rec.intent_id not in qs or rec.intent_id in seen:
            continue
        seen.add(rec.intent_id)
        q = qs[rec.intent_id]
        items.append(
            LabelItem(
                item_id=item_id(q.qid, model, effort),
                qid=q.qid,
                model=model,
                effort=effort,
                question=q.question,
                reference=q.reference_answer,
                answer=rec.response.text,
                sources=context_from_request(rec.request),
            )
        )
    items.sort(key=lambda it: it.item_id)
    random.Random(seed).shuffle(items)
    return items[:n]


def _ask_score(input_fn: Callable[[str], str], prompt: str) -> int | None:
    while True:
        s = input_fn(prompt).strip().lower()
        if s in {"q", "quit"}:
            return None
        if s in {"1", "2", "3", "4", "5"}:
            return int(s)


def label_items(
    items: Sequence[LabelItem],
    existing: Sequence[HumanLabel] = (),
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[[str], None] = print,
    save: Callable[[list[HumanLabel]], None] | None = None,
    max_source_chars: int = 1500,
) -> list[HumanLabel]:
    labels = list(existing)
    done = {lab.item_id for lab in labels}
    todo = [it for it in items if it.item_id not in done]
    for i, it in enumerate(todo, start=1):
        print_fn(f"\n===== [{i}/{len(todo)}] {it.item_id}")
        print_fn(f"QUESTION:  {it.question}\nREFERENCE: {it.reference}\n--- ANSWER ---\n{it.answer}")
        for n, s in enumerate(it.sources, start=1):
            print_fn(f"--- source [{n}] ---\n{s[:max_source_chars]}")
        c = _ask_score(input_fn, "correctness 1-5 (q = quit) > ")
        if c is None:
            break
        f = _ask_score(input_fn, "faithfulness 1-5 (q = quit) > ")
        if f is None:
            break
        notes = input_fn("notes (optional) > ").strip()
        labels.append(
            HumanLabel(
                item_id=it.item_id, correctness=c, faithfulness=f, notes=notes, labeled_at=datetime.now(UTC)
            )
        )
        if save:
            save(labels)
    return labels


def agreement(
    human: Mapping[str, HumanLabel] | Sequence[HumanLabel],
    judge: Mapping[str, JudgeVerdict],
    field: str = "correctness",
    pass_threshold: int = 4,
) -> dict[str, float]:
    """Agreement on `field` over items both labelled and parsed by the judge:
    exact_pct, within1_pct, kappa_quadratic (1-5 scale), kappa_binary (score >= pass_threshold)."""
    hmap = {h.item_id: h for h in human} if not isinstance(human, Mapping) else dict(human)
    ids = sorted(i for i in hmap if i in judge and judge[i].parse_ok and getattr(judge[i], field) is not None)
    if not ids:
        return {"n": 0, "exact_pct": float("nan"), "within1_pct": float("nan"),
                "kappa_quadratic": float("nan"), "kappa_binary": float("nan")}  # fmt: skip
    h = [int(getattr(hmap[i], field)) for i in ids]
    j = [int(getattr(judge[i], field)) for i in ids]
    n = len(ids)
    return {
        "n": n,
        "exact_pct": 100.0 * sum(a == b for a, b in zip(h, j, strict=True)) / n,
        "within1_pct": 100.0 * sum(abs(a - b) <= 1 for a, b in zip(h, j, strict=True)) / n,
        "kappa_quadratic": cohen_kappa(h, j, weights="quadratic", labels=[1, 2, 3, 4, 5]),
        "kappa_binary": cohen_kappa(
            [a >= pass_threshold for a in h], [b >= pass_threshold for b in j], labels=[False, True]
        ),
    }


def verdicts_by_item(records: Sequence[VerdictRecord]) -> dict[str, JudgeVerdict]:
    return {item_id(r.intent_id, r.model, r.effort): r.verdict for r in records}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eval.human_labels")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("sample")
    p.add_argument("--recordings", type=Path, default=Path("results/recordings.sqlite"))
    p.add_argument("--questions", type=Path, default=Path("data/eval/questions.jsonl"))
    p.add_argument("--model", default="gpt-oss-120b")
    p.add_argument("--effort", default="medium")
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=DEFAULT_ITEMS)
    p = sub.add_parser("label")
    p.add_argument("--items", type=Path, default=DEFAULT_ITEMS)
    p.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    p = sub.add_parser("agree")
    p.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    p.add_argument("--verdicts", type=Path, default=Path("results/judge/verdicts.jsonl"))
    args = ap.parse_args(argv)

    if args.cmd == "sample":
        store = RecordingStore(args.recordings)
        qs = read_jsonl(args.questions, EvalQuestion)
        effort = None if args.effort in ("", "none", "-") else args.effort
        items = items_from_recordings(store, qs, args.model, effort, args.n, args.seed)
        write_jsonl(args.out, items)
        print(f"wrote {len(items)} items → {args.out}")
    elif args.cmd == "label":
        items = read_jsonl(args.items, LabelItem)
        existing = read_jsonl(args.labels, HumanLabel)
        labels = label_items(items, existing, save=lambda ls: write_jsonl(args.labels, ls))
        print(f"{len(labels)} labels in {args.labels}")
    elif args.cmd == "agree":
        human = read_jsonl(args.labels, HumanLabel)
        judge = verdicts_by_item(read_jsonl(args.verdicts, VerdictRecord))
        for fld in ("correctness", "faithfulness"):
            a = agreement(human, judge, field=fld)
            print(fld, {k: round(v, 3) if isinstance(v, float) else v for k, v in a.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
