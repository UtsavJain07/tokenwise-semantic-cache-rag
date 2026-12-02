"""Human review of generated questions and pairs.

  uv run python -m eval.review --auto            # heuristic pre-filter: flagged → rejected (with notes)
  uv run python -m eval.review                   # interactive: questions
  uv run python -m eval.review --pairs           # interactive: pairs
Keys: [a]ccept  [e]dit  [r]eject  [s]kip  [q]uit (progress is saved after every decision).
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Callable, Sequence
from pathlib import Path

from eval.datasets import CachePair, EvalQuestion, Passage, read_jsonl, write_jsonl
from tokenwise.core.textutil import normalize_query

InputFn = Callable[[str], str]
PrintFn = Callable[[str], None]

_META_REF = re.compile(
    r"\b(passage|the text|this text|above|below|the document|this document|this section|this page|"
    r"the excerpt|the snippet|according to the|mentioned in)\b",
    re.IGNORECASE,
)


def auto_flags(q: EvalQuestion, seen: set[str]) -> list[str]:
    """Reasons a question looks unusable. Mutates `seen` (normalized questions so far)."""
    flags: list[str] = []
    text = q.question.strip()
    if _META_REF.search(text):
        flags.append("meta_reference")
    if len(text) < 15 or len(text.split()) < 4:
        flags.append("too_short")
    if "?" not in text:
        flags.append("no_question_mark")
    if len(q.reference_answer.strip()) < 15:
        flags.append("short_reference")
    n = normalize_query(text)
    if n in seen:
        flags.append("duplicate")
    seen.add(n)
    return flags


def auto_review(questions: Sequence[EvalQuestion]) -> tuple[list[EvalQuestion], int]:
    """Reject flagged *pending* questions (notes = reasons); reviewed ones are left untouched."""
    seen: set[str] = set()
    out: list[EvalQuestion] = []
    n_flagged = 0
    for q in questions:
        flags = auto_flags(q, seen)
        if q.status == "pending" and flags:
            n_flagged += 1
            q = q.model_copy(update={"status": "rejected", "notes": "auto: " + ",".join(flags)})
        out.append(q)
    return out, n_flagged


def auto_review_pairs(pairs: Sequence[CachePair]) -> tuple[list[CachePair], int]:
    seen: set[tuple[str, str]] = set()
    out: list[CachePair] = []
    n = 0
    for p in pairs:
        key = (normalize_query(p.a), normalize_query(p.b))
        flags = []
        if key[0] == key[1]:
            flags.append("identical")
        if key in seen:
            flags.append("duplicate")
        if len(p.b.split()) < 3:
            flags.append("too_short")
        seen.add(key)
        if p.status == "pending" and flags:
            n += 1
            p = p.model_copy(update={"status": "rejected", "notes": "auto: " + ",".join(flags)})
        out.append(p)
    return out, n


def _ask(input_fn: InputFn, prompt: str) -> str:
    while True:
        k = input_fn(prompt).strip().lower()[:1]
        if k in {"a", "e", "r", "s", "q"}:
            return k


def review_questions(
    questions: list[EvalQuestion],
    input_fn: InputFn = input,
    print_fn: PrintFn = print,
    passages: dict[str, Passage] | None = None,
    save: Callable[[list[EvalQuestion]], None] | None = None,
) -> list[EvalQuestion]:
    """Interactive loop over pending questions. Returns the updated list (also passed to `save` after each)."""
    pending = [i for i, q in enumerate(questions) if q.status == "pending"]
    for n, i in enumerate(pending, start=1):
        q = questions[i]
        print_fn(f"\n[{n}/{len(pending)}] {q.qid}  ({q.difficulty})  {q.source_title}  {q.source_url}")
        if passages and q.passage_id in passages:
            print_fn("--- passage ---\n" + passages[q.passage_id].text.strip()[:2500])
        print_fn(f"Q: {q.question}\nA: {q.reference_answer}")
        k = _ask(input_fn, "[a]ccept [e]dit [r]eject [s]kip [q]uit > ")
        if k == "q":
            break
        if k == "s":
            continue
        if k == "a":
            q = q.model_copy(update={"status": "accepted"})
        elif k == "r":
            q = q.model_copy(update={"status": "rejected", "notes": "human"})
        elif k == "e":
            new_q = input_fn("new question (blank = keep): ").strip() or q.question
            new_a = input_fn("new reference answer (blank = keep): ").strip() or q.reference_answer
            new_d = input_fn("difficulty f/p/r (blank = keep): ").strip().lower()[:1]
            diff = {"f": "factual", "p": "procedural", "r": "reasoning"}.get(new_d, q.difficulty)
            q = q.model_copy(
                update={"question": new_q, "reference_answer": new_a, "difficulty": diff, "status": "edited"}
            )
        questions[i] = q
        if save:
            save(questions)
    return questions


def review_pairs(
    pairs: list[CachePair],
    input_fn: InputFn = input,
    print_fn: PrintFn = print,
    save: Callable[[list[CachePair]], None] | None = None,
) -> list[CachePair]:
    pending = [i for i, p in enumerate(pairs) if p.status == "pending"]
    for n, i in enumerate(pending, start=1):
        p = pairs[i]
        verdict = "SAME intent (should hit)" if p.label == 1 else "DIFFERENT intent (must NOT hit)"
        print_fn(f"\n[{n}/{len(pending)}] {p.pair_id} {p.kind}: claimed {verdict}\n  A: {p.a}\n  B: {p.b}")
        k = _ask(input_fn, "[a]ccept [e]dit B [r]eject [s]kip [q]uit > ")
        if k == "q":
            break
        if k == "s":
            continue
        if k == "a":
            p = p.model_copy(update={"status": "accepted"})
        elif k == "r":
            p = p.model_copy(update={"status": "rejected", "notes": "human"})
        elif k == "e":
            new_b = input_fn("new B (blank = keep): ").strip() or p.b
            flip = input_fn("flip label? y/N: ").strip().lower().startswith("y")
            label = (1 - p.label) if flip else p.label
            kind = p.kind
            if flip and kind in ("paraphrase", "hard_negative"):
                kind = "paraphrase" if label == 1 else "hard_negative"
            p = p.model_copy(update={"b": new_b, "label": label, "kind": kind, "status": "edited"})
        pairs[i] = p
        if save:
            save(pairs)
    return pairs


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eval.review")
    ap.add_argument("--questions", type=Path, default=Path("data/eval/questions.jsonl"))
    ap.add_argument("--passages", type=Path, default=Path("data/eval/passages.jsonl"))
    ap.add_argument("--pairs", nargs="?", const=Path("data/eval/pairs.jsonl"), type=Path, default=None)
    ap.add_argument("--auto", action="store_true", help="heuristic pre-filter only (no prompts)")
    args = ap.parse_args(argv)

    if args.pairs is not None:
        pairs = read_jsonl(args.pairs, CachePair)
        if args.auto:
            pairs, n = auto_review_pairs(pairs)
            write_jsonl(args.pairs, pairs)
            print(f"auto-rejected {n} of {len(pairs)} pairs")
            return 0
        review_pairs(pairs, save=lambda ps: write_jsonl(args.pairs, ps))
        _summary(pairs)
        return 0

    qs = read_jsonl(args.questions, EvalQuestion)
    if args.auto:
        qs, n = auto_review(qs)
        write_jsonl(args.questions, qs)
        print(f"auto-rejected {n} of {len(qs)} questions")
        return 0
    passages = {p.passage_id: p for p in read_jsonl(args.passages, Passage)}
    review_questions(qs, passages=passages, save=lambda xs: write_jsonl(args.questions, xs))
    _summary(qs)
    return 0


def _summary(items: Sequence[EvalQuestion] | Sequence[CachePair]) -> None:
    counts: dict[str, int] = {}
    for it in items:
        counts[it.status] = counts.get(it.status, 0) + 1
    print("status counts:", counts)


if __name__ == "__main__":
    raise SystemExit(main())
