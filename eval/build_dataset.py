"""Build the eval datasets: passages → questions → paraphrase / hard-negative pairs → train/test split.

All LLM calls go through `RecordingLLMClient` in the CLI, so re-running a step never spends quota twice.

CLI (run from the project root):
  uv run python -m eval.build_dataset passages  --n 240
  uv run python -m eval.build_dataset questions [--limit 8]          # gemini-3.5-flash-lite, 4 passages/call
  uv run python -m eval.review --auto && uv run python -m eval.review  # human review
  uv run python -m eval.build_dataset split
  uv run python -m eval.build_dataset pairs --n-questions 80
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import random
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ValidationError, field_validator

from eval.datasets import (
    DIFFICULTIES,
    CachePair,
    Difficulty,
    EvalQuestion,
    Passage,
    read_jsonl,
    write_jsonl,
)
from tokenwise.core.errors import ParseError
from tokenwise.core.hashing import sha256_hex
from tokenwise.core.models import ChatMessage, LLMRequest
from tokenwise.core.protocols import LLMClient
from tokenwise.core.textutil import extract_json, normalize_query

log = logging.getLogger(__name__)

RETRY_SUFFIX = "\n\nReturn ONLY the JSON object, with no other text, no markdown and no code fences."

QUESTION_PROMPT = """You are building an evaluation set for a question-answering assistant that answers \
questions using the official Kubernetes documentation.

For EACH passage below, write exactly ONE question that a real Kubernetes user might type into a chat \
assistant, plus a reference answer.

Rules:
- The question must be answerable ONLY from that passage, and the reference answer must use only facts \
stated in that passage.
- Write it the way a real user would ask. NEVER mention "the passage", "the text", "the document", \
"the documentation", "above", "this page" or "this section". The question must make sense on its own: \
name the Kubernetes object, field or feature explicitly.
- Use the requested difficulty if the passage supports it; otherwise pick the closest one and report it:
  - factual: a specific fact, default value, field name, limit or definition.
  - procedural: how to do something (steps, commands, manifest fields to set).
  - reasoning: why / when / what happens if, or combining two facts from the passage.
- The reference answer: 1-4 sentences, self-contained and precise (keep exact field names, commands and values).
- If a passage has nothing a user would ask about, return an empty "question" for it.

Return ONLY a JSON object of this form:
{{"items": [{{"passage_id": "P1", "difficulty": "factual", "question": "...", "reference_answer": "..."}}]}}

{passages}"""

PAIRS_PROMPT = """You are building a test set for a semantic cache in front of a Kubernetes documentation \
assistant. The cache may reuse a stored answer ONLY when two questions have the same intent (the same \
correct answer).

For EACH question below write:
- {n_p} paraphrases: the SAME intent and the same correct answer, worded the way different real users would \
(vary wording, word order, formality and length; terse search-style queries; common abbreviations such as \
k8s, PVC, HPA, ns).
- {n_h} hard negatives: questions on the SAME topic with HEAVY word overlap, that a naive similarity search \
would confuse with the original, but with a DIFFERENT intent and a DIFFERENT correct answer. Change exactly \
one meaningful thing: the action (create vs delete, enable vs disable, increase vs decrease, list vs describe), \
the object (Deployment vs StatefulSet, Pod vs Node, ConfigMap vs Secret), the scope (namespace vs cluster), \
or add a negation / condition.

Return ONLY a JSON object of this form:
{{"items": [{{"id": "Q1", "paraphrases": ["..."], "hard_negatives": ["..."]}}]}}

{questions}"""


# --------------------------------------------------------------------------- parsing models
def _norm_difficulty(v: Any) -> str:
    s = str(v).strip().lower()
    return {"fact": "factual", "procedure": "procedural", "how-to": "procedural", "why": "reasoning"}.get(
        s, s
    )


class _QItem(BaseModel):
    passage_id: str
    difficulty: Difficulty = "factual"
    question: str = ""
    reference_answer: str = ""

    @field_validator("difficulty", mode="before")
    @classmethod
    def _d(cls, v: Any) -> str:
        return _norm_difficulty(v)


class _QBatch(BaseModel):
    items: list[_QItem]


class _PItem(BaseModel):
    id: str
    paraphrases: list[str] = []
    hard_negatives: list[str] = []


class _PBatch(BaseModel):
    items: list[_PItem]


def _parse_batch(raw: str, model: type[BaseModel], aliases: Sequence[str]) -> Any:
    obj = extract_json(raw)
    if "items" not in obj:
        for a in aliases:
            if a in obj:
                obj = {"items": obj[a]}
                break
    return model.model_validate(obj)


def _batches(seq: Sequence[Any], size: int) -> list[Sequence[Any]]:
    size = max(1, size)
    return [seq[i : i + size] for i in range(0, len(seq), size)]


async def _call_json(
    llm: LLMClient,
    model: str,
    prompt: str,
    parse_model: type[BaseModel],
    aliases: Sequence[str],
    max_tokens: int,
    temperature: float,
) -> Any | None:
    """One call + one retry with a stricter suffix. Returns the parsed batch or None."""
    for attempt, content in enumerate((prompt, prompt + RETRY_SUFFIX)):
        req = LLMRequest(
            model=model,
            messages=(ChatMessage(role="user", content=content),),
            max_tokens=max_tokens,
            temperature=temperature,
            response_format="json",
            purpose="datagen",
        )
        resp = await llm.complete(req)
        try:
            return _parse_batch(resp.text, parse_model, aliases)
        except (ParseError, ValidationError) as e:
            log.warning("datagen parse failed (attempt %d): %s", attempt + 1, str(e)[:200])
    return None


# --------------------------------------------------------------------------- questions
def _passage_block(i: int, p: Passage, difficulty: str) -> str:
    return f'<passage id="P{i}" title="{p.title}" difficulty="{difficulty}">\n{p.text.strip()}\n</passage>'


def question_id(passage_id: str, question: str) -> str:
    return "q_" + sha256_hex(passage_id, normalize_query(question))[:12]


async def generate_questions(
    passages: Sequence[Passage],
    llm: LLMClient,
    model: str,
    per_call: int = 4,
    *,
    max_tokens: int = 2048,
    temperature: float = 0.3,
) -> list[EvalQuestion]:
    """One call per batch of `per_call` passages → one question per passage (status pending).
    Requested difficulties rotate factual → procedural → reasoning across passages for a balanced mix."""
    out: list[EvalQuestion] = []
    gidx = 0
    for batch in _batches(list(passages), per_call):
        wanted: dict[str, tuple[Passage, str]] = {}
        blocks = []
        for i, p in enumerate(batch, start=1):
            d = DIFFICULTIES[gidx % len(DIFFICULTIES)]
            gidx += 1
            wanted[f"P{i}"] = (p, d)
            blocks.append(_passage_block(i, p, d))
        prompt = QUESTION_PROMPT.format(passages="\n\n".join(blocks))
        parsed = await _call_json(llm, model, prompt, _QBatch, ("questions",), max_tokens, temperature)
        if parsed is None:
            log.warning("skipping batch of %d passages: unparseable output", len(batch))
            continue
        seen: set[str] = set()
        for it in parsed.items:
            key = it.passage_id.strip()
            if not key.startswith("P"):
                key = f"P{key}"
            if key not in wanted or key in seen:
                continue
            q, ref = it.question.strip(), it.reference_answer.strip()
            if not q or not ref:
                continue
            seen.add(key)
            p, _ = wanted[key]
            out.append(
                EvalQuestion(
                    qid=question_id(p.passage_id, q),
                    question=q,
                    reference_answer=ref,
                    source_doc_id=p.doc_id,
                    source_char_start=p.char_start,
                    source_char_end=p.char_end,
                    source_title=p.title,
                    source_url=p.url,
                    difficulty=it.difficulty,
                    generator_model=model,
                    passage_id=p.passage_id,
                )
            )
    return out


# --------------------------------------------------------------------------- pairs
def pair_id(qid: str, kind: str, text: str) -> str:
    prefix = {"paraphrase": "pp_", "hard_negative": "hn_"}.get(kind, "x_")
    return prefix + sha256_hex(qid, kind, normalize_query(text))[:12]


def _pair_split(q: EvalQuestion) -> Literal["train", "test"]:
    return "test" if q.split == "test" else "train"


async def generate_pairs(
    questions: Sequence[EvalQuestion],
    llm: LLMClient,
    model: str,
    n_paraphrases: int = 3,
    n_hard_negatives: int = 2,
    *,
    per_call: int = 5,
    max_tokens: int = 2048,
    temperature: float = 0.5,
) -> list[CachePair]:
    """Paraphrases (label 1) and hard negatives (label 0) for each question. Pair split = question split
    (unassigned → train; re-run `split` later to propagate)."""
    out: list[CachePair] = []
    for batch in _batches(list(questions), per_call):
        by_id = {f"Q{i}": q for i, q in enumerate(batch, start=1)}
        listing = "\n".join(f'{k}: "{q.question}"' for k, q in by_id.items())
        prompt = PAIRS_PROMPT.format(n_p=n_paraphrases, n_h=n_hard_negatives, questions=listing)
        parsed = await _call_json(
            llm, model, prompt, _PBatch, ("questions", "pairs"), max_tokens, temperature
        )
        if parsed is None:
            log.warning("skipping pair batch of %d questions: unparseable output", len(batch))
            continue
        for it in parsed.items:
            key = it.id.strip()
            if not key.startswith("Q"):
                key = f"Q{key}"
            q = by_id.get(key)
            if q is None:
                continue
            seen = {normalize_query(q.question)}
            for kind, label, texts, limit in (
                ("paraphrase", 1, it.paraphrases, n_paraphrases),
                ("hard_negative", 0, it.hard_negatives, n_hard_negatives),
            ):
                kept = 0
                for t in texts:
                    t = str(t).strip()
                    nt = normalize_query(t)
                    if not t or nt in seen or kept >= limit:
                        continue
                    seen.add(nt)
                    kept += 1
                    out.append(
                        CachePair(
                            pair_id=pair_id(q.qid, kind, t),
                            a=q.question,
                            b=t,
                            label=label,  # type: ignore[arg-type]
                            kind=kind,  # type: ignore[arg-type]
                            qid=q.qid,
                            split=_pair_split(q),
                            generator_model=model,
                        )
                    )
    return out


# --------------------------------------------------------------------------- splits
def assign_splits(
    questions: Sequence[EvalQuestion], seed: int = 0, test_frac: float = 0.5
) -> list[EvalQuestion]:
    """Stratified (by difficulty) train/test split. Rejected questions stay `unassigned`.
    Returns copies in the input order; deterministic for a given seed and question set."""
    rng = random.Random(seed)
    groups: dict[str, list[str]] = defaultdict(list)
    for q in questions:
        if q.status != "rejected":
            groups[q.difficulty].append(q.qid)
    split_of: dict[str, str] = {}
    for d in sorted(groups):
        ids = sorted(groups[d])
        rng.shuffle(ids)
        n_test = int(round(len(ids) * test_frac))
        for i, qid in enumerate(ids):
            split_of[qid] = "test" if i < n_test else "train"
    return [q.model_copy(update={"split": split_of.get(q.qid, "unassigned")}) for q in questions]


def propagate_splits(pairs: Sequence[CachePair], questions: Sequence[EvalQuestion]) -> list[CachePair]:
    """Domain pairs inherit their question's split (prevents train/test leakage)."""
    qs = {q.qid: q for q in questions}
    out = []
    for p in pairs:
        q = qs.get(p.qid or "")
        if p.kind != "qqp" and q is not None and q.split in ("train", "test"):
            p = p.model_copy(update={"split": q.split})
        out.append(p)
    return out


def merge_questions(existing: Sequence[EvalQuestion], new: Sequence[EvalQuestion]) -> list[EvalQuestion]:
    """Keep reviewed records; append new qids."""
    have = {q.qid for q in existing}
    return [*existing, *(q for q in new if q.qid not in have)]


def merge_pairs(existing: Sequence[CachePair], new: Sequence[CachePair]) -> list[CachePair]:
    have = {p.pair_id for p in existing}
    return [*existing, *(p for p in new if p.pair_id not in have)]


# --------------------------------------------------------------------------- CLI
def _settings() -> Any:
    from eval._wiring import load_settings_for_cli

    return load_settings_for_cli()


def _recording_llm(settings: Any, recordings: Path | None) -> Any:
    from eval._wiring import make_provider_client
    from eval.recording import RecordingLLMClient, RecordingStore

    store = RecordingStore(recordings or settings.eval.recordings_path)
    return RecordingLLMClient(make_provider_client(settings), store)


def _load_docs_jsonl(path: Path) -> list[Any]:
    from types import SimpleNamespace

    return [SimpleNamespace(**json.loads(line)) for line in path.read_text().splitlines() if line.strip()]


async def _amain(args: argparse.Namespace) -> int:
    settings = _settings()
    data_dir = Path(settings.eval.data_dir)
    qpath = Path(args.questions) if getattr(args, "questions", None) else data_dir / "questions.jsonl"
    ppath = Path(args.pairs) if getattr(args, "pairs", None) else data_dir / "pairs.jsonl"

    if args.cmd == "passages":
        from eval._wiring import load_documents
        from eval.passages import sample_passages

        docs = _load_docs_jsonl(Path(args.docs)) if args.docs else load_documents(settings)
        ps = sample_passages(docs, args.n, window_tokens=args.window, seed=args.seed)
        out = Path(args.out or data_dir / "passages.jsonl")
        write_jsonl(out, ps)
        print(f"wrote {len(ps)} passages from {len({p.doc_id for p in ps})} docs → {out}")
    elif args.cmd == "questions":
        ps = read_jsonl(args.passages or data_dir / "passages.jsonl", Passage)
        if args.limit:
            ps = ps[: args.limit]
        llm = _recording_llm(settings, args.recordings)
        try:
            qs = await generate_questions(ps, llm, args.model or settings.eval.datagen_model, args.per_call)
        finally:
            await llm.aclose()
        merged = merge_questions(read_jsonl(qpath, EvalQuestion), qs)
        write_jsonl(qpath, merged)
        print(f"generated {len(qs)} questions ({llm.recorded_count} live calls); {len(merged)} in {qpath}")
    elif args.cmd == "pairs":
        qs = read_jsonl(qpath, EvalQuestion)
        pool = [q for q in qs if q.usable or (args.include_pending and q.status == "pending")]
        if args.split_only:
            pool = [q for q in pool if q.split == args.split_only]
        rng = random.Random(args.seed)
        pool = sorted(pool, key=lambda q: q.qid)
        rng.shuffle(pool)
        pool = pool[: args.n_questions]
        llm = _recording_llm(settings, args.recordings)
        try:
            pairs = await generate_pairs(
                pool,
                llm,
                args.model or settings.eval.datagen_model,
                args.n_paraphrases,
                args.n_hard_negatives,
            )
        finally:
            await llm.aclose()
        merged = merge_pairs(read_jsonl(ppath, CachePair), pairs)
        write_jsonl(ppath, merged)
        print(f"generated {len(pairs)} pairs for {len(pool)} questions; {len(merged)} in {ppath}")
    elif args.cmd == "split":
        qs = assign_splits(read_jsonl(qpath, EvalQuestion), seed=args.seed, test_frac=args.test_frac)
        write_jsonl(qpath, qs)
        counts: dict[str, int] = defaultdict(int)
        for q in qs:
            counts[f"{q.split}/{q.difficulty}"] += 1
        pairs = read_jsonl(ppath, CachePair)
        if pairs:
            write_jsonl(ppath, propagate_splits(pairs, qs))
        print(json.dumps(dict(sorted(counts.items())), indent=2))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eval.build_dataset")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("passages", help="sample source passages from the cleaned corpus")
    p.add_argument(
        "--docs", help="JSONL of docs {doc_id,source_path,url,title,text}; default: parse the corpus"
    )
    p.add_argument("--n", type=int, default=240)
    p.add_argument("--window", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out")
    p = sub.add_parser("questions", help="generate one question per passage (live LLM, recorded)")
    p.add_argument("--passages")
    p.add_argument("--questions")
    p.add_argument("--model")
    p.add_argument("--per-call", type=int, default=4)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--recordings", type=Path)
    p = sub.add_parser("pairs", help="generate paraphrases + hard negatives (live LLM, recorded)")
    p.add_argument("--questions")
    p.add_argument("--pairs")
    p.add_argument("--model")
    p.add_argument("--n-questions", type=int, default=80)
    p.add_argument("--n-paraphrases", type=int, default=3)
    p.add_argument("--n-hard-negatives", type=int, default=2)
    p.add_argument("--split-only", choices=["train", "test"])
    p.add_argument("--include-pending", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--recordings", type=Path)
    p = sub.add_parser("split", help="stratified train/test split (propagates to pairs)")
    p.add_argument("--questions")
    p.add_argument("--pairs")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--test-frac", type=float, default=0.5)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    return asyncio.run(_amain(args))


if __name__ == "__main__":
    raise SystemExit(main())
