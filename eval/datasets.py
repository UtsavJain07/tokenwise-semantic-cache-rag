"""Eval dataset records (pydantic) and JSONL helpers.

Files (contract §10, all under `settings.eval.data_dir` = data/eval/):
  passages.jsonl  (Passage)      questions.jsonl (EvalQuestion)
  pairs.jsonl     (CachePair)    qqp_pairs.jsonl (CachePair, kind="qqp")
  traffic_{seed}.jsonl (TrafficRequest)
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

Split = Literal["train", "test", "unassigned"]
Difficulty = Literal["factual", "procedural", "reasoning"]
ReviewStatus = Literal["pending", "accepted", "edited", "rejected"]
PairKind = Literal["paraphrase", "hard_negative", "qqp"]
PairSplit = Literal["train", "test", "qqp_tune", "qqp_test"]
Variant = Literal["canonical", "paraphrase", "hard_negative"]

DIFFICULTIES: tuple[Difficulty, ...] = ("factual", "procedural", "reasoning")
USABLE_STATUSES: frozenset[str] = frozenset({"accepted", "edited"})


class Passage(BaseModel):
    """A window of a cleaned source document; offsets index into that document's cleaned text."""

    passage_id: str
    doc_id: str
    source_path: str
    url: str
    title: str
    text: str
    char_start: int
    char_end: int


class EvalQuestion(BaseModel):
    qid: str
    split: Split = "unassigned"
    question: str
    reference_answer: str
    source_doc_id: str
    source_char_start: int
    source_char_end: int
    source_title: str
    source_url: str
    difficulty: Difficulty
    status: ReviewStatus = "pending"
    generator_model: str = ""
    passage_id: str | None = None
    notes: str | None = None  # review notes (e.g. auto-filter reasons)

    @property
    def usable(self) -> bool:
        """Human-approved (accepted or edited)."""
        return self.status in USABLE_STATUSES


class CachePair(BaseModel):
    """Two queries; label 1 = same intent (cache SHOULD hit), 0 = different intent (must NOT hit).
    For domain pairs `a` is the canonical EvalQuestion text and `qid` its id."""

    pair_id: str
    a: str
    b: str
    label: Literal[0, 1]
    kind: PairKind
    qid: str | None = None
    split: PairSplit = "train"
    status: ReviewStatus = "pending"
    generator_model: str = ""
    notes: str | None = None

    @property
    def hard_negative_intent(self) -> str:
        """Intent id used in traffic / recordings for the hard-negative query `b`."""
        return f"hn:{self.pair_id}"


class TrafficRequest(BaseModel):
    seq: int
    t_arrival_s: float
    intent_id: str  # qid for canonical/paraphrase; "hn:{pair_id}" for hard negatives
    text: str
    variant: Variant
    pair_id: str | None = None


def read_jsonl[T: BaseModel](path: Path | str, model: type[T]) -> list[T]:
    """Read a JSONL file of `model` records (blank lines ignored). Missing file → []."""
    p = Path(path)
    if not p.exists():
        return []
    out: list[T] = []
    with p.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(model.model_validate_json(line))
    return out


def write_jsonl(path: Path | str, items: Iterable[BaseModel]) -> int:
    """Atomically (tmp + rename) write records as JSONL. Returns the number written."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    n = 0
    with tmp.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(it.model_dump_json() + "\n")
            n += 1
    tmp.replace(p)
    return n


def append_jsonl(path: Path | str, items: Iterable[BaseModel]) -> int:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with p.open("a", encoding="utf-8") as f:
        for it in items:
            f.write(it.model_dump_json() + "\n")
            n += 1
    return n


def read_jsonl_dicts(path: Path | str) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
