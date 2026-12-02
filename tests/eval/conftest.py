"""Shared helpers for eval tests (fakes only, no network)."""

from __future__ import annotations

from pathlib import Path

import pytest

from eval.datasets import CachePair, EvalQuestion
from eval.recording import RecordingStore
from tokenwise.core.models import ChatMessage, LLMRequest


def make_request(
    text: str, model: str = "gpt-oss-20b", effort: str | None = "low", purpose: str = "answer"
) -> LLMRequest:
    return LLMRequest(
        model=model,
        messages=(ChatMessage(role="user", content=text),),
        reasoning_effort=effort,  # type: ignore[arg-type]
        max_tokens=64,
        purpose=purpose,  # type: ignore[arg-type]
    )


def make_question(qid: str, difficulty: str = "factual", split: str = "test", status: str = "accepted",
                  question: str | None = None, doc_id: str = "d1", start: int = 0, end: int = 100) -> EvalQuestion:  # fmt: skip
    return EvalQuestion(
        qid=qid,
        split=split,  # type: ignore[arg-type]
        question=question or f"How does feature {qid} work in Kubernetes?",
        reference_answer=f"Feature {qid} works by doing the documented thing.",
        source_doc_id=doc_id,
        source_char_start=start,
        source_char_end=end,
        source_title="Doc",
        source_url="https://kubernetes.io/docs/x/",
        difficulty=difficulty,  # type: ignore[arg-type]
        status=status,  # type: ignore[arg-type]
        generator_model="fake",
    )


def make_pair(pid: str, qid: str, b: str, label: int, a: str = "q", split: str = "test") -> CachePair:
    return CachePair(
        pair_id=pid,
        a=a,
        b=b,
        label=label,  # type: ignore[arg-type]
        kind="paraphrase" if label == 1 else "hard_negative",
        qid=qid,
        split=split,  # type: ignore[arg-type]
    )


@pytest.fixture
def store(tmp_path: Path) -> RecordingStore:
    s = RecordingStore(tmp_path / "rec.sqlite")
    yield s
    s.close()
