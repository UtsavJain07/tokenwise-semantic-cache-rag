"""LLM-as-judge: correctness vs the reference answer and faithfulness to the retrieved context.

Judge = gemma-4-31b-it (Google family, ≠ the gpt-oss answerers → less self-preference); cross-check
qwen3.8-27b on a sample. Gemma writes <thought> text first, so parsing strips thinking and requires JSON.
Judge calls go through RecordingLLMClient in jobs, so verdicts are recorded and re-judging is free.
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError, field_validator

from eval.datasets import read_jsonl, write_jsonl
from tokenwise.core.errors import ParseError
from tokenwise.core.models import ChatMessage, LLMRequest, RetrievedChunk
from tokenwise.core.protocols import LLMClient
from tokenwise.core.textutil import extract_json

log = logging.getLogger(__name__)

REFUSAL_SENTINEL = "I don't know based on the provided documentation."
RETRY_SUFFIX = "\n\nReturn ONLY the JSON object, with no other text, no markdown and no code fences."

JUDGE_RUBRIC = """You are a strict, impartial grader for a question-answering assistant over the Kubernetes \
documentation. You get a user QUESTION, a REFERENCE answer written from the source documentation, the \
CONTEXT documents the assistant was given, and the assistant's ANSWER. Ignore answer length and style; \
judge content only. Citation markers like [1] refer to the numbered context documents.

CORRECTNESS (1-5): does the ANSWER give the same essential information as the REFERENCE?
  5 = fully correct and complete: every key fact of the reference is present, nothing contradicts it.
  4 = correct, but misses a minor detail or adds minor imprecision that would not mislead the user.
  3 = partially correct: some key facts present, but an important part is missing or vague.
  2 = mostly incorrect or unhelpful: only a small part is right, or it mostly answers a different question.
  1 = wrong, contradicts the reference, or gives no answer.
  Extra correct information beyond the reference is NOT penalised.

FAITHFULNESS (1-5): is every claim in the ANSWER supported by the CONTEXT (not by your own knowledge)?
  5 = every claim is supported by the context.
  4 = almost all supported; one minor unsupported but harmless detail.
  3 = several claims are unsupported by the context, though not contradicted.
  2 = important claims are unsupported or loosely inferred.
  1 = contradicts the context or is largely invented.

REFUSALS: if the ANSWER declines to answer (e.g. "I don't know based on the provided documentation."):
  correctness = 1, faithfulness = 5, and refusal_appropriate = true if the CONTEXT really lacks the \
information needed to answer, false if the context contains it. For non-refusals refusal_appropriate = null.

Think briefly, then return ONLY a JSON object (rationale first, 1-3 sentences):
{"rationale": "...", "correctness": <1-5>, "faithfulness": <1-5>, "refusal_appropriate": true|false|null}"""


class JudgeVerdict(BaseModel):
    correctness: int | None = Field(default=None, ge=1, le=5)
    faithfulness: int | None = Field(default=None, ge=1, le=5)
    refusal_appropriate: bool | None = None
    rationale: str = ""
    parse_ok: bool = True
    judge_model: str = ""
    rubric_version: str = "j1"
    raw: str = ""

    @field_validator("correctness", "faithfulness", mode="before")
    @classmethod
    def _score(cls, v: Any) -> Any:
        if v is None or isinstance(v, bool):
            return v
        if isinstance(v, str):
            m = re.search(r"\d+(\.\d+)?", v)
            if not m:
                raise ValueError(f"not a score: {v!r}")
            v = float(m.group(0))
        if isinstance(v, float):
            if not v.is_integer():
                v = round(v)
            v = int(v)
        return v

    @field_validator("refusal_appropriate", mode="before")
    @classmethod
    def _tri(cls, v: Any) -> Any:
        if isinstance(v, str):
            s = v.strip().lower()
            return {"true": True, "yes": True, "false": False, "no": False}.get(s)
        return v


class VerdictRecord(BaseModel):
    """A verdict for one recorded answer: key (intent_id, model, effort) is what benchmarks look up."""

    intent_id: str
    model: str
    effort: str | None = None
    verdict: JudgeVerdict

    @property
    def key(self) -> tuple[str, str, str | None]:
        return (self.intent_id, self.model, self.effort)


def parse_verdict(raw: str, judge_model: str = "", rubric_version: str = "j1") -> JudgeVerdict:
    """Parse a verdict; never raises. Missing / out-of-range scores → parse_ok False."""
    try:
        obj = extract_json(raw)
        v = JudgeVerdict(
            correctness=obj.get("correctness"),
            faithfulness=obj.get("faithfulness"),
            refusal_appropriate=obj.get("refusal_appropriate"),
            rationale=str(obj.get("rationale", "") or ""),
            judge_model=judge_model,
            rubric_version=rubric_version,
            raw=raw,
        )
        if v.correctness is None or v.faithfulness is None:
            raise ValueError("missing scores")
        return v
    except (ParseError, ValidationError, ValueError, TypeError, AttributeError):
        return JudgeVerdict(parse_ok=False, judge_model=judge_model, rubric_version=rubric_version, raw=raw)


def format_context(context: Sequence[RetrievedChunk] | Sequence[str], max_chars_per_doc: int = 4000) -> str:
    parts = []
    for i, c in enumerate(context, start=1):
        if isinstance(c, RetrievedChunk):
            text, title = c.chunk.text, c.chunk.title
            parts.append(f'<doc n="{i}" title="{title}">\n{text[:max_chars_per_doc]}\n</doc>')
        else:
            parts.append(f'<doc n="{i}">\n{str(c)[:max_chars_per_doc]}\n</doc>')
    return "\n".join(parts) if parts else "(no context documents)"


_DOC_BLOCK = re.compile(r"<doc\b[^>]*>\n?(.*?)\n?</doc>", re.DOTALL)


def context_from_request(req: LLMRequest) -> list[str]:
    """Recover the context documents from a recorded answer request (contract §4 <doc ...> blocks)."""
    text = "\n".join(m.content for m in req.messages if m.role != "assistant")
    return [m.group(1).strip() for m in _DOC_BLOCK.finditer(text)]


def question_from_request(req: LLMRequest) -> str:
    """Best-effort: the last user message with <doc> blocks removed."""
    users = [m.content for m in req.messages if m.role == "user"]
    return _DOC_BLOCK.sub("", users[-1]).strip() if users else ""


class Judge:
    def __init__(self, llm: LLMClient, model: str, rubric_version: str = "j1", max_tokens: int = 1024):
        self.llm = llm
        self.model = model
        self.rubric_version = rubric_version
        self.max_tokens = max_tokens

    def build_prompt(
        self, question: str, reference: str, answer: str, context: Sequence[RetrievedChunk] | Sequence[str]
    ) -> str:
        return (
            f"{JUDGE_RUBRIC}\n\n"
            f"QUESTION:\n{question.strip()}\n\n"
            f"REFERENCE:\n{reference.strip()}\n\n"
            f"CONTEXT:\n{format_context(context)}\n\n"
            f"ANSWER:\n{answer.strip() or '(empty)'}"
        )

    def build_request(self, prompt: str) -> LLMRequest:
        # system rules merged into the single user turn (Gemma has no system role)
        return LLMRequest(
            model=self.model,
            messages=(ChatMessage(role="user", content=prompt),),
            max_tokens=self.max_tokens,
            temperature=0.0,
            response_format="json",
            purpose="judge",
        )

    async def judge(
        self,
        question: str,
        reference: str,
        answer: str,
        context: Sequence[RetrievedChunk] | Sequence[str],
    ) -> JudgeVerdict:
        prompt = self.build_prompt(question, reference, answer, context)
        v = JudgeVerdict(parse_ok=False, judge_model=self.model, rubric_version=self.rubric_version)
        for content in (prompt, prompt + RETRY_SUFFIX):
            resp = await self.llm.complete(self.build_request(content))
            v = parse_verdict(resp.text, judge_model=self.model, rubric_version=self.rubric_version)
            if v.parse_ok:
                return v
            log.warning("judge output unparseable (%s): %r", self.model, resp.text[:200])
        return v

    async def judge_many(
        self,
        items: Sequence[tuple[str, str, str, Sequence[RetrievedChunk] | Sequence[str]]],
        concurrency: int = 4,
    ) -> list[JudgeVerdict]:
        """Judge (question, reference, answer, context) tuples with bounded concurrency (Gemma: ≤ 4)."""
        sem = asyncio.Semaphore(max(1, concurrency))

        async def one(it: tuple[str, str, str, Any]) -> JudgeVerdict:
            async with sem:
                return await self.judge(*it)

        return list(await asyncio.gather(*(one(it) for it in items)))


def save_verdicts(path: Path | str, records: Sequence[VerdictRecord]) -> int:
    return write_jsonl(path, records)


def load_verdicts(path: Path | str) -> dict[tuple[str, str, str | None], JudgeVerdict]:
    return {r.key: r.verdict for r in read_jsonl(path, VerdictRecord)}
