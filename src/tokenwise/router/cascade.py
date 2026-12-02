"""Cascade routing: the small tier answers with a JSON self-assessment; the pipeline escalates to the
large tier when the assessment is unparseable, says "not answerable", is a refusal, or is unconfident."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from tokenwise.core.config import Settings, TierCfg
from tokenwise.core.errors import ParseError
from tokenwise.core.models import (
    CascadeAssessment,
    ChatMessage,
    LLMRequest,
    LLMResponse,
    RetrievedChunk,
    RouteDecision,
    RoutingContext,
)
from tokenwise.core.textutil import extract_json
from tokenwise.router.base import decision_for_tier
from tokenwise.router.features import extract_features

# Same string as tokenwise.generation's REFUSAL_SENTINEL (CONTRACTS §4); duplicated so router depends on core only.
REFUSAL_SENTINEL = "I don't know based on the provided documentation."

CASCADE_SYSTEM_PROMPT = f"""You are a Kubernetes documentation assistant.
Answer the user's question using ONLY the documentation excerpts provided in <doc> blocks.
Rules:
- Use only facts stated in the provided documents. Do not use outside knowledge.
- Cite every claim with the number of the supporting document in square brackets, e.g. [1] or [2].
- If the documents do not contain the answer, set "answer" to exactly: {REFUSAL_SENTINEL}
  and set "answerable_from_context" to false.
- Be concise and precise; prefer the documented commands and field names.

Respond ONLY with a single JSON object, no prose before or after, with exactly these keys:
{{"answer": string (the answer text, with [n] citations),
 "citations": array of integers (the document numbers you cited),
 "answerable_from_context": boolean (true only if the documents fully support the answer),
 "confidence": number between 0 and 1 (how sure you are the answer is correct and complete)}}"""

# Bare JSON Schema object (the LLM layer wraps it in the provider's response_format envelope).
CASCADE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "citations": {"type": "array", "items": {"type": "integer"}},
        "answerable_from_context": {"type": "boolean"},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    },
    "required": ["answer", "citations", "answerable_from_context", "confidence"],
    "additionalProperties": False,
}

# Prompt registry keyed by settings.prompt_version (unknown versions use the latest).
CASCADE_PROMPTS: dict[str, str] = {"v1": CASCADE_SYSTEM_PROMPT}


def format_context(chunks: list[RetrievedChunk]) -> str:
    blocks = []
    for n, rc in enumerate(chunks, start=1):
        c = rc.chunk
        blocks.append(f'<doc n="{n}" title="{c.title}" url="{c.url}">\n{c.text}\n</doc>')
    return "\n\n".join(blocks)


def build_cascade_messages(
    query: str, chunks: list[RetrievedChunk], prompt_version: str
) -> tuple[ChatMessage, ...]:
    system = CASCADE_PROMPTS.get(prompt_version, CASCADE_PROMPTS[max(CASCADE_PROMPTS)])
    context = format_context(chunks) if chunks else "(no documents were retrieved)"
    user = f"Documentation:\n\n{context}\n\nQuestion: {query.strip()}\n\nRespond with the JSON object only."
    return (ChatMessage(role="system", content=system), ChatMessage(role="user", content=user))


def is_refusal(answer: str) -> bool:
    a = answer.replace("’", "'").strip().lower()
    if not a:
        return False
    sentinel = REFUSAL_SENTINEL.lower().rstrip(".")
    return sentinel in a or a.rstrip(".") in {"i don't know", "i do not know"}


def _as_bool(v: Any) -> bool | None:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    if isinstance(v, str):
        s = v.strip().lower()
        if s in {"true", "yes", "1"}:
            return True
        if s in {"false", "no", "0"}:
            return False
    return None


def _as_confidence(v: Any) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    if x != x:  # NaN
        return None
    if 1.0 < x <= 100.0:  # model answered in percent
        x /= 100.0
    return max(0.0, min(1.0, x))


def _as_citations(v: Any) -> list[int]:
    if not isinstance(v, list):
        return []
    out: list[int] = []
    for item in v:
        try:
            n = int(str(item).strip().strip("[]"))
        except ValueError:
            continue
        if n >= 1 and n not in out:
            out.append(n)
    return out


class CascadeEscalator:
    """Implements core.protocols.Escalator."""

    def __init__(self, settings: Settings, confidence_threshold: float | None = None):
        self.settings = settings
        self.confidence_threshold = (
            confidence_threshold
            if confidence_threshold is not None
            else settings.router.cascade_confidence_threshold
        )

    def build_request(self, query: str, chunks: list[RetrievedChunk], tier: TierCfg) -> LLMRequest:
        return LLMRequest(
            model=tier.model,
            messages=build_cascade_messages(query, chunks, self.settings.prompt_version),
            reasoning_effort=tier.reasoning_effort,
            max_tokens=tier.max_tokens,
            temperature=0.0,
            response_format="json",
            json_schema=CASCADE_JSON_SCHEMA,
            purpose="cascade",
        )

    def assess(self, resp: LLMResponse) -> CascadeAssessment:
        failed = CascadeAssessment(
            answer="", citations=[], answerable_from_context=False, confidence=0.0, parse_ok=False
        )
        try:
            obj = extract_json(resp.text or "")
        except ParseError:
            return failed
        answer = obj.get("answer")
        answerable = _as_bool(obj.get("answerable_from_context"))
        confidence = _as_confidence(obj.get("confidence"))
        if not isinstance(answer, str) or answerable is None or confidence is None:
            return failed.model_copy(update={"answer": answer if isinstance(answer, str) else ""})
        return CascadeAssessment(
            answer=answer.strip(),
            citations=_as_citations(obj.get("citations", [])),
            answerable_from_context=answerable,
            confidence=confidence,
            parse_ok=True,
        )

    def escalation_reason(self, a: CascadeAssessment) -> str | None:
        """Why we would escalate (None = keep the small answer)."""
        if not a.parse_ok:
            return "self-assessment JSON unparseable"
        if not a.answer.strip():
            return "empty answer"
        if is_refusal(a.answer):
            return "small model refused"
        if not a.answerable_from_context:
            return "small model says not answerable from context"
        if a.confidence < self.confidence_threshold:
            return f"confidence {a.confidence:.2f} < {self.confidence_threshold:.2f}"
        return None

    def should_escalate(self, a: CascadeAssessment) -> bool:
        return self.escalation_reason(a) is not None


class CascadeRouter:
    """Always starts on the small tier with escalate_to = large tier."""

    def __init__(self, settings: Settings, count_tokens: Callable[[str], int] | None = None):
        self.settings = settings
        self.count_tokens = count_tokens

    async def route(self, ctx: RoutingContext) -> RouteDecision:
        rc = self.settings.router
        feats = extract_features(ctx.query, ctx.retrieved, self.count_tokens) if self.count_tokens else {}
        return decision_for_tier(
            self.settings,
            rc.small_tier,
            router="cascade",
            reasons=[
                f"cascade: try {rc.small_tier} first, escalate to {rc.large_tier} if the "
                f"self-assessment fails (confidence < {rc.cascade_confidence_threshold:.2f})"
            ],
            features=feats,
            escalate_to=rc.large_tier,
        )
