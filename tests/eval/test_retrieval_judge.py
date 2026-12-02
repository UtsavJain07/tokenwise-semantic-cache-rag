from __future__ import annotations

import json

import numpy as np
import pytest

from eval.judge import (
    RETRY_SUFFIX,
    Judge,
    JudgeVerdict,
    VerdictRecord,
    context_from_request,
    load_verdicts,
    parse_verdict,
    save_verdicts,
)
from eval.retrieval_eval import evaluate_retrieval, span_overlap, span_relevant
from tests.eval.conftest import make_question
from tokenwise.core.hashing import doc_id_for
from tokenwise.core.models import ChatMessage, Chunk, LLMRequest, RetrievedChunk
from tokenwise.testing.fakes import FakeLLMClient


def chunk(doc: str, s: int, e: int, i: int = 0) -> Chunk:
    sp = f"content/en/docs/{doc}.md"
    return Chunk(id=f"{doc}-{s}-{i}", doc_id=doc_id_for(sp), source_path=sp, url="u", title="T", heading_path=[],
                 text="x" * (e - s), position=i, char_start=s, char_end=e, n_tokens=10, corpus_version="cv")  # fmt: skip


# --------------------------------------------------------------------------- retrieval
def test_span_relevant() -> None:
    q = make_question("q", doc_id=doc_id_for("content/en/docs/a.md"), start=100, end=300)
    assert span_relevant(chunk("a", 0, 400), q)  # contains the source span
    assert span_relevant(chunk("a", 150, 250), q)  # lies inside it
    assert span_relevant(chunk("a", 180, 600), q)  # 120/200 = 0.6
    assert not span_relevant(chunk("a", 250, 600), q)  # 50/200
    assert not span_relevant(chunk("b", 100, 300), q)  # other doc
    assert span_overlap(chunk("a", 300, 400), q) == 0.0


async def test_evaluate_retrieval_metrics() -> None:
    a = doc_id_for("content/en/docs/a.md")
    qs = [
        make_question("q1", difficulty="factual", doc_id=a, start=0, end=100),  # relevant at rank 1
        make_question("q2", difficulty="factual", doc_id=a, start=1000, end=1100),  # rank 3
        make_question("q3", difficulty="reasoning", doc_id=a, start=5000, end=5100),  # never
        make_question("q4", difficulty="reasoning", doc_id=a, start=2000, end=2100),  # rank 5
    ]
    rel = {"q1": 1, "q2": 3, "q3": None, "q4": 5}
    by_text = {q.question: q for q in qs}
    seen_k: list[int] = []

    async def embed_query(text: str) -> np.ndarray:
        return np.array([float(list(by_text).index(text))], dtype=np.float32)

    async def retrieve(vec: np.ndarray, k: int) -> list[RetrievedChunk]:
        seen_k.append(k)
        q = qs[int(vec[0])]
        out = []
        for r in range(1, k + 1):
            if rel[q.qid] == r:
                c = chunk("a", q.source_char_start, q.source_char_end, r)
            else:
                c = chunk("b", 0, 100, r)
            out.append(RetrievedChunk(chunk=c, score=1.0 - r / 100, rank=r))
        return out

    rep = await evaluate_retrieval(qs, embed_query, retrieve, ks=(1, 3, 4, 5, 10))
    assert seen_k == [10] * 4
    assert rep.n == 4 and rep.ranks == rel
    assert rep.recall_at == {1: 0.25, 3: 0.5, 4: 0.5, 5: 0.75, 10: 0.75}
    assert rep.mrr == pytest.approx((1 + 1 / 3 + 0 + 1 / 5) / 4)
    assert rep.by_difficulty["factual"].recall_at[3] == 1.0
    assert rep.by_difficulty["reasoning"].mrr == pytest.approx(0.1)
    assert "MRR" in rep.summary()


# --------------------------------------------------------------------------- judge
GOOD = '{"rationale": "Matches the reference.", "correctness": 5, "faithfulness": 4, "refusal_appropriate": null}'


def test_parse_verdict_variants() -> None:
    v = parse_verdict(GOOD, judge_model="gemma")
    assert v.parse_ok and v.correctness == 5 and v.faithfulness == 4 and v.refusal_appropriate is None
    assert v.judge_model == "gemma" and v.raw == GOOD
    fenced = parse_verdict(f"Here is my grade:\n```json\n{GOOD}\n```")
    assert fenced.parse_ok and fenced.correctness == 5
    thought = parse_verdict(f"<thought>The answer says {{x}} and the reference...</thought>\n{GOOD}")
    assert thought.parse_ok and thought.faithfulness == 4
    stringy = parse_verdict(
        '{"correctness": "4", "faithfulness": 3.0, "refusal_appropriate": "true", "rationale": "r"}'
    )
    assert (
        stringy.parse_ok
        and stringy.correctness == 4
        and stringy.faithfulness == 3
        and stringy.refusal_appropriate
    )
    for bad in ("no json here", '{"correctness": 9, "faithfulness": 3}', '{"faithfulness": 3}', "[1, 2]"):
        assert not parse_verdict(bad).parse_ok


async def test_judge_retry_then_fail() -> None:
    calls: list[LLMRequest] = []

    def answer(req: LLMRequest) -> str:
        calls.append(req)
        return "I think it is pretty good." if len(calls) % 2 else GOOD

    judge = Judge(FakeLLMClient(answer_fn=answer, latency_ms=0), "gemma-4-31b-it")
    v = await judge.judge(
        "What is a Pod?", "A Pod is a group of containers.", "A Pod is ... [1]", ["Pods are groups"]
    )
    assert v.parse_ok and v.correctness == 5 and len(calls) == 2
    first, second = calls
    assert first.purpose == "judge" and first.temperature == 0.0 and first.response_format == "json"
    assert len(first.messages) == 1 and first.messages[0].role == "user"  # rubric merged into the user turn
    body = first.messages[0].content
    assert "CORRECTNESS (1-5)" in body and "What is a Pod?" in body and "Pods are groups" in body
    assert second.messages[0].content.endswith(RETRY_SUFFIX)

    garbage = Judge(FakeLLMClient(answer_fn=lambda r: "nope", latency_ms=0), "gemma-4-31b-it")
    v2 = await garbage.judge("q", "r", "a", [])
    assert (
        not v2.parse_ok and v2.correctness is None and v2.raw == "nope" and v2.judge_model == "gemma-4-31b-it"
    )


async def test_judge_many_and_context_chunks() -> None:
    llm = FakeLLMClient(answer_fn=lambda r: GOOD, latency_ms=1)
    judge = Judge(llm, "gemma-4-31b-it")
    rc = RetrievedChunk(chunk=chunk("a", 0, 10), score=0.9, rank=1)
    vs = await judge.judge_many([("q1", "r", "a", [rc]), ("q2", "r", "a", ["s"])], concurrency=2)
    assert [v.correctness for v in vs] == [5, 5]
    assert '<doc n="1" title="T">' in llm.requests[0].messages[0].content


def test_context_from_request_and_verdict_io(tmp_path) -> None:  # noqa: ANN001
    content = (
        'Answer from the docs.\n<doc n="1" title="A" url="u1">\nfirst text\n</doc>\n'
        '<doc n="2" title="B" url="u2">\nsecond\ntext\n</doc>\nQuestion: what?'
    )
    req = LLMRequest(
        model="m",
        messages=(ChatMessage(role="system", content="rules"), ChatMessage(role="user", content=content)),
    )
    assert context_from_request(req) == ["first text", "second\ntext"]
    recs = [VerdictRecord(intent_id="q1", model="gpt-oss-20b", effort="low", verdict=parse_verdict(GOOD))]
    save_verdicts(tmp_path / "v.jsonl", recs)
    loaded = load_verdicts(tmp_path / "v.jsonl")
    assert loaded[("q1", "gpt-oss-20b", "low")].correctness == 5
    assert json.loads((tmp_path / "v.jsonl").read_text())["verdict"]["parse_ok"] is True
    assert JudgeVerdict(parse_ok=False).correctness is None
