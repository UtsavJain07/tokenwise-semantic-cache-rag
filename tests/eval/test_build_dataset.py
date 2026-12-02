from __future__ import annotations

import json
import re
from collections import Counter

from eval.build_dataset import (
    RETRY_SUFFIX,
    assign_splits,
    generate_pairs,
    generate_questions,
    merge_questions,
    propagate_splits,
)
from eval.datasets import EvalQuestion, Passage, read_jsonl, write_jsonl
from tests.eval.conftest import make_question
from tokenwise.core.models import LLMRequest
from tokenwise.testing.fakes import FakeLLMClient


def _passages(n: int) -> list[Passage]:
    return [
        Passage(
            passage_id=f"pid{i}",
            doc_id=f"doc{i}",
            source_path=f"content/en/docs/x/{i}.md",
            url=f"https://kubernetes.io/docs/x/{i}/",
            title=f"Title {i}",
            text=f"Passage {i} text about ConfigMaps.",
            char_start=10 * i,
            char_end=10 * i + 200,
        )
        for i in range(n)
    ]


def _answer_questions(req: LLMRequest, wrap: str = "fenced") -> str:
    prompt = req.messages[-1].content
    ids = re.findall(r'<passage id="(P\d+)" title="[^"]*" difficulty="(\w+)"', prompt)
    items = [
        {"passage_id": pid, "difficulty": d.upper(), "question": f"How do I use thing {pid}?", "reference_answer": f"You use {pid} by doing X."}
        for pid, d in ids
    ]  # fmt: skip
    body = json.dumps({"items": items})
    if wrap == "fenced":
        return f"<thought>Let me think about these passages.</thought>\nHere you go:\n```json\n{body}\n```"
    return body


async def test_generate_questions_fenced_and_thinking() -> None:
    llm = FakeLLMClient(answer_fn=_answer_questions, latency_ms=0)
    ps = _passages(6)
    qs = await generate_questions(ps, llm, "gemini-3.5-flash-lite", per_call=4)
    assert len(llm.requests) == 2  # 4 + 2
    assert len(qs) == 6
    req = llm.requests[0]
    assert req.response_format == "json" and req.purpose == "datagen" and req.model == "gemini-3.5-flash-lite"
    assert len(req.messages) == 1 and req.messages[0].role == "user"
    q0 = qs[0]
    assert q0.source_doc_id == "doc0" and q0.source_char_start == 0 and q0.source_char_end == 200
    assert q0.passage_id == "pid0" and q0.status == "pending" and q0.split == "unassigned"
    assert q0.generator_model == "gemini-3.5-flash-lite"
    # difficulty requested in rotation → balanced mix; upper-case output normalized
    assert Counter(q.difficulty for q in qs) == {"factual": 2, "procedural": 2, "reasoning": 2}
    assert len({q.qid for q in qs}) == 6


async def test_generate_questions_retry_then_skip() -> None:
    calls: list[str] = []

    def answer(req: LLMRequest) -> str:
        content = req.messages[-1].content
        calls.append(content)
        if len(calls) == 1:
            return "Sure! I will write the questions now."  # garbage → retry
        if len(calls) == 2:
            assert content.endswith(RETRY_SUFFIX)
            return _answer_questions(req, wrap="plain")
        return "still not json"  # second batch: both attempts fail → skipped

    llm = FakeLLMClient(answer_fn=answer, latency_ms=0)
    qs = await generate_questions(_passages(5), llm, "m", per_call=4)
    assert len(calls) == 4
    assert len(qs) == 4


async def test_generate_questions_ignores_unknown_and_empty() -> None:
    def answer(req: LLMRequest) -> str:
        return json.dumps(
            {"questions": [
                {"passage_id": "P1", "difficulty": "factual", "question": "What is X?", "reference_answer": "X is Y."},
                {"passage_id": "P1", "difficulty": "factual", "question": "Dup?", "reference_answer": "dup"},
                {"passage_id": "P9", "difficulty": "factual", "question": "Unknown?", "reference_answer": "z"},
                {"passage_id": "2", "difficulty": "reasoning", "question": "", "reference_answer": ""},
            ]}
        )  # fmt: skip

    qs = await generate_questions(_passages(2), FakeLLMClient(answer_fn=answer, latency_ms=0), "m")
    assert [q.question for q in qs] == ["What is X?"]


async def test_generate_pairs() -> None:
    def answer(req: LLMRequest) -> str:
        ids = re.findall(r"^(Q\d+): ", req.messages[-1].content, re.M)
        return json.dumps(
            {
                "items": [
                    {
                        "id": i,
                        "paraphrases": [
                            f"para one {i}",
                            f"para two {i}",
                            f"para two {i}",
                            f"para three {i}",
                            "x4",
                        ],
                        "hard_negatives": [f"delete instead {i}", f"disable instead {i}"],
                    }
                    for i in ids
                ]
            }
        )

    qs = [
        make_question("qa", split="test"),
        make_question("qb", split="train"),
        make_question("qc", split="unassigned"),
    ]
    pairs = await generate_pairs(qs, FakeLLMClient(answer_fn=answer, latency_ms=0), "m", 3, 2)
    assert len(pairs) == 3 * (3 + 2)  # duplicates dropped, extra truncated
    by_q = Counter((p.qid, p.kind) for p in pairs)
    assert by_q[("qa", "paraphrase")] == 3 and by_q[("qa", "hard_negative")] == 2
    assert all(p.label == (1 if p.kind == "paraphrase" else 0) for p in pairs)
    assert {p.split for p in pairs if p.qid == "qa"} == {"test"}
    assert {p.split for p in pairs if p.qid == "qc"} == {"train"}
    assert all(p.a == next(q.question for q in qs if q.qid == p.qid) for p in pairs)
    assert len({p.pair_id for p in pairs}) == len(pairs)


def test_assign_splits_stratified_and_deterministic() -> None:
    qs = [
        make_question(f"q{i}", difficulty=d, split="unassigned")
        for i, d in enumerate(["factual"] * 10 + ["procedural"] * 6 + ["reasoning"] * 4)
    ]
    qs.append(make_question("rej", status="rejected", split="unassigned"))
    a = assign_splits(qs, seed=1)
    b = assign_splits(list(reversed(qs)), seed=1)
    assert {q.qid: q.split for q in a} == {q.qid: q.split for q in b}
    c = Counter((q.difficulty, q.split) for q in a if q.qid != "rej")
    assert c[("factual", "test")] == 5 and c[("procedural", "test")] == 3 and c[("reasoning", "test")] == 2
    assert next(q for q in a if q.qid == "rej").split == "unassigned"
    assert [q.qid for q in a] == [q.qid for q in qs]  # order preserved
    other = assign_splits(qs, seed=2)
    assert {q.qid: q.split for q in a} != {q.qid: q.split for q in other}


def test_propagate_and_merge(tmp_path) -> None:  # noqa: ANN001
    from tests.eval.conftest import make_pair

    qs = [make_question("q1", split="test"), make_question("q2", split="train")]
    pairs = [make_pair("p1", "q1", "x", 1, split="train"), make_pair("p2", "q2", "y", 0, split="test")]
    out = propagate_splits(pairs, qs)
    assert [p.split for p in out] == ["test", "train"]
    reviewed = qs[0].model_copy(update={"status": "edited", "question": "edited?"})
    merged = merge_questions([reviewed], qs)
    assert [q.qid for q in merged] == ["q1", "q2"] and merged[0].question == "edited?"
    write_jsonl(tmp_path / "q.jsonl", merged)
    assert read_jsonl(tmp_path / "q.jsonl", EvalQuestion) == merged
