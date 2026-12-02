"""Retrieval eval: recall@k and MRR, zero LLM calls.

Each EvalQuestion knows the char span of its source passage in the cleaned document; a retrieved chunk is
relevant when it is from the same document and its span overlaps that source span enough.

  uv run python -m eval.retrieval_eval [--split test] [--out results/retrieval/<name>.json]
"""

from __future__ import annotations

import argparse
import asyncio
import json
from collections import defaultdict
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from eval.datasets import EvalQuestion, read_jsonl
from tokenwise.core.models import Chunk, RetrievedChunk


def span_overlap(chunk: Chunk, q: EvalQuestion) -> float:
    """|chunk ∩ source| / min(|chunk|, |source|) (0 for different docs). Using the smaller span means a chunk
    that fully contains the source passage, or lies entirely inside it, scores 1."""
    if chunk.doc_id != q.source_doc_id:
        return 0.0
    inter = min(chunk.char_end, q.source_char_end) - max(chunk.char_start, q.source_char_start)
    if inter <= 0:
        return 0.0
    denom = min(chunk.char_end - chunk.char_start, q.source_char_end - q.source_char_start)
    return inter / denom if denom > 0 else 0.0


def span_relevant(chunk: Chunk, question: EvalQuestion, min_overlap: float = 0.5) -> bool:
    return span_overlap(chunk, question) >= min_overlap


class RetrievalSlice(BaseModel):
    n: int
    recall_at: dict[int, float]
    mrr: float


class RetrievalReport(BaseModel):
    n: int
    ks: list[int]
    recall_at: dict[int, float]
    mrr: float
    by_difficulty: dict[str, RetrievalSlice]
    ranks: dict[str, int | None]  # qid -> 1-based rank of first relevant chunk (None = not in top max(ks))
    min_overlap: float = 0.5

    def summary(self) -> str:
        r = " ".join(f"R@{k}={v:.3f}" for k, v in sorted(self.recall_at.items()))
        return f"n={self.n} {r} MRR={self.mrr:.3f}"


def _slice(ranks: Sequence[int | None], ks: Sequence[int]) -> RetrievalSlice:
    n = len(ranks)
    if n == 0:
        return RetrievalSlice(n=0, recall_at={k: 0.0 for k in ks}, mrr=0.0)
    recall = {k: sum(1 for r in ranks if r is not None and r <= k) / n for k in ks}
    mrr = float(np.mean([1.0 / r if r else 0.0 for r in ranks]))
    return RetrievalSlice(n=n, recall_at=recall, mrr=mrr)


def first_relevant_rank(
    results: Sequence[RetrievedChunk], q: EvalQuestion, min_overlap: float = 0.5
) -> int | None:
    for pos, rc in enumerate(sorted(results, key=lambda r: r.rank), start=1):
        if span_relevant(rc.chunk, q, min_overlap):
            return pos
    return None


async def evaluate_retrieval(
    questions: Sequence[EvalQuestion],
    embed_query: Callable[[str], Awaitable[np.ndarray]],
    retrieve: Callable[[np.ndarray, int], Awaitable[list[RetrievedChunk]]],
    ks: Sequence[int] = (1, 3, 4, 5, 10),
    min_overlap: float = 0.5,
) -> RetrievalReport:
    ks = sorted(set(ks))
    kmax = ks[-1]
    ranks: dict[str, int | None] = {}
    by_diff: dict[str, list[int | None]] = defaultdict(list)
    for q in questions:
        vec = await embed_query(q.question)
        res = await retrieve(vec, kmax)
        r = first_relevant_rank(res, q, min_overlap)
        ranks[q.qid] = r
        by_diff[q.difficulty].append(r)
    overall = _slice(list(ranks.values()), ks)
    return RetrievalReport(
        n=overall.n,
        ks=ks,
        recall_at=overall.recall_at,
        mrr=overall.mrr,
        by_difficulty={d: _slice(rs, ks) for d, rs in sorted(by_diff.items())},
        ranks=ranks,
        min_overlap=min_overlap,
    )


def _write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))


async def _amain(args: argparse.Namespace) -> int:
    from eval._wiring import load_settings_for_cli, make_retrieval_fns

    settings = load_settings_for_cli()
    qs = read_jsonl(args.questions or Path(settings.eval.data_dir) / "questions.jsonl", EvalQuestion)
    qs = [q for q in qs if q.status != "rejected" and (args.split == "all" or q.split == args.split)]
    embed_query, retrieve, close = make_retrieval_fns(settings)
    try:
        rep = await evaluate_retrieval(qs, embed_query, retrieve, min_overlap=args.min_overlap)
    finally:
        await close()
    print(rep.summary())
    for d, s in rep.by_difficulty.items():
        print(
            f"  {d:<11} n={s.n} "
            + " ".join(f"R@{k}={v:.3f}" for k, v in s.recall_at.items())
            + f" MRR={s.mrr:.3f}"
        )
    if args.out:
        _write_json(Path(args.out), rep.model_dump(mode="json"))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eval.retrieval_eval")
    ap.add_argument("--questions", type=Path)
    ap.add_argument("--split", default="all", choices=["all", "train", "test", "unassigned"])
    ap.add_argument("--min-overlap", type=float, default=0.5)
    ap.add_argument("--out")
    return asyncio.run(_amain(ap.parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
