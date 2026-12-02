"""Simulated traffic: Zipf-popular intents from the TEST split, as canonical / paraphrase / hard-negative
variants, with Poisson arrivals.

Intent ids: a canonical question or its paraphrase carries the question's `qid` (a cache hit between them
is correct); a hard negative carries `hn:{pair_id}` (a hit on the original question's entry is FALSE).

  uv run python -m eval.traffic --n 1000 --seed 0     # → data/eval/traffic_0.jsonl
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from eval.datasets import CachePair, EvalQuestion, TrafficRequest, read_jsonl, write_jsonl


def zipf_weights(n: int, s: float) -> np.ndarray:
    """p(rank r) ∝ 1 / r^s for r = 1..n (normalized)."""
    if n <= 0:
        return np.zeros(0)
    w = 1.0 / np.power(np.arange(1, n + 1, dtype=float), s)
    return w / w.sum()


def _eligible_question(q: EvalQuestion, require_reviewed: bool) -> bool:
    if q.split != "test" or q.status == "rejected":
        return False
    return q.usable if require_reviewed else True


def generate_traffic(
    questions: Sequence[EvalQuestion],
    pairs: Sequence[CachePair],
    n: int = 1000,
    zipf_s: float = 1.1,
    mix: tuple[float, float, float] = (0.5, 0.4, 0.1),
    rate_per_min: float = 10.0,
    seed: int = 0,
    require_reviewed: bool = False,
) -> list[TrafficRequest]:
    """`mix` = (canonical, paraphrase, hard_negative) probabilities. A variant with no pair available for
    the drawn intent falls back to the canonical question. Deterministic for a given seed."""
    rng = np.random.default_rng(seed)
    intents = sorted((q for q in questions if _eligible_question(q, require_reviewed)), key=lambda q: q.qid)
    if not intents:
        raise ValueError("no test-split questions to build traffic from")
    order = rng.permutation(len(intents))  # popularity rank independent of file order
    ranked = [intents[i] for i in order]
    weights = zipf_weights(len(ranked), zipf_s)

    para: dict[str, list[CachePair]] = defaultdict(list)
    hard: dict[str, list[CachePair]] = defaultdict(list)
    test_ids = {q.qid for q in ranked}
    for p in sorted(pairs, key=lambda p: p.pair_id):
        if p.qid not in test_ids or p.status == "rejected" or p.kind == "qqp":
            continue
        (para if p.label == 1 else hard)[p.qid].append(p)

    probs = np.asarray(mix, dtype=float)
    probs = probs / probs.sum()
    picks = rng.choice(len(ranked), size=n, p=weights)
    variants = rng.choice(3, size=n, p=probs)
    gaps = rng.exponential(60.0 / rate_per_min, size=n)
    arrivals = np.cumsum(gaps)

    out: list[TrafficRequest] = []
    for seq in range(n):
        q = ranked[int(picks[seq])]
        v = int(variants[seq])
        if v == 1 and para[q.qid]:
            p = para[q.qid][int(rng.integers(len(para[q.qid])))]
            req = TrafficRequest(
                seq=seq, t_arrival_s=0.0, intent_id=q.qid, text=p.b, variant="paraphrase", pair_id=p.pair_id
            )
        elif v == 2 and hard[q.qid]:
            p = hard[q.qid][int(rng.integers(len(hard[q.qid])))]
            req = TrafficRequest(
                seq=seq,
                t_arrival_s=0.0,
                intent_id=p.hard_negative_intent,
                text=p.b,
                variant="hard_negative",
                pair_id=p.pair_id,
            )
        else:
            req = TrafficRequest(
                seq=seq, t_arrival_s=0.0, intent_id=q.qid, text=q.question, variant="canonical"
            )
        req.t_arrival_s = round(float(arrivals[seq]), 3)
        out.append(req)
    return out


def default_traffic_path(seed: int, data_dir: Path | str = Path("data/eval")) -> Path:
    return Path(data_dir) / f"traffic_{seed}.jsonl"


def save_traffic(reqs: Sequence[TrafficRequest], path: Path | str) -> int:
    return write_jsonl(path, reqs)


def load_traffic(path: Path | str) -> list[TrafficRequest]:
    return read_jsonl(path, TrafficRequest)


def unique_texts(reqs: Sequence[TrafficRequest]) -> dict[str, str]:
    """text → intent_id for every distinct request text (what recording jobs must cover)."""
    return {r.text: r.intent_id for r in reqs}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eval.traffic")
    ap.add_argument("--questions", type=Path, default=Path("data/eval/questions.jsonl"))
    ap.add_argument("--pairs", type=Path, default=Path("data/eval/pairs.jsonl"))
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--zipf-s", type=float, default=1.1)
    ap.add_argument("--mix", type=float, nargs=3, default=(0.5, 0.4, 0.1))
    ap.add_argument("--rate-per-min", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--require-reviewed", action="store_true")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    reqs = generate_traffic(
        read_jsonl(args.questions, EvalQuestion),
        read_jsonl(args.pairs, CachePair),
        n=args.n,
        zipf_s=args.zipf_s,
        mix=tuple(args.mix),
        rate_per_min=args.rate_per_min,
        seed=args.seed,
        require_reviewed=args.require_reviewed,
    )
    out = args.out or default_traffic_path(args.seed)
    save_traffic(reqs, out)
    by_var: dict[str, int] = defaultdict(int)
    for r in reqs:
        by_var[r.variant] += 1
    print(f"{len(reqs)} requests, {len(unique_texts(reqs))} unique texts, {dict(by_var)} → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
