from __future__ import annotations

from tests.router.helpers import EASY_Q, HARD_Q, confident, ctx, diffuse, word_tokens
from tokenwise.core.config import Settings
from tokenwise.router.features import extract_features
from tokenwise.router.heuristic import DEFAULT_WEIGHTS, HeuristicRouter, signals


async def test_easy_routes_small(settings: Settings) -> None:
    d = await HeuristicRouter(settings, word_tokens).route(ctx(EASY_Q, confident()))
    assert d.router == "heuristic"
    assert d.tier == "t0" and d.model == "gpt-oss-20b" and d.reasoning_effort == "low"
    assert d.score is not None and d.score < 0.5
    assert d.features and d.features["cue_what_is"] == 1.0
    assert len(d.reasons) >= 2


async def test_hard_routes_large(settings: Settings) -> None:
    d = await HeuristicRouter(settings, word_tokens).route(ctx(HARD_Q, diffuse()))
    assert d.tier == "t2" and d.model == "gpt-oss-120b" and d.reasoning_effort == "medium"
    assert d.score is not None and d.score > 0.9
    assert any("troubleshooting" in r for r in d.reasons)
    assert d.escalate_to is None and not d.quota_adjusted


async def test_hard_query_is_large_even_with_confident_retrieval(settings: Settings) -> None:
    d = await HeuristicRouter(settings, word_tokens).route(ctx(HARD_Q, confident()))
    assert d.tier == "t2"


async def test_no_retrieval_still_routes(settings: Settings) -> None:
    d = await HeuristicRouter(settings, word_tokens).route(ctx(EASY_Q, []))
    assert d.tier == "t0"


def test_reasons_are_top3_by_magnitude(settings: Settings) -> None:
    r = HeuristicRouter(settings, word_tokens)
    _, contrib = r.score(extract_features(HARD_Q, diffuse(), word_tokens))
    reasons = r.explain(contrib)
    assert len(reasons) == 3
    assert reasons[0].startswith("harder: troubleshooting")


def test_threshold_and_weight_overrides(settings: Settings) -> None:
    f = extract_features(EASY_Q, confident(), word_tokens)
    assert HeuristicRouter(settings, word_tokens, threshold=0.01).decide(f).tier == "t2"
    heavy = HeuristicRouter(settings, word_tokens, weights={"bias": 10.0})
    assert heavy.decide(f).tier == "t2"
    assert heavy.weights["what_is"] == DEFAULT_WEIGHTS["what_is"]


def test_score_monotone_in_cues(settings: Settings) -> None:
    r = HeuristicRouter(settings, word_tokens)
    base = extract_features("tell me about pods", confident(), word_tokens)
    s0, _ = r.score(base)
    s1, _ = r.score({**base, "cue_troubleshoot": 1.0})
    s2, _ = r.score({**base, "cue_what_is": 1.0})
    assert s2 < s0 < s1


def test_signals_bounded() -> None:
    s = signals(
        {
            "q_tokens": 500,
            "multi_entity": 20,
            "n_clauses": 40,
            "n_qmarks": 9,
            "top1": 5,
            "gap12": 3,
            "n_distinct_docs": 50,
        }
    )
    assert s["length"] == 30 and s["extra_entities"] == 3 and s["extra_clauses"] == 3
    assert s["extra_questions"] == 2 and s["retrieval_confidence"] == 0.3 and s["retrieval_gap"] == 0.2
