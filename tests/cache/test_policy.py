from __future__ import annotations

import pytest

from tokenwise.cache.policy import WRITE_REASONS, DefaultWritePolicy
from tokenwise.core.config import CacheCfg
from tokenwise.core.models import LLMResponse, QueryOptions, SourceRef

ANSWER = "Create a PersistentVolumeClaim with kubectl apply -f pvc.yaml [1]."


def _src(cited: bool = True) -> SourceRef:
    return SourceRef(n=1, chunk_id="c1", title="T", url="u", heading_path=[], score=0.8, cited=cited)


def _decide(policy: DefaultWritePolicy, **over) -> tuple[bool, str]:  # noqa: ANN003
    args = {
        "path": "llm",
        "response": LLMResponse(text=ANSWER, model="gpt-oss-20b", provider="groq"),
        "answer": ANSWER,
        "sources": [_src()],
        "refusal": False,
        "options": QueryOptions(),
        "query": "How do I create a PVC?",
    }
    args.update(over)
    return policy.decide(**args)


@pytest.fixture
def policy(cache_cfg: CacheCfg) -> DefaultWritePolicy:
    return DefaultWritePolicy(cache_cfg)


def test_ok(policy: DefaultWritePolicy) -> None:
    assert _decide(policy) == (True, "ok")
    assert _decide(policy, path="llm_escalated") == (True, "ok")


@pytest.mark.parametrize("path", ["cache_exact", "cache_semantic", "llm_fallback", "error"])
def test_path_not_cacheable(policy: DefaultWritePolicy, path: str) -> None:
    assert _decide(policy, path=path) == (False, "path_not_cacheable")


def test_truncated(policy: DefaultWritePolicy) -> None:
    resp = LLMResponse(text=ANSWER, model="m", provider="p", finish_reason="length")
    assert _decide(policy, response=resp) == (False, "truncated")


def test_refusal(policy: DefaultWritePolicy) -> None:
    assert _decide(policy, refusal=True) == (False, "refusal")
    sentinel = "I don't know based on the provided documentation."
    assert _decide(policy, answer=sentinel) == (False, "refusal")


def test_no_citations(policy: DefaultWritePolicy) -> None:
    assert _decide(policy, sources=[_src(cited=False)]) == (False, "no_citations")
    assert _decide(policy, sources=[]) == (False, "no_citations")


def test_min_citations_zero_allows_uncited(cache_cfg: CacheCfg) -> None:
    p = DefaultWritePolicy(cache_cfg.model_copy(update={"min_citations": 0}))
    assert _decide(p, sources=[]) == (True, "ok")


def test_too_short(policy: DefaultWritePolicy) -> None:
    assert _decide(policy, answer="Yes [1].") == (False, "too_short")


def test_no_cache_write_option(policy: DefaultWritePolicy) -> None:
    assert _decide(policy, options=QueryOptions(no_cache_write=True)) == (False, "no_cache_write_option")


@pytest.mark.parametrize(
    "q",
    [
        "What is the latest Kubernetes release?",
        "current version of kubectl",
        "what changed TODAY",
        "right now",
    ],
)
def test_volatile_query(policy: DefaultWritePolicy, q: str) -> None:
    assert _decide(policy, query=q) == (False, "volatile_query")


def test_non_volatile_word_boundaries(policy: DefaultWritePolicy) -> None:
    assert _decide(policy, query="How do I use the latestRevision field?") == (True, "ok")


def test_reason_list_complete() -> None:
    assert set(WRITE_REASONS) == {
        "ok", "path_not_cacheable", "truncated", "refusal", "no_citations", "too_short",
        "no_cache_write_option", "volatile_query",
    }  # fmt: skip
