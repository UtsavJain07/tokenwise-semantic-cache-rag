from __future__ import annotations

import pytest

from tests.router.helpers import EASY_Q, HARD_Q, confident, diffuse, retrieved, word_tokens
from tokenwise.router.features import FEATURE_NAMES, entities_in, extract_features


def test_keys_and_types() -> None:
    f = extract_features(EASY_Q, confident(), word_tokens)
    assert tuple(f) == FEATURE_NAMES
    assert all(isinstance(v, float) for v in f.values())
    assert 14 <= len(FEATURE_NAMES) <= 20


def test_easy_query_cues() -> None:
    f = extract_features(EASY_Q, confident(), word_tokens)
    assert f["cue_what_is"] == 1.0
    assert f["cue_why"] == f["cue_compare"] == f["cue_troubleshoot"] == 0.0
    assert f["multi_entity"] == 1.0
    assert f["n_qmarks"] == 1.0
    assert f["q_tokens"] == 4.0 and f["q_words"] == 4.0


def test_hard_query_cues() -> None:
    f = extract_features(HARD_Q, diffuse(), word_tokens)
    assert f["cue_why"] == f["cue_compare"] == f["cue_troubleshoot"] == 1.0
    assert f["cue_what_is"] == 0.0
    assert f["multi_entity"] == 4.0  # StatefulSet, Pod, Node, Deployment
    assert f["n_clauses"] >= 3  # ", and" → two separators


@pytest.mark.parametrize(
    ("query", "feature"),
    [
        ("kubectl get pods shows CrashLoopBackOff", "cue_troubleshoot"),
        ("my pod is not working", "cue_troubleshoot"),
        ("How do I scale a Deployment?", "cue_howto"),
        ("steps to rotate certificates", "cue_howto"),
        ("Deployment vs StatefulSet", "cue_compare"),
        ("what's the difference between a Job and a CronJob", "cue_compare"),
        ("Define a namespace", "cue_what_is"),
        ("apply `replicas: 3` with kubectl apply -f x.yaml", "has_code"),
    ],
)
def test_cue_flags(query: str, feature: str) -> None:
    assert extract_features(query, [], word_tokens)[feature] == 1.0


def test_entities_longest_match_and_abbreviations() -> None:
    assert entities_in("How do I resize a persistent volume claim?") == ["PersistentVolumeClaim"]
    assert entities_in("hpa vs vpa") == ["HorizontalPodAutoscaler", "VerticalPodAutoscaler"]
    assert entities_in("Pods and pods and PODS") == ["Pod"]
    assert entities_in("how do I deploy an app") == []


def test_retrieval_features() -> None:
    f = extract_features("q", confident(), word_tokens)
    assert f["top1"] == pytest.approx(0.88)
    assert f["gap12"] == pytest.approx(0.14)
    assert f["mean_topk"] == pytest.approx((0.88 + 0.74 + 0.72 + 0.70) / 4)
    assert f["n_distinct_docs"] == 2.0
    assert f["top_doc_share"] == pytest.approx(0.75)


def test_empty_inputs_are_safe() -> None:
    f = extract_features("", [], word_tokens)
    assert set(f) == set(FEATURE_NAMES)
    assert f["top1"] == f["gap12"] == f["mean_topk"] == f["n_distinct_docs"] == f["top_doc_share"] == 0.0
    single = extract_features("x", retrieved([0.5]), word_tokens)
    assert single["gap12"] == 0.0 and single["top_doc_share"] == 1.0


def test_deterministic() -> None:
    a = extract_features(HARD_Q, diffuse(), word_tokens)
    b = extract_features(HARD_Q, diffuse(), word_tokens)
    assert a == b
