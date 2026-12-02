"""Cheap, deterministic routing features computed from the query text and the retrieval result.

Everything here is pure Python (regex + arithmetic): no network, no model calls, < 1 ms per query.
The same function is used online (router) and offline (eval/train_router.py), so the learned router
sees exactly the features it was trained on.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable

from tokenwise.core.models import RetrievedChunk

FEATURE_NAMES: tuple[str, ...] = (
    "q_tokens",
    "q_words",
    "n_clauses",
    "n_qmarks",
    "has_code",
    "cue_why",
    "cue_compare",
    "cue_troubleshoot",
    "cue_howto",
    "cue_what_is",
    "multi_entity",
    "top1",
    "gap12",
    "mean_topk",
    "n_distinct_docs",
    "top_doc_share",
)

# Kubernetes kinds (canonical name -> accepted spellings / common abbreviations, matched case-insensitively
# as whole words, optional plural). Overlapping matches are resolved longest-first, so "persistent volume
# claim" counts once as PersistentVolumeClaim, not also as PersistentVolume / Volume.
_KINDS: dict[str, tuple[str, ...]] = {
    "Pod": ("pod",),
    "Deployment": ("deployment",),
    "ReplicaSet": ("replicaset", "replica set", "rs"),
    "StatefulSet": ("statefulset", "stateful set", "sts"),
    "DaemonSet": ("daemonset", "daemon set", "ds"),
    "Job": ("job",),
    "CronJob": ("cronjob", "cron job"),
    "Service": ("service", "svc"),
    "Ingress": ("ingress",),
    "Gateway": ("gateway",),
    "NetworkPolicy": ("networkpolicy", "network policy"),
    "ConfigMap": ("configmap", "config map", "cm"),
    "Secret": ("secret",),
    "PersistentVolumeClaim": ("persistentvolumeclaim", "persistent volume claim", "pvc"),
    "PersistentVolume": ("persistentvolume", "persistent volume", "pv"),
    "StorageClass": ("storageclass", "storage class"),
    "Volume": ("volume",),
    "Namespace": ("namespace", "ns"),
    "Node": ("node",),
    "ServiceAccount": ("serviceaccount", "service account", "sa"),
    "Role": ("role", "clusterrole", "rolebinding", "clusterrolebinding"),
    "HorizontalPodAutoscaler": ("horizontalpodautoscaler", "horizontal pod autoscaler", "hpa"),
    "VerticalPodAutoscaler": ("verticalpodautoscaler", "vertical pod autoscaler", "vpa"),
    "PodDisruptionBudget": ("poddisruptionbudget", "pod disruption budget", "pdb"),
    "ResourceQuota": ("resourcequota", "resource quota"),
    "LimitRange": ("limitrange", "limit range"),
    "CustomResourceDefinition": ("customresourcedefinition", "crd"),
    "EndpointSlice": ("endpointslice", "endpoint slice", "endpoints"),
    "PriorityClass": ("priorityclass", "priority class"),
}


def _kind_pattern(spellings: tuple[str, ...]) -> re.Pattern[str]:
    alts = sorted((re.escape(s).replace(r"\ ", r"\s+") for s in spellings), key=len, reverse=True)
    return re.compile(r"\b(?:" + "|".join(alts) + r")(?:e?s)?\b", re.IGNORECASE)


_KIND_PATTERNS: dict[str, re.Pattern[str]] = {k: _kind_pattern(v) for k, v in _KINDS.items()}

_RE_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9'_./:-]*")
_RE_CLAUSE_SEP = re.compile(r"\b(?:and|or|but|then|while|whereas|also)\b|[,;]", re.IGNORECASE)
_RE_CODE = re.compile(
    r"`|\bkubectl\b|\bhelm\b|\bapiVersion\b|\bkind:\s|\bmetadata:|\bspec:|^\s*-{3}\s*$|\s--[a-z][a-z-]+"
    r"|\.ya?ml\b|\{\{|\$\(|\b[a-z]+\.[a-z]+/[a-z0-9.-]+\b",
    re.IGNORECASE | re.MULTILINE,
)
_RE_WHY = re.compile(r"\bwhy\b|\bwhat causes\b|\breason (?:for|why)\b", re.IGNORECASE)
_RE_COMPARE = re.compile(
    r"\bvs\.?\b|\bversus\b|\bcompar(?:e|ed|ing|ison)\b|\bdifferen(?:ce|ces|t)\b|\bbetter\b"
    r"|\bpros and cons\b|\btrade-?offs?\b|\binstead of\b|\bwhen (?:should|to) (?:i )?use\b",
    re.IGNORECASE,
)
_RE_TROUBLE = re.compile(
    r"\berrors?\b|\bfail(?:s|ed|ing|ure)?\b|\bcrash\w*\b|\bstuck\b|\bpending\b|\bnot working\b"
    r"|\bdoesn'?t work\b|\bdebug\w*\b|\bwhy is my\b|\btroubleshoot\w*\b|\bbroken\b|\bcan'?t\b|\bcannot\b"
    r"|\bunable\b|\bimagepullbackoff\b|\bcrashloopbackoff\b|\boomkilled\b|\bevicted\b|\btimeouts?\b"
    r"|\brefused\b|\bdenied\b|\bforbidden\b|\bhangs?\b|\bnot (?:starting|ready|running|scheduling)\b",
    re.IGNORECASE,
)
_RE_HOWTO = re.compile(
    r"\bhow (?:do|can|should) (?:i|you|we)\b|\bhow to\b|\bsteps?\b|\bset ?up\b|\bconfigure\b|\binstall\b",
    re.IGNORECASE,
)
_RE_WHAT_IS = re.compile(
    r"^\s*(?:what\s+(?:is|are|'s)|what's|define|definition of|meaning of|explain what)\b", re.IGNORECASE
)


def _flag(pattern: re.Pattern[str], text: str) -> float:
    return 1.0 if pattern.search(text) else 0.0


def entities_in(query: str) -> list[str]:
    """Canonical Kubernetes kinds mentioned in `query` (sorted, distinct)."""
    spans = [(m.start(), m.end(), kind) for kind, p in _KIND_PATTERNS.items() for m in p.finditer(query)]
    spans.sort(key=lambda s: (-(s[1] - s[0]), s[0]))
    taken: list[tuple[int, int]] = []
    found: set[str] = set()
    for start, end, kind in spans:
        if any(start < e and s < end for s, e in taken):
            continue
        taken.append((start, end))
        found.add(kind)
    return sorted(found)


def extract_features(
    query: str,
    retrieved: list[RetrievedChunk],
    count_tokens: Callable[[str], int],
) -> dict[str, float]:
    """Return a dict with exactly the keys in FEATURE_NAMES (all floats)."""
    q = query.strip()
    words = _RE_WORD.findall(q)
    scores = sorted((float(r.score) for r in retrieved), reverse=True)
    top1 = scores[0] if scores else 0.0
    top2 = scores[1] if len(scores) > 1 else 0.0
    doc_counts = Counter(r.chunk.doc_id for r in retrieved)
    n = len(retrieved)

    feats: dict[str, float] = {
        "q_tokens": float(count_tokens(q)) if q else 0.0,
        "q_words": float(len(words)),
        "n_clauses": float(1 + len(_RE_CLAUSE_SEP.findall(q))) if q else 0.0,
        "n_qmarks": float(q.count("?")),
        "has_code": _flag(_RE_CODE, q),
        "cue_why": _flag(_RE_WHY, q),
        "cue_compare": _flag(_RE_COMPARE, q),
        "cue_troubleshoot": _flag(_RE_TROUBLE, q),
        "cue_howto": _flag(_RE_HOWTO, q),
        "cue_what_is": _flag(_RE_WHAT_IS, q),
        "multi_entity": float(len(entities_in(q))),
        "top1": top1,
        "gap12": (top1 - top2) if len(scores) > 1 else 0.0,
        "mean_topk": (sum(scores) / n) if n else 0.0,
        "n_distinct_docs": float(len(doc_counts)),
        "top_doc_share": (max(doc_counts.values()) / n) if n else 0.0,
    }
    return {k: feats[k] for k in FEATURE_NAMES}
