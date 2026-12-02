"""Kubernetes abbreviation expansion for the cache verifier.

The Quora cross-encoder has never seen "PVC" or "svc": "create a PersistentVolumeClaim" vs "make a PVC" scores
~0.001 raw but ~0.99 once "PVC" is expanded. Expansion maps kubectl short names and common jargon to the
lowercase compound kind name, word-boundary and case-insensitive. Verbs are never touched, so "create" vs
"delete" stays distinct.

Deliberately NOT expanded (ambiguous in plain English): "deploy" (verb), "no" (nodes), "po" (pods), "ha",
"quota", "limits". "kubectl" is left alone.
"""

from __future__ import annotations

import re

# Countable kinds: the plural ("pvcs") is derived as short+"s" -> full+"s".
_KINDS: dict[str, str] = {
    "pvc": "persistentvolumeclaim",
    "pv": "persistentvolume",
    "hpa": "horizontalpodautoscaler",
    "vpa": "verticalpodautoscaler",
    "ns": "namespace",
    "svc": "service",
    "cm": "configmap",
    "sa": "serviceaccount",
    "ds": "daemonset",
    "sts": "statefulset",
    "rs": "replicaset",
    "rc": "replicationcontroller",
    "crd": "customresourcedefinition",
    "cr": "custom resource",
    "cj": "cronjob",
    "csr": "certificatesigningrequest",
    "ing": "ingress",
    "netpol": "networkpolicy",
    "pdb": "poddisruptionbudget",
    "sc": "storageclass",
    "pc": "priorityclass",
    "lb": "load balancer",
    "env var": "environment variable",
}

# Uncountable / irregular terms: matched exactly as written.
_TERMS: dict[str, str] = {
    "ep": "endpoints",
    "eps": "endpointslice",
    "k8s": "kubernetes",
    "kube": "kubernetes",
    "rbac": "role-based access control",
    "cni": "container network interface",
    "csi": "container storage interface",
    "cri": "container runtime interface",
    "oci": "open container initiative",
    "oom": "out of memory",
}


def _build_table() -> dict[str, str]:
    table: dict[str, str] = {}
    for short, full in _KINDS.items():
        table[short] = full
        table[short + "s"] = full + ("es" if full.endswith("s") else "s")
    table.update(_TERMS)
    table["ings"] = "ingresses"
    return table


ABBREVIATIONS: dict[str, str] = _build_table()

# Longest keys first so "env vars" wins over "env var". The look-arounds keep "pv" in "pv-1", "kube" in
# "kube-proxy" and "cm" in "my.cm" untouched.
_PATTERN = re.compile(
    r"(?<![\w\-/.])("
    + "|".join(re.escape(k) for k in sorted(ABBREVIATIONS, key=len, reverse=True))
    + r")(?![\w\-])",
    re.IGNORECASE,
)


def expand_abbreviations(text: str) -> str:
    """Replace Kubernetes short names with their full kind names (case-insensitive, word-boundary)."""
    return _PATTERN.sub(lambda m: ABBREVIATIONS[m.group(1).lower()], text)
