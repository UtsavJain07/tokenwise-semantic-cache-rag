from __future__ import annotations

import pytest

from tokenwise.cache.abbrev import ABBREVIATIONS, expand_abbreviations
from tokenwise.core.textutil import normalize_query


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("How can I make a PVC?", "How can I make a persistentvolumeclaim?"),
        ("list PVCs", "list persistentvolumeclaims"),
        ("bind a pv", "bind a persistentvolume"),
        ("pvs and pvcs", "persistentvolumes and persistentvolumeclaims"),
        ("What is a k8s svc?", "What is a kubernetes service?"),
        ("Configure an HPA", "Configure an horizontalpodautoscaler"),
        ("mount a cm into a pod", "mount a configmap into a pod"),
        ("create an sa", "create an serviceaccount"),
        ("ds vs sts", "daemonset vs statefulset"),
        ("scale the rs", "scale the replicaset"),
        ("install a CRD", "install a customresourcedefinition"),
        ("set up RBAC", "set up role-based access control"),
        ("write a netpol", "write a networkpolicy"),
        ("pick a CNI plugin", "pick a container network interface plugin"),
        ("env vars from a ConfigMap", "environment variables from a ConfigMap"),
        ("delete the ns", "delete the namespace"),
        ("add a PDB", "add a poddisruptionbudget"),
        ("expose via ing", "expose via ingress"),
    ],
)
def test_expansions(text: str, expected: str) -> None:
    assert expand_abbreviations(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "How do I deploy an app?",  # 'deploy' is a verb, never expanded
        "kubectl get pods",
        "kube-proxy modes",  # hyphenated names are left alone
        "delete pv-0001",
        "open my.cm file",
        "PersistentVolumeClaim",  # already full
        "persuade the svchost",  # no partial-word matches
        "Is there a node quota",
    ],
)
def test_untouched(text: str) -> None:
    assert expand_abbreviations(text) == text


def test_case_insensitive() -> None:
    assert expand_abbreviations("PvC") == expand_abbreviations("pvc") == "persistentvolumeclaim"


def test_table_values_are_lowercase() -> None:
    assert all(v == v.lower() for v in ABBREVIATIONS.values())
    assert "deploy" not in ABBREVIATIONS and "no" not in ABBREVIATIONS and "kubectl" not in ABBREVIATIONS


def test_create_and_delete_stay_distinct() -> None:
    a, b = "How do I create a PVC?", "How do I delete a PVC?"
    assert normalize_query(a) != normalize_query(b)
    assert expand_abbreviations(normalize_query(a)) != expand_abbreviations(normalize_query(b))
    assert "create" in expand_abbreviations(a) and "delete" in expand_abbreviations(b)


def test_normalization_does_not_drop_negation() -> None:
    assert normalize_query("Why is my pod not starting?") != normalize_query("Why is my pod starting?")
