"""Realistic Kubernetes question mix for load tests, with Zipf-distributed popularity.

Intents are ordered by expected popularity (rank 1 = most popular). Each intent has 2-3 paraphrases so the
semantic cache (not only the exact cache) gets exercised. Categories double as "expected path buckets":
popular basics should mostly be served from cache, hard troubleshooting/comparison questions mostly by the
larger tiers.
"""

from __future__ import annotations

import json
import random
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

Category = str  # "popular" | "howto" | "hard"


@dataclass(frozen=True)
class LoadQuery:
    text: str
    intent_id: str
    category: Category = "popular"


@dataclass(frozen=True)
class Intent:
    intent_id: str
    category: Category
    paraphrases: tuple[str, ...]


INTENTS: tuple[Intent, ...] = (
    # ---- popular basics
    Intent(
        "what-is-pod",
        "popular",
        (
            "What is a Pod in Kubernetes?",
            "Explain what a Kubernetes pod is.",
            "what's a pod in k8s",
        ),
    ),
    Intent(
        "what-is-deployment",
        "popular",
        (
            "What is a Deployment?",
            "What does a Kubernetes Deployment do?",
            "Explain Deployments in Kubernetes.",
        ),
    ),
    Intent(
        "service-types",
        "popular",
        (
            "What are the different Service types in Kubernetes?",
            "Explain ClusterIP vs NodePort vs LoadBalancer services.",
        ),
    ),
    Intent(
        "what-is-namespace",
        "popular",
        (
            "What is a namespace used for?",
            "What are Kubernetes namespaces?",
        ),
    ),
    Intent(
        "configmap-vs-secret",
        "popular",
        (
            "What is the difference between a ConfigMap and a Secret?",
            "ConfigMap vs Secret: when should I use each?",
            "How do Secrets differ from ConfigMaps?",
        ),
    ),
    Intent(
        "what-is-pvc",
        "popular",
        (
            "What is a PersistentVolumeClaim?",
            "What is a PVC in Kubernetes?",
        ),
    ),
    Intent(
        "what-is-ingress",
        "popular",
        (
            "What is an Ingress?",
            "What does an Ingress resource do in Kubernetes?",
        ),
    ),
    Intent(
        "what-is-daemonset",
        "popular",
        (
            "What is a DaemonSet?",
            "When would I use a DaemonSet?",
        ),
    ),
    # ---- how-tos
    Intent(
        "scale-deployment",
        "howto",
        (
            "How do I scale a deployment?",
            "How can I change the number of replicas of a Deployment?",
            "scale deployment to 5 replicas",
        ),
    ),
    Intent(
        "rolling-update",
        "howto",
        (
            "How do I perform a rolling update of a Deployment?",
            "How do I update the image of a deployment without downtime?",
        ),
    ),
    Intent(
        "rollback-deployment",
        "howto",
        (
            "How do I roll back a Deployment to a previous revision?",
            "How can I undo a bad rollout?",
        ),
    ),
    Intent(
        "configure-hpa",
        "howto",
        (
            "How do I configure a HorizontalPodAutoscaler?",
            "How do I autoscale pods based on CPU usage?",
            "set up HPA for my deployment",
        ),
    ),
    Intent(
        "liveness-probe",
        "howto",
        (
            "How do I configure a liveness probe?",
            "How do I add liveness and readiness probes to a container?",
        ),
    ),
    Intent(
        "resource-limits",
        "howto",
        (
            "How do I set CPU and memory requests and limits for a container?",
            "How do I limit memory for a pod?",
        ),
    ),
    Intent(
        "mount-configmap",
        "howto",
        (
            "How do I mount a ConfigMap as a volume?",
            "How can I use a ConfigMap as files inside a pod?",
        ),
    ),
    Intent(
        "drain-node",
        "howto",
        (
            "How do I safely drain a node for maintenance?",
            "How do I evict all pods from a node before upgrading it?",
        ),
    ),
    Intent(
        "network-policy-deny",
        "howto",
        (
            "How do I create a default deny NetworkPolicy?",
            "How do I block all ingress traffic to pods in a namespace?",
        ),
    ),
    Intent(
        "rbac-role",
        "howto",
        (
            "How do I give a service account read-only access to pods?",
            "How do I create a Role and RoleBinding for a ServiceAccount?",
        ),
    ),
    # ---- hard: troubleshooting / comparisons
    Intent(
        "crashloopbackoff",
        "hard",
        (
            "My pod is stuck in CrashLoopBackOff. How do I debug it?",
            "How do I troubleshoot a pod that keeps restarting with CrashLoopBackOff?",
        ),
    ),
    Intent(
        "pending-pod",
        "hard",
        (
            "Why is my pod stuck in Pending and how do I fix it?",
            "Pod remains Pending with FailedScheduling events, what should I check?",
        ),
    ),
    Intent(
        "statefulset-vs-deployment",
        "hard",
        (
            "When should I use a StatefulSet instead of a Deployment?",
            "Compare StatefulSets and Deployments for running a database.",
            "StatefulSet vs Deployment differences",
        ),
    ),
    Intent(
        "service-no-endpoints",
        "hard",
        (
            "My Service has no endpoints. What could be wrong?",
            "Why can't I reach my pods through the Service even though they are running?",
        ),
    ),
    Intent(
        "pdb-drain-blocked",
        "hard",
        (
            "Node drain is blocked by a PodDisruptionBudget, how do I resolve it safely?",
            "How do PodDisruptionBudgets interact with kubectl drain?",
        ),
    ),
    Intent(
        "taints-vs-affinity",
        "hard",
        (
            "What is the difference between taints/tolerations and node affinity?",
            "Should I use node affinity or taints to dedicate nodes to a workload?",
        ),
    ),
    Intent(
        "oomkilled",
        "hard",
        (
            "My container gets OOMKilled. How do memory limits and QoS classes affect this?",
            "Why was my container OOMKilled even though the node has free memory?",
        ),
    ),
)


def builtin_queries() -> list[LoadQuery]:
    return [LoadQuery(t, it.intent_id, it.category) for it in INTENTS for t in it.paraphrases]


def zipf_weights(n: int, s: float = 1.1) -> list[float]:
    w = [1.0 / (r**s) for r in range(1, n + 1)]
    z = sum(w)
    return [x / z for x in w]


def zipf_stream(seed: int = 0, s: float = 1.1, intents: Sequence[Intent] = INTENTS) -> Iterator[LoadQuery]:
    """Infinite deterministic stream: intent ~ Zipf(rank, s), paraphrase ~ uniform within the intent."""
    rng = random.Random(seed)
    weights = zipf_weights(len(intents), s)
    idx = list(range(len(intents)))
    while True:
        it = intents[rng.choices(idx, weights=weights, k=1)[0]]
        yield LoadQuery(rng.choice(it.paraphrases), it.intent_id, it.category)


def load_traffic(path: Path) -> list[LoadQuery]:
    """Load a pre-generated traffic stream (jsonl with `text` and `intent_id`; optional `category`)."""
    out: list[LoadQuery] = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except ValueError:
            continue
        text = d.get("text") or d.get("query")
        if not isinstance(text, str) or not text.strip():
            continue
        out.append(LoadQuery(text, str(d.get("intent_id") or "unknown"), str(d.get("category") or "traffic")))
    return out


def find_traffic_file(data_dir: Path = Path("data/eval")) -> Path | None:
    files = sorted(Path(data_dir).glob("traffic_*.jsonl"))
    return files[0] if files else None


def traffic_stream(queries: Sequence[LoadQuery], seed: int = 0) -> Iterator[LoadQuery]:
    """Cycle through a pre-generated (already Zipf-shaped) traffic list from a seed-dependent offset."""
    if not queries:
        raise ValueError("empty traffic list")
    i = random.Random(seed).randrange(len(queries))
    while True:
        yield queries[i % len(queries)]
        i += 1
