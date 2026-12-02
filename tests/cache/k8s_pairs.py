"""Hand-made Kubernetes query pairs for verifier / tau evaluation: (a, b, same_intent)."""

from __future__ import annotations

PAIRS: list[tuple[str, str, bool]] = [
    # paraphrases
    ("How do I create a PersistentVolumeClaim?", "How can I make a PVC?", True),
    ("How do I scale a Deployment?", "How to scale a deployment", True),
    ("What is a Kubernetes Service?", "What is a k8s svc?", True),
    ("How do I mount a ConfigMap as a volume?", "How can I mount a cm into a pod as a volume?", True),
    ("How do I view the logs of a pod?", "How can I see the logs for a pod?", True),
    ("What is a DaemonSet used for?", "What's the purpose of a ds?", True),
    ("How do I configure an HPA?", "How do I set up horizontal pod autoscaling?", True),
    # hard negatives (same topic, different intent)
    ("How do I create a PersistentVolumeClaim?", "How do I delete a PersistentVolumeClaim?", False),
    ("How do I scale a Deployment?", "How do I scale a StatefulSet?", False),
    ("How do I drain a node?", "How do I cordon a node?", False),
    ("How do I expose a Deployment with a Service?", "How do I expose a Deployment with an Ingress?", False),
    ("Why is my pod stuck in Pending?", "Why is my pod stuck in CrashLoopBackOff?", False),
    ("How do I create a Secret?", "How do I create a ConfigMap?", False),
    (
        "How do I increase the memory limit of a container?",
        "How do I decrease the memory limit of a container?",
        False,
    ),
]
