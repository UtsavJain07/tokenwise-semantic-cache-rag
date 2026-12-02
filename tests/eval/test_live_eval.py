"""Live smoke tests (real APIs). Excluded by default; run with:
    TW_ALLOW_LIVE=1 uv run pytest -q -m live tests/eval/test_live_eval.py
Budget: 1 datagen call (gemini-3.5-flash-lite) + 1 judge call (gemma-4-31b-it); a hard guard caps the
module at 3 calls in total (covers one parse retry).
"""

from __future__ import annotations

import os

import pytest

from eval.build_dataset import generate_questions
from eval.datasets import Passage
from eval.judge import Judge
from tokenwise.core.config import load_settings
from tokenwise.core.models import LLMRequest, LLMResponse

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.environ.get("TW_ALLOW_LIVE") != "1", reason="set TW_ALLOW_LIVE=1 for live tests"),
]

_BUDGET = {"left": int(os.environ.get("TW_LIVE_BUDGET", "3"))}


class BudgetGuard:
    def __init__(self, inner):  # noqa: ANN001
        self.inner = inner

    async def complete(self, req: LLMRequest) -> LLMResponse:
        if _BUDGET["left"] <= 0:
            pytest.fail("live call budget exhausted")
        _BUDGET["left"] -= 1
        return await self.inner.complete(req)

    async def aclose(self) -> None:
        await self.inner.aclose()


PASSAGES = [
    Passage(
        passage_id="live1", doc_id="d1", source_path="content/en/docs/concepts/workloads/pods/_index.md",
        url="https://kubernetes.io/docs/concepts/workloads/pods/", title="Pods",
        text=("Pods are the smallest deployable units of computing that you can create and manage in Kubernetes. "
              "A Pod is a group of one or more containers, with shared storage and network resources, and a "
              "specification for how to run the containers. A Pod's contents are always co-located and co-scheduled, "
              "and run in a shared context."),
        char_start=0, char_end=330,
    ),
    Passage(
        passage_id="live2", doc_id="d2", source_path="content/en/docs/tasks/run-application/scale.md",
        url="https://kubernetes.io/docs/tasks/run-application/scale/", title="Scale a Deployment",
        text=("You can scale a Deployment by using the following command: kubectl scale deployment/nginx-deployment "
              "--replicas=10. Assuming horizontal Pod autoscaling is enabled in your cluster, you can set up an "
              "autoscaler for your Deployment and choose the minimum and maximum number of Pods you want to run "
              "based on the CPU utilization of your existing Pods: kubectl autoscale deployment/nginx-deployment "
              "--min=10 --max=15 --cpu-percent=80."),
        char_start=0, char_end=400,
    ),
    Passage(
        passage_id="live3", doc_id="d3", source_path="content/en/docs/concepts/storage/persistent-volumes.md",
        url="https://kubernetes.io/docs/concepts/storage/persistent-volumes/", title="Persistent Volumes",
        text=("The reclaim policy for a PersistentVolume tells the cluster what to do with the volume after it has "
              "been released of its claim. Currently, volumes can either be Retained, Recycled, or Deleted. The "
              "Retain reclaim policy allows for manual reclamation of the resource. When the PersistentVolumeClaim "
              "is deleted, the PersistentVolume still exists and the volume is considered released, but it is not "
              "yet available for another claim because the previous claimant's data remains on the volume."),
        char_start=0, char_end=480,
    ),
]  # fmt: skip


@pytest.fixture
def live_llm():  # noqa: ANN201
    from tokenwise.llm.provider_client import ProviderRouterClient

    return BudgetGuard(ProviderRouterClient(load_settings("full")))


async def test_live_generate_questions(live_llm) -> None:  # noqa: ANN001
    try:
        qs = await generate_questions(PASSAGES, live_llm, "gemini-3.5-flash-lite", per_call=4)
    finally:
        await live_llm.aclose()
    for q in qs:
        print(f"[{q.difficulty}] {q.question}\n    -> {q.reference_answer}")
    assert len(qs) >= 2
    assert all("passage" not in q.question.lower() for q in qs)


async def test_live_judge(live_llm) -> None:  # noqa: ANN001
    judge = Judge(live_llm, "gemma-4-31b-it")
    try:
        v = await judge.judge(
            "How do I scale the nginx Deployment to 10 replicas?",
            "Run `kubectl scale deployment/nginx-deployment --replicas=10`.",
            "Use `kubectl scale deployment/nginx-deployment --replicas=10` [1].",
            [PASSAGES[1].text],
        )
    finally:
        await live_llm.aclose()
    print(v.model_dump(exclude={"raw"}), "\nRAW:", v.raw[:600])
    assert v.parse_ok and v.correctness is not None and v.correctness >= 4
