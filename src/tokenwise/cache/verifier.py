"""Duplicate-question verifiers for semantic-cache candidates.

`CrossEncoderVerifier` uses fastembed's ONNX cross-encoder runtime with the Quora duplicate-question model
(`cross-encoder/quora-distilroberta-base`, int8 ARM64 ONNX file, no torch). MS-MARCO / Jina rerankers fail the
"create vs delete a PersistentVolumeClaim" test (they score topical relevance, not same-intent), Quora does not.
Raw output is a logit -> sigmoid. Kubernetes abbreviations are expanded on both sides first ("PVC" is unknown
to the model).
"""

from __future__ import annotations

import asyncio
import logging
import math
import re
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from tokenwise.cache.abbrev import expand_abbreviations

log = logging.getLogger(__name__)

_REGISTER_LOCK = threading.Lock()


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


def custom_model_name(model_id: str, model_file: str) -> str:
    """Name under which a (hf repo, onnx file) pair is registered with fastembed."""
    stem = re.sub(r"[^A-Za-z0-9]+", "-", model_file.rsplit("/", 1)[-1].removesuffix(".onnx")).strip("-")
    return f"tokenwise/{model_id.rsplit('/', 1)[-1]}-{stem}"


class CrossEncoderVerifier:
    """Verifier protocol: `await score([(query, candidate_query), ...]) -> [0..1, ...]`.

    The model is loaded lazily (first `score()` or `warmup()`) inside a dedicated single-thread executor, which
    also serializes inference (ONNX sessions are not re-entrant-friendly and the work is CPU bound).
    """

    def __init__(
        self,
        model_id: str = "cross-encoder/quora-distilroberta-base",
        model_file: str | None = "onnx/model_qint8_arm64.onnx",
        expand: bool = True,
        threads: int | None = None,
        cache_dir: str | None = None,
        batch_size: int = 32,
    ):
        self.model_id = model_id
        self.model_file = model_file
        self.expand = expand
        self.threads = threads
        self.cache_dir = cache_dir
        self.batch_size = batch_size
        self._model: Any = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tw-verifier")

    # ------------------------------------------------------------------ model
    def _fastembed_name(self) -> str:
        from fastembed.common.model_description import ModelSource
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        if self.model_file is None:
            return self.model_id  # must be a model fastembed already supports
        name = custom_model_name(self.model_id, self.model_file)
        with _REGISTER_LOCK:
            known = {m["model"] for m in TextCrossEncoder.list_supported_models()}
            if name not in known:
                TextCrossEncoder.add_custom_model(
                    model=name,
                    sources=ModelSource(hf=self.model_id),
                    model_file=self.model_file,
                    description="Quora duplicate-question cross-encoder (TokenWise cache verifier)",
                    license="apache-2.0",
                    size_in_gb=0.09,
                )
        return name

    def _load_sync(self) -> Any:
        if self._model is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            import tokenwise  # noqa: F401  (pins FASTEMBED_CACHE_PATH to .cache/)

            name = self._fastembed_name()
            log.info("loading verifier %s (%s)", self.model_id, self.model_file)
            self._model = TextCrossEncoder(name, cache_dir=self.cache_dir, threads=self.threads)
        return self._model

    def _prep(self, text: str) -> str:
        return expand_abbreviations(text) if self.expand else text

    def _score_sync(self, pairs: list[tuple[str, str]]) -> list[float]:
        model = self._load_sync()
        prepped = [(self._prep(a), self._prep(b)) for a, b in pairs]
        logits = model.rerank_pairs(prepped, batch_size=self.batch_size)
        return [_sigmoid(float(x)) for x in logits]

    async def warmup(self) -> None:
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._executor, self._load_sync)

    async def score(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, self._score_sync, list(pairs))

    async def aclose(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)


class IdentityVerifier:
    """Accepts everything (score 1.0). Use to disable verification while keeping the code path."""

    model_id = "identity"

    async def score(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        return [1.0 for _ in pairs]
