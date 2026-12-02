"""Local ONNX embeddings via fastembed (BAAI/bge-small-en-v1.5, 384-d)."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

import tokenwise  # noqa: F401  (sets FASTEMBED_CACHE_PATH before fastembed is imported)
from tokenwise.core.models import EmbedKind


class FastEmbedEmbedder:
    """Implements `core.protocols.Embedder`.

    - kind="query": prepends `query_prefix` (BGE retrieval instruction; fastembed does not add it).
    - kind="similarity" / "passage": raw text.
    Model loading is lazy and happens on the dedicated single worker thread.
    """

    def __init__(
        self,
        model_id: str = "BAAI/bge-small-en-v1.5",
        query_prefix: str = "Represent this sentence for searching relevant passages: ",
        threads: int | None = None,
        batch_size: int = 64,
        dim: int = 384,
    ):
        self.model_id = model_id
        self.query_prefix = query_prefix
        self.threads = threads
        self.batch_size = batch_size
        self.dim = dim
        self._model: Any = None
        self._wp_tokenizer: Any = None
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tw-embed")

    # ---- model
    def _load(self) -> Any:
        with self._lock:
            if self._model is None:
                from fastembed import TextEmbedding

                self._model = TextEmbedding(self.model_id, threads=self.threads)
            return self._model

    def _texts_for(self, texts: Sequence[str], kind: EmbedKind) -> list[str]:
        if kind == "query":
            return [self.query_prefix + t for t in texts]
        return list(texts)

    def embed_sync(self, texts: Sequence[str], kind: EmbedKind) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        model = self._load()
        vecs = list(model.embed(self._texts_for(texts, kind), batch_size=self.batch_size))
        arr = np.asarray(vecs, dtype=np.float32).reshape(len(texts), -1)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return arr / norms

    async def embed(self, texts: Sequence[str], kind: EmbedKind) -> np.ndarray:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, self.embed_sync, list(texts), kind)

    async def warmup(self) -> None:
        await self.embed(["warmup"], "similarity")

    # ---- tokenizer
    def _tokenizer(self) -> Any:
        if self._wp_tokenizer is None:
            from tokenizers import Tokenizer

            base = self._load().model.tokenizer  # fastembed's tokenizers.Tokenizer (truncates at 512)
            tok = Tokenizer.from_str(base.to_str())  # copy: never mutate the model's own tokenizer
            tok.no_truncation()
            tok.no_padding()
            self._wp_tokenizer = tok
        return self._wp_tokenizer

    def wordpiece_len(self, text: str) -> int:
        """WordPiece tokens of `text` without special tokens and without truncation."""
        return len(self._tokenizer().encode(text, add_special_tokens=False).ids)

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
