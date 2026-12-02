"""Dense retriever over a VectorStore collection."""

from __future__ import annotations

import numpy as np

from tokenwise.core.errors import RetrievalError
from tokenwise.core.models import RetrievedChunk
from tokenwise.core.protocols import VectorStore


class Retriever:
    def __init__(self, store: VectorStore, collection: str, top_k: int = 4):
        self.store = store
        self.collection = collection
        self.top_k = top_k

    async def retrieve(self, query_vec: np.ndarray, k: int | None = None) -> list[RetrievedChunk]:
        k = self.top_k if k is None else k
        if k <= 0:
            return []
        vec = np.asarray(query_vec, dtype=np.float32).reshape(-1)
        try:
            hits = await self.store.search(self.collection, vec, k)
        except RetrievalError:
            raise
        except Exception as e:
            raise RetrievalError(f"retrieval failed: {e}") from e
        hits = sorted(hits, key=lambda h: -h.score)[:k]
        return [h.model_copy(update={"rank": i + 1}) for i, h in enumerate(hits)]
