"""Qdrant implementation of `core.protocols.VectorStore` (async client, cosine HNSW)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models as qm

from tokenwise.core.errors import RetrievalError
from tokenwise.core.models import Chunk, RetrievedChunk


class QdrantStore:
    def __init__(
        self,
        url: str = "http://localhost:6333",
        hnsw_m: int = 16,
        ef_construct: int = 128,
        search_ef: int = 64,
        batch_size: int = 256,
        timeout: int = 30,
        check_compatibility: bool = True,
    ):
        self.url = url
        self.hnsw_m = hnsw_m
        self.ef_construct = ef_construct
        self.search_ef = search_ef
        self.batch_size = batch_size
        self._client = AsyncQdrantClient(url=url, timeout=timeout, check_compatibility=check_compatibility)

    async def ensure_collection(self, name: str, dim: int) -> None:
        if await self._client.collection_exists(name):
            info = await self._client.get_collection(name)
            vectors = info.config.params.vectors
            size = getattr(vectors, "size", None)
            if size is not None and size != dim:
                raise RetrievalError(f"collection {name!r} has dim {size}, expected {dim}")
            return
        try:
            await self._client.create_collection(
                collection_name=name,
                vectors_config=qm.VectorParams(size=dim, distance=qm.Distance.COSINE),
                hnsw_config=qm.HnswConfigDiff(m=self.hnsw_m, ef_construct=self.ef_construct),
            )
        except Exception:
            # lost a creation race with another process: fine if it exists now
            if not await self._client.collection_exists(name):
                raise

    async def upsert(self, name: str, chunks: Sequence[Chunk], vectors: np.ndarray) -> int:
        vecs = np.asarray(vectors, dtype=np.float32)
        if len(chunks) != len(vecs):
            raise RetrievalError(f"{len(chunks)} chunks but {len(vecs)} vectors")
        for i in range(0, len(chunks), self.batch_size):
            points = [
                qm.PointStruct(id=c.id, vector=v.tolist(), payload=c.model_dump(mode="json"))
                for c, v in zip(chunks[i : i + self.batch_size], vecs[i : i + self.batch_size], strict=True)
            ]
            await self._client.upsert(collection_name=name, points=points, wait=True)
        return len(chunks)

    async def search(self, name: str, vector: np.ndarray, k: int) -> list[RetrievedChunk]:
        try:
            res = await self._client.query_points(
                collection_name=name,
                query=np.asarray(vector, dtype=np.float32).tolist(),
                limit=k,
                with_payload=True,
                search_params=qm.SearchParams(hnsw_ef=max(self.search_ef, k)),
            )
        except Exception as e:
            raise RetrievalError(f"qdrant search failed on {name!r}: {e}") from e
        return [
            RetrievedChunk(chunk=Chunk.model_validate(p.payload), score=float(p.score), rank=r + 1)
            for r, p in enumerate(res.points)
        ]

    async def count(self, name: str) -> int:
        if not await self._client.collection_exists(name):
            return 0
        return (await self._client.count(collection_name=name, exact=True)).count

    async def healthy(self) -> bool:
        try:
            await self._client.get_collections()
            return True
        except Exception:
            return False

    async def delete_collection(self, name: str) -> bool:
        return bool(await self._client.delete_collection(collection_name=name))

    async def list_collections(self) -> list[str]:
        return [c.name for c in (await self._client.get_collections()).collections]

    async def aclose(self) -> None:
        await self._client.close()
