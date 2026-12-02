"""L2: semantic cache on Redis vector search (HNSW / COSINE), CONTRACTS §5.

Gotchas (from the spike):
  * COSINE returns a distance in [0, 2] -> similarity = 1 - dist.
  * KNN needs DIALECT 2 and `.paging(0, k)` when k > 10.
  * A vector with the wrong byte length is NOT rejected by HSET: the hash silently fails indexing
    (`hash_indexing_failures`). We validate dim/dtype before writing.
  * FT.CREATE is not idempotent -> check FT.INFO first and tolerate "Index already exists" races.
  * TAG values are sanitized (`keys.safe_tag`) so they never need escaping.
  * Expired hashes drop out of the index automatically.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from redis.asyncio import Redis
from redis.commands.search.field import NumericField, TagField, VectorField
from redis.commands.search.index_definition import IndexDefinition, IndexType
from redis.commands.search.query import Query
from redis.exceptions import ResponseError

from tokenwise.cache import keys
from tokenwise.cache._redis import as_str, delete_by_pattern, redis_errors
from tokenwise.core.config import CacheCfg
from tokenwise.core.errors import CacheError
from tokenwise.core.models import CacheEntry
from tokenwise.core.textutil import normalize_query

log = logging.getLogger(__name__)

SCHEMA_VERSION = "l2s1"
_KNN_QUERY = "(@cv:{$cv} @pv:{$pv})=>[KNN $k @vec $B EF_RUNTIME $ef AS dist]"
_PURGE_BATCH = 1000


def _is_missing_index(e: ResponseError) -> bool:
    msg = str(e).lower()
    return "no such index" in msg or "not found" in msg or "unknown index" in msg


def as_vector_bytes(vector: np.ndarray, dim: int) -> bytes:
    """Validate and serialize a vector as little-endian float32 bytes (raises CacheError)."""
    v = np.asarray(vector)
    if v.ndim == 2 and v.shape[0] == 1:
        v = v[0]
    if v.ndim != 1 or v.shape[0] != dim:
        raise CacheError(f"vector must have shape ({dim},), got {tuple(np.shape(vector))}")
    if not np.issubdtype(v.dtype, np.number):
        raise CacheError(f"vector dtype must be numeric, got {v.dtype}")
    v = v.astype("<f4", copy=False)
    if not np.all(np.isfinite(v)):
        raise CacheError("vector contains NaN/inf")
    if float(np.linalg.norm(v)) == 0.0:
        raise CacheError("zero vector has no cosine similarity")
    return v.tobytes()


def _attrs(info: dict[Any, Any]) -> dict[str, dict[str, str]]:
    """FT.INFO 'attributes' -> {identifier: {key: value}} with str keys/values (RESP2 or RESP3, bytes or str)."""
    raw = info.get("attributes") or info.get(b"attributes") or []
    out: dict[str, dict[str, str]] = {}
    for attr in raw:
        items = list(attr)
        d = {as_str(items[i]).lower(): as_str(items[i + 1]) for i in range(0, len(items) - 1, 2)}
        if "identifier" in d:
            out[d["identifier"]] = d
    return out


class SemanticIndex:
    def __init__(self, redis: Redis, ns: str, dim: int, cfg: CacheCfg):
        self.redis = redis
        self.ns = keys.safe_namespace(ns)
        self.dim = int(dim)
        self.cfg = cfg
        self.index_name = keys.l2_index_name(self.ns)
        self.prefix = keys.l2_prefix(self.ns)
        self._ready = False

    # ------------------------------------------------------------------ schema
    @property
    def signature(self) -> str:
        return (
            f"{SCHEMA_VERSION}|dim={self.dim}|m={self.cfg.hnsw_m}|efc={self.cfg.hnsw_ef_construction}|cosine"
        )

    def _schema(self) -> list[Any]:
        return [
            TagField("cv"),
            TagField("pv"),
            NumericField("created_at"),
            VectorField(
                "vec",
                "HNSW",
                {
                    "TYPE": "FLOAT32",
                    "DIM": self.dim,
                    "DISTANCE_METRIC": "COSINE",
                    "M": self.cfg.hnsw_m,
                    "EF_CONSTRUCTION": self.cfg.hnsw_ef_construction,
                    "EF_RUNTIME": self.cfg.hnsw_ef_runtime,
                },
            ),
        ]

    def _matches(self, info: dict[Any, Any]) -> bool:
        attrs = _attrs(info)
        vec = attrs.get("vec")
        if vec is None or not {"cv", "pv", "created_at"} <= attrs.keys():
            return False
        try:
            return (
                int(vec.get("dim", -1)) == self.dim
                and vec.get("distance_metric", "").upper() == "COSINE"
                and int(vec.get("m", -1)) == self.cfg.hnsw_m
                and int(vec.get("ef_construction", -1)) == self.cfg.hnsw_ef_construction
            )
        except ValueError:
            return False

    async def _info(self) -> dict[Any, Any] | None:
        try:
            return await self.redis.ft(self.index_name).info()
        except ResponseError as e:
            if _is_missing_index(e):
                return None
            raise

    async def ensure_index(self) -> bool:
        """Create the index if missing; drop + recreate (deleting stale docs) on schema mismatch.
        Idempotent. Returns True when an index was (re)created."""
        with redis_errors("l2 ensure_index"):
            info = await self._info()
            meta = await self.redis.get(keys.l2_meta_key(self.ns))
            meta_s = as_str(meta) if meta is not None else None
            if info is not None:
                if self._matches(info) and meta_s in (None, self.signature):
                    if meta_s is None:
                        await self.redis.set(keys.l2_meta_key(self.ns), self.signature)
                    self._ready = True
                    return False
                log.warning("cache index %s schema mismatch (meta=%s) -> recreating", self.index_name, meta_s)
                await self._drop_index()
                await delete_by_pattern(self.redis, self.prefix + "*")
            try:
                await self.redis.ft(self.index_name).create_index(
                    self._schema(),
                    definition=IndexDefinition(prefix=[self.prefix], index_type=IndexType.HASH),
                )
            except ResponseError as e:
                if "already exists" not in str(e).lower():
                    raise
            await self.redis.set(keys.l2_meta_key(self.ns), self.signature)
            self._ready = True
            return True

    async def _drop_index(self) -> None:
        try:
            await self.redis.ft(self.index_name).dropindex(delete_documents=False)
        except ResponseError as e:
            if not _is_missing_index(e):
                raise

    # ------------------------------------------------------------------ data
    async def put(self, entry: CacheEntry, vector: np.ndarray) -> str:
        """Upsert one entry; key = entry_id(normalized, cv, pv) so re-stores overwrite. Returns the key."""
        blob = as_vector_bytes(vector, self.dim)
        normalized = normalize_query(entry.query)
        eid = keys.entry_id(normalized, entry.corpus_version, entry.prompt_version)
        key = keys.l2_key(self.ns, eid)
        mapping = {
            "vec": blob,
            "cv": keys.safe_tag(entry.corpus_version),
            "pv": keys.safe_tag(entry.prompt_version),
            "created_at": float(entry.created_at),
            "entry": entry.model_dump_json(),
        }
        with redis_errors("l2 put"):
            async with self.redis.pipeline(transaction=True) as pipe:
                pipe.hset(key, mapping=mapping)
                pipe.expire(key, max(1, int(self.cfg.ttl_s)))
                await pipe.execute()
        return key

    async def knn(self, vector: np.ndarray, cv: str, pv: str, k: int) -> list[tuple[CacheEntry, float]]:
        """Top-k entries of (cv, pv) by cosine similarity (1 - dist), best first."""
        if k <= 0:
            return []
        blob = as_vector_bytes(vector, self.dim)
        q = Query(_KNN_QUERY).sort_by("dist").return_fields("dist", "entry").paging(0, k).dialect(2)
        params = {
            "cv": keys.safe_tag(cv),
            "pv": keys.safe_tag(pv),
            "k": int(k),
            "ef": max(int(self.cfg.hnsw_ef_runtime), int(k)),
            "B": blob,
        }
        with redis_errors("l2 knn"):
            try:
                res = await self.redis.ft(self.index_name).search(q, query_params=params)
            except ResponseError as e:
                if _is_missing_index(e):  # index dropped behind our back (FLUSHALL, clear elsewhere)
                    await self.ensure_index()
                    return []
                raise
        out: list[tuple[CacheEntry, float]] = []
        for doc in res.docs:
            try:
                entry = CacheEntry.model_validate_json(as_str(doc.entry))
                sim = 1.0 - float(as_str(doc.dist))
            except (AttributeError, ValueError) as e:
                log.warning("skipping corrupt L2 doc %s: %s", getattr(doc, "id", "?"), e)
                continue
            if entry.corpus_version != cv or entry.prompt_version != pv:
                continue
            out.append((entry, sim))
        out.sort(key=lambda t: -t[1])
        return out

    async def purge_version(self, cv: str) -> int:
        """Delete every L2 entry of corpus version `cv`. Returns the number of hashes removed."""
        q = Query("@cv:{$cv}").no_content().paging(0, _PURGE_BATCH).dialect(2)
        removed = 0
        with redis_errors("l2 purge"):
            for _ in range(10_000):  # hard stop; each round removes up to _PURGE_BATCH docs
                try:
                    res = await self.redis.ft(self.index_name).search(
                        q, query_params={"cv": keys.safe_tag(cv)}
                    )
                except ResponseError as e:
                    if _is_missing_index(e):
                        return removed
                    raise
                ids = [d.id for d in res.docs]
                if not ids:
                    break
                n = int(await self.redis.unlink(*ids))
                removed += n
                if n == 0:  # only ghosts of already-expired keys left
                    break
        return removed

    async def clear(self) -> int:
        """Delete all `tw:{ns}:l2:*` hashes and drop the index (call ensure_index() before reuse)."""
        with redis_errors("l2 clear"):
            await self._drop_index()
            n = await delete_by_pattern(self.redis, self.prefix + "*")
            await self.redis.delete(keys.l2_meta_key(self.ns))
        self._ready = False
        return n

    async def count(self) -> int:
        with redis_errors("l2 count"):
            info = await self._info()
        if info is None:
            return 0
        return int(as_str(info.get("num_docs", info.get(b"num_docs", 0))))

    async def indexing_failures(self) -> int:
        with redis_errors("l2 info"):
            info = await self._info()
        if info is None:
            return 0
        return int(as_str(info.get("hash_indexing_failures", info.get(b"hash_indexing_failures", 0))))
