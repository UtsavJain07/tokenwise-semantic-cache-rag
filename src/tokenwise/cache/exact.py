"""L1: exact-match cache on the normalized query (CONTRACTS §5)."""

from __future__ import annotations

from redis.asyncio import Redis

from tokenwise.cache import keys
from tokenwise.cache._redis import delete_by_pattern, redis_errors
from tokenwise.core.errors import CacheError
from tokenwise.core.models import CacheEntry
from tokenwise.core.textutil import normalize_query


class ExactCache:
    """`tw:{ns}:l1:{cv}:{pv}:{sha256(normalized)[:32]}` -> JSON CacheEntry with `EX ttl_s`."""

    def __init__(self, redis: Redis, ns: str, ttl_s: int):
        self.redis = redis
        self.ns = keys.safe_namespace(ns)
        self.ttl_s = int(ttl_s)

    async def get(self, normalized: str, cv: str, pv: str) -> CacheEntry | None:
        with redis_errors("l1 get"):
            raw = await self.redis.get(keys.l1_key(self.ns, cv, pv, normalized))
        if raw is None:
            return None
        try:
            entry = CacheEntry.model_validate_json(raw)
        except ValueError as e:
            raise CacheError(f"corrupt L1 entry: {e}") from e
        if entry.corpus_version != cv or entry.prompt_version != pv:
            return None  # sanitized-tag collision (practically impossible) -> never serve a wrong version
        return entry

    async def put(self, entry: CacheEntry) -> None:
        normalized = normalize_query(entry.query)
        key = keys.l1_key(self.ns, entry.corpus_version, entry.prompt_version, normalized)
        with redis_errors("l1 put"):
            await self.redis.set(key, entry.model_dump_json(), ex=max(1, self.ttl_s))

    async def purge_version(self, cv: str) -> int:
        with redis_errors("l1 purge"):
            return await delete_by_pattern(self.redis, keys.l1_version_prefix(self.ns, cv) + "*")

    async def clear(self) -> int:
        with redis_errors("l1 clear"):
            return await delete_by_pattern(self.redis, keys.l1_prefix(self.ns) + "*")

    async def count(self) -> int:
        n = 0
        with redis_errors("l1 count"):
            async for _ in self.redis.scan_iter(match=keys.l1_prefix(self.ns) + "*", count=500):
                n += 1
        return n
