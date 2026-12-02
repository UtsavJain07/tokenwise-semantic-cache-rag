from __future__ import annotations

import contextlib
import secrets
from collections.abc import AsyncIterator

import pytest
from redis.asyncio import Redis

from tokenwise.cache import keys
from tokenwise.cache._redis import delete_by_pattern
from tokenwise.core.config import CacheCfg, Settings


@pytest.fixture
def cache_cfg(settings: Settings) -> CacheCfg:
    return settings.cache.model_copy()


@pytest.fixture
def ns() -> str:
    return f"test-{secrets.token_hex(4)}"


@pytest.fixture
async def redis_client(ns: str) -> AsyncIterator[Redis]:
    r = Redis.from_url("redis://localhost:6379/0")
    try:
        yield r
    finally:
        with contextlib.suppress(Exception):
            await r.ft(keys.l2_index_name(ns)).dropindex(delete_documents=False)
        await delete_by_pattern(r, f"tw:{ns}:*")
        await r.aclose()
