"""Small Redis helpers shared by the exact and semantic layers."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from redis.asyncio import Redis
from redis.exceptions import RedisError

from tokenwise.core.errors import CacheError


@contextmanager
def redis_errors(op: str) -> Iterator[None]:
    """Translate redis-py / socket failures into CacheError (the pipeline fails open on CacheError)."""
    try:
        yield
    except CacheError:
        raise
    except (RedisError, OSError) as e:
        raise CacheError(f"redis {op} failed: {type(e).__name__}: {e}") from e


def as_str(v: object) -> str:
    if isinstance(v, bytes | bytearray):
        return v.decode("utf-8")
    return str(v)


async def delete_by_pattern(redis: Redis, pattern: str, batch: int = 500) -> int:
    """SCAN + UNLINK every key matching `pattern`. Returns the number of keys removed."""
    removed = 0
    buf: list[bytes | str] = []
    async for key in redis.scan_iter(match=pattern, count=batch):
        buf.append(key)
        if len(buf) >= batch:
            removed += int(await redis.unlink(*buf))
            buf.clear()
    if buf:
        removed += int(await redis.unlink(*buf))
    return removed
