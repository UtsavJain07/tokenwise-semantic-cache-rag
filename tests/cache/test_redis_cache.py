"""Integration tests against the docker Redis (search module). Each test uses its own namespace and cleans up."""

from __future__ import annotations

import asyncio
import time

import numpy as np
import pytest
from redis.asyncio import Redis
from redis.backoff import NoBackoff
from redis.retry import Retry

from tests.cache.helpers import make_entry, near, rand_unit
from tests.contracts.suites import cache_contract
from tokenwise.cache import TwoLayerCache, build_cache, keys, make_redis
from tokenwise.cache.semantic import SemanticIndex
from tokenwise.core.config import CacheCfg, Settings
from tokenwise.core.errors import CacheError
from tokenwise.core.protocols import Cache
from tokenwise.testing.fakes import FakeVerifier, NullMetrics

pytestmark = pytest.mark.integration

Q = "How do I create a PersistentVolumeClaim?"


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(11)


async def _cache(redis: Redis, cfg: CacheCfg, ns: str, verifier=None, metrics=None) -> TwoLayerCache:  # noqa: ANN001
    return await TwoLayerCache.create(redis, cfg, verifier, metrics or NullMetrics(), dim=384, namespace=ns)


async def test_contract(redis_client: Redis, cache_cfg: CacheCfg, ns: str) -> None:
    cache = await _cache(redis_client, cache_cfg, ns, FakeVerifier(default=1.0))
    assert isinstance(cache, Cache)
    await cache_contract(cache)


async def test_key_layout_and_ttl_set(redis_client: Redis, cache_cfg: CacheCfg, ns: str, rng) -> None:  # noqa: ANN001
    cache = await _cache(redis_client, cache_cfg, ns)
    e = make_entry(Q)
    await cache.store(e, rand_unit(rng))
    l1 = keys.l1_key(ns, "cv1", "v1", e.normalized_query)
    l2 = keys.l2_key(ns, e.entry_id)
    assert await redis_client.exists(l1) and await redis_client.exists(l2)
    assert 0 < await redis_client.ttl(l1) <= cache_cfg.ttl_s
    assert 0 < await redis_client.ttl(l2) <= cache_cfg.ttl_s
    h = await redis_client.hgetall(l2)
    assert set(h) == {b"vec", b"cv", b"pv", b"created_at", b"entry"}
    assert len(h[b"vec"]) == 384 * 4 and h[b"cv"] == b"cv1" and h[b"pv"] == b"v1"
    assert await cache.semantic.count() == 1 and await cache.semantic.indexing_failures() == 0


async def test_semantic_verifier_and_rejections(
    redis_client: Redis, cache_cfg: CacheCfg, ns: str, rng
) -> None:  # noqa: ANN001
    neg = "How do I delete a PersistentVolumeClaim?"
    metrics = NullMetrics()
    cache = await _cache(
        redis_client, cache_cfg, ns, FakeVerifier(default=0.95, mapping={(neg, Q): 0.001}), metrics
    )
    v = rand_unit(rng)
    await cache.store(make_entry(Q), v)
    await cache.store(make_entry("unrelated question about ingress"), near(v, 0.3, rng))
    res = await cache.lookup(neg, near(v, 0.97, rng), "cv1", "v1")
    assert res.hit is None and res.candidates == 2
    by_reason = {r.reason: r for r in res.rejected}
    assert by_reason["verifier"].query == Q and by_reason["verifier"].similarity == pytest.approx(
        0.97, abs=1e-3
    )
    assert by_reason["below_tau"].similarity == pytest.approx(0.3 * 0.97, abs=0.1)
    ok = await cache.lookup("How can I make a PVC?", near(v, 0.96, rng), "cv1", "v1")
    assert ok.hit is not None and ok.hit.layer == "semantic"
    assert ok.hit.similarity == pytest.approx(0.96, abs=1e-3)
    assert metrics.cache_events == [
        ("exact", "miss"), ("semantic", "rejected"), ("exact", "miss"), ("semantic", "hit"),
    ]  # fmt: skip


async def test_unsafe_version_strings(redis_client: Redis, cache_cfg: CacheCfg, ns: str, rng) -> None:  # noqa: ANN001
    cache = await _cache(redis_client, cache_cfg, ns)
    v = rand_unit(rng)
    await cache.store(make_entry(Q, cv="cv-test", pv="V1.2"), v)
    assert (await cache.lookup("paraphrase", v, "cv-test", "V1.2")).hit is not None
    assert (await cache.lookup("paraphrase", v, "cv-test", "v1.2")).hit is None
    assert await cache.invalidate_version("cv-test") == 2


async def test_knn_k_above_ten(redis_client: Redis, cache_cfg: CacheCfg, ns: str, rng) -> None:  # noqa: ANN001
    cfg = cache_cfg.model_copy(update={"knn_k": 15, "tau": 0.99})
    cache = await _cache(redis_client, cfg, ns)
    v = rand_unit(rng)
    for i in range(20):
        await cache.store(make_entry(f"question {i}"), near(v, 0.5 + i * 0.01, rng))
    res = await cache.lookup("probe", v, "cv1", "v1")
    assert res.candidates == 15 and res.hit is None
    sims = [r.similarity for r in res.rejected]
    assert sims == sorted(sims, reverse=True)


async def test_ttl_expiry(redis_client: Redis, cache_cfg: CacheCfg, ns: str, rng) -> None:  # noqa: ANN001
    cache = await _cache(redis_client, cache_cfg.model_copy(update={"ttl_s": 1}), ns)
    v = rand_unit(rng)
    await cache.store(make_entry(Q), v)
    assert (await cache.lookup(Q, v, "cv1", "v1")).hit.layer == "exact"
    assert (await cache.lookup("paraphrase", v, "cv1", "v1")).hit.layer == "semantic"
    await asyncio.sleep(2.2)
    assert (await cache.lookup(Q, v, "cv1", "v1")).hit is None
    res = await cache.lookup("paraphrase", v, "cv1", "v1")
    assert res.hit is None and res.candidates == 0


async def test_ensure_index_idempotent_and_recreates_on_mismatch(
    redis_client: Redis,
    cache_cfg: CacheCfg,
    ns: str,
    rng,  # noqa: ANN001
) -> None:
    idx = SemanticIndex(redis_client, ns, 384, cache_cfg)
    assert await idx.ensure_index() is True
    assert await idx.ensure_index() is False
    assert await SemanticIndex(redis_client, ns, 384, cache_cfg).ensure_index() is False
    await idx.put(make_entry(Q), rand_unit(rng))
    assert await idx.count() == 1
    # same config again keeps data
    assert await SemanticIndex(redis_client, ns, 384, cache_cfg).ensure_index() is False
    assert await idx.count() == 1
    # schema change (different M) -> drop + recreate, stale docs removed
    changed = SemanticIndex(redis_client, ns, 384, cache_cfg.model_copy(update={"hnsw_m": 8}))
    assert await changed.ensure_index() is True
    assert await changed.count() == 0
    # concurrent ensure on a fresh namespace must not raise
    fresh = f"{ns}x"
    try:
        r = await asyncio.gather(
            *[SemanticIndex(redis_client, fresh, 384, cache_cfg).ensure_index() for _ in range(5)]
        )
        assert any(r)
    finally:
        await SemanticIndex(redis_client, fresh, 384, cache_cfg).clear()


async def test_purge_version(redis_client: Redis, cache_cfg: CacheCfg, ns: str, rng) -> None:  # noqa: ANN001
    cache = await _cache(redis_client, cache_cfg, ns)
    for i in range(7):
        await cache.store(make_entry(f"old q {i}", cv="aaaa"), rand_unit(rng))
    for i in range(3):
        await cache.store(make_entry(f"new q {i}", cv="bbbb"), rand_unit(rng))
    assert await cache.semantic.purge_version("aaaa") == 7
    assert await cache.exact.purge_version("aaaa") == 7
    assert await cache.invalidate_version("aaaa") == 0
    assert await cache.stats() == {"l1_keys": 3, "l2_docs": 3}
    assert await cache.invalidate_version("bbbb") == 6


async def test_wrong_dim_rejected(redis_client: Redis, cache_cfg: CacheCfg, ns: str) -> None:
    cache = await _cache(redis_client, cache_cfg, ns)
    with pytest.raises(CacheError):
        await cache.store(make_entry(Q), np.ones(256, dtype=np.float32))
    with pytest.raises(CacheError):
        await cache.lookup(Q, np.ones(256, dtype=np.float32), "cv1", "v1")
    assert await cache.stats() == {"l1_keys": 0, "l2_docs": 0}
    assert await cache.semantic.indexing_failures() == 0


async def test_clear_and_recover_after_index_dropped(
    redis_client: Redis, cache_cfg: CacheCfg, ns: str, rng
) -> None:  # noqa: ANN001
    cache = await _cache(redis_client, cache_cfg, ns)
    v = rand_unit(rng)
    await cache.store(make_entry(Q), v)
    await cache.clear()
    assert await cache.stats() == {"l1_keys": 0, "l2_docs": 0}
    await redis_client.ft(keys.l2_index_name(ns)).dropindex(delete_documents=False)
    assert (await cache.lookup("paraphrase", v, "cv1", "v1")).hit is None  # recreates index, no error
    await cache.store(make_entry(Q), v)
    assert (await cache.lookup("paraphrase", v, "cv1", "v1")).hit is not None


async def test_redis_down_raises_cache_error(cache_cfg: CacheCfg, settings: Settings) -> None:
    dead = make_redis("redis://127.0.0.1:6399/0", connect_timeout_s=0.3)
    metrics = NullMetrics()
    cache = TwoLayerCache(dead, cache_cfg, None, metrics, namespace="test-dead", breaker_cooldown_s=60)
    with pytest.raises(CacheError):
        await cache.init()
    assert cache.breaker_open
    t0 = time.perf_counter()
    with pytest.raises(CacheError, match="circuit open"):
        await cache.lookup(Q, np.ones(384, dtype=np.float32), "cv1", "v1")
    assert time.perf_counter() - t0 < 0.05  # fails fast while the breaker is open
    assert metrics.cache_events == [("exact", "error")]
    with pytest.raises(CacheError):
        await cache.store(make_entry(Q), np.ones(384, dtype=np.float32))
    with pytest.raises(CacheError):
        await cache.invalidate_version("cv1")
    assert await cache.healthy() is False
    with pytest.raises(CacheError):
        await build_cache(settings, "redis://127.0.0.1:6399/0", None, metrics)
    await dead.aclose()


async def test_default_client_down_raises_cache_error(cache_cfg: CacheCfg) -> None:
    dead = Redis(host="127.0.0.1", port=6399, socket_connect_timeout=0.2, retry=Retry(NoBackoff(), 0))
    cache = TwoLayerCache(dead, cache_cfg, None, NullMetrics(), namespace="test-dead", breaker_cooldown_s=0.0)
    for _ in range(2):  # breaker disabled (cooldown 0) -> real attempt each time, still CacheError
        with pytest.raises(CacheError, match="ConnectionError"):
            await cache.lookup(Q, np.ones(384, dtype=np.float32), "cv1", "v1")
    await dead.aclose()


async def test_breaker_closes_after_cooldown(redis_client: Redis, cache_cfg: CacheCfg, ns: str, rng) -> None:  # noqa: ANN001
    cache = await _cache(redis_client, cache_cfg, ns)
    cache._open_until = time.monotonic() + 60  # simulate a recent outage
    with pytest.raises(CacheError, match="circuit open"):
        await cache.lookup(Q, rand_unit(rng), "cv1", "v1")
    assert await cache.healthy()  # a successful ping closes it
    assert not cache.breaker_open
    assert (await cache.lookup(Q, rand_unit(rng), "cv1", "v1")).hit is None


async def test_factory_builds_two_layer(settings: Settings, redis_client: Redis, ns: str) -> None:
    cache = await build_cache(settings, redis_client, FakeVerifier(default=1.0), NullMetrics(), namespace=ns)
    assert isinstance(cache, TwoLayerCache) and cache.namespace == ns
    assert await cache.healthy()
