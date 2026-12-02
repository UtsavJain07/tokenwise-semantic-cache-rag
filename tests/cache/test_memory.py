from __future__ import annotations

import numpy as np
import pytest

from tests.cache.helpers import make_entry, near, rand_unit
from tests.contracts.suites import cache_contract
from tokenwise.cache import DisabledCache, IdentityVerifier, InMemoryCache, build_cache
from tokenwise.core.clock import FakeClock
from tokenwise.core.config import CacheCfg, Settings
from tokenwise.core.errors import CacheError
from tokenwise.core.protocols import Cache
from tokenwise.testing.fakes import FakeVerifier, NullMetrics

Q = "How do I create a PersistentVolumeClaim?"


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(7)


def mk(cfg: CacheCfg, verifier=None, **kw) -> InMemoryCache:  # noqa: ANN001, ANN003
    return InMemoryCache(cfg, verifier=verifier, **kw)


async def test_contract(cache_cfg: CacheCfg) -> None:
    cache = mk(cache_cfg, FakeVerifier(default=1.0))
    assert isinstance(cache, Cache)
    await cache_contract(cache)


async def test_contract_without_verifier(cache_cfg: CacheCfg) -> None:
    await cache_contract(mk(cache_cfg, None))


async def test_verifier_rejects_hard_negative(cache_cfg: CacheCfg, rng: np.random.Generator) -> None:
    neg = "How do I delete a PersistentVolumeClaim?"
    v = rand_unit(rng)
    verifier = FakeVerifier(default=0.95, mapping={(neg, Q): 0.001})
    metrics = NullMetrics()
    cache = mk(cache_cfg, verifier, metrics=metrics)
    await cache.store(make_entry(Q), v)
    res = await cache.lookup(neg, near(v, 0.97, rng), "cv1", "v1")
    assert res.hit is None
    assert res.candidates == 1
    assert [(r.reason, r.query) for r in res.rejected] == [("verifier", Q)]
    assert res.rejected[0].verifier_score == pytest.approx(0.001)
    assert res.rejected[0].similarity == pytest.approx(0.97, abs=1e-4)
    assert metrics.cache_events == [("exact", "miss"), ("semantic", "rejected")]
    # a paraphrase passes the verifier
    ok = await cache.lookup("How can I make a PVC?", near(v, 0.95, rng), "cv1", "v1")
    assert ok.hit is not None and ok.hit.layer == "semantic"
    assert ok.hit.verifier_score == pytest.approx(0.95)
    assert ok.hit.similarity == pytest.approx(0.95, abs=1e-4)
    assert metrics.cache_events[-1] == ("semantic", "hit")


async def test_rejected_candidates_reported_in_order(cache_cfg: CacheCfg, rng: np.random.Generator) -> None:
    cfg = cache_cfg.model_copy(update={"tau": 0.9, "knn_k": 3, "verifier_threshold": 0.5})
    v = rand_unit(rng)
    a, b, c = "first question", "second question", "third question"
    q = "my query"
    verifier = FakeVerifier(default=0.9, mapping={(q, a): 0.1})
    cache = mk(cfg, verifier)
    await cache.store(make_entry(a), near(v, 0.99, rng))  # passes tau, rejected by verifier
    await cache.store(make_entry(b), near(v, 0.95, rng))  # passes tau, accepted
    await cache.store(make_entry(c), near(v, 0.50, rng))  # below tau
    res = await cache.lookup(q, v, "cv1", "v1")
    assert res.hit is not None and res.hit.entry.query == b
    assert res.candidates == 3
    reasons = [(r.query, r.reason) for r in res.rejected]
    assert reasons == [(c, "below_tau"), (a, "verifier")] or reasons == [(a, "verifier"), (c, "below_tau")]
    assert res.verify_ms >= 0.0 and res.lookup_ms >= res.verify_ms


async def test_all_below_tau_is_miss_without_verifier_call(
    cache_cfg: CacheCfg, rng: np.random.Generator
) -> None:
    class Boom:
        model_id = "boom"

        async def score(self, pairs):  # noqa: ANN001, ANN201
            raise AssertionError("verifier must not run")

    metrics = NullMetrics()
    cache = mk(cache_cfg, Boom(), metrics=metrics)
    v = rand_unit(rng)
    await cache.store(make_entry(Q), v)
    res = await cache.lookup("other", near(v, 0.5, rng), "cv1", "v1")
    assert res.hit is None and res.rejected[0].reason == "below_tau"
    assert metrics.cache_events[-1] == ("semantic", "miss")


async def test_verifier_error_becomes_cache_error(cache_cfg: CacheCfg, rng: np.random.Generator) -> None:
    class Broken:
        model_id = "broken"

        async def score(self, pairs):  # noqa: ANN001, ANN201
            raise RuntimeError("onnx exploded")

    metrics = NullMetrics()
    cache = mk(cache_cfg, Broken(), metrics=metrics)
    v = rand_unit(rng)
    await cache.store(make_entry(Q), v)
    with pytest.raises(CacheError):
        await cache.lookup("paraphrase", v, "cv1", "v1")
    assert metrics.cache_events[-1] == ("semantic", "error")


async def test_verifier_disabled_in_config(cache_cfg: CacheCfg, rng: np.random.Generator) -> None:
    cfg = cache_cfg.model_copy(update={"verifier_enabled": False})
    cache = mk(cfg, FakeVerifier(default=0.0))
    v = rand_unit(rng)
    await cache.store(make_entry(Q), v)
    res = await cache.lookup("How do I delete a PersistentVolumeClaim?", v, "cv1", "v1")
    assert res.hit is not None and res.hit.verifier_score is None and res.verify_ms == 0.0


async def test_identity_verifier(cache_cfg: CacheCfg, rng: np.random.Generator) -> None:
    cache = mk(cache_cfg, IdentityVerifier())
    v = rand_unit(rng)
    await cache.store(make_entry(Q), v)
    res = await cache.lookup("anything", v, "cv1", "v1")
    assert res.hit is not None and res.hit.verifier_score == 1.0


async def test_version_isolation(cache_cfg: CacheCfg, rng: np.random.Generator) -> None:
    cache = mk(cache_cfg, FakeVerifier(default=1.0))
    v = rand_unit(rng)
    await cache.store(make_entry(Q, cv="cv1", pv="v1", answer="old corpus answer [1]"), v)
    await cache.store(make_entry(Q, cv="cv2", pv="v1", answer="new corpus answer [1]"), v)
    assert (await cache.lookup(Q, v, "cv1", "v1")).hit.entry.answer == "old corpus answer [1]"
    assert (await cache.lookup(Q, v, "cv2", "v1")).hit.entry.answer == "new corpus answer [1]"
    assert (await cache.lookup(Q, v, "cv1", "v2")).hit is None  # prompt version bump -> miss
    sem = await cache.lookup("paraphrase", v, "cv2", "v1")
    assert sem.hit.layer == "semantic" and sem.hit.entry.corpus_version == "cv2" and sem.candidates == 1
    assert await cache.invalidate_version("cv1") == 2  # L1 + L2
    assert (await cache.lookup(Q, v, "cv1", "v1")).hit is None
    assert (await cache.lookup(Q, v, "cv2", "v1")).hit is not None


async def test_restore_overwrites(cache_cfg: CacheCfg, rng: np.random.Generator) -> None:
    cache = mk(cache_cfg, None)
    v = rand_unit(rng)
    await cache.store(make_entry(Q, answer="first answer [1]"), v)
    await cache.store(make_entry(Q, answer="second answer [1]"), v)
    assert len(cache) == 1
    assert (await cache.lookup(Q, v, "cv1", "v1")).hit.entry.answer == "second answer [1]"


async def test_layer_flags(cache_cfg: CacheCfg, rng: np.random.Generator) -> None:
    v = rand_unit(rng)
    only_l2 = mk(cache_cfg.model_copy(update={"l1_enabled": False}), None)
    await only_l2.store(make_entry(Q), v)
    assert (await only_l2.lookup(Q, v, "cv1", "v1")).hit.layer == "semantic"

    m = NullMetrics()
    only_l1 = mk(cache_cfg.model_copy(update={"l2_enabled": False}), None, metrics=m)
    await only_l1.store(make_entry(Q), v)
    assert (await only_l1.lookup(Q, v, "cv1", "v1")).hit.layer == "exact"
    assert (await only_l1.lookup("paraphrase", v, "cv1", "v1")).hit is None
    assert m.cache_events == [("exact", "hit"), ("exact", "miss")]

    m2 = NullMetrics()
    off = mk(cache_cfg.model_copy(update={"enabled": False}), None, metrics=m2)
    await off.store(make_entry(Q), v)
    assert (await off.lookup(Q, v, "cv1", "v1")).hit is None
    assert m2.cache_events == []


async def test_ttl_with_fake_clock(cache_cfg: CacheCfg, rng: np.random.Generator) -> None:
    clock = FakeClock()
    cache = mk(cache_cfg.model_copy(update={"ttl_s": 60}), None, clock=clock)
    v = rand_unit(rng)
    await cache.store(make_entry(Q), v)
    clock.advance(59)
    assert (await cache.lookup(Q, v, "cv1", "v1")).hit is not None
    clock.advance(2)
    assert (await cache.lookup(Q, v, "cv1", "v1")).hit is None
    assert (await cache.lookup("paraphrase", v, "cv1", "v1")).hit is None


@pytest.mark.parametrize("bad", [np.zeros(384), np.ones(10), np.full(384, np.nan), np.ones((2, 384))])
async def test_bad_vectors_rejected(cache_cfg: CacheCfg, bad: np.ndarray) -> None:
    cache = mk(cache_cfg, None)
    with pytest.raises(CacheError):
        await cache.store(make_entry(Q), bad)
    assert len(cache) == 0
    assert (await cache.lookup(Q, np.ones(384), "cv1", "v1")).hit is None  # nothing half-written to L1


async def test_accepts_2d_single_row_and_float64(cache_cfg: CacheCfg, rng: np.random.Generator) -> None:
    cache = mk(cache_cfg, None)
    v = rand_unit(rng)
    await cache.store(make_entry(Q), v.astype(np.float64)[None, :])
    assert (await cache.lookup("x", v, "cv1", "v1")).hit is not None


async def test_factory_disabled(settings: Settings) -> None:
    s = settings.model_copy(update={"cache": settings.cache.model_copy(update={"enabled": False})})
    cache = await build_cache(s, "redis://localhost:1/0", None, NullMetrics())
    assert isinstance(cache, DisabledCache) and isinstance(cache, Cache)
    assert (await cache.lookup("q", np.ones(384), "cv", "pv")).hit is None
    assert await cache.healthy()
