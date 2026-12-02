"""Real models (downloads bge-small ~67 MB + Quora cross-encoder int8 ~87 MB into .cache/ on first run).

Marked integration: needs network on the first run, no docker, no LLM calls.
"""

from __future__ import annotations

import numpy as np
import pytest

import tokenwise  # noqa: F401  (pins model caches to .cache/)
from tests.cache.helpers import make_entry
from tests.cache.k8s_pairs import PAIRS
from tokenwise.cache import CrossEncoderVerifier, InMemoryCache, build_verifier, expand_abbreviations
from tokenwise.core.config import CacheCfg

pytestmark = pytest.mark.integration

CREATE = "How do I create a PersistentVolumeClaim?"
MAKE = "How can I make a PVC?"
DELETE = "How do I delete a PersistentVolumeClaim?"
INCREASE = "How do I increase the memory limit of a container?"
DECREASE = "How do I decrease the memory limit of a container?"


@pytest.fixture(scope="module")
def embed():  # noqa: ANN201
    from fastembed import TextEmbedding

    model = TextEmbedding("BAAI/bge-small-en-v1.5")

    def _embed(text: str) -> np.ndarray:  # kind="similarity": raw text, no query prefix
        v = np.asarray(next(iter(model.embed([text]))), dtype=np.float32)
        return v / np.linalg.norm(v)

    return _embed


@pytest.fixture(scope="module")
def verifier() -> CrossEncoderVerifier:
    return CrossEncoderVerifier()


async def test_verifier_create_vs_make_vs_delete(verifier: CrossEncoderVerifier) -> None:
    make, delete, same = await verifier.score([(CREATE, MAKE), (CREATE, DELETE), (CREATE, CREATE)])
    assert make > 0.9
    assert delete < 0.05
    assert same > 0.95


async def test_expansion_is_what_makes_pvc_work(verifier: CrossEncoderVerifier) -> None:
    raw = CrossEncoderVerifier(expand=False)
    (raw_score,) = await raw.score([(CREATE, MAKE)])
    assert raw_score < 0.1  # the model does not know "PVC"
    (exp_score,) = await verifier.score([(CREATE, MAKE)])
    assert exp_score > 0.9


async def test_build_verifier_from_config(cache_cfg: CacheCfg) -> None:
    v = build_verifier(cache_cfg)
    assert isinstance(v, CrossEncoderVerifier) and v.model_id == cache_cfg.verifier_model
    assert build_verifier(cache_cfg.model_copy(update={"verifier_enabled": False})) is None


async def test_cache_accepts_paraphrase_rejects_negative_above_tau(
    cache_cfg: CacheCfg, embed, verifier
) -> None:  # noqa: ANN001
    """End to end with real embeddings: expanded-text similarity embeddings + the real verifier at default
    tau (0.92) / threshold (0.5)."""
    cache = InMemoryCache(cache_cfg, verifier=verifier)

    def vec(q: str) -> np.ndarray:
        return embed(expand_abbreviations(q))

    await cache.store(make_entry(CREATE), vec(CREATE))
    await cache.store(make_entry(INCREASE), vec(INCREASE))

    hit = await cache.lookup(MAKE, vec(MAKE), "cv1", "v1")
    assert hit.hit is not None and hit.hit.layer == "semantic" and hit.hit.entry.query == CREATE
    assert hit.hit.similarity >= cache_cfg.tau and hit.hit.verifier_score > 0.9

    # cosine(increase, decrease) is ~0.95 >= tau, only the verifier stops the false hit
    neg = await cache.lookup(DECREASE, vec(DECREASE), "cv1", "v1")
    assert neg.hit is None
    rej = [r for r in neg.rejected if r.query == INCREASE]
    assert rej and rej[0].reason == "verifier" and rej[0].similarity >= cache_cfg.tau
    assert rej[0].verifier_score is not None and rej[0].verifier_score < 0.05

    # create vs delete: with a looser tau the candidate passes the embedding gate, the verifier rejects it
    loose = InMemoryCache(cache_cfg.model_copy(update={"tau": 0.8}), verifier=verifier)
    await loose.store(make_entry(CREATE), vec(CREATE))
    res = await loose.lookup(DELETE, vec(DELETE), "cv1", "v1")
    assert res.hit is None and res.rejected[0].reason == "verifier" and res.rejected[0].similarity >= 0.8


async def test_raw_embeddings_miss_abbreviated_paraphrase(cache_cfg: CacheCfg, embed, verifier) -> None:  # noqa: ANN001
    """Documents the finding: raw-text similarity embeddings put 'make a PVC' far below tau."""
    cache = InMemoryCache(cache_cfg, verifier=verifier)
    await cache.store(make_entry(CREATE), embed(CREATE))
    res = await cache.lookup(MAKE, embed(MAKE), "cv1", "v1")
    assert res.hit is None and res.rejected[0].reason == "below_tau" and res.rejected[0].similarity < 0.8


async def test_score_table(embed, verifier, capsys) -> None:  # noqa: ANN001
    """Prints the cosine / verifier table and checks it separates the classes."""
    scores = await verifier.score([(a, b) for a, b, _ in PAIRS])
    rows = []
    for (a, b, same), s in zip(PAIRS, scores, strict=True):
        cos_raw = float(embed(a) @ embed(b))
        cos_exp = float(embed(expand_abbreviations(a)) @ embed(expand_abbreviations(b)))
        rows.append((a, b, same, cos_raw, cos_exp, s))
    with capsys.disabled():
        print("\n| A | B | same | cos raw | cos expanded | verifier |")
        for a, b, same, cr, ce, s in rows:
            print(f"| {a} | {b} | {'yes' if same else 'no'} | {cr:.3f} | {ce:.3f} | {s:.4f} |")
    negatives = [s for *_, same, _, _, s in rows if not same]
    assert max(negatives) < 0.5, "every hard negative must be rejected at the default threshold"
    positives = [s for *_, same, _, _, s in rows if same]
    assert sum(s >= 0.5 for s in positives) >= len(positives) - 1  # 'ds' purpose paraphrase is the known miss
