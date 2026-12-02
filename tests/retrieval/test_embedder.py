from __future__ import annotations

import numpy as np
import pytest

from tokenwise.core.protocols import Embedder
from tokenwise.retrieval.embedder import FastEmbedEmbedder

pytestmark = pytest.mark.integration

PREFIX = "Represent this sentence for searching relevant passages: "


@pytest.fixture(scope="module")
def emb() -> FastEmbedEmbedder:
    e = FastEmbedEmbedder("BAAI/bge-small-en-v1.5", PREFIX)
    yield e
    e.close()


async def test_protocol_dims_and_normalization(emb: FastEmbedEmbedder) -> None:
    assert isinstance(emb, Embedder) and emb.dim == 384
    v = await emb.embed(["What is a Pod?", "Pods run containers."], "passage")
    assert v.shape == (2, 384) and v.dtype == np.float32
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)
    assert (await emb.embed([], "query")).shape == (0, 384)


async def test_query_kind_adds_prefix(emb: FastEmbedEmbedder) -> None:
    q = await emb.embed(["How do I drain a node?"], "query")
    s = await emb.embed(["How do I drain a node?"], "similarity")
    p = await emb.embed([PREFIX + "How do I drain a node?"], "similarity")
    assert not np.allclose(q, s, atol=1e-3)
    assert np.allclose(q, p, atol=1e-5)
    assert np.allclose(s, await emb.embed(["How do I drain a node?"], "passage"), atol=1e-6)


async def test_related_beats_unrelated(emb: FastEmbedEmbedder) -> None:
    q = (await emb.embed(["How do I create a PersistentVolumeClaim?"], "query"))[0]
    docs = await emb.embed(
        [
            "A PersistentVolumeClaim (PVC) is a request for storage by a user. Create it with kubectl apply.",
            "Bananas are a good source of potassium and grow in tropical climates.",
        ],
        "passage",
    )
    scores = docs @ q
    assert scores[0] > scores[1] + 0.1
    s = await emb.embed(
        ["how to make a PVC", "how do I create a persistentvolumeclaim", "best pizza in Rome"], "similarity"
    )
    assert s[0] @ s[1] > s[0] @ s[2]


async def test_wordpiece_len_no_truncation(emb: FastEmbedEmbedder) -> None:
    assert emb.wordpiece_len("hello world") == 2
    long = "kubernetes " * 1000
    assert emb.wordpiece_len(long) >= 1000  # not truncated at 512
    # the model's own tokenizer still truncates (we use a copy)
    v = await emb.embed([long], "passage")
    assert v.shape == (1, 384)
