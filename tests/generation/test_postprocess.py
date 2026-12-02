from __future__ import annotations

import pytest

from tokenwise.core.models import RetrievedChunk
from tokenwise.generation.postprocess import (
    clean_answer,
    finalize_answer,
    is_refusal,
    parse_citations,
    to_sources,
)
from tokenwise.generation.prompts import REFUSAL_SENTINEL
from tokenwise.testing.fakes import make_chunk


def chunks(n: int) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk=make_chunk(i, f"t{i}", title=f"T{i}", heading_path=["H"]), score=1 - i / 10, rank=i + 1
        )
        for i in range(n)
    ]


@pytest.mark.parametrize(
    "raw,clean",
    [
        ("A pod 【1】.", "A pod [1]."),
        ("A pod [doc-2].", "A pod [2]."),
        ("A pod 【doc-3】.", "A pod [3]."),
        ("A pod [Doc 1].", "A pod [1]."),
        ("A pod 【1†L3-L9】.", "A pod [1]."),
        ("A pod [doc-1, doc-3].", "A pod [1, 3]."),
        ("A pod [1,3].", "A pod [1, 3]."),
        ("  spaced [1]  \n", "spaced [1]"),
        ("see [link](http://x) [1]", "see [link](http://x) [1]"),
        ("code `a[doc-2]` stays", "code `a[doc-2]` stays"),
    ],
)
def test_clean_answer(raw: str, clean: str) -> None:
    assert clean_answer(raw) == clean


def test_parse_citations_order_unique_range() -> None:
    assert parse_citations("x [3] y [1, 3] z [2] w [9] [0]", 3) == [3, 1, 2]
    assert parse_citations("【2】 and [doc-1]", 4) == [2, 1]
    assert parse_citations("no citations here", 4) == []
    assert parse_citations("", 4) == []


def test_parse_citations_ignores_code() -> None:
    text = "Use this [1]:\n```yaml\nports: [2, 3]\n```\nand `arr[4]`."
    assert parse_citations(text, 4) == [1]


def test_parse_citations_ignores_markdown_link_text_numbers() -> None:
    assert parse_citations("see [2](http://x)", 4) == []


@pytest.mark.parametrize(
    "text",
    [
        REFUSAL_SENTINEL,
        "i don't know based on the provided documentation",
        "I don’t know based on the provided documentation.",
        '"I DON\'T KNOW BASED ON THE PROVIDED DOCUMENTATION!"',
        "I do not know based on the provided documentation.",
        f"{REFUSAL_SENTINEL} The documents only cover Pods.",
    ],
)
def test_is_refusal_positive(text: str) -> None:
    assert is_refusal(text)


@pytest.mark.parametrize(
    "text", ["", "A Pod is a group of containers [1].", "I don't know much, but [1] says X."]
)
def test_is_refusal_negative(text: str) -> None:
    assert not is_refusal(text)


def test_to_sources_cited() -> None:
    cs = chunks(4)
    refs = to_sources(cs, [3, 1, 3, 7])
    assert [(r.n, r.cited) for r in refs] == [(1, True), (3, True)]
    assert refs[1].chunk_id == cs[2].chunk.id and refs[1].title == "T2" and refs[1].heading_path == ["H"]
    assert refs[1].score == cs[2].score and refs[1].url == cs[2].chunk.url


def test_to_sources_uncited_falls_back_to_all() -> None:
    refs = to_sources(chunks(3), [])
    assert [(r.n, r.cited) for r in refs] == [(1, False), (2, False), (3, False)]
    assert to_sources(chunks(2), [5]) == to_sources(chunks(2), [])
    assert to_sources([], []) == []


def test_finalize_answer() -> None:
    answer, refs, refusal = finalize_answer("Pods 【2】 are small [doc-1].  ", chunks(3))
    assert answer == "Pods [2] are small [1]." and not refusal
    assert [r.n for r in refs if r.cited] == [1, 2]
    answer, refs, refusal = finalize_answer(REFUSAL_SENTINEL, chunks(2))
    assert refusal and not any(r.cited for r in refs)
