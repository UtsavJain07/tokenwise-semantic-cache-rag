from __future__ import annotations

from pathlib import Path

import pytest

from tests.ingest.conftest import URL_BASE
from tokenwise.core.config import ChunkingCfg
from tokenwise.core.hashing import uuid5_chunk
from tokenwise.core.models import Chunk
from tokenwise.ingest.chunker import MIN_CHUNK_TOKENS, Chunker
from tokenwise.ingest.loader import RawDoc
from tokenwise.ingest.parser import ParsedDoc, parse

CFG = ChunkingCfg()  # o200k_base, target 350, max 400, overlap 0.15, 510 wordpieces


def _doc(body: str, path: str = "content/en/docs/concepts/t.md", title: str = "T") -> ParsedDoc:
    return parse(RawDoc(path, body, {"title": title}), URL_BASE, Path("/nonexistent"))


def _sentences(n: int, word: str = "pod") -> str:
    return " ".join(f"The {word} number {i} is scheduled onto a node by the scheduler." for i in range(n))


def _check_invariants(doc: ParsedDoc, chunks: list[Chunk], chunker: Chunker) -> None:
    assert [c.position for c in chunks] == list(range(len(chunks)))
    for c in chunks:
        assert doc.text[c.char_start : c.char_end] == c.text
        assert c.text == c.text.strip() and c.text
        assert c.n_tokens == chunker.count(c.text) <= chunker.cfg.max_tokens
        assert c.id == uuid5_chunk(doc.source_path, c.position)
        assert c.doc_id == doc.doc_id and c.url == doc.url and c.title == doc.title
    starts = [c.char_start for c in chunks]
    assert starts == sorted(starts)


def test_small_doc_is_one_chunk() -> None:
    doc = _doc("Just a short page.")
    ch = Chunker(CFG)
    chunks = ch.chunk(doc, "cv1")
    assert len(chunks) == 1 and chunks[0].text == "Just a short page."
    assert chunks[0].corpus_version == "cv1" and chunks[0].heading_path == []


def test_empty_doc_has_no_chunks() -> None:
    assert Chunker(CFG).chunk(_doc("   \n\n"), "cv") == []


def test_paragraph_packing_respects_target_and_offsets() -> None:
    paras = "\n\n".join(_sentences(4, f"w{i}") for i in range(40))
    doc = _doc(f"## Section\n\n{paras}")
    ch = Chunker(CFG)
    chunks = ch.chunk(doc, "cv")
    assert len(chunks) > 3
    _check_invariants(doc, chunks, ch)
    assert all(c.heading_path == ["Section"] for c in chunks)
    # packed reasonably full: every chunk but the last is at least half the target
    assert all(c.n_tokens >= CFG.target_tokens // 2 for c in chunks[:-1])


def test_overlap_between_consecutive_chunks_in_a_section() -> None:
    paras = "\n\n".join(_sentences(3, f"w{i}") for i in range(40))
    doc = _doc(paras)
    ch = Chunker(CFG)
    chunks = ch.chunk(doc, "cv")
    assert len(chunks) >= 3
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        assert nxt.char_start < prev.char_end, "consecutive chunks must overlap"
        ov = ch.count(doc.text[nxt.char_start : prev.char_end])
        expected = CFG.overlap_ratio * prev.n_tokens
        assert 0.5 * expected <= ov <= 1.5 * expected + 3
        assert doc.text[nxt.char_start - 1].isspace()  # snapped to a word boundary


def test_no_overlap_across_sections() -> None:
    a = "\n\n".join(_sentences(3, f"a{i}") for i in range(12))
    b = "\n\n".join(_sentences(3, f"b{i}") for i in range(12))
    doc = _doc(f"## A\n\n{a}\n\n## B\n\n{b}")
    chunks = Chunker(CFG).chunk(doc, "cv")
    first_b = next(c for c in chunks if c.heading_path == ["B"])
    last_a = [c for c in chunks if c.heading_path == ["A"]][-1]
    assert first_b.char_start >= last_a.char_end
    assert first_b.text.startswith("## B")


def test_oversize_paragraph_split_by_sentences() -> None:
    doc = _doc(_sentences(120))  # one ~1600-token paragraph, single line
    ch = Chunker(CFG)
    chunks = ch.chunk(doc, "cv")
    assert len(chunks) >= 4
    _check_invariants(doc, chunks, ch)
    for c in chunks[1:]:
        assert c.text[0].isupper() or c.text[0].isdigit() or c.text.startswith(("number", "is", "pod"))


def test_unbreakable_text_is_hard_split() -> None:
    doc = _doc("x" * 20000)
    ch = Chunker(CFG)
    chunks = ch.chunk(doc, "cv")
    assert len(chunks) > 1
    _check_invariants(doc, chunks, ch)


def test_big_code_block_split_by_lines() -> None:
    code = "\n".join(f"  key{i}: value-{i}-with-some-extra-words" for i in range(400))
    doc = _doc(f"Intro text for the manifest below.\n\n```yaml\n{code}\n```\n\nAfter.")
    ch = Chunker(CFG)
    chunks = ch.chunk(doc, "cv")
    _check_invariants(doc, chunks, ch)
    assert len(chunks) > 3
    for c in chunks:  # cuts happen on line boundaries
        assert c.char_start == 0 or doc.text[c.char_start - 1] in "\n " or c.text.startswith("value")


def test_small_chunks_merged_into_neighbour() -> None:
    big = "\n\n".join(_sentences(3, f"w{i}") for i in range(6))
    doc = _doc(f"## A\n\n{big}\n\n## Tiny\n\nShort.\n\n## C\n\n{big}")
    ch = Chunker(CFG)
    chunks = ch.chunk(doc, "cv")
    _check_invariants(doc, chunks, ch)
    assert all(c.n_tokens >= MIN_CHUNK_TOKENS for c in chunks)
    assert any("## Tiny" in c.text for c in chunks)


def test_parent_heading_only_section_merges_forward() -> None:
    body = "\n\n".join(_sentences(3, f"w{i}") for i in range(3))
    doc = _doc(f"## Parent\n\n### Child\n\n{body}")
    chunks = Chunker(CFG).chunk(doc, "cv")
    assert len(chunks) == 1
    assert chunks[0].text.startswith("## Parent") and chunks[0].heading_path == ["Parent", "Child"]


def test_wordpiece_limit_enforced() -> None:
    def wp(s: str) -> int:  # pessimistic fake: 3 wordpieces per whitespace token
        return 3 * len(s.split())

    paras = "\n\n".join(_sentences(4, f"w{i}") for i in range(30))
    doc = _doc(paras, title="A Title")
    cfg = ChunkingCfg(max_embed_wordpieces=300)
    ch = Chunker(cfg, wordpiece_len=wp)
    chunks = ch.chunk(doc, "cv")
    _check_invariants(doc, chunks, ch)
    for c in chunks:
        assert wp(c.embed_text()) <= 300
    # without the wordpiece limit, chunks are bigger and fewer
    assert len(Chunker(cfg).chunk(doc, "cv")) < len(chunks)


def test_deterministic_ids_and_spans(demo_doc: ParsedDoc) -> None:
    a = Chunker(CFG).chunk(demo_doc, "cv")
    b = Chunker(CFG).chunk(demo_doc, "cv")
    assert a == b
    assert len({c.id for c in a}) == len(a)
    _check_invariants(demo_doc, a, Chunker(CFG))


@pytest.mark.parametrize("target,maxt", [(120, 150), (200, 240), (350, 400)])
def test_size_limits_for_various_configs(target: int, maxt: int) -> None:
    paras = "\n\n".join(_sentences(5, f"w{i}") for i in range(40))
    doc = _doc(f"## S\n\n{paras}\n\n```bash\n" + "\n".join(f"echo {i}" for i in range(300)) + "\n```")
    ch = Chunker(ChunkingCfg(target_tokens=target, max_tokens=maxt))
    chunks = ch.chunk(doc, "cv")
    _check_invariants(doc, chunks, ch)
    assert max(c.n_tokens for c in chunks) <= maxt


def test_embed_text_has_heading_path(demo_doc: ParsedDoc) -> None:
    chunks = Chunker(CFG).chunk(demo_doc, "cv")
    tabs = next(c for c in chunks if c.heading_path[:2] == ["Examples", "Tabs"] or "Tab: Linux" in c.text)
    assert tabs.embed_text().startswith("Shortcode Demo > Examples")
