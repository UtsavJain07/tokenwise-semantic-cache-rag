from __future__ import annotations

from dataclasses import dataclass

from eval.passages import sample_passages, segment_paragraphs


@dataclass
class Doc:
    doc_id: str
    source_path: str
    url: str
    title: str
    text: str


def words(n: int, tag: str) -> str:
    return " ".join(f"{tag}{i}" for i in range(n))


def count_words(s: str) -> int:
    return len(s.split())


def make_doc(i: int, n_paras: int = 6, section: str = "concepts") -> Doc:
    paras = [f"## Heading {i}"]
    for p in range(n_paras):
        paras.append(words(60, f"d{i}p{p}w") + ".")
        if p == 2:
            paras.append("```yaml\napiVersion: v1\nkind: Pod\n\nmetadata:\n  name: x\n```")
    return Doc(
        f"doc{i}",
        f"content/en/docs/{section}/s{i % 3}/doc{i}.md",
        f"https://k/{i}",
        f"Title {i}",
        "\n\n".join(paras),
    )


def test_segments_keep_code_fence_whole() -> None:
    text = "Intro line one\nline two\n\n```sh\nkubectl get pods\n\nkubectl get nodes\n```\n\nAfter."
    segs = segment_paragraphs(text)
    assert [text[s.start : s.end] for s in segs] == [
        "Intro line one\nline two",
        "```sh\nkubectl get pods\n\nkubectl get nodes\n```",
        "After.",
    ]
    assert [s.noise for s in segs] == [False, True, False]


def test_sample_passages_windows() -> None:
    docs = [make_doc(i, section="tasks" if i % 2 else "concepts") for i in range(10)]
    by_id = {d.doc_id: d for d in docs}
    ps = sample_passages(docs, 10, window_tokens=100, seed=1, count_tokens=count_words)
    assert len(ps) == 10
    assert len({p.doc_id for p in ps}) == 10  # n ≤ n_docs → one per doc (stratified)
    for p in ps:
        d = by_id[p.doc_id]
        assert d.text[p.char_start : p.char_end] == p.text  # offsets index the cleaned text
        assert count_words(p.text) >= 50  # not too short
        assert not p.text.startswith("```") and not p.text.rstrip().endswith("```")
        # snapped to paragraph boundaries
        assert p.char_start == 0 or d.text[p.char_start - 2 : p.char_start] == "\n\n"
        assert p.char_end == len(d.text) or d.text[p.char_end : p.char_end + 2] == "\n\n"
        assert p.url == d.url and p.title == d.title and p.source_path == d.source_path


def test_sample_passages_multiple_per_doc_no_overlap_and_deterministic() -> None:
    docs = [make_doc(i, n_paras=12) for i in range(3)]
    a = sample_passages(docs, 9, window_tokens=100, seed=3, count_tokens=count_words)
    b = sample_passages(docs, 9, window_tokens=100, seed=3, count_tokens=count_words)
    assert [p.passage_id for p in a] == [p.passage_id for p in b]
    assert len(a) == 9
    for d in docs:
        spans = sorted((p.char_start, p.char_end) for p in a if p.doc_id == d.doc_id)
        assert len(spans) == 3
        assert all(e1 <= s2 for (_, e1), (s2, _) in zip(spans, spans[1:], strict=False))


def test_skips_code_only_and_short_docs() -> None:
    code_only = Doc("c", "content/en/docs/x/c.md", "u", "Code", "```yaml\n" + "a: b\n" * 200 + "```")
    short = Doc("s", "content/en/docs/x/s.md", "u", "Short", "Just a tiny note.")
    table = Doc("t", "content/en/docs/x/t.md", "u", "Table", "\n".join(["| a | b |"] * 200))
    good = make_doc(1)
    ps = sample_passages([code_only, short, table, good], 4, window_tokens=100, count_tokens=count_words)
    assert ps and {p.doc_id for p in ps} == {"doc1"}
