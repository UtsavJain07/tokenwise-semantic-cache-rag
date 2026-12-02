"""Answer post-processing: citation normalisation/parsing, refusal detection, source refs."""

from __future__ import annotations

import re
from collections.abc import Sequence

from tokenwise.core.models import RetrievedChunk, SourceRef
from tokenwise.generation.prompts import REFUSAL_SENTINEL

# [1] [1, 3] [doc-1] [doc 1] 【1】 【doc-1】 【1†L3-L9】 (gpt-oss style) [Doc1; doc2]
_NUM = r"(?:doc(?:ument)?[-\s_]?)?\d{1,3}"
_CITE = re.compile(
    rf"[\[【]\s*(?P<nums>{_NUM}(?:\s*[,;]\s*{_NUM})*)\s*(?:†[^\]】\n]*)?[\]】](?!\()",
    re.IGNORECASE,
)
_DIGITS = re.compile(r"\d+")
_FENCED = re.compile(r"```.*?(?:```|$)|~~~.*?(?:~~~|$)", re.DOTALL)
_INLINE_CODE = re.compile(r"`[^`\n]*`")


def _normalize_match(m: re.Match[str]) -> str:
    return "[" + ", ".join(_DIGITS.findall(m.group("nums"))) + "]"


def _segments(text: str) -> list[tuple[bool, str]]:
    """Split into (is_code, segment): fenced blocks and inline code spans are code."""
    out: list[tuple[bool, str]] = []
    pos = 0
    for m in _FENCED.finditer(text):
        out.extend(_inline_segments(text[pos : m.start()]))
        out.append((True, m.group(0)))
        pos = m.end()
    out.extend(_inline_segments(text[pos:]))
    return out


def _inline_segments(seg: str) -> list[tuple[bool, str]]:
    out: list[tuple[bool, str]] = []
    pos = 0
    for m in _INLINE_CODE.finditer(seg):
        out.append((False, seg[pos : m.start()]))
        out.append((True, m.group(0)))
        pos = m.end()
    out.append((False, seg[pos:]))
    return out


def clean_answer(text: str) -> str:
    """Normalise citation styles to [n] / [n, m] and strip surrounding whitespace."""
    parts = [seg if code else _CITE.sub(_normalize_match, seg) for code, seg in _segments(text or "")]
    return "".join(parts).strip()


def parse_citations(text: str, n_chunks: int) -> list[int]:
    """Unique in-range citation numbers (1-based) in order of first appearance. Ignores code."""
    found: list[int] = []
    for code, seg in _segments(text or ""):
        if code:
            continue
        for m in _CITE.finditer(seg):
            for d in _DIGITS.findall(m.group("nums")):
                n = int(d)
                if 1 <= n <= n_chunks and n not in found:
                    found.append(n)
    return found


def _norm_refusal(s: str) -> str:
    s = s.lower().replace("’", "'").replace("‘", "'").replace("`", "'")
    s = s.replace("do not", "don't").replace("dont", "don't")
    s = re.sub(r"[^a-z' ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


_SENTINEL_NORM = _norm_refusal(REFUSAL_SENTINEL)


def is_refusal(text: str) -> bool:
    """True when the answer is (or starts with) the refusal sentinel; tolerant to case/punctuation/quotes."""
    norm = _norm_refusal(text or "")
    return bool(norm) and (norm == _SENTINEL_NORM or norm.startswith(_SENTINEL_NORM))


def to_sources(chunks: Sequence[RetrievedChunk], cited: Sequence[int]) -> list[SourceRef]:
    """Cited chunks (cited=True, ascending n); if nothing valid was cited, all chunks with cited=False."""

    def ref(n: int, rc: RetrievedChunk, is_cited: bool) -> SourceRef:
        c = rc.chunk
        return SourceRef(
            n=n,
            chunk_id=c.id,
            title=c.title,
            url=c.url,
            heading_path=list(c.heading_path),
            score=rc.score,
            cited=is_cited,
        )

    valid = sorted({n for n in cited if 1 <= n <= len(chunks)})
    if valid:
        return [ref(n, chunks[n - 1], True) for n in valid]
    return [ref(i + 1, rc, False) for i, rc in enumerate(chunks)]


def finalize_answer(text: str, chunks: Sequence[RetrievedChunk]) -> tuple[str, list[SourceRef], bool]:
    """Convenience: (clean answer, sources, refusal). A refusal reports no cited sources."""
    answer = clean_answer(text)
    refusal = is_refusal(answer)
    cited = [] if refusal else parse_citations(answer, len(chunks))
    return answer, to_sources(chunks, cited), refusal
