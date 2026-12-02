"""Sample source passages for question generation, independently of any chunker.

Windows are snapped to paragraph boundaries of the *cleaned* document text (so the passage's
char offsets line up with `Chunk.char_start/char_end` for the retrieval eval), stratified across
documents and topic directories, and skip code-only / table-only / very short windows.
"""

from __future__ import annotations

import random
import re
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import PurePosixPath
from typing import Protocol

from eval.datasets import Passage
from tokenwise.core.hashing import sha256_hex


class DocLike(Protocol):
    doc_id: str
    source_path: str
    url: str
    title: str
    text: str


@dataclass(frozen=True)
class _Segment:
    start: int
    end: int
    noise: bool  # code fence / table / shortcode-only paragraph


@lru_cache(maxsize=1)
def _tiktoken_counter() -> Callable[[str], int]:
    import tiktoken

    enc = tiktoken.get_encoding("o200k_base")
    return lambda s: len(enc.encode(s, disallowed_special=()))


def default_count_tokens(text: str) -> int:
    return _tiktoken_counter()(text)


_FENCE = re.compile(r"^\s*(```|~~~)")
_NOISE_LINE = re.compile(r"^\s*(\||\{\{[<%]|<!--|<|\$ |#\s*$)")


def segment_paragraphs(text: str) -> list[_Segment]:
    """Paragraphs = maximal runs of non-blank lines; a fenced code block is one (noise) segment.
    Segment ends exclude the trailing newline."""
    segs: list[_Segment] = []
    para_start: int | None = None
    para_end = 0
    para_lines: list[str] = []
    fence_start: int | None = None
    pos = 0

    def flush() -> None:
        nonlocal para_start, para_lines
        if para_start is not None and para_lines:
            n_noise = sum(1 for ln in para_lines if _NOISE_LINE.match(ln))
            segs.append(_Segment(para_start, para_end, n_noise >= max(1.0, 0.6 * len(para_lines))))
        para_start, para_lines = None, []

    for line in text.splitlines(keepends=True):
        content = line.rstrip("\r\n")
        line_end = pos + len(content)
        if fence_start is not None:
            if _FENCE.match(content):
                segs.append(_Segment(fence_start, line_end, True))
                fence_start = None
        elif _FENCE.match(content):
            flush()
            fence_start = pos
        elif not content.strip():
            flush()
        else:
            if para_start is None:
                para_start = pos
            para_lines.append(content)
            para_end = line_end
        pos += len(line)
    if fence_start is not None:  # unterminated fence
        segs.append(_Segment(fence_start, len(text.rstrip()), True))
    flush()
    return segs


def _group_key(source_path: str) -> str:
    return str(PurePosixPath(source_path).parent)


def _interleave_docs(docs: Sequence[DocLike], rng: random.Random) -> list[DocLike]:
    """Shuffle docs, then round-robin across topic directories so early picks span topics."""
    groups: dict[str, list[DocLike]] = defaultdict(list)
    for d in docs:
        groups[_group_key(d.source_path)].append(d)
    keys = sorted(groups)
    rng.shuffle(keys)
    for k in keys:
        rng.shuffle(groups[k])
    out: list[DocLike] = []
    i = 0
    while len(out) < len(docs):
        for k in keys:
            if i < len(groups[k]):
                out.append(groups[k][i])
        i += 1
    return out


def _window_at(
    text: str,
    segs: list[_Segment],
    i: int,
    window_tokens: int,
    count_tokens: Callable[[str], int],
) -> tuple[int, int, int, int] | None:
    """Window starting at segment i: (seg_i, seg_j, char_start, char_end) or None if invalid."""
    if segs[i].noise:
        return None
    start = segs[i].start
    j = i
    while True:
        end = segs[j].end
        n_tok = count_tokens(text[start:end])
        if n_tok >= window_tokens or j + 1 >= len(segs):
            break
        nxt_tok = count_tokens(text[start : segs[j + 1].end])
        if nxt_tok > 2 * window_tokens and n_tok >= window_tokens // 2:
            break
        j += 1
    # trim trailing noise segments
    while j > i and segs[j].noise:
        j -= 1
    end = segs[j].end
    window = text[start:end]
    n_tok = count_tokens(window)
    if n_tok < max(40, window_tokens // 2):
        return None
    prose_chars = sum(s.end - s.start for s in segs[i : j + 1] if not s.noise)
    prose_words = sum(len(text[s.start : s.end].split()) for s in segs[i : j + 1] if not s.noise)
    if prose_chars < 0.5 * len(window) or prose_words < 40:
        return None
    return i, j, start, end


def sample_passages(
    docs: Sequence[DocLike],
    n: int,
    window_tokens: int = 200,
    seed: int = 0,
    count_tokens: Callable[[str], int] | None = None,
    max_tries_per_doc: int = 8,
) -> list[Passage]:
    """Pick `n` passages (~window_tokens each), at most one per doc per round, spread across topics.
    Windows in the same doc never overlap. Deterministic for a given seed."""
    count = count_tokens or default_count_tokens
    rng = random.Random(seed)
    order = _interleave_docs([d for d in docs if d.text.strip()], rng)
    segs_by_doc = {d.doc_id: segment_paragraphs(d.text) for d in order}
    used: dict[str, list[tuple[int, int]]] = defaultdict(list)  # doc_id -> used segment ranges
    exhausted: set[str] = set()
    out: list[Passage] = []

    while len(out) < n and len(exhausted) < len(order):
        progressed = False
        for d in order:
            if len(out) >= n:
                break
            if d.doc_id in exhausted:
                continue
            segs = segs_by_doc[d.doc_id]
            starts = [
                k
                for k in range(len(segs))
                if not segs[k].noise and not any(a <= k <= b for a, b in used[d.doc_id])
            ]
            rng.shuffle(starts)
            picked = None
            for k in starts[:max_tries_per_doc]:
                w = _window_at(d.text, segs, k, window_tokens, count)
                if w is None:
                    continue
                i, j, _, _ = w
                if any(not (j < a or i > b) for a, b in used[d.doc_id]):
                    continue
                picked = w
                break
            if picked is None:
                exhausted.add(d.doc_id)
                continue
            i, j, cs, ce = picked
            used[d.doc_id].append((i, j))
            out.append(
                Passage(
                    passage_id="p_" + sha256_hex(d.doc_id, str(cs), str(ce))[:12],
                    doc_id=d.doc_id,
                    source_path=d.source_path,
                    url=d.url,
                    title=d.title,
                    text=d.text[cs:ce],
                    char_start=cs,
                    char_end=ce,
                )
            )
            progressed = True
        if not progressed:
            break
    return out
