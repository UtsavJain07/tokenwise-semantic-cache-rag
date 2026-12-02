"""Heading-aware recursive chunker.

Every chunk is a contiguous span of `ParsedDoc.text`: `chunk.text == doc.text[char_start:char_end]`.

Algorithm (per section):
1. Split the section into units: paragraphs (blank-line separated), fenced code blocks kept whole.
2. Units that do not fit `target_tokens` are split recursively: lines → sentences → words → characters.
3. Units are packed greedily up to `target_tokens`. Each new chunk inside a section starts with an overlap of
   ≈ `overlap_ratio` × the previous chunk's tokens (snapped to a word boundary), bounded by `max_tokens`.
4. Chunks < MIN_CHUNK_TOKENS are merged into a neighbour (same section preferred) when the result fits.
5. Final guard: any chunk over `max_tokens` (o200k) or `max_embed_wordpieces` (embedder's WordPiece count of
   `Chunk.embed_text()`) is split in two at the best boundary near its middle, recursively.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

import tiktoken

from tokenwise.core.config import ChunkingCfg
from tokenwise.core.hashing import uuid5_chunk
from tokenwise.core.models import Chunk
from tokenwise.ingest.parser import ParsedDoc, Section

MIN_CHUNK_TOKENS = 40

_FENCE_LINE = re.compile(r"^ {0,8}(```|~~~)")
_SENTENCE_END = re.compile(r"(?<=[.!?:;])\s+")
_BLANK_RUN = re.compile(r"\n[ \t]*\n")


@dataclass
class _Span:
    start: int
    end: int
    heading_path: list[str]
    section: int


def _strip_span(text: str, s: int, e: int) -> tuple[int, int]:
    while s < e and text[s].isspace():
        s += 1
    while e > s and text[e - 1].isspace():
        e -= 1
    return s, e


def _paragraph_spans(text: str, s: int, e: int) -> list[tuple[int, int]]:
    """Blank-line separated blocks within [s, e); fenced code blocks are never split here."""
    out: list[tuple[int, int]] = []
    block_start = s
    pos = s
    in_code, marker = False, ""
    prev_blank = False
    while pos < e:
        nl = text.find("\n", pos, e)
        line_end = e if nl == -1 else nl
        line = text[pos:line_end]
        m = _FENCE_LINE.match(line)
        blank = not line.strip()
        if in_code:
            if m and m.group(1) == marker and line.strip() == marker:
                in_code = False
        elif m:
            in_code, marker = True, m.group(1)
        elif blank and not prev_blank:
            bs, be = _strip_span(text, block_start, pos)
            if be > bs:
                out.append((bs, be))
            block_start = line_end
        prev_blank = blank and not in_code
        pos = line_end + 1
    bs, be = _strip_span(text, block_start, e)
    if be > bs:
        out.append((bs, be))
    return out


def _pieces(text: str, s: int, e: int, level: int) -> list[tuple[int, int]]:
    """Split [s, e) into stripped pieces at the separator of `level` (0=lines, 1=sentences, 2=words)."""
    seg = text[s:e]
    if level == 0:
        cuts = [m.end() for m in re.finditer(r"\n", seg)]
    elif level == 1:
        cuts = [m.end() for m in _SENTENCE_END.finditer(seg)]
    else:
        cuts = [m.end() for m in re.finditer(r"\s+", seg)]
    out: list[tuple[int, int]] = []
    prev = 0
    for c in [*cuts, len(seg)]:
        ps, pe = _strip_span(text, s + prev, s + c)
        if pe > ps:
            out.append((ps, pe))
        prev = c
    return out


class Chunker:
    def __init__(self, cfg: ChunkingCfg, wordpiece_len: Callable[[str], int] | None = None):
        self.cfg = cfg
        self.wordpiece_len = wordpiece_len
        self._enc = tiktoken.get_encoding(cfg.tokenizer)

    # ---- counting
    def count(self, text: str) -> int:
        return len(self._enc.encode(text, disallowed_special=()))

    @staticmethod
    def _prefix(title: str, heading_path: list[str]) -> str:
        path = " > ".join([title, *heading_path]) if heading_path else title
        return f"{path}\n\n"

    def _fits(self, text: str, s: int, e: int, limit: int, prefix: str) -> bool:
        seg = text[s:e]
        if self.count(seg) > limit:
            return False
        if self.wordpiece_len is not None:
            return self.wordpiece_len(prefix + seg) <= self.cfg.max_embed_wordpieces
        return True

    # ---- splitting
    def _split_unit(self, text: str, s: int, e: int, prefix: str, level: int = 0) -> list[tuple[int, int]]:
        target = self.cfg.target_tokens
        if self._fits(text, s, e, target, prefix):
            return [(s, e)]
        if level > 2:
            return self._hard_split(text, s, e, prefix)
        pieces = _pieces(text, s, e, level)
        if len(pieces) <= 1:
            return self._split_unit(text, s, e, prefix, level + 1)
        out: list[tuple[int, int]] = []
        cur: tuple[int, int] | None = None
        for ps, pe in pieces:
            if not self._fits(text, ps, pe, target, prefix):
                if cur:
                    out.append(cur)
                    cur = None
                out.extend(self._split_unit(text, ps, pe, prefix, level + 1))
            elif cur is None:
                cur = (ps, pe)
            elif self._fits(text, cur[0], pe, target, prefix):
                cur = (cur[0], pe)
            else:
                out.append(cur)
                cur = (ps, pe)
        if cur:
            out.append(cur)
        return out

    def _hard_split(self, text: str, s: int, e: int, prefix: str) -> list[tuple[int, int]]:
        if e - s <= 1 or self._fits(text, s, e, self.cfg.target_tokens, prefix):
            return [(s, e)]
        mid = (s + e) // 2
        return self._hard_split(text, s, mid, prefix) + self._hard_split(text, mid, e, prefix)

    def _overlap_start(self, text: str, s: int, e: int) -> int:
        """Start offset of the last ≈ overlap_ratio share of [s, e), snapped forward to a word boundary."""
        n_ov = int(round(self.count(text[s:e]) * self.cfg.overlap_ratio))
        if n_ov <= 0:
            return e
        toks = self._enc.encode(text[s:e], disallowed_special=())
        tail = self._enc.decode(toks[-n_ov:])
        off = max(s, e - len(tail))
        if off > s and not text[off - 1].isspace():
            ws = re.search(r"\s", text[off:e])
            off = off + ws.start() if ws else e
        off, _ = _strip_span(text, off, e)
        return off

    # ---- main
    def _section_spans(self, doc: ParsedDoc, idx: int, sec: Section) -> list[_Span]:
        text = doc.text
        prefix = self._prefix(doc.title, sec.heading_path)
        units: list[tuple[int, int]] = []
        for ps, pe in _paragraph_spans(text, sec.char_start, sec.char_end):
            units.extend(self._split_unit(text, ps, pe, prefix))
        spans: list[_Span] = []
        cur: tuple[int, int] | None = None
        for us, ue in units:
            if cur is None:
                cur = (us, ue)
            elif self._fits(text, cur[0], ue, self.cfg.target_tokens, prefix):
                cur = (cur[0], ue)
            else:
                spans.append(_Span(cur[0], cur[1], sec.heading_path, idx))
                ov = self._overlap_start(text, cur[0], cur[1])
                if ov < us and self._fits(text, ov, ue, self.cfg.max_tokens, prefix):
                    cur = (ov, ue)
                else:
                    cur = (us, ue)
        if cur is not None:
            spans.append(_Span(cur[0], cur[1], sec.heading_path, idx))
        return spans

    def _merge_small(self, doc: ParsedDoc, spans: list[_Span]) -> list[_Span]:
        text = doc.text
        out = list(spans)
        i = 0
        while i < len(out):
            c = out[i]
            if len(out) == 1 or self.count(text[c.start : c.end]) >= MIN_CHUNK_TOKENS:
                i += 1
                continue
            prev = out[i - 1] if i > 0 else None
            nxt = out[i + 1] if i + 1 < len(out) else None
            options: list[tuple[str, _Span]] = []
            same_prev = prev is not None and prev.section == c.section
            same_next = nxt is not None and nxt.section == c.section
            parent_of_next = nxt is not None and nxt.heading_path[: len(c.heading_path)] == c.heading_path
            if same_prev:
                options.append(("prev", prev))  # type: ignore[arg-type]
            if same_next or (nxt is not None and parent_of_next):
                options.append(("next", nxt))  # type: ignore[arg-type]
            if prev is not None and not same_prev:
                options.append(("prev", prev))
            if nxt is not None and not (same_next or parent_of_next):
                options.append(("next", nxt))
            merged = False
            for side, nb in options:
                if side == "prev":
                    cand = _Span(nb.start, max(nb.end, c.end), nb.heading_path, nb.section)
                else:
                    cand = _Span(min(c.start, nb.start), nb.end, nb.heading_path, nb.section)
                if self._fits(
                    text,
                    cand.start,
                    cand.end,
                    self.cfg.max_tokens,
                    self._prefix(doc.title, cand.heading_path),
                ):
                    if side == "prev":
                        out[i - 1 : i + 1] = [cand]
                        i -= 1
                    else:
                        out[i : i + 2] = [cand]
                    merged = True
                    break
            if not merged:
                i += 1
        return out

    def _enforce_limits(self, doc: ParsedDoc, sp: _Span) -> list[_Span]:
        text = doc.text
        prefix = self._prefix(doc.title, sp.heading_path)
        if self._fits(text, sp.start, sp.end, self.cfg.max_tokens, prefix) or sp.end - sp.start <= 1:
            return [sp]
        mid = (sp.start + sp.end) // 2
        best = None
        for pat in ("\n\n", "\n", ". ", " "):
            lo = text.rfind(pat, sp.start + 1, mid)
            hi = text.find(pat, mid, sp.end - 1)
            cands = [p for p in (lo, hi) if p > sp.start]
            if cands:
                best = min(cands, key=lambda p: abs(p - mid)) + len(pat)
                break
        cut = best if best is not None and sp.start < best < sp.end else mid
        a = _strip_span(text, sp.start, cut)
        b = _strip_span(text, cut, sp.end)
        parts = [_Span(x[0], x[1], sp.heading_path, sp.section) for x in (a, b) if x[1] > x[0]]
        out: list[_Span] = []
        for p in parts:
            out.extend(self._enforce_limits(doc, p))
        return out

    def spans(self, doc: ParsedDoc) -> list[_Span]:
        spans: list[_Span] = []
        for idx, sec in enumerate(doc.sections):
            spans.extend(self._section_spans(doc, idx, sec))
        spans = self._merge_small(doc, spans)
        final: list[_Span] = []
        for sp in spans:
            final.extend(self._enforce_limits(doc, sp))
        return final

    def chunk(self, doc: ParsedDoc, corpus_version: str) -> list[Chunk]:
        chunks: list[Chunk] = []
        for pos, sp in enumerate(self.spans(doc)):
            body = doc.text[sp.start : sp.end]
            chunks.append(
                Chunk(
                    id=uuid5_chunk(doc.source_path, pos),
                    doc_id=doc.doc_id,
                    source_path=doc.source_path,
                    url=doc.url,
                    title=doc.title,
                    heading_path=list(sp.heading_path),
                    text=body,
                    position=pos,
                    char_start=sp.start,
                    char_end=sp.end,
                    n_tokens=self.count(body),
                    corpus_version=corpus_version,
                )
            )
        return chunks
