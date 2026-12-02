"""Text helpers shared across modules."""

from __future__ import annotations

import json
import re
import unicodedata
from typing import Any

from tokenwise.core.errors import ParseError

# Exact refusal sentence the answer prompt asks for (shared by generation and router/cascade).
REFUSAL_SENTINEL = "I don't know based on the provided documentation."

_WS = re.compile(r"\s+")
_TRAIL = re.compile(r"[\s?!.]+$")
_QUOTES = "\"'“”‘’`"
_THINK_BLOCKS = re.compile(r"<(thought|think|thinking)>.*?</\1>", re.DOTALL | re.IGNORECASE)
_STRAY_TAG = re.compile(r"</?(thought|think|thinking)>", re.IGNORECASE)
_FENCE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.DOTALL)


def normalize_query(q: str) -> str:
    """Normalization for the exact cache: NFKC, lowercase, collapse whitespace, strip quotes and
    trailing punctuation. Never removes words (negations and verbs carry meaning)."""
    s = unicodedata.normalize("NFKC", q).lower().strip()
    s = s.strip(_QUOTES).strip()
    s = _WS.sub(" ", s)
    s = _TRAIL.sub("", s)
    return s


def strip_thinking(text: str) -> str:
    """Remove <thought>/<think>/<thinking> blocks (Gemma, Qwen) and any stray unmatched tags."""
    s = _THINK_BLOCKS.sub("", text)
    s = _STRAY_TAG.sub("", s)
    return s.strip()


def extract_json(text: str) -> dict[str, Any]:
    """Parse a JSON object from model output: strips thinking + code fences, then takes the
    outermost balanced {...}. Raises ParseError."""
    s = strip_thinking(text)
    m = _FENCE.search(s)
    if m:
        s = m.group(1)
    s = s.strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    # scan for balanced braces, prefer the last complete object
    candidates: list[str] = []
    depth, start, in_str, esc = 0, -1, False, False
    for i, ch in enumerate(s):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start >= 0:
                candidates.append(s[start : i + 1])
    for c in reversed(candidates):
        try:
            obj = json.loads(c)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    raise ParseError("no JSON object found in model output", raw=text)
