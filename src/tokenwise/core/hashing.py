"""Deterministic hashing / ids."""

from __future__ import annotations

import hashlib
import json
import uuid
from typing import Any

_NAMESPACE = uuid.UUID("6f1f6a52-3c2e-4c55-9b7e-7a0c0e7f2b11")  # fixed project namespace for uuid5


def sha256_hex(*parts: str) -> str:
    h = hashlib.sha256()
    for i, p in enumerate(parts):
        if i:
            h.update(b"\x1f")  # unit separator so ("ab","c") != ("a","bc")
        h.update(p.encode("utf-8"))
    return h.hexdigest()


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def uuid5_chunk(source_path: str, position: int) -> str:
    return str(uuid.uuid5(_NAMESPACE, f"{source_path}#{position}"))


def doc_id_for(source_path: str) -> str:
    return sha256_hex(source_path)[:16]
