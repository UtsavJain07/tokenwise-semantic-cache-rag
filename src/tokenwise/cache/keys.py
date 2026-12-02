"""Redis key layout for the two-layer cache (CONTRACTS §5).

    L1  tw:{ns}:l1:{cv}:{pv}:{sha256_hex(normalized)[:32]}   -> JSON CacheEntry (EX ttl)
    L2  tw:{ns}:l2:{entry_id}                                -> HASH vec/cv/pv/created_at/entry (EXPIRE ttl)
    idx tw:{ns}:l2idx                                        -> FT index ON HASH PREFIX tw:{ns}:l2:

`corpus_version` / `prompt_version` are normally short lowercase hex / ids ("3fa9c0d1e2b4a6f8", "v1"). They are
used both inside keys and as TAG values, so anything outside ``[a-z0-9_]`` is replaced by a stable hash
(TAG queries are case-insensitive and choke on punctuation; key globs must not contain ``*?[]``).
"""

from __future__ import annotations

import re

from tokenwise.core.hashing import sha256_hex

_SAFE_TAG = re.compile(r"^[a-z0-9_]{1,64}$")
_NS_BAD = re.compile(r"[^A-Za-z0-9_\-]")


def safe_tag(value: str) -> str:
    """Identity for ``[a-z0-9_]{1,64}``; otherwise ``'h' + sha256_hex(value)[:16]`` (stable, collision-safe enough)."""
    if _SAFE_TAG.match(value):
        return value
    return "h" + sha256_hex(value)[:16]


def safe_namespace(ns: str) -> str:
    """Namespaces may contain letters, digits, '_' and '-' (e.g. ``test-1a2b``, ``bench-run7``)."""
    out = _NS_BAD.sub("_", ns.strip())
    if not out:
        raise ValueError("cache namespace must not be empty")
    return out


def query_hash(normalized: str) -> str:
    return sha256_hex(normalized)[:32]


def entry_id(normalized: str, cv: str, pv: str) -> str:
    return sha256_hex(normalized, cv, pv)[:32]


def l1_prefix(ns: str) -> str:
    return f"tw:{safe_namespace(ns)}:l1:"


def l1_version_prefix(ns: str, cv: str) -> str:
    return f"{l1_prefix(ns)}{safe_tag(cv)}:"


def l1_key(ns: str, cv: str, pv: str, normalized: str) -> str:
    return f"{l1_version_prefix(ns, cv)}{safe_tag(pv)}:{query_hash(normalized)}"


def l2_prefix(ns: str) -> str:
    return f"tw:{safe_namespace(ns)}:l2:"


def l2_key(ns: str, eid: str) -> str:
    return f"{l2_prefix(ns)}{eid}"


def l2_index_name(ns: str) -> str:
    return f"tw:{safe_namespace(ns)}:l2idx"


def l2_meta_key(ns: str) -> str:
    """Holds the schema signature of the live index (lets ensure_index detect config changes)."""
    return f"tw:{safe_namespace(ns)}:l2meta"
