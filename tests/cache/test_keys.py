from __future__ import annotations

import pytest

from tokenwise.cache import keys
from tokenwise.core.hashing import sha256_hex


def test_l1_key_layout() -> None:
    k = keys.l1_key("live", "3fa9c0d1e2b4a6f8", "v1", "how do i create a pod")
    assert k == f"tw:live:l1:3fa9c0d1e2b4a6f8:v1:{sha256_hex('how do i create a pod')[:32]}"


def test_l2_layout() -> None:
    eid = keys.entry_id("q", "cv1", "v1")
    assert eid == sha256_hex("q", "cv1", "v1")[:32] and len(eid) == 32
    assert keys.l2_key("live", eid) == f"tw:live:l2:{eid}"
    assert keys.l2_index_name("live") == "tw:live:l2idx"
    assert keys.l2_prefix("live") == "tw:live:l2:"
    # the index name must not match the L2 prefix glob (clear() scans tw:{ns}:l2:*)
    assert not keys.l2_index_name("live").startswith(keys.l2_prefix("live"))


def test_entry_id_depends_on_versions() -> None:
    assert (
        keys.entry_id("q", "cv1", "v1") != keys.entry_id("q", "cv2", "v1") != keys.entry_id("q", "cv1", "v2")
    )


@pytest.mark.parametrize("v", ["3fa9c0d1e2b4a6f8", "v1", "cv_test"])
def test_safe_tag_identity(v: str) -> None:
    assert keys.safe_tag(v) == v


@pytest.mark.parametrize("v", ["cv-test", "V1", "a b", "x*y", "{}", "", "a" * 65])
def test_safe_tag_hashes_unsafe(v: str) -> None:
    t = keys.safe_tag(v)
    assert t.startswith("h") and len(t) == 17 and t.isalnum()
    assert keys.safe_tag(v) == t  # stable


def test_unsafe_versions_do_not_collide_and_have_no_glob_chars() -> None:
    k1 = keys.l1_key("ns", "cv*", "v1", "q")
    k2 = keys.l1_key("ns", "cv?", "v1", "q")
    assert k1 != k2
    assert not any(c in k1 for c in "*?[]")


def test_namespace_sanitized() -> None:
    assert keys.safe_namespace("bench-run_7") == "bench-run_7"
    assert keys.safe_namespace("a*b:c") == "a_b_c"
    with pytest.raises(ValueError):
        keys.safe_namespace("  ")
