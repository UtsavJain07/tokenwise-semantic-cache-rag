from __future__ import annotations

import itertools
import json
import sqlite3
from collections import Counter
from pathlib import Path

from loadtest.profile import MODEL_IDS, LatencyProfile, build_profile, default_profile
from loadtest.queries import (
    INTENTS,
    builtin_queries,
    find_traffic_file,
    load_traffic,
    traffic_stream,
    zipf_stream,
)


# --------------------------------------------------------------------------- profile
def test_default_profile_plausible() -> None:
    p = default_profile()
    assert set(p.per_model) == set(MODEL_IDS)
    m20 = p.per_model["openai/gpt-oss-20b"]
    assert min(m20.ttft_ms) >= 300 and max(m20.ttft_ms) <= 600
    assert min(m20.total_ms) >= 600 and max(m20.total_ms) <= 1200
    m120 = p.per_model["openai/gpt-oss-120b"]
    assert max(m120.total_ms) <= 2500 and min(m120.ttft_ms) >= 500
    g = p.per_model["gemini-3.5-flash-lite"]
    assert min(g.total_ms) >= 1000 and max(g.total_ms) <= 3000
    for m in p.per_model.values():
        assert all(t <= tot for t, tot in zip(m.ttft_ms, m.total_ms, strict=True))
        assert all(r <= c for r, c in zip(m.reasoning_tokens, m.completion_tokens, strict=True))
    assert m20.tpm == 8000 and m20.rpd == 1000


def _make_request_log(path: Path, n: int, model: str = "gpt-oss-20b") -> None:
    con = sqlite3.connect(path)
    con.execute(
        "CREATE TABLE request_log (request_id TEXT, ts REAL, path TEXT, model TEXT, latency_ms TEXT, "
        "reasoning_tokens INTEGER, output_tokens INTEGER, replay INTEGER)"
    )
    for i in range(n):
        lat = {"embed": 10, "llm_ttft": 400 + i, "llm_total": 900 + i, "total": 1000 + i}
        con.execute(
            "INSERT INTO request_log VALUES (?,?,?,?,?,?,?,?)",
            (f"r{i}", float(i), "llm", model, json.dumps(lat), 50, 200, 0),
        )
    # cache rows and replay rows are ignored
    con.execute(
        "INSERT INTO request_log VALUES (?,?,?,?,?,?,?,?)",
        ("c", 0.0, "cache_exact", None, json.dumps({"total": 12}), 0, 0, 0),
    )
    con.execute(
        "INSERT INTO request_log VALUES (?,?,?,?,?,?,?,?)",
        ("rp", 0.0, "llm", model, json.dumps({"llm_total": 99999}), 1, 1, 1),
    )
    con.commit()
    con.close()


def _make_recordings(path: Path, n: int, model: str = "gpt-oss-120b") -> None:
    con = sqlite3.connect(path)
    con.execute(
        "CREATE TABLE recordings (fingerprint TEXT PRIMARY KEY, request TEXT, response TEXT, created_at REAL)"
    )
    for i in range(n):
        resp = {
            "text": "x [1]",
            "model": model,
            "provider": "groq",
            "latency_ms": 1500.0 + i,
            "ttft_ms": None,
            "usage": {"prompt_tokens": 1500, "completion_tokens": 300 + i, "reasoning_tokens": 80},
        }
        con.execute("INSERT INTO recordings VALUES (?,?,?,?)", (f"f{i}", "{}", json.dumps(resp), 0.0))
    con.commit()
    con.close()


def test_build_profile_from_sqlite(tmp_path: Path) -> None:
    rl, rec = tmp_path / "request_log.sqlite", tmp_path / "recordings.sqlite"
    _make_request_log(rl, 25)
    _make_recordings(rec, 30)
    p = build_profile(rl, rec)
    m20 = p.per_model["openai/gpt-oss-20b"]
    assert len(m20.total_ms) == 25 and min(m20.total_ms) == 900 and max(m20.total_ms) < 99999
    assert m20.ttft_ms[0] == 400 and m20.completion_tokens[0] == 250 and m20.reasoning_tokens[0] == 50
    m120 = p.per_model["openai/gpt-oss-120b"]
    assert len(m120.total_ms) == 30 and m120.completion_tokens[0] == 300
    # no TTFT recorded -> approximated, but never above total
    assert all(0 < t <= tot for t, tot in zip(m120.ttft_ms, m120.total_ms, strict=True))
    # models without enough samples fall back to defaults
    assert p.per_model["qwen/qwen3.8-27b"] == default_profile().per_model["qwen/qwen3.8-27b"]
    assert "recorded(25)" in p.source and "default" in p.source


def test_build_profile_falls_back_below_min_samples(tmp_path: Path) -> None:
    rl = tmp_path / "rl.sqlite"
    _make_request_log(rl, 5)
    p = build_profile(rl, tmp_path / "missing.sqlite")
    assert p.per_model == default_profile().per_model


def test_build_profile_tolerates_garbage(tmp_path: Path) -> None:
    db = tmp_path / "weird.sqlite"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE t (a TEXT, b BLOB)")
    con.execute("INSERT INTO t VALUES ('{not json', x'00ff')")
    con.commit()
    con.close()
    (tmp_path / "notdb.sqlite").write_text("hello")
    p = build_profile(db, tmp_path / "notdb.sqlite")
    assert set(p.per_model) == set(MODEL_IDS)
    assert build_profile(None, None).per_model == default_profile().per_model


def test_profile_save_load_roundtrip(tmp_path: Path) -> None:
    p = default_profile()
    p.save(tmp_path / "x" / "p.json")
    q = LatencyProfile.load(tmp_path / "x" / "p.json")
    assert q == p
    assert q.get("gpt-oss-20b") is q.per_model["openai/gpt-oss-20b"]


# --------------------------------------------------------------------------- queries
def test_builtin_queries_shape() -> None:
    qs = builtin_queries()
    assert 50 <= len(qs) <= 70
    assert len({q.text for q in qs}) == len(qs)
    assert {q.category for q in qs} == {"popular", "howto", "hard"}
    assert all(2 <= len(it.paraphrases) <= 3 for it in INTENTS)
    assert len({it.intent_id for it in INTENTS}) == len(INTENTS)


def test_zipf_stream_deterministic_and_skewed() -> None:
    a = list(itertools.islice(zipf_stream(7), 500))
    b = list(itertools.islice(zipf_stream(7), 500))
    c = list(itertools.islice(zipf_stream(8), 500))
    assert a == b and a != c
    counts = Counter(q.intent_id for q in itertools.islice(zipf_stream(1), 5000))
    top = INTENTS[0].intent_id
    assert counts.most_common(1)[0][0] == top
    assert counts[top] > 5 * counts[INTENTS[-1].intent_id]


def test_traffic_loading(tmp_path: Path) -> None:
    d = tmp_path / "eval"
    d.mkdir()
    f = d / "traffic_0.jsonl"
    f.write_text(
        "\n".join(
            [
                json.dumps({"text": "What is a Pod?", "intent_id": "i1"}),
                "",
                "not json",
                json.dumps({"text": "Scale it", "intent_id": "i2", "category": "howto"}),
            ]
        )
    )
    assert find_traffic_file(d) == f
    assert find_traffic_file(tmp_path / "nope") is None
    qs = load_traffic(f)
    assert [q.intent_id for q in qs] == ["i1", "i2"] and qs[1].category == "howto"
    s = list(itertools.islice(traffic_stream(qs, seed=0), 4))
    assert len(s) == 4 and set(s) == set(qs)
