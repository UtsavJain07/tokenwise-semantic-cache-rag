"""Latency / usage profiles that drive the mock LLM server.

A profile holds, per provider model id, empirical samples of TTFT, total latency, completion tokens and
reasoning tokens, plus the free-tier limits the mock enforces. Profiles are built from recorded data
(the API's request log and/or the eval recordings store) and fall back to synthetic defaults per model
when fewer than `min_samples` real samples exist.
"""

from __future__ import annotations

import json
import logging
import random
import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from pydantic import BaseModel

log = logging.getLogger(__name__)

MIN_SAMPLES = 20

# alias (our config key) -> provider model id served by the mock
ALIAS_TO_ID: dict[str, str] = {
    "gpt-oss-20b": "openai/gpt-oss-20b",
    "gpt-oss-120b": "openai/gpt-oss-120b",
    "qwen3.8-27b": "qwen/qwen3.8-27b",
    "gemini-3.5-flash-lite": "gemini-3.5-flash-lite",
}
MODEL_IDS: tuple[str, ...] = tuple(ALIAS_TO_ID.values())


class ModelProfile(BaseModel):
    ttft_ms: list[float]
    total_ms: list[float]
    completion_tokens: list[int]
    reasoning_tokens: list[int]
    tpm: int = 8000
    rpm: int = 30
    rpd: int = 1000


class LatencyProfile(BaseModel):
    per_model: dict[str, ModelProfile]
    source: str

    def get(self, model: str) -> ModelProfile | None:
        """Look up by provider id or alias."""
        if model in self.per_model:
            return self.per_model[model]
        alt = ALIAS_TO_ID.get(model)
        if alt and alt in self.per_model:
            return self.per_model[alt]
        for alias, mid in ALIAS_TO_ID.items():
            if mid == model and alias in self.per_model:
                return self.per_model[alias]
        return None

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2))

    @classmethod
    def load(cls, path: Path) -> LatencyProfile:
        return cls.model_validate_json(Path(path).read_text())


def save_profile(profile: LatencyProfile, path: Path) -> None:
    profile.save(path)


def load_profile(path: Path) -> LatencyProfile:
    return LatencyProfile.load(path)


# --------------------------------------------------------------------------- synthetic defaults
# (ttft range ms, total range ms, completion range, reasoning range, tpm, rpm, rpd)
_DEFAULT_SPECS: dict[
    str, tuple[tuple[float, float], tuple[float, float], tuple[int, int], tuple[int, int], int, int, int]
] = {
    "openai/gpt-oss-20b": ((300, 600), (600, 1200), (180, 450), (40, 160), 8000, 30, 1000),
    "openai/gpt-oss-120b": ((500, 900), (1000, 2500), (200, 520), (60, 220), 8000, 30, 1000),
    "qwen/qwen3.8-27b": ((250, 500), (400, 1000), (150, 400), (0, 0), 8000, 30, 1000),
    "gemini-3.5-flash-lite": ((800, 1300), (1000, 3000), (150, 420), (0, 0), 250000, 15, 500),
}


def _tri(rng: random.Random, lo: float, hi: float) -> float:
    # right-skewed within [lo, hi]: mode at 30 % of the range, like real latency
    return rng.triangular(lo, hi, lo + 0.3 * (hi - lo))


def _synthetic(model_id: str, n: int = 200, seed: int = 0) -> ModelProfile:
    (t_lo, t_hi), (tot_lo, tot_hi), (c_lo, c_hi), (r_lo, r_hi), tpm, rpm, rpd = _DEFAULT_SPECS[model_id]
    rng = random.Random(f"{seed}:{model_id}")
    ttft, total, comp, reas = [], [], [], []
    for _ in range(n):
        t = _tri(rng, t_lo, t_hi)
        tot = max(t + 50.0, _tri(rng, tot_lo, tot_hi))
        r = int(round(_tri(rng, r_lo, r_hi))) if r_hi > 0 else 0
        c = max(r + 40, int(round(_tri(rng, c_lo, c_hi))))
        ttft.append(round(t, 1))
        total.append(round(tot, 1))
        comp.append(c)
        reas.append(r)
    return ModelProfile(
        ttft_ms=ttft, total_ms=total, completion_tokens=comp, reasoning_tokens=reas, tpm=tpm, rpm=rpm, rpd=rpd
    )


def default_profile(seed: int = 0) -> LatencyProfile:
    return LatencyProfile(
        per_model={m: _synthetic(m, seed=seed) for m in MODEL_IDS}, source="synthetic defaults"
    )


# --------------------------------------------------------------------------- building from sqlite
class _Samples:
    def __init__(self) -> None:
        self.ttft: list[float] = []
        self.total: list[float] = []
        self.completion: list[int] = []
        self.reasoning: list[int] = []

    def add(self, ttft: float | None, total: float, completion: int | None, reasoning: int | None) -> None:
        if total <= 0:
            return
        self.total.append(float(total))
        # non-stream calls have no TTFT: approximate with 45 % of total (typical for short answers)
        t = float(ttft) if ttft is not None and 0 < ttft <= total else 0.45 * float(total)
        self.ttft.append(t)
        if completion is not None and completion > 0:
            self.completion.append(int(completion))
            self.reasoning.append(max(0, min(int(reasoning or 0), int(completion))))

    def __len__(self) -> int:
        return len(self.total)


def _normalize_model(m: Any) -> str | None:
    if not isinstance(m, str) or not m:
        return None
    if m in MODEL_IDS:
        return m
    return ALIAS_TO_ID.get(m)


def _maybe_json(v: Any) -> Any:
    if isinstance(v, (bytes, bytearray)):
        try:
            v = v.decode()
        except UnicodeDecodeError:
            return v
    if isinstance(v, str) and v[:1] in "{[":
        try:
            return json.loads(v)
        except ValueError:
            return v
    return v


def _iter_rows(db: Path, max_rows: int = 200_000) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield (table, row-dict with JSON columns decoded) for every table in a sqlite file."""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        for t in tables:
            try:
                cur = con.execute(f'SELECT * FROM "{t}" LIMIT {int(max_rows)}')
            except sqlite3.Error:
                continue
            cols = [d[0] for d in cur.description or []]
            for row in cur:
                yield t, {c: _maybe_json(v) for c, v in zip(cols, row, strict=False)}
    finally:
        con.close()


def _num(v: Any) -> float | None:
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _from_request_log_row(
    row: dict[str, Any],
) -> tuple[str, float | None, float, int | None, int | None] | None:
    # The row may store fields as columns or as a single JSON document column.
    doc = row
    if "latency_ms" not in row:
        for v in row.values():
            if isinstance(v, dict) and "latency_ms" in v:
                doc = v
                break
        else:
            return None
    if doc.get("replay") in (1, True, "1", "true"):
        return None
    model = _normalize_model(doc.get("model"))
    lat = doc.get("latency_ms")
    if not model or not isinstance(lat, dict):
        return None
    total = _num(lat.get("llm_total"))
    if total is None:
        return None
    ttft = _num(lat.get("llm_ttft"))
    reasoning = _num(doc.get("reasoning_tokens"))
    output = _num(doc.get("output_tokens"))
    completion = None
    if output is not None:
        completion = int((reasoning or 0) + output)
    return model, ttft, total, completion, int(reasoning) if reasoning is not None else None


def _from_recording_row(
    row: dict[str, Any],
) -> tuple[str, float | None, float, int | None, int | None] | None:
    resp: dict[str, Any] | None = None
    for key in ("response", "response_json", "resp"):
        if isinstance(row.get(key), dict):
            resp = row[key]
            break
    if resp is None:
        for v in row.values():
            if isinstance(v, dict) and "latency_ms" in v and ("usage" in v or "text" in v):
                resp = v
                break
    if resp is None:
        return None
    if resp.get("from_replay") in (1, True):
        return None
    model = _normalize_model(resp.get("model")) or _normalize_model(row.get("model"))
    total = _num(resp.get("latency_ms"))
    if not model or total is None:
        return None
    usage = resp.get("usage") if isinstance(resp.get("usage"), dict) else {}
    comp = _num(usage.get("completion_tokens"))
    reas = _num(usage.get("reasoning_tokens"))
    if reas is None and isinstance(usage.get("completion_tokens_details"), dict):
        reas = _num(usage["completion_tokens_details"].get("reasoning_tokens"))
    return (
        model,
        _num(resp.get("ttft_ms")),
        total,
        int(comp) if comp is not None else None,
        int(reas) if reas is not None else None,
    )


def _collect(db: Path | None, extractor: Any, samples: dict[str, _Samples]) -> int:
    if db is None or not Path(db).exists():
        return 0
    n = 0
    try:
        for _table, row in _iter_rows(Path(db)):
            try:
                got = extractor(row)
            except Exception:  # defensive: unknown schemas must never break profile building
                got = None
            if got is None:
                continue
            model, ttft, total, comp, reas = got
            samples.setdefault(model, _Samples()).add(ttft, total, comp, reas)
            n += 1
    except sqlite3.Error as e:
        log.warning("could not read %s: %s", db, e)
    return n


def build_profile(
    request_log_sqlite: Path | None,
    recordings_sqlite: Path | None,
    *,
    min_samples: int = MIN_SAMPLES,
    seed: int = 0,
) -> LatencyProfile:
    samples: dict[str, _Samples] = {}
    _collect(request_log_sqlite, _from_request_log_row, samples)
    _collect(recordings_sqlite, _from_recording_row, samples)
    defaults = default_profile(seed)
    per_model: dict[str, ModelProfile] = {}
    parts: list[str] = []
    for mid in MODEL_IDS:
        d = defaults.per_model[mid]
        s = samples.get(mid)
        if s is not None and len(s) >= min_samples:
            use_tokens = len(s.completion) >= min_samples
            per_model[mid] = ModelProfile(
                ttft_ms=s.ttft,
                total_ms=s.total,
                completion_tokens=s.completion if use_tokens else d.completion_tokens,
                reasoning_tokens=s.reasoning if use_tokens else d.reasoning_tokens,
                tpm=d.tpm,
                rpm=d.rpm,
                rpd=d.rpd,
            )
            parts.append(f"{mid}=recorded({len(s)})")
        else:
            per_model[mid] = d
            parts.append(f"{mid}=default({len(s) if s else 0} samples)")
    return LatencyProfile(per_model=per_model, source="; ".join(parts))


def main(argv: list[str] | None = None) -> None:
    import argparse

    p = argparse.ArgumentParser(description="Build the mock-LLM latency profile from recorded data")
    p.add_argument("--request-log", type=Path, default=Path("data/request_log.sqlite"))
    p.add_argument("--recordings", type=Path, default=Path("results/recordings.sqlite"))
    p.add_argument("--out", type=Path, default=Path("results/latency_profile.json"))
    a = p.parse_args(argv)
    prof = build_profile(a.request_log, a.recordings)
    prof.save(a.out)
    print(f"wrote {a.out}: {prof.source}")


if __name__ == "__main__":
    main()
