"""Locust load test for the TokenWise API. CLI only — never import this module from tests or src/.

  uv run locust -f loadtest/locustfile.py --headless -u 50 -r 5 -t 60s --host http://127.0.0.1:8000

Env knobs:
  LOAD_WAIT_MIN / LOAD_WAIT_MAX   think time between requests per user (default 1 / 3 s)
  LOAD_SEED                       base seed of the per-user Zipf streams (default 0)
  LOAD_ZIPF_S                     Zipf exponent (default 1.1)
  LOAD_TRAFFIC                    traffic jsonl to replay instead of the built-in questions ("auto" = data/eval/traffic_*.jsonl,
                                  "" = built-in; default "")
  LOAD_QUERY_WEIGHT / LOAD_STREAM_WEIGHT   user-class mix (default 3 / 1); set one to 0 to disable it
  LOAD_RESULTS_OUT                if set, raw per-request samples (latency, served path, TTFT) are dumped there as JSON
                                  at test stop (run_matrix uses this for exact percentiles and the path breakdown)
  LOAD_REQUEST_OPTIONS            JSON for the request "options" object (default {})
"""

from __future__ import annotations

import itertools
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from locust import HttpUser, between, events, task

try:
    from loadtest.queries import LoadQuery, find_traffic_file, load_traffic, traffic_stream, zipf_stream
except ImportError:  # running from a checkout without the package installed
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from loadtest.queries import LoadQuery, find_traffic_file, load_traffic, traffic_stream, zipf_stream

DEFAULT_HOST = os.environ.get("LOAD_HOST", "http://127.0.0.1:8000")
WAIT_MIN = float(os.environ.get("LOAD_WAIT_MIN", "1"))
WAIT_MAX = float(os.environ.get("LOAD_WAIT_MAX", "3"))
BASE_SEED = int(os.environ.get("LOAD_SEED", "0"))
ZIPF_S = float(os.environ.get("LOAD_ZIPF_S", "1.1"))
OPTIONS: dict[str, Any] = json.loads(os.environ.get("LOAD_REQUEST_OPTIONS", "{}") or "{}")

_user_ids = itertools.count()
_traffic: list[LoadQuery] | None = None
_tv = os.environ.get("LOAD_TRAFFIC", "")
if _tv:
    _tp = find_traffic_file() if _tv == "auto" else Path(_tv)
    if _tp is not None and _tp.exists():
        _traffic = load_traffic(_tp) or None

RESULTS: dict[str, Any] = {"started": time.time(), "stopped": None, "requests": []}


def _query_stream(seed: int):
    return traffic_stream(_traffic, seed) if _traffic else zipf_stream(seed, ZIPF_S)


def _record(**row: Any) -> None:
    row["t"] = time.time()
    RESULTS["requests"].append(row)


@events.test_start.add_listener
def _on_start(environment: Any, **_: Any) -> None:
    RESULTS["started"] = time.time()
    RESULTS["requests"].clear()


@events.test_stop.add_listener
def _on_stop(environment: Any, **_: Any) -> None:
    RESULTS["stopped"] = time.time()
    out = os.environ.get("LOAD_RESULTS_OUT")
    if out:
        p = Path(out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(RESULTS))


class _Base(HttpUser):
    abstract = True
    host = DEFAULT_HOST
    wait_time = between(WAIT_MIN, WAIT_MAX)

    def on_start(self) -> None:
        self.queries = _query_stream(BASE_SEED * 100_003 + next(_user_ids))

    def _body(self, q: LoadQuery) -> dict[str, Any]:
        return {"query": q.text, "options": dict(OPTIONS)}


class TokenwiseUser(_Base):
    weight = int(os.environ.get("LOAD_QUERY_WEIGHT", "3"))

    @task
    def query(self) -> None:
        q = next(self.queries)
        t0 = time.perf_counter()
        path: str | None = None
        with self.client.post(
            "/v1/query", json=self._body(q), name=f"/v1/query [{q.category}]", catch_response=True
        ) as resp:
            ms = (time.perf_counter() - t0) * 1000
            ok = False
            if resp.status_code == 200:
                try:
                    path = resp.json()["meta"]["path"]
                    ok = path != "error"
                    if ok:
                        resp.success()
                    else:
                        resp.failure("served path=error")
                except (ValueError, KeyError, TypeError):
                    resp.failure("malformed QueryResult")
            else:
                resp.failure(f"HTTP {resp.status_code}")
            _record(kind="query", ms=ms, path=path, ok=ok, status=resp.status_code, category=q.category)


class StreamUser(_Base):
    weight = int(os.environ.get("LOAD_STREAM_WEIGHT", "1"))

    @task
    def query_stream(self) -> None:
        q = next(self.queries)
        t0 = time.perf_counter()
        ttft_ms: float | None = None
        path: str | None = None
        error: str | None = None
        got_final = False
        with self.client.post(
            "/v1/query/stream",
            json=self._body(q),
            name=f"/v1/query/stream [{q.category}]",
            stream=True,
            catch_response=True,
        ) as resp:
            if resp.status_code == 200:
                event = ""
                try:
                    for raw in resp.iter_lines(decode_unicode=True):
                        if not raw:
                            continue
                        if raw.startswith("event:"):
                            event = raw[6:].strip()
                            continue
                        if not raw.startswith("data:"):
                            continue
                        data = raw[5:].strip()
                        if event == "token" and ttft_ms is None:
                            ttft_ms = (time.perf_counter() - t0) * 1000
                        elif event == "route":
                            path = _safe_json(data).get("path", path)
                        elif event == "final":
                            got_final = True
                            meta = _safe_json(data).get("meta") or {}
                            path = meta.get("path", path)
                        elif event == "error":
                            error = str(_safe_json(data).get("type") or "error")
                except Exception as e:  # connection dropped mid-stream
                    error = f"stream: {type(e).__name__}"
            else:
                error = f"HTTP {resp.status_code}"
            total_ms = (time.perf_counter() - t0) * 1000
            # Locust measured only time-to-headers for stream=True; report the full stream duration instead.
            resp.request_meta["response_time"] = total_ms
            if ttft_ms is None and got_final:
                ttft_ms = total_ms  # cache hits may deliver the answer only in `final`
            ok = error is None and got_final
            if ok:
                resp.success()
            else:
                resp.failure(error or "stream ended without final event")
        if ttft_ms is not None:
            self.environment.events.request.fire(
                request_type="TTFT",
                name=f"/v1/query/stream [ttft {q.category}]",
                response_time=ttft_ms,
                response_length=0,
                exception=None,
                context={},
            )
        _record(
            kind="stream",
            ms=total_ms,
            ttft_ms=ttft_ms,
            path=path,
            ok=ok,
            status=resp.status_code,
            category=q.category,
        )


def _safe_json(s: str) -> dict[str, Any]:
    try:
        d = json.loads(s)
        return d if isinstance(d, dict) else {}
    except ValueError:
        return {}
