"""Fire N concurrent queries at the running API and summarise how the limiter / failover coped.

    uv run python scripts/burst.py --n 30 --concurrency 30 --bypass-cache
    uv run python scripts/burst.py --url http://127.0.0.1:8000/v1/query --n 10 --tier t0

Every query that misses the cache costs real provider quota. Prints status codes, latency percentiles,
serve paths, answering models, rate-limit wait and failovers (requests with > 1 attempt model).
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
import time
from collections import Counter
from typing import Any

import httpx

QUESTIONS = [
    "How do I create a Deployment?",
    "What is a PersistentVolumeClaim?",
    "How does a HorizontalPodAutoscaler decide to scale?",
    "What is the difference between a Service of type ClusterIP and NodePort?",
    "How do I mount a ConfigMap as a volume?",
    "Why would a Pod be stuck in Pending?",
    "How do I drain a node safely?",
    "What does a NetworkPolicy do?",
    "How do liveness and readiness probes differ?",
    "How do I roll back a Deployment?",
    "What is a StatefulSet used for?",
    "How do I set resource requests and limits for a container?",
    "What is a DaemonSet?",
    "How do I expose a Service with an Ingress?",
    "How do taints and tolerations work?",
    "How do I create a Secret from a file?",
    "What is the role of the kube-scheduler?",
    "How do init containers work?",
    "How do I configure a Pod to use a ServiceAccount?",
    "What is a Job and how is it different from a CronJob?",
]


def _pct(xs: list[float], p: float) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    return s[min(len(s) - 1, int(round(p * (len(s) - 1))))]


async def one(
    client: httpx.AsyncClient, url: str, i: int, args: argparse.Namespace, sem: asyncio.Semaphore
) -> dict[str, Any]:
    q = QUESTIONS[i % len(QUESTIONS)]
    if args.unique:
        q = f"{q} (variant {i})"
    options: dict[str, Any] = {"bypass_cache": args.bypass_cache, "no_cache_write": args.no_cache_write}
    if args.tier:
        options["force_tier"] = args.tier
    async with sem:
        t0 = time.perf_counter()
        try:
            r = await client.post(url, json={"query": q, "options": options})
            dt = time.perf_counter() - t0
            body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
            return {
                "status": r.status_code,
                "latency_s": dt,
                "body": body,
                "retry_after": r.headers.get("retry-after"),
            }
        except httpx.HTTPError as e:
            return {"status": f"exc:{type(e).__name__}", "latency_s": time.perf_counter() - t0, "body": {}}


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1/query")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--concurrency", type=int, default=20)
    ap.add_argument("--tier", default=None, help="force_tier, e.g. t0")
    ap.add_argument("--bypass-cache", action="store_true")
    ap.add_argument("--no-cache-write", action="store_true")
    ap.add_argument("--unique", action="store_true", help="append a variant suffix so queries never repeat")
    ap.add_argument("--timeout", type=float, default=180.0)
    args = ap.parse_args()

    sem = asyncio.Semaphore(args.concurrency)
    t0 = time.perf_counter()
    async with httpx.AsyncClient(timeout=args.timeout) as client:
        results = await asyncio.gather(*(one(client, args.url, i, args, sem) for i in range(args.n)))
    wall = time.perf_counter() - t0

    statuses = Counter(str(r["status"]) for r in results)
    lat = [r["latency_s"] for r in results]
    paths: Counter[str] = Counter()
    models: Counter[str] = Counter()
    waits: list[float] = []
    failovers = 0
    errors: Counter[str] = Counter()
    for r in results:
        b = r["body"]
        meta = b.get("meta") if isinstance(b, dict) else None
        if meta:
            paths[meta.get("path") or "?"] += 1
            models[meta.get("model") or "-"] += 1
            waits.append(float(meta.get("ratelimit_wait_ms") or 0.0))
            if len({a.get("model") for a in meta.get("attempts") or []}) > 1:
                failovers += 1
        elif isinstance(b, dict) and "error" in b:
            errors[b["error"].get("type", "?")] += 1

    print(f"{args.n} requests, concurrency {args.concurrency}, wall {wall:.1f}s")
    print(f"status: {dict(statuses)}")
    print(
        f"latency s: p50={_pct(lat, 0.5):.2f} p95={_pct(lat, 0.95):.2f} max={max(lat):.2f} "
        f"mean={statistics.mean(lat):.2f}"
    )
    print(f"paths: {dict(paths)}")
    print(f"models: {dict(models)}")
    if waits:
        print(
            f"ratelimit wait ms: mean={statistics.mean(waits):.0f} p95={_pct(waits, 0.95):.0f} max={max(waits):.0f}"
        )
    print(f"requests that failed over: {failovers}")
    if errors:
        print(f"errors: {dict(errors)}")
    retry_after = [r["retry_after"] for r in results if r.get("retry_after")]
    if retry_after:
        print(f"Retry-After headers seen: {retry_after[:10]}")
    return 0 if all(str(r["status"]) == "200" for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
