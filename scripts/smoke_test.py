"""LIVE smoke test of the LLM layer (real Groq + Gemini calls — free tier, uses quota).

    uv run python scripts/smoke_test.py            # 4 calls: 20b complete, 20b stream, flash-lite, gemma (native)
    uv run python scripts/smoke_test.py --skip-gemma

Goes through the full stack (ResilientLLMClient → limiter → ProviderRouterClient) but with failover disabled and
max_attempts=1 so every provider call is accounted for; a hard call budget aborts before exceeding it.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from collections.abc import AsyncIterator
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import tokenwise  # noqa: E402,F401
from tokenwise.core.clock import SystemClock  # noqa: E402
from tokenwise.core.config import Settings, load_settings  # noqa: E402
from tokenwise.core.errors import LLMError  # noqa: E402
from tokenwise.core.models import ChatMessage, LLMRequest, LLMResponse, StreamChunk  # noqa: E402
from tokenwise.core.protocols import LLMClient  # noqa: E402
from tokenwise.llm.provider_client import ProviderRouterClient  # noqa: E402
from tokenwise.llm.ratelimit import LimiterRegistry, MemoryDailyCounter  # noqa: E402
from tokenwise.llm.resilient import ResilientLLMClient  # noqa: E402
from tokenwise.llm.tokens import TokenEstimator  # noqa: E402


class BudgetExceeded(RuntimeError):
    pass


class CountingClient:
    """Wraps the provider client; refuses to make more than `budget` real calls."""

    def __init__(self, inner: LLMClient, budget: int):
        self.inner = inner
        self.budget = budget
        self.calls = 0

    def _bump(self, req: LLMRequest) -> None:
        if self.calls >= self.budget:
            raise BudgetExceeded(f"live call budget {self.budget} reached (next: {req.model})")
        self.calls += 1
        print(f"  [live call #{self.calls}] {req.model}")

    async def complete(self, req: LLMRequest) -> LLMResponse:
        self._bump(req)
        return await self.inner.complete(req)

    async def stream(self, req: LLMRequest) -> AsyncIterator[StreamChunk]:
        self._bump(req)
        async for c in self.inner.stream(req):
            yield c

    async def aclose(self) -> None:
        await self.inner.aclose()


def _settings() -> Settings:
    return load_settings(
        "full",
        config_dir=ROOT / "config",
        overrides={"retry": {"max_attempts": 1}, "failover": {"chains": {}}},
    )


def _show(label: str, r: LLMResponse, wall_s: float) -> None:
    u = r.usage
    print(
        f"== {label}: model={r.model} provider={r.provider} effort={r.reasoning_effort} finish={r.finish_reason}"
    )
    print(f"   text: {r.text[:200]!r}")
    if r.reasoning_text:
        print(f"   reasoning: {r.reasoning_text[:120]!r}")
    print(
        f"   usage: prompt={u.prompt_tokens} completion={u.completion_tokens} reasoning={u.reasoning_tokens} "
        f"output={u.output_tokens} estimated={u.estimated}"
    )
    ttft = f"{r.ttft_ms:.0f}ms" if r.ttft_ms is not None else "-"
    print(f"   latency={r.latency_ms:.0f}ms ttft={ttft} wall={wall_s * 1000:.0f}ms wait={r.wait_ms:.0f}ms")
    if r.ratelimit is not None:
        rl = r.ratelimit
        print(
            f"   ratelimit[{rl.source}]: tpm_remaining={rl.tpm_remaining} rpd_remaining={rl.rpd_remaining} "
            f"reset_tokens_s={rl.reset_tokens_s} reset_requests_s={rl.reset_requests_s}"
        )
    print(f"   attempts: {[(a.model, a.outcome) for a in r.attempts]}")


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=4)
    ap.add_argument("--skip-gemma", action="store_true")
    args = ap.parse_args()

    settings = _settings()
    if not settings.groq_api_key or not settings.gemini_api_key:
        print("GROQ_API_KEY / GEMINI_API_KEY missing (.env)")
        return 2
    clock = SystemClock()
    counting = CountingClient(ProviderRouterClient(settings, clock), args.budget)
    registry = LimiterRegistry(settings, clock, MemoryDailyCounter(clock))
    client = ResilientLLMClient(counting, registry, TokenEstimator(settings), settings, clock)

    def req(model: str, q: str, effort: str | None = None, max_tokens: int = 256) -> LLMRequest:
        return LLMRequest(
            model=model,
            messages=(
                ChatMessage(role="system", content="You are a concise Kubernetes assistant."),
                ChatMessage(role="user", content=q),
            ),
            reasoning_effort=effort,  # type: ignore[arg-type]
            max_tokens=max_tokens,
            purpose="smoke",
        )

    failures = 0
    try:
        cases: list[tuple[str, LLMRequest, bool]] = [
            (
                "gpt-oss-20b complete",
                req("gpt-oss-20b", "Which Kubernetes object runs containers? One word.", "low"),
                False,
            ),
            (
                "gpt-oss-20b stream",
                req("gpt-oss-20b", "Name three Kubernetes objects, comma separated.", "low"),
                True,
            ),
            (
                "gemini-3.5-flash-lite complete",
                req("gemini-3.5-flash-lite", "What does kubectl apply do? One sentence."),
                False,
            ),
        ]
        if not args.skip_gemma:
            cases.append(
                (
                    "gemma-4-31b-it native complete",
                    req("gemma-4-31b-it", "What is a Kubernetes Pod? One sentence.", None, 2048),
                    False,
                )
            )
        for label, r, streaming in cases:
            t0 = time.perf_counter()
            try:
                if streaming:
                    deltas: list[str] = []
                    final: LLMResponse | None = None
                    async for c in client.stream(r):
                        if c.final is not None:
                            final = c.final
                        else:
                            deltas.append(c.delta)
                    assert final is not None
                    assert "".join(deltas) == final.text, "stream deltas must join to final text"
                    print(f"   ({len(deltas)} deltas)")
                    _show(label, final, time.perf_counter() - t0)
                else:
                    _show(label, await client.complete(r), time.perf_counter() - t0)
            except (LLMError, BudgetExceeded, AssertionError) as e:
                failures += 1
                print(f"!! {label} FAILED: {type(e).__name__}: {e}")
    finally:
        await client.aclose()
    print(f"\nlive calls used: {counting.calls}; failures: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
