"""Wires the production LLM stack: ResilientLLMClient(ProviderRouterClient) + LimiterRegistry + TokenEstimator."""

from __future__ import annotations

from typing import Any

from tokenwise.core.config import Settings
from tokenwise.core.protocols import Clock, MetricsSink
from tokenwise.llm.provider_client import ProviderRouterClient
from tokenwise.llm.ratelimit import DailyCounter, LimiterRegistry, MemoryDailyCounter, RedisDailyCounter
from tokenwise.llm.resilient import ResilientLLMClient
from tokenwise.llm.tokens import TokenEstimator


def build_llm_stack(
    settings: Settings,
    clock: Clock,
    metrics: MetricsSink | None,
    redis: Any | None = None,
) -> tuple[ResilientLLMClient, LimiterRegistry, TokenEstimator]:
    """`redis` (a redis.asyncio client) → daily counters shared across processes; otherwise in-memory."""
    daily: DailyCounter = RedisDailyCounter(redis) if redis is not None else MemoryDailyCounter(clock)
    registry = LimiterRegistry(settings, clock, daily)
    estimator = TokenEstimator(settings)
    inner = ProviderRouterClient(settings, clock)
    client = ResilientLLMClient(inner, registry, estimator, settings, clock, metrics)
    return client, registry, estimator
