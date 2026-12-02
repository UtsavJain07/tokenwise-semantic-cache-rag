"""Shared fixtures. Unit tests use the `test` profile and fakes only (no docker, no network)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from tokenwise.core.config import Settings, load_settings
from tokenwise.testing.fakes import (
    FakeEmbedder,
    FakeLLMClient,
    InMemoryRequestLog,
    InMemoryVectorStore,
    NullCache,
    NullMetrics,
    StaticQuotaView,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _no_real_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unit tests must never reach real providers: blank the keys unless a test is marked live."""
    if os.environ.get("TW_ALLOW_LIVE") != "1":
        monkeypatch.setenv("GROQ_API_KEY", "test-key-groq")
        monkeypatch.setenv("GEMINI_API_KEY", "test-key-gemini")


@pytest.fixture
def settings() -> Settings:
    return load_settings("test", config_dir=ROOT / "config")


@pytest.fixture
def fake_llm() -> FakeLLMClient:
    return FakeLLMClient()


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def memory_store() -> InMemoryVectorStore:
    return InMemoryVectorStore()


@pytest.fixture
def null_cache() -> NullCache:
    return NullCache()


@pytest.fixture
def quota() -> StaticQuotaView:
    return StaticQuotaView()


@pytest.fixture
def request_log() -> InMemoryRequestLog:
    return InMemoryRequestLog()


@pytest.fixture
def metrics() -> NullMetrics:
    return NullMetrics()


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip integration tests when docker services are not reachable."""
    import socket

    def up(port: int) -> bool:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.3):
                return True
        except OSError:
            return False

    services_up = up(6333) and up(6379)
    skip = pytest.mark.skip(reason="docker services (qdrant:6333, redis:6379) not running")
    for item in items:
        if "integration" in item.keywords and not services_up:
            item.add_marker(skip)
