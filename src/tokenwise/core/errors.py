"""Typed exceptions shared by all modules."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from tokenwise.core.models import AttemptRecord


class TokenwiseError(Exception):
    """Base class for all project errors."""


class ConfigError(TokenwiseError):
    pass


class LLMError(TokenwiseError):
    def __init__(self, msg: str, *, model: str, status_code: int | None = None):
        super().__init__(msg)
        self.model = model
        self.status_code = status_code


class RateLimited(LLMError):
    """Per-minute limit hit (or local limiter would wait too long). Retryable / fail-over-able."""

    def __init__(
        self,
        msg: str,
        *,
        model: str,
        status_code: int | None = 429,
        retry_after_s: float | None = None,
        scope: Literal["rpm", "tpm", "unknown"] = "unknown",
    ):
        super().__init__(msg, model=model, status_code=status_code)
        self.retry_after_s = retry_after_s
        self.scope = scope


class QuotaExhausted(LLMError):
    """Daily quota gone. Not retryable on this model until `resets_at`."""

    def __init__(
        self,
        msg: str,
        *,
        model: str,
        status_code: int | None = 429,
        scope: Literal["rpd", "tpd"] = "tpd",
        resets_at: datetime | None = None,
    ):
        super().__init__(msg, model=model, status_code=status_code)
        self.scope = scope
        self.resets_at = resets_at


class RequestTooLarge(LLMError):
    """Prompt + reserved output can never fit the model's per-minute token budget (or HTTP 413)."""


class ProviderUnavailable(LLMError):
    """5xx, timeout, connection error. Retryable."""


class ProviderBadRequest(LLMError):
    """400/401/403/404/422. Never retried, never failed over."""


class EmptyCompletion(LLMError):
    """finish_reason == 'length' with empty text (reasoning ate the budget)."""


class AllModelsFailed(LLMError):
    def __init__(
        self,
        msg: str,
        *,
        model: str,
        attempts: list[AttemptRecord] | None = None,
        retry_after_s: float | None = None,
    ):
        super().__init__(msg, model=model, status_code=503)
        self.attempts = attempts or []
        self.retry_after_s = retry_after_s


class ReplayMiss(LLMError):
    def __init__(self, msg: str, *, model: str, fingerprint: str):
        super().__init__(msg, model=model)
        self.fingerprint = fingerprint


class RetrievalError(TokenwiseError):
    pass


class CacheError(TokenwiseError):
    """Always caught by the pipeline and treated as a cache miss (fail open)."""


class ParseError(TokenwiseError):
    def __init__(self, msg: str, raw: str = ""):
        super().__init__(msg)
        self.raw = raw
