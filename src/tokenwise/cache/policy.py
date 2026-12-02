"""Cache write policy (CONTRACTS §5): only cache answers that are complete, grounded and not time-sensitive."""

from __future__ import annotations

import re

from tokenwise.core.config import CacheCfg
from tokenwise.core.models import LLMResponse, QueryOptions, ServePath, SourceRef

# Same text as generation.REFUSAL_SENTINEL; duplicated so the cache does not depend on the generation package.
_REFUSAL_SENTINEL = "I don't know based on the provided documentation."

WRITE_REASONS = (
    "ok",
    "path_not_cacheable",
    "truncated",
    "refusal",
    "no_citations",
    "too_short",
    "no_cache_write_option",
    "volatile_query",
)


class DefaultWritePolicy:
    """`decide(...) -> (should_write, reason)`; the first failing rule (in WRITE_REASONS order) is the reason."""

    def __init__(self, cfg: CacheCfg):
        self.cfg = cfg
        self.write_paths = frozenset(cfg.write_paths)
        self._patterns = [re.compile(p, re.IGNORECASE) for p in cfg.no_cache_patterns]

    def is_volatile(self, query: str) -> bool:
        return any(p.search(query) for p in self._patterns)

    def decide(
        self,
        *,
        path: ServePath,
        response: LLMResponse,
        answer: str,
        sources: list[SourceRef],
        refusal: bool,
        options: QueryOptions,
        query: str,
    ) -> tuple[bool, str]:
        if path not in self.write_paths:
            return False, "path_not_cacheable"
        if response.finish_reason != "stop":
            return False, "truncated"
        if refusal or _REFUSAL_SENTINEL.lower() in answer.strip().lower()[: len(_REFUSAL_SENTINEL) + 8]:
            return False, "refusal"
        if sum(1 for s in sources if s.cited) < self.cfg.min_citations:
            return False, "no_citations"
        if len(answer.strip()) < self.cfg.min_answer_chars:
            return False, "too_short"
        if options.no_cache_write:
            return False, "no_cache_write_option"
        if self.is_volatile(query):
            return False, "volatile_query"
        return True, "ok"
