"""Typed configuration.

Layering (lowest → highest priority):
  config/settings.yaml → config/profiles/<profile>.yaml → config/limits.yaml → config/pricing.yaml
  → `overrides` argument → environment variables / .env (prefix TW_, nested delimiter "__").
API keys are read from GROQ_API_KEY / GEMINI_API_KEY (no prefix), as in the shared .env file.
"""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import AliasChoices, BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

from tokenwise.core.errors import ConfigError

Effort = Literal["low", "medium", "high"]


class ProviderCfg(BaseModel):
    name: str
    kind: Literal["openai_compat", "gemini_native"] = "openai_compat"
    base_url: str
    api_key_env: str
    sends_ratelimit_headers: bool = False
    max_tokens_param: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"
    connect_timeout_s: float = 5.0


class ModelCfg(BaseModel):
    alias: str  # label-safe key used everywhere in our code, e.g. "gpt-oss-120b"
    id: str  # provider model id, e.g. "openai/gpt-oss-120b"
    provider: str
    supports_reasoning_effort: bool = False
    effort_map: dict[str, str | None] = {}
    supports_system_role: bool = True
    supports_stream_usage: bool = True
    strip_thinking: bool = False
    json_mode: Literal["json_schema", "json_object", "prompt"] = "json_object"
    extra_body: dict[str, Any] = {}
    timeout_s: float = 60.0
    prompt_overhead_tokens: int = 0
    per_message_overhead_tokens: int = 0
    token_estimate_ratio: float = 1.0


class LimitCfg(BaseModel):
    rpm: int | None = None
    tpm: int | None = None
    rpd: int | None = None
    tpd: int | None = None
    daily_reset: Literal["utc_midnight", "pacific_midnight"] = "utc_midnight"
    serving_share: float = 1.0
    source: str = ""
    measured_on: date | None = None


class PriceCfg(BaseModel):
    input_per_mtok: float | None = None
    output_per_mtok: float | None = None
    cached_input_per_mtok: float | None = None
    source: str = ""
    as_of: date | None = None
    verified: bool = False


class TierCfg(BaseModel):
    id: str
    model: str
    reasoning_effort: Effort | None = None
    max_tokens: int = 1024


class CorpusCfg(BaseModel):
    repo: str = "https://github.com/kubernetes/website.git"
    commit: str
    subdirs: list[str] = ["content/en/docs/concepts", "content/en/docs/tasks"]
    extra_subdirs: list[str] = []
    raw_dir: Path = Path("data/raw/k8s-website")
    url_base: str = "https://kubernetes.io/docs/"
    parser_version: str = "p1"


class ChunkingCfg(BaseModel):
    tokenizer: str = "o200k_base"
    target_tokens: int = 350
    max_tokens: int = 400
    overlap_ratio: float = 0.15
    max_embed_wordpieces: int = 510


class RetrievalCfg(BaseModel):
    embed_model: str = "BAAI/bge-small-en-v1.5"
    dim: int = 384
    query_prefix: str = "Represent this sentence for searching relevant passages: "
    collection_prefix: str = "tw_chunks"
    top_k: int = 4
    hnsw_m: int = 16
    hnsw_ef_construct: int = 128
    search_ef: int = 64
    context_token_budget: int = 1600
    manifest_path: Path = Path("data/index/manifest.json")


class CacheCfg(BaseModel):
    enabled: bool = True
    l1_enabled: bool = True
    l2_enabled: bool = True
    verifier_enabled: bool = True
    verifier_model: str = "cross-encoder/quora-distilroberta-base"
    verifier_model_file: str | None = "onnx/model_qint8_arm64.onnx"
    verifier_expand_abbreviations: bool = True
    verifier_threads: int = 2
    expand_for_similarity: bool = True  # embed expand_abbreviations(q) for cache similarity
    breaker_cooldown_s: float = 5.0
    tau: float = 0.92
    verifier_threshold: float = 0.5
    knn_k: int = 3
    ttl_s: int = 7 * 86400
    namespace: str = "live"
    write_paths: list[str] = ["llm", "llm_escalated"]
    min_citations: int = 1
    min_answer_chars: int = 20
    no_cache_patterns: list[str] = []
    hnsw_m: int = 16
    hnsw_ef_construction: int = 200
    hnsw_ef_runtime: int = 50


class LimiterCfg(BaseModel):
    max_queue_wait_s: float = 15.0
    safety_factor: float = 1.1
    output_reservation: Literal["max_tokens", "p90"] = "max_tokens"
    p90_completion_tokens: dict[str, int] = {}  # per tier id


class RetryCfg(BaseModel):
    max_attempts: int = 3
    base_delay_s: float = 0.5
    max_delay_s: float = 8.0
    max_total_wait_s: float = 20.0


class FailoverCfg(BaseModel):
    chains: dict[str, list[str]] = {}  # model alias -> ordered fallback aliases


class RouterCfg(BaseModel):
    mode: Literal["fixed", "heuristic", "learned", "cascade"] = "heuristic"
    tiers: list[TierCfg]
    fixed_tier: str = "t2"
    small_tier: str = "t0"
    large_tier: str = "t2"
    learned_model_path: Path = Path("models/router_lr.joblib")
    learned_threshold: float = 0.5
    cascade_confidence_threshold: float = 0.7
    quota_aware: bool = True
    borderline_margin: float = 0.1
    min_headroom_ratio: float = 0.2


class AccountingCfg(BaseModel):
    counterfactual_tier: str = "t2"
    counterfactual_completion_tokens: int = 600


class ObservabilityCfg(BaseModel):
    request_log_path: Path = Path("data/request_log.sqlite")
    log_json: bool = True
    metrics_enabled: bool = True


class ApiCfg(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8000
    max_query_chars: int = 500
    web_dir: Path = Path("web")


class EvalCfg(BaseModel):
    llm_mode: Literal["live", "record", "replay"] = "live"
    recordings_path: Path = Path("results/recordings.sqlite")
    data_dir: Path = Path("data/eval")
    results_dir: Path = Path("results")
    judge_model: str = "gemini-3.5-flash-lite"
    crosscheck_model: str = "qwen3.8-27b"
    datagen_model: str = "gemini-3.5-flash-lite"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="TW_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    profile: Literal["full", "test", "loadtest"] = "full"
    groq_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("GROQ_API_KEY", "TW_GROQ_API_KEY")
    )
    gemini_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("GEMINI_API_KEY", "TW_GEMINI_API_KEY")
    )
    redis_url: str = "redis://localhost:6379/0"
    qdrant_url: str = "http://localhost:6333"
    prompt_version: str = "v1"

    providers: dict[str, ProviderCfg]
    models: dict[str, ModelCfg]
    limits: dict[str, LimitCfg] = {}
    pricing: dict[str, PriceCfg] = {}
    corpus: CorpusCfg
    chunking: ChunkingCfg = ChunkingCfg()
    retrieval: RetrievalCfg = RetrievalCfg()
    cache: CacheCfg = CacheCfg()
    limiter: LimiterCfg = LimiterCfg()
    retry: RetryCfg = RetryCfg()
    failover: FailoverCfg = FailoverCfg()
    router: RouterCfg
    accounting: AccountingCfg = AccountingCfg()
    observability: ObservabilityCfg = ObservabilityCfg()
    api: ApiCfg = ApiCfg()
    eval: EvalCfg = EvalCfg()

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # Environment beats YAML (which arrives through init kwargs).
        return env_settings, dotenv_settings, init_settings, file_secret_settings

    # ---- helpers -------------------------------------------------------
    def tier(self, tier_id: str) -> TierCfg:
        for t in self.router.tiers:
            if t.id == tier_id:
                return t
        raise ConfigError(f"unknown tier {tier_id!r}")

    def model(self, alias: str) -> ModelCfg:
        try:
            return self.models[alias]
        except KeyError as e:
            raise ConfigError(f"unknown model alias {alias!r}") from e

    def provider_for(self, alias: str) -> ProviderCfg:
        m = self.model(alias)
        try:
            return self.providers[m.provider]
        except KeyError as e:
            raise ConfigError(f"model {alias!r} references unknown provider {m.provider!r}") from e

    def limit(self, alias: str) -> LimitCfg:
        return self.limits.get(alias, LimitCfg())

    def price(self, alias: str) -> PriceCfg:
        return self.pricing.get(alias, PriceCfg())

    def api_key_for(self, alias: str) -> str | None:
        env = self.provider_for(alias).api_key_env
        secret = {"GROQ_API_KEY": self.groq_api_key, "GEMINI_API_KEY": self.gemini_api_key}.get(env)
        if secret is not None:
            return secret.get_secret_value()
        return os.environ.get(env)


def deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge `over` into a copy of `base` (dicts merge, everything else replaces)."""
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    data = yaml.safe_load(path.read_text()) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a mapping")
    return data


def load_settings(
    profile: str | None = None,
    config_dir: Path | str = Path("config"),
    overrides: dict[str, Any] | None = None,
) -> Settings:
    config_dir = Path(config_dir)
    profile = profile or os.environ.get("TW_PROFILE", "full")
    merged = _read_yaml(config_dir / "settings.yaml")
    prof_path = config_dir / "profiles" / f"{profile}.yaml"
    if not prof_path.exists():
        raise ConfigError(f"unknown profile {profile!r} (no {prof_path})")
    merged = deep_merge(merged, _read_yaml(prof_path))
    merged = deep_merge(merged, _read_yaml(config_dir / "limits.yaml"))
    merged = deep_merge(merged, _read_yaml(config_dir / "pricing.yaml"))
    if overrides:
        merged = deep_merge(merged, overrides)
    merged["profile"] = profile
    return Settings(**merged)
