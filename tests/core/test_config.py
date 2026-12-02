import pytest

from tokenwise.core.config import ConfigError, deep_merge, load_settings


def test_load_test_profile(settings):
    assert settings.profile == "test"
    assert settings.cache.namespace == "test"
    assert settings.tier("t2").model == "gpt-oss-120b"
    assert settings.limit("gpt-oss-120b").tpm == 8000
    assert settings.provider_for("gemma-4-31b-it").kind == "gemini_native"
    assert settings.model("gemma-4-31b-it").supports_system_role is False
    assert settings.failover.chains["gpt-oss-20b"] == ["qwen3.8-27b", "gemini-3.5-flash-lite"]


def test_full_and_loadtest_profiles():
    from tests.conftest import ROOT

    full = load_settings("full", config_dir=ROOT / "config")
    lt = load_settings("loadtest", config_dir=ROOT / "config")
    assert full.cache.namespace == "live"
    assert lt.providers["groq"].base_url.startswith("http://127.0.0.1:9100")
    assert lt.providers["groq"].api_key_env == "GROQ_API_KEY"  # deep-merged, not replaced


def test_env_overrides_yaml(monkeypatch):
    from tests.conftest import ROOT

    monkeypatch.setenv("TW_CACHE__TAU", "0.81")
    s = load_settings("test", config_dir=ROOT / "config")
    assert s.cache.tau == 0.81


def test_unknown_profile_and_tier(settings):
    from tests.conftest import ROOT

    with pytest.raises(ConfigError):
        load_settings("nope", config_dir=ROOT / "config")
    with pytest.raises(ConfigError):
        settings.tier("t9")


def test_api_key_lookup(settings):
    assert settings.api_key_for("gpt-oss-20b") == "test-key-groq"
    assert settings.api_key_for("gemma-4-31b-it") == "test-key-gemini"


def test_deep_merge():
    assert deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"c": 3}}) == {"a": {"b": 1, "c": 3}}
