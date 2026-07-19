import pytest

from legal_scraper.config import ConfigurationError, LLMConfig, RuntimeConfig


ENV_NAMES = (
    "LEGALQA_DEMO",
    "NEO4J_URI",
    "NEO4J_USER",
    "NEO4J_PASSWORD",
    "NEO4J_DATABASE",
    "LLM_PROVIDER",
    "LLM_BASE_URL",
    "LLM_MODEL",
    "LLM_API_KEY",
    "OPENAI_API_BASE",
    "OPENAI_API_KEY",
    "OPENAI_MODEL",
    "OPENROUTER_API_KEY",
    "OPENROUTER_MODEL",
)


def clear_runtime_env(monkeypatch):
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)


def test_demo_mode_needs_no_external_credentials(monkeypatch):
    clear_runtime_env(monkeypatch)
    monkeypatch.setenv("LEGALQA_DEMO", "1")

    config = RuntimeConfig.from_env()

    assert config.demo_mode is True
    assert config.neo4j is None
    assert config.llm is None


def test_real_mode_fails_fast_when_configuration_is_missing(monkeypatch):
    clear_runtime_env(monkeypatch)
    monkeypatch.setenv("LEGALQA_DEMO", "0")

    with pytest.raises(ConfigurationError, match="NEO4J_URI"):
        RuntimeConfig.from_env()


def test_openrouter_configuration_requires_key_and_model(monkeypatch):
    clear_runtime_env(monkeypatch)
    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("OPENROUTER_MODEL", "provider/model")

    with pytest.raises(ConfigurationError, match="OPENROUTER_API_KEY"):
        LLMConfig.from_env()

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    config = LLMConfig.from_env()

    assert config.provider == "openrouter"
    assert config.base_url == "https://openrouter.ai/api/v1"
    assert config.model == "provider/model"


def test_local_provider_accepts_legacy_base_url_alias(monkeypatch):
    clear_runtime_env(monkeypatch)
    monkeypatch.setenv("LLM_PROVIDER", "local")
    monkeypatch.setenv("OPENAI_API_BASE", "http://localhost:11434/v1")
    monkeypatch.setenv("LLM_MODEL", "local-model")

    config = LLMConfig.from_env()

    assert config.base_url == "http://localhost:11434/v1"
    assert config.api_key == "not-needed"
