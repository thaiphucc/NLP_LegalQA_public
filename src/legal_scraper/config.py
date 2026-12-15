"""Runtime configuration for demo and full Graph RAG modes."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Literal

from legal_scraper.research_agent.opencode_go import OpenCodeGoConfig, ProviderError


class ConfigurationError(ValueError):
    """Raised when real mode is missing required runtime configuration."""


def env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _required(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value or value.lower().startswith("replace_with_"):
        raise ConfigurationError(f"{name} must be set for full RAG mode")
    return value


@dataclass(frozen=True)
class Neo4jConfig:
    uri: str
    user: str
    password: str = field(repr=False)
    database: str = "neo4j"

    @classmethod
    def from_env(cls) -> "Neo4jConfig":
        return cls(
            uri=_required("NEO4J_URI"),
            user=_required("NEO4J_USER"),
            password=_required("NEO4J_PASSWORD"),
            database=os.getenv("NEO4J_DATABASE", "neo4j").strip() or "neo4j",
        )


@dataclass(frozen=True)
class LLMConfig:
    provider: str
    base_url: str
    model: str
    api_key: str = field(repr=False)

    @classmethod
    def from_env(cls, provider: str | None = None) -> "LLMConfig":
        selected = (provider or os.getenv("LLM_PROVIDER", "")).strip().lower()
        if selected == "openrouter":
            return cls(
                provider=selected,
                base_url="https://openrouter.ai/api/v1",
                model=_required("OPENROUTER_MODEL"),
                api_key=_required("OPENROUTER_API_KEY"),
            )
        if selected == "openai":
            return cls(
                provider=selected,
                base_url=os.getenv(
                    "OPENAI_BASE_URL", "https://api.openai.com/v1"
                ).rstrip("/"),
                model=_required("OPENAI_MODEL"),
                api_key=_required("OPENAI_API_KEY"),
            )
        if selected == "local":
            # OPENAI_API_BASE is retained as a compatibility alias for old .env files.
            base_url = (
                os.getenv("LLM_BASE_URL") or os.getenv("OPENAI_API_BASE") or ""
            ).strip()
            if not base_url:
                raise ConfigurationError(
                    "LLM_BASE_URL must be set when LLM_PROVIDER=local"
                )
            return cls(
                provider=selected,
                base_url=base_url.rstrip("/"),
                model=_required("LLM_MODEL"),
                api_key=os.getenv("LLM_API_KEY", "not-needed").strip() or "not-needed",
            )
        raise ConfigurationError(
            "LLM_PROVIDER must be one of: openrouter, openai, local"
        )

    @property
    def models_url(self) -> str:
        return f"{self.base_url.rstrip('/')}/models"


def _opencode_config_error(code: str) -> str:
    if code == "missing_credentials":
        return "OPENCODE_API_KEY must be set for agent chat runtime"
    if code == "invalid_model":
        return "OPENCODE_GO_MODEL must be set for agent chat runtime"
    return f"OpenCode Go configuration is invalid for agent chat runtime ({code})"


@dataclass(frozen=True)
class RuntimeConfig:
    demo_mode: bool
    neo4j: Neo4jConfig | None = None
    llm: LLMConfig | None = None
    enable_cypher_query: bool = False
    chat_runtime: Literal["pipeline", "agent"] = "pipeline"
    opencode_go: OpenCodeGoConfig | None = None

    @classmethod
    def from_env(cls) -> "RuntimeConfig":
        raw_runtime = os.getenv("LEGALQA_CHAT_RUNTIME", "").strip().lower()
        if raw_runtime not in ("", "pipeline", "agent"):
            raise ConfigurationError(
                "LEGALQA_CHAT_RUNTIME must be one of: pipeline, agent"
            )
        chat_runtime: Literal["pipeline", "agent"] = (
            "agent" if raw_runtime == "agent" else "pipeline"
        )
        demo_mode = env_flag("LEGALQA_DEMO")
        if demo_mode:
            if chat_runtime == "agent":
                raise ConfigurationError(
                    "LEGALQA_CHAT_RUNTIME=agent cannot be combined with LEGALQA_DEMO"
                )
            return cls(demo_mode=True, chat_runtime="pipeline")
        if chat_runtime == "agent":
            try:
                opencode_go = OpenCodeGoConfig.from_env()
            except ProviderError as exc:
                raise ConfigurationError(_opencode_config_error(exc.code)) from exc
            return cls(
                demo_mode=False,
                neo4j=Neo4jConfig.from_env(),
                enable_cypher_query=False,
                chat_runtime="agent",
                opencode_go=opencode_go,
            )
        return cls(
            demo_mode=False,
            neo4j=Neo4jConfig.from_env(),
            llm=LLMConfig.from_env(),
            enable_cypher_query=env_flag("ENABLE_CYPHER_QUERY"),
            chat_runtime="pipeline",
        )
