from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient
from neo4j.exceptions import ServiceUnavailable

from legal_scraper.config import ConfigurationError, RuntimeConfig
from legal_scraper.research_agent.contracts import (
    AgentResult,
    Claim,
    Evidence,
    TraceEvent,
    Usage,
)
from legal_scraper.research_agent.graph_tools import GraphUnavailableError
from legal_scraper.research_agent.loop import AgentTimeoutError
from legal_scraper.research_agent.opencode_go import ProviderError

ENV_NAMES = (
    "LEGALQA_DEMO",
    "LEGALQA_CHAT_RUNTIME",
    "NEO4J_URI",
    "NEO4J_USER",
    "NEO4J_PASSWORD",
    "NEO4J_DATABASE",
    "LLM_PROVIDER",
    "LLM_BASE_URL",
    "LLM_MODEL",
    "LLM_API_KEY",
    "OPENROUTER_API_KEY",
    "OPENROUTER_MODEL",
    "OPENAI_API_KEY",
    "OPENAI_MODEL",
    "OPENCODE_API_KEY",
    "OPENCODE_GO_MODEL",
    "ENABLE_CYPHER_QUERY",
)
READY_DATABASE = {
    "documents": 2,
    "retrieval_nodes": 3,
    "node_counts": {},
    "relationship_counts": {},
    "embedding_counts": {},
    "index_states": {},
    "missing_indexes": [],
    "offline_indexes": [],
    "incomplete_embeddings": [],
}


def clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)


def set_pipeline_env(monkeypatch: pytest.MonkeyPatch) -> None:
    clear_env(monkeypatch)
    monkeypatch.setenv("LEGALQA_DEMO", "0")
    monkeypatch.setenv("NEO4J_URI", "neo4j://localhost:7687")
    monkeypatch.setenv("NEO4J_USER", "neo4j")
    monkeypatch.setenv("NEO4J_PASSWORD", "pipeline-secret")
    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "pipeline-key")
    monkeypatch.setenv("OPENROUTER_MODEL", "vendor/pipeline-model")


def set_agent_env(monkeypatch: pytest.MonkeyPatch) -> None:
    clear_env(monkeypatch)
    monkeypatch.setenv("LEGALQA_DEMO", "0")
    monkeypatch.setenv("LEGALQA_CHAT_RUNTIME", "agent")
    monkeypatch.setenv("NEO4J_URI", "neo4j://localhost:7687")
    monkeypatch.setenv("NEO4J_USER", "neo4j")
    monkeypatch.setenv("NEO4J_PASSWORD", "agent-secret")
    monkeypatch.setenv("OPENCODE_API_KEY", "unit-opencode-key")
    monkeypatch.setenv("OPENCODE_GO_MODEL", "glm-test-model")


class FakeEmbedder:
    instances: list[FakeEmbedder] = []
    init_error: Exception | None = None

    def __init__(self, **kwargs: Any) -> None:
        if FakeEmbedder.init_error is not None:
            raise FakeEmbedder.init_error
        self.kwargs = kwargs
        self.closed = False
        FakeEmbedder.instances.append(self)

    def get_database_status(self) -> dict[str, Any]:
        return dict(READY_DATABASE)

    def close(self) -> None:
        self.closed = True


class FakeReranker:
    instances: list[FakeReranker] = []

    def __init__(self) -> None:
        self.device = "cpu"
        FakeReranker.instances.append(self)


class FakeProvider:
    instances: list[FakeProvider] = []
    verify_error: Exception | None = None

    def __init__(self, config: Any) -> None:
        self.config = config
        self.verify_calls = 0
        self.complete_calls = 0
        self.closed = False
        FakeProvider.instances.append(self)

    def verify_model(self, *, timeout_seconds: float = 10.0) -> dict[str, Any]:
        self.verify_calls += 1
        if FakeProvider.verify_error is not None:
            raise FakeProvider.verify_error
        return {"id": self.config.model}

    def complete(self, *args: Any, **kwargs: Any) -> Any:
        self.complete_calls += 1
        raise AssertionError("agent chat tests must patch run_agent")

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def agent_components(monkeypatch: pytest.MonkeyPatch):
    import legal_scraper.embedder as embedder_module
    import legal_scraper.reranker as reranker_module
    import legal_scraper.research_agent.opencode_go as opencode_module
    from legal_scraper import api

    FakeEmbedder.instances = []
    FakeEmbedder.init_error = None
    FakeReranker.instances = []
    FakeProvider.instances = []
    FakeProvider.verify_error = None
    monkeypatch.setattr(embedder_module, "Neo4jEmbedder", FakeEmbedder)
    monkeypatch.setattr(reranker_module, "VietnameseReranker", FakeReranker)
    monkeypatch.setattr(opencode_module, "OpenCodeGoProvider", FakeProvider)
    monkeypatch.setattr(api, "_components", {})
    yield api
    api._components.clear()


def make_result(*, include_unused: bool = True) -> AgentResult:
    evidence = [
        Evidence(
            evidence_id="ev_0123abcd_1",
            uid="168/2024/NĐ-CP::article::6::clause::1::point::a",
            label="Point",
            uid_formatted="Điểm a Khoản 1 Điều 6 168/2024/NĐ-CP",
            quote="Trích đoạn một.",
            context="Ngữ cảnh một.",
            document_number="168/2024/NĐ-CP",
            document_title="Nghị định 168",
            source_url="https://example.test/168",
            effective_date="2025-01-01",
            status="Còn hiệu lực",
        ),
        Evidence(
            evidence_id="ev_0123abcd_2",
            uid="168/2024/NĐ-CP::article::6",
            label="Article",
            uid_formatted="Điều 6 168/2024/NĐ-CP",
            quote="Trích đoạn hai.",
            context=None,
            document_number="168/2024/NĐ-CP",
        ),
    ]
    if include_unused:
        evidence.append(
            Evidence(
                evidence_id="ev_0123abcd_3",
                uid="168/2024/NĐ-CP::article::7",
                label="Article",
                uid_formatted="Điều 7 168/2024/NĐ-CP",
                quote="Trích đoạn không dùng.",
                document_number="168/2024/NĐ-CP",
            )
        )
    return AgentResult(
        status="answered",
        answer="Trả lời có căn cứ.",
        claims=[
            Claim(
                text="Nhận định một.",
                evidence_ids=["ev_0123abcd_1", "ev_0123abcd_2"],
            )
        ],
        evidence=evidence,
        trace=[
            TraceEvent(
                step=0,
                event="model",
                purpose_code="research",
                result_code="read_provision",
                elapsed_ms=12,
                input_tokens=10,
                output_tokens=4,
            ),
            TraceEvent(
                step=1,
                event="tool",
                purpose_code="read_provision",
                result_code="ok",
                tool="read_provision",
                uid="168/2024/NĐ-CP::article::6",
                candidate_count=1,
                elapsed_ms=8,
            ),
            TraceEvent(
                step=2,
                event="stop",
                purpose_code="verify",
                result_code="verified",
                elapsed_ms=1,
                stop_reason="verified",
            ),
        ],
        stop_reason="verified",
        usage=Usage(
            model_calls=2,
            tool_calls=1,
            input_tokens=20,
            output_tokens=8,
            elapsed_ms=1234,
        ),
        missing=[],
    )


class FakeToolbox:
    instances: list[FakeToolbox] = []

    def __init__(self, embedder: Any, reranker: Any, *, run_id: str) -> None:
        self.embedder = embedder
        self.reranker = reranker
        self.run_id = run_id
        FakeToolbox.instances.append(self)


def patch_agent_run(monkeypatch: pytest.MonkeyPatch, behaviour):
    import legal_scraper.research_agent.graph_tools as graph_tools_module
    import legal_scraper.research_agent.loop as loop_module

    calls: list[dict[str, Any]] = []

    def fake_run_agent(
        question,
        history,
        model,
        tools,
        limits,
        *,
        session_id=None,
    ):
        calls.append(
            {
                "question": question,
                "history": history,
                "model": model,
                "tools": tools,
                "limits": limits,
                "session_id": session_id,
            }
        )
        if isinstance(behaviour, BaseException):
            raise behaviour
        if callable(behaviour):
            return behaviour()
        return behaviour

    FakeToolbox.instances = []
    monkeypatch.setattr(graph_tools_module, "GraphToolbox", FakeToolbox)
    monkeypatch.setattr(loop_module, "run_agent", fake_run_agent)
    return calls


def test_chat_runtime_defaults_to_pipeline(monkeypatch):
    set_pipeline_env(monkeypatch)

    config = RuntimeConfig.from_env()

    assert config.chat_runtime == "pipeline"
    assert config.llm is not None
    assert config.llm.provider == "openrouter"
    assert config.opencode_go is None


def test_chat_runtime_rejects_unknown_value(monkeypatch):
    set_pipeline_env(monkeypatch)
    monkeypatch.setenv("LEGALQA_CHAT_RUNTIME", "unknown")

    with pytest.raises(ConfigurationError, match="LEGALQA_CHAT_RUNTIME"):
        RuntimeConfig.from_env()


def test_agent_runtime_rejects_demo_mode(monkeypatch):
    clear_env(monkeypatch)
    monkeypatch.setenv("LEGALQA_DEMO", "1")
    monkeypatch.setenv("LEGALQA_CHAT_RUNTIME", "agent")

    with pytest.raises(ConfigurationError, match="LEGALQA_CHAT_RUNTIME=agent"):
        RuntimeConfig.from_env()


def test_agent_runtime_requires_opencode_key(monkeypatch):
    set_agent_env(monkeypatch)
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)

    with pytest.raises(ConfigurationError, match="OPENCODE_API_KEY"):
        RuntimeConfig.from_env()


def test_agent_runtime_requires_opencode_model(monkeypatch):
    set_agent_env(monkeypatch)
    monkeypatch.delenv("OPENCODE_GO_MODEL", raising=False)

    with pytest.raises(ConfigurationError, match="OPENCODE_GO_MODEL"):
        RuntimeConfig.from_env()


def test_agent_runtime_does_not_require_llm_provider(monkeypatch):
    set_agent_env(monkeypatch)

    config = RuntimeConfig.from_env()

    assert config.chat_runtime == "agent"
    assert config.llm is None
    assert config.opencode_go is not None
    assert config.opencode_go.model == "glm-test-model"
    assert config.neo4j is not None


def test_agent_lifespan_initializes_once_and_readiness_does_not_infer(
    monkeypatch, agent_components
):
    set_agent_env(monkeypatch)
    api = agent_components

    with TestClient(api.app) as client:
        health = client.get("/health")
        ready = client.get("/ready")
        ready_with_check = client.get("/ready", params={"check_llm": "true"})
        components = dict(api._components)

    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["runtime"] == "agent"
    assert health.json()["provider"] == "opencode-go"
    assert health.json()["model"] == "glm-test-model"
    assert health.json()["demo_mode"] is False
    assert health.json()["reranker_device"] == "cpu"
    assert ready.status_code == 200
    assert ready.json()["status"] == "ready"
    assert ready.json()["mode"] == "real"
    assert ready.json()["runtime"] == "agent"
    assert ready_with_check.status_code == 200
    assert ready_with_check.json()["runtime"] == "agent"
    assert len(FakeEmbedder.instances) == 1
    assert len(FakeReranker.instances) == 1
    assert len(FakeProvider.instances) == 1
    provider = FakeProvider.instances[0]
    assert provider.verify_calls == 1
    assert provider.complete_calls == 0
    assert provider.closed is True
    assert FakeEmbedder.instances[0].closed is True
    assert components["agent_model"] is provider
    assert components["runtime"] == "agent"
    assert not {"rewriter", "router", "generator", "cypher_tool"} & components.keys()
    assert api._components == {}


def test_agent_startup_verification_failure_is_degraded(monkeypatch, agent_components):
    set_agent_env(monkeypatch)
    FakeProvider.verify_error = ProviderError("unsupported_model")
    api = agent_components

    with TestClient(api.app) as client:
        health = client.get("/health")
        ready = client.get("/ready")
        chat = client.post("/chat", json={"query": "Câu hỏi"})

    assert health.status_code == 200
    assert health.json()["status"] == "degraded"
    assert health.json()["runtime"] == "agent"
    assert "unsupported_model" in health.json()["startup_error"]
    assert ready.status_code == 503
    assert chat.status_code == 503
    assert FakeEmbedder.instances[0].closed is True
    assert FakeProvider.instances[0].closed is True


def test_agent_startup_unexpected_error_hides_details(monkeypatch, agent_components):
    set_agent_env(monkeypatch)
    FakeEmbedder.init_error = RuntimeError("secret-password-detail")
    api = agent_components

    with TestClient(api.app) as client:
        health = client.get("/health")
        ready = client.get("/ready")

    assert health.json()["status"] == "degraded"
    assert "secret-password-detail" not in health.json()["startup_error"]
    assert ready.status_code == 503


def test_agent_missing_configuration_is_degraded_503(monkeypatch, agent_components):
    set_agent_env(monkeypatch)
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    api = agent_components

    with TestClient(api.app) as client:
        health = client.get("/health")
        ready = client.get("/ready")
        chat = client.post("/chat", json={"query": "Câu hỏi"})

    assert health.status_code == 200
    assert health.json()["status"] == "degraded"
    assert health.json()["runtime"] == "agent"
    assert "OPENCODE_API_KEY" in health.json()["startup_error"]
    assert ready.status_code == 503
    assert chat.status_code == 503
    assert FakeEmbedder.instances == []


def test_agent_chat_maps_claims_evidence_trace_and_session(
    monkeypatch, agent_components
):
    set_agent_env(monkeypatch)
    api = agent_components
    calls = patch_agent_run(monkeypatch, make_result())

    with TestClient(api.app) as client:
        response = client.post(
            "/chat",
            json={
                "query": "Câu hỏi nhiều vế",
                "conversation_id": "conv_12345678",
                "chat_history": [
                    {"role": "user", "content": "Dữ kiện trước"},
                    {"role": "assistant", "content": "Câu hỏi làm rõ"},
                ],
                "decompose": False,
                "hybrid": False,
                "aggregate": "max",
                "fetch_k": 1,
                "rerank_top": 1,
                "top_k": 1,
                "max_history": 5,
                "labels": ["Point"],
                "expand": True,
            },
        )

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Trả lời có căn cứ."
    assert body["intent"] == "retrieve"
    assert body["mode"] == "real"
    assert body["strategy"] == "agent"
    assert body["status"] == "answered"
    assert body["stop_reason"] == "verified"
    assert body["missing"] == []
    assert body["claims"] == [
        {
            "text": "Nhận định một.",
            "evidence_ids": ["ev_0123abcd_1", "ev_0123abcd_2"],
        }
    ]
    assert [event["event"] for event in body["trace"]] == ["model", "tool", "stop"]
    assert body["timings"] == {"total": 1.234}
    assert len(body["sources"]) == 2
    first, second = body["sources"]
    assert first["evidence_id"] == "ev_0123abcd_1"
    assert first["score"] is None
    assert first["evidence_excerpt"] == "Trích đoạn một."
    assert first["context_snippet"] == "Ngữ cảnh một."
    assert first["uid"] == "168/2024/NĐ-CP::article::6::clause::1::point::a"
    assert first["document_number"] == "168/2024/NĐ-CP"
    assert first["amended_by"] == []
    assert second["evidence_id"] == "ev_0123abcd_2"
    assert second["score"] is None
    assert second["context_snippet"] == "Trích đoạn hai."
    assert all(source["evidence_id"] != "ev_0123abcd_3" for source in body["sources"])

    assert len(calls) == 1
    call = calls[0]
    assert call["question"] == "Câu hỏi nhiều vế"
    assert call["session_id"] == "conv_12345678"
    assert call["history"] == [
        {"role": "user", "content": "Dữ kiện trước"},
        {"role": "assistant", "content": "Câu hỏi làm rõ"},
    ]
    assert call["model"] is FakeProvider.instances[0]
    assert isinstance(call["tools"], FakeToolbox)
    assert len(FakeToolbox.instances) == 1
    assert len(call["tools"].run_id) == 8
    assert call["limits"].max_tool_calls == 8
    assert call["limits"].max_model_calls == 12


def test_agent_chat_ignores_old_tuning_fields_and_generates_ids(
    monkeypatch, agent_components
):
    set_agent_env(monkeypatch)
    api = agent_components
    calls = patch_agent_run(monkeypatch, make_result())

    with TestClient(api.app) as client:
        first = client.post(
            "/chat",
            json={
                "query": "Câu một",
                "decompose": False,
                "top_k": 2,
                "labels": ["Article"],
                "expand": True,
            },
        )
        second = client.post(
            "/chat",
            json={"query": "Câu hai", "max_history": 1},
        )

    assert first.status_code == 200
    assert second.status_code == 200
    first_session = calls[0]["session_id"]
    second_session = calls[1]["session_id"]
    assert len(first_session) == 32
    assert len(second_session) == 32
    assert first_session != second_session
    assert first_session.isalnum()
    assert len(FakeToolbox.instances) == 2
    assert FakeToolbox.instances[0] is not FakeToolbox.instances[1]


@pytest.mark.parametrize(
    "payload",
    [
        {"query": "Câu hỏi", "chat_history": [{"role": "system", "content": "x"}]},
        {"query": "Câu hỏi", "chat_history": [{"role": "tool", "content": "x"}]},
        {
            "query": "Câu hỏi",
            "chat_history": [{"role": "user", "content": "x", "extra": "not-allowed"}],
        },
        {"query": "Câu hỏi", "conversation_id": "short"},
        {"query": "Câu hỏi", "conversation_id": "bad id with spaces"},
    ],
)
def test_agent_chat_rejects_invalid_history_and_conversation_id(
    monkeypatch, agent_components, payload
):
    set_agent_env(monkeypatch)
    api = agent_components
    calls = patch_agent_run(monkeypatch, make_result())

    with TestClient(api.app) as client:
        response = client.post("/chat", json=payload)

    assert response.status_code == 422
    assert calls == []


def timeout_error():
    return AgentTimeoutError()


def provider_timeout():
    return ProviderError("timeout")


def provider_rate_limited():
    return ProviderError("rate_limited")


def provider_protocol_error():
    return ProviderError("protocol_error")


def provider_invalid_tool_call():
    return ProviderError("invalid_tool_call")


def provider_invalid_tool_id():
    return ProviderError("invalid_tool_id")


def provider_truncated():
    return ProviderError("truncated")


def provider_missing_credentials():
    return ProviderError("missing_credentials")


def provider_invalid_model():
    return ProviderError("invalid_model")


def provider_unsupported_model():
    return ProviderError("unsupported_model")


def provider_unauthorized():
    return ProviderError("unauthorized")


def provider_forbidden():
    return ProviderError("forbidden")


def provider_network_error():
    return ProviderError("network_error")


def provider_unexpected_status():
    return ProviderError("unexpected_status")


def graph_unavailable():
    return GraphUnavailableError()


def neo4j_service_unavailable():
    return ServiceUnavailable("secret-neo4j-body")


def os_error():
    return OSError("secret-os-detail")


@pytest.mark.parametrize(
    ("factory", "expected_status"),
    [
        (timeout_error, 504),
        (provider_timeout, 504),
        (provider_rate_limited, 429),
        (provider_protocol_error, 502),
        (provider_invalid_tool_call, 502),
        (provider_invalid_tool_id, 502),
        (provider_truncated, 502),
        (provider_missing_credentials, 503),
        (provider_invalid_model, 503),
        (provider_unsupported_model, 503),
        (provider_unauthorized, 503),
        (provider_forbidden, 503),
        (provider_network_error, 503),
        (provider_unexpected_status, 503),
        (graph_unavailable, 503),
        (neo4j_service_unavailable, 503),
        (os_error, 503),
    ],
)
def test_agent_chat_maps_errors_to_fixed_safe_responses(
    monkeypatch, agent_components, factory, expected_status
):
    set_agent_env(monkeypatch)
    api = agent_components
    patch_agent_run(monkeypatch, factory())

    with TestClient(api.app, raise_server_exceptions=False) as client:
        response = client.post("/chat", json={"query": "Câu hỏi"})

    assert response.status_code == expected_status
    detail = response.json()["detail"]
    assert isinstance(detail, str)
    assert "secret" not in detail
    assert "unit-opencode-key" not in detail
    assert FakeProvider.instances[0].complete_calls == 0


def test_agent_chat_missing_model_component_returns_503_without_pipeline_fallback(
    monkeypatch, agent_components
):
    import legal_scraper.research_agent.loop as loop_module
    from fastapi import HTTPException

    from legal_scraper import api

    set_agent_env(monkeypatch)
    api._components.clear()
    api._components.update(
        {
            "runtime": "agent",
            "settings": object(),
            "embedder": FakeEmbedder(),
            "reranker": FakeReranker(),
            "agent_model": None,
        }
    )
    called = []
    monkeypatch.setattr(
        loop_module,
        "run_agent",
        lambda *args, **kwargs: called.append(True),
    )

    with pytest.raises(HTTPException) as exc_info:
        api.chat(api.ChatRequest(query="Câu hỏi"))

    assert exc_info.value.status_code == 503
    assert called == []


def test_agent_chat_rejects_oversized_history_bounds(monkeypatch, agent_components):
    set_agent_env(monkeypatch)
    api = agent_components
    calls = patch_agent_run(monkeypatch, make_result())
    oversized_message = {
        "query": "Câu hỏi",
        "chat_history": [{"role": "user", "content": "x" * 20001}],
    }
    oversized_list = {
        "query": "Câu hỏi",
        "chat_history": [{"role": "user", "content": "x"} for _ in range(101)],
    }
    oversized_total = {
        "query": "Câu hỏi",
        "chat_history": [{"role": "user", "content": "x" * 15000} for _ in range(3)],
    }

    with TestClient(api.app) as client:
        responses = [
            client.post("/chat", json=payload)
            for payload in (oversized_message, oversized_list, oversized_total)
        ]

    assert [response.status_code for response in responses] == [422, 422, 422]
    assert calls == []
    assert FakeToolbox.instances == []


def test_api_main_defaults_to_loopback_and_honors_host_override(monkeypatch):
    import uvicorn

    from legal_scraper import api

    calls = []
    monkeypatch.setattr(
        uvicorn,
        "run",
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )
    monkeypatch.delenv("LEGALQA_API_HOST", raising=False)
    monkeypatch.setenv("PORT", "8123")

    api.main()

    assert calls[-1][0] == ("legal_scraper.api:app",)
    assert calls[-1][1] == {
        "host": "127.0.0.1",
        "port": 8123,
        "reload": False,
    }

    monkeypatch.setenv("LEGALQA_API_HOST", "0.0.0.0")
    api.main()
    assert calls[-1][1]["host"] == "0.0.0.0"

    monkeypatch.setenv("LEGALQA_API_HOST", "  ")
    api.main()
    assert calls[-1][1]["host"] == "127.0.0.1"


def test_agent_chat_rejects_extra_history_metadata_before_run(
    monkeypatch, agent_components
):
    set_agent_env(monkeypatch)
    api = agent_components
    calls = patch_agent_run(monkeypatch, make_result())

    with TestClient(api.app) as client:
        response = client.post(
            "/chat",
            json={
                "query": "Câu hỏi",
                "chat_history": [
                    {
                        "role": "user",
                        "content": "Câu trước",
                        "metadata": {"source": "legacy-ui"},
                        "timestamp": 123,
                    }
                ],
            },
        )

    assert response.status_code == 422
    assert "role and content" in response.json()["detail"]
    assert calls == []
    assert FakeToolbox.instances == []


def test_agent_chat_rejects_blank_query_before_run(monkeypatch, agent_components):
    set_agent_env(monkeypatch)
    api = agent_components
    calls = patch_agent_run(monkeypatch, make_result())

    with TestClient(api.app) as client:
        response = client.post("/chat", json={"query": "  \n\t  "})

    assert response.status_code == 422
    assert calls == []
    assert FakeToolbox.instances == []


def test_demo_chat_accepts_history_with_extra_metadata(monkeypatch, agent_components):
    clear_env(monkeypatch)
    monkeypatch.setenv("LEGALQA_DEMO", "1")
    api = agent_components

    with TestClient(api.app) as client:
        response = client.post(
            "/chat",
            json={
                "query": "không đội mũ bảo hiểm phạt bao nhiêu",
                "chat_history": [
                    {
                        "role": "user",
                        "content": "Câu trước",
                        "metadata": {"source": "legacy-ui"},
                        "timestamp": 123,
                    },
                    {
                        "role": "assistant",
                        "content": "Trả lời trước",
                        "message_id": "m1",
                    },
                ],
            },
        )

    assert response.status_code == 200
    assert response.json()["mode"] == "demo"


def test_pipeline_chat_accepts_history_extra_metadata_and_filters_it(
    monkeypatch, agent_components
):
    from types import SimpleNamespace

    import legal_scraper.retrieval as retrieval_module
    from legal_scraper import api

    set_pipeline_env(monkeypatch)

    class FakeRouter:
        def route(self, query: str) -> str:
            return "retrieve"

    class FakeRewriter:
        def __init__(self) -> None:
            self.history_calls = []

        def rewrite(self, history, query):
            self.history_calls.append(history)
            return query

    fake_rewriter = FakeRewriter()
    monkeypatch.setattr(
        retrieval_module,
        "retrieve_and_build_context",
        lambda **kwargs: SimpleNamespace(
            final_results=[],
            timings={},
            sub_queries=[],
        ),
    )
    api._components.clear()
    api._components.update(
        {
            "runtime": "pipeline",
            "demo_mode": False,
            "settings": object(),
            "embedder": FakeEmbedder(),
            "reranker": object(),
            "rewriter": fake_rewriter,
            "router": FakeRouter(),
            "generator": object(),
            "cypher_tool": None,
        }
    )

    response = api.chat(
        api.ChatRequest(
            query="Câu hỏi",
            chat_history=[
                {
                    "role": "user",
                    "content": "Câu trước",
                    "metadata": {"source": "legacy-ui"},
                    "timestamp": 123,
                }
            ],
        )
    )

    assert response.intent == "retrieve"
    assert response.strategy is None
    assert fake_rewriter.history_calls == [[{"role": "user", "content": "Câu trước"}]]
    assert "metadata" not in fake_rewriter.history_calls[0][0]


def test_pipeline_chat_runtime_still_uses_old_router(monkeypatch, agent_components):
    import legal_scraper.research_agent.loop as loop_module
    from legal_scraper import api

    set_pipeline_env(monkeypatch)
    calls = []
    monkeypatch.setattr(
        loop_module,
        "run_agent",
        lambda *args, **kwargs: calls.append(True),
    )

    class FakeRouter:
        def route(self, query: str) -> str:
            return "reject"

    api._components.clear()
    api._components.update(
        {
            "runtime": "pipeline",
            "demo_mode": False,
            "settings": object(),
            "embedder": FakeEmbedder(),
            "reranker": object(),
            "rewriter": object(),
            "router": FakeRouter(),
            "generator": object(),
        }
    )

    response = api.chat(api.ChatRequest(query="Câu hỏi ngoài phạm vi"))

    assert response.intent == "reject"
    assert response.strategy is None
    assert "chỉ hỗ trợ" in response.answer
    assert calls == []
