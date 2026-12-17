from __future__ import annotations

import copy
import re
import time
from typing import Any

import pytest
from fastapi.testclient import TestClient

from legal_scraper.config import ConfigurationError, RuntimeConfig
from legal_scraper.research_agent.contracts import (
    AgentResult,
    Claim,
    Evidence,
    TraceEvent,
    Usage,
)
from legal_scraper.research_agent.worker import WorkerJob, WorkerReply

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
SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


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


class FakeSupervisor:
    """In-memory stand-in for WorkerSupervisor's public interface."""

    instances: list[FakeSupervisor] = []
    start_error: Exception | None = None
    start_state: str = "ready"
    start_error_code: str | None = None
    start_error_detail: str | None = None

    @classmethod
    def reset(cls) -> None:
        cls.instances = []
        cls.start_error = None
        cls.start_state = "ready"
        cls.start_error_code = None
        cls.start_error_detail = None

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.args = args
        self.kwargs = kwargs
        self.started = False
        self.closed = False
        self.close_calls = 0
        self._state = "closed"
        self._generation = 1
        self._last_error_code: str | None = None
        self._last_error_detail: str | None = None
        self._last_progress: dict[str, Any] | None = None
        self._clock_offset = 0.0
        self.database: dict[str, Any] = copy.deepcopy(READY_DATABASE)
        self.probe_behaviour: Any = None
        self.chat_script: list[Any] = []
        self.jobs: list[WorkerJob] = []
        self.probe_jobs: list[WorkerJob] = []
        self.chat_jobs: list[WorkerJob] = []
        self.posts = self.chat_jobs
        self.deadline_calls: list[tuple[float, float]] = []
        self.wait_ready_calls: list[float] = []
        FakeSupervisor.instances.append(self)

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def last_error_code(self) -> str | None:
        return self._last_error_code

    @property
    def last_error_detail(self) -> str | None:
        return self._last_error_detail

    @property
    def last_progress(self) -> dict[str, Any] | None:
        if self._last_progress is None:
            return None
        return dict(self._last_progress)

    def _now(self) -> float:
        return time.monotonic() + self._clock_offset

    def start(self) -> None:
        if FakeSupervisor.start_error is not None:
            raise FakeSupervisor.start_error
        self.started = True
        self._state = FakeSupervisor.start_state
        self._last_error_code = FakeSupervisor.start_error_code
        self._last_error_detail = FakeSupervisor.start_error_detail

    def state(self) -> str:
        return self._state

    def set_state(
        self,
        state: str,
        *,
        generation: int | None = None,
        last_error_code: str | None = None,
        last_error_detail: str | None = None,
    ) -> None:
        self._state = state
        if generation is not None:
            self._generation = generation
        self._last_error_code = last_error_code
        self._last_error_detail = last_error_detail

    def mark_ready(self, *, generation: int | None = None) -> None:
        if generation is not None:
            self._generation = generation
        self._state = "ready"
        self._last_error_code = None
        self._last_error_detail = None

    def deadline_after(self, timeout_seconds: float) -> float:
        value = self._now() + float(timeout_seconds)
        self.deadline_calls.append((float(timeout_seconds), value))
        return value

    def wait_ready(self, timeout_seconds: float) -> bool:
        self.wait_ready_calls.append(timeout_seconds)
        return self._state == "ready"

    def close(self) -> None:
        self.close_calls += 1
        self.closed = True
        self._state = "closed"

    def _result_reply(self, job: WorkerJob, payload: Any) -> WorkerReply:
        if isinstance(payload, AgentResult):
            result = payload.model_dump(mode="json")
        elif isinstance(payload, dict):
            result = payload
        else:
            raise AssertionError(f"unsupported result payload: {type(payload)!r}")
        return WorkerReply(
            generation=job.generation,
            request_id=job.request_id,
            kind=job.kind,
            status="result",
            result=result,
        )

    def _timeout_reply(self, job: WorkerJob) -> WorkerReply:
        self._state = "recovering"
        return WorkerReply(
            generation=job.generation,
            request_id=job.request_id,
            kind=job.kind,
            status="timeout",
            code="timeout",
            waited_ms=0,
        )

    def _failure_reply(self, job: WorkerJob, code: str) -> WorkerReply:
        return WorkerReply(
            generation=job.generation,
            request_id=job.request_id,
            kind=job.kind,
            status="failure",
            code=code,
        )

    def _run_spec(self, job: WorkerJob, spec: Any) -> WorkerReply:
        if callable(spec) and not isinstance(spec, type):
            spec = spec(job)
        if isinstance(spec, WorkerReply):
            return spec
        if isinstance(spec, (AgentResult, dict)):
            return self._result_reply(job, spec)
        if not isinstance(spec, tuple) or not spec:
            raise AssertionError(f"unsupported supervisor behaviour: {spec!r}")
        kind = spec[0]
        if kind == "result":
            return self._result_reply(job, spec[1])
        if kind == "failure":
            return self._failure_reply(job, spec[1])
        if kind == "timeout":
            return self._timeout_reply(job)
        if kind == "late_result":
            self._clock_offset += 10_000.0
            return self._result_reply(job, spec[1])
        if kind == "stale_generation":
            reply = self._result_reply(job, spec[1])
            return reply.model_copy(update={"generation": job.generation + 1})
        if kind == "wrong_request":
            reply = self._result_reply(job, spec[1])
            return reply.model_copy(update={"request_id": "different_request"})
        if kind == "wrong_kind":
            reply = self._result_reply(job, spec[1])
            return reply.model_copy(update={"kind": "probe"})
        if kind == "raise":
            raise spec[1]
        raise AssertionError(f"unsupported supervisor behaviour: {spec!r}")

    def execute(self, job: WorkerJob, *, deadline_at: float) -> WorkerReply:
        assert isinstance(job, WorkerJob)
        self.jobs.append(job)
        if job.kind == "probe":
            self.probe_jobs.append(job)
            spec = (
                ("result", copy.deepcopy(self.database))
                if self.probe_behaviour is None
                else self.probe_behaviour
            )
            return self._run_spec(job, spec)
        if job.kind == "chat":
            self.chat_jobs.append(job)
            if not self.chat_script:
                raise AssertionError("unexpected chat job executed")
            return self._run_spec(job, self.chat_script.pop(0))
        raise AssertionError(f"unexpected job kind: {job.kind}")


@pytest.fixture
def agent_components(monkeypatch: pytest.MonkeyPatch):
    import legal_scraper.research_agent.supervisor as supervisor_module
    from legal_scraper import api

    FakeSupervisor.reset()
    monkeypatch.setattr(supervisor_module, "WorkerSupervisor", FakeSupervisor)
    monkeypatch.setattr(api, "_components", {})
    monkeypatch.setattr(api, "_detect_reranker_device", lambda: "cpu", raising=False)
    yield api
    api._components.clear()


def make_result(
    *,
    include_unused: bool = True,
    evidence_hex: str = "0123abcd",
    answer: str = "Trả lời có căn cứ.",
) -> AgentResult:
    evidence = [
        Evidence(
            evidence_id=f"ev_{evidence_hex}_1",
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
            evidence_id=f"ev_{evidence_hex}_2",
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
                evidence_id=f"ev_{evidence_hex}_3",
                uid="168/2024/NĐ-CP::article::7",
                label="Article",
                uid_formatted="Điều 7 168/2024/NĐ-CP",
                quote="Trích đoạn không dùng.",
                document_number="168/2024/NĐ-CP",
            )
        )
    return AgentResult(
        status="answered",
        answer=answer,
        claims=[
            Claim(
                text="Nhận định một.",
                evidence_ids=[f"ev_{evidence_hex}_1", f"ev_{evidence_hex}_2"],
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


def test_agent_lifespan_starts_supervisor_and_readiness_probes_without_parent_models(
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
    assert health.json()["ready"] is True
    assert health.json()["runtime"] == "agent"
    assert health.json()["provider"] == "opencode-go"
    assert health.json()["model"] == "glm-test-model"
    assert health.json()["demo_mode"] is False
    assert health.json()["reranker_device"] == "cpu"
    assert health.json()["startup_error"] is None
    assert ready.status_code == 200
    assert ready.json()["status"] == "ready"
    assert ready.json()["mode"] == "real"
    assert ready.json()["runtime"] == "agent"
    assert ready.json()["documents"] == 2
    assert ready_with_check.status_code == 200
    assert ready_with_check.json()["runtime"] == "agent"

    assert len(FakeSupervisor.instances) == 1
    supervisor = FakeSupervisor.instances[0]
    assert supervisor.started is True
    assert supervisor.closed is True
    assert supervisor.close_calls == 1
    assert len(supervisor.probe_jobs) == 2
    assert supervisor.chat_jobs == []
    for job in supervisor.probe_jobs:
        assert job.kind == "probe"
        assert job.session_id == "probe"
        assert job.question is None
        assert job.history == []
        assert job.generation == 1
        assert SAFE_ID_RE.fullmatch(job.request_id)
        assert job.deadline_at > 0
    assert supervisor.probe_jobs[0].request_id != supervisor.probe_jobs[1].request_id
    assert any(seconds == 5.0 for seconds, _ in supervisor.deadline_calls)

    assert components["agent_supervisor"] is supervisor
    assert components["runtime"] == "agent"
    assert "agent_model" not in components
    assert "embedder" not in components
    assert "reranker" not in components
    assert not {"rewriter", "router", "generator", "cypher_tool"} & components.keys()
    assert api._components == {}


def test_agent_startup_degraded_state_is_reported_safely(monkeypatch, agent_components):
    set_agent_env(monkeypatch)
    FakeSupervisor.start_state = "degraded"
    FakeSupervisor.start_error_code = "unsupported_model"
    api = agent_components

    with TestClient(api.app) as client:
        health = client.get("/health")
        ready = client.get("/ready")
        chat = client.post("/chat", json={"query": "Câu hỏi"})

    assert health.status_code == 200
    assert health.json()["status"] == "degraded"
    assert health.json()["ready"] is False
    assert health.json()["runtime"] == "agent"
    assert "unsupported_model" in health.json()["startup_error"]
    assert ready.status_code == 503
    assert isinstance(ready.json()["detail"], str)
    assert "unsupported_model" in ready.json()["detail"]
    assert chat.status_code == 503
    assert isinstance(chat.json()["detail"], str)
    supervisor = FakeSupervisor.instances[0]
    assert supervisor.probe_jobs == []
    assert supervisor.chat_jobs == []
    assert supervisor.closed is True


def test_agent_startup_unexpected_error_hides_details(monkeypatch, agent_components):
    set_agent_env(monkeypatch)
    FakeSupervisor.start_error = RuntimeError("secret-password-detail")
    api = agent_components

    with TestClient(api.app, raise_server_exceptions=False) as client:
        health = client.get("/health")
        ready = client.get("/ready")
        chat = client.post("/chat", json={"query": "Câu hỏi"})

    assert health.status_code == 200
    assert health.json()["status"] == "degraded"
    assert health.json()["ready"] is False
    assert "secret-password-detail" not in health.json()["startup_error"]
    assert ready.status_code == 503
    assert "secret-password-detail" not in ready.text
    assert chat.status_code == 503
    assert "secret-password-detail" not in chat.text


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
    assert FakeSupervisor.instances == []


def test_agent_chat_maps_claims_evidence_trace_and_session(
    monkeypatch, agent_components
):
    set_agent_env(monkeypatch)
    api = agent_components

    with TestClient(api.app) as client:
        supervisor = FakeSupervisor.instances[0]
        supervisor.chat_script = [make_result()]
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

    assert supervisor.probe_jobs == []
    assert len(supervisor.chat_jobs) == 1
    chat_job = supervisor.chat_jobs[0]
    assert [job.kind for job in supervisor.jobs] == ["chat"]
    assert chat_job.question == "Câu hỏi nhiều vế"
    assert chat_job.session_id == "conv_12345678"
    assert [message.model_dump() for message in chat_job.history] == [
        {"role": "user", "content": "Dữ kiện trước"},
        {"role": "assistant", "content": "Câu hỏi làm rõ"},
    ]
    assert chat_job.generation == 1
    assert SAFE_ID_RE.fullmatch(chat_job.request_id)
    assert "decompose" not in chat_job.model_dump()
    assert "top_k" not in chat_job.model_dump()

    assert supervisor.deadline_calls[0][0] == 120.0
    request_deadline = supervisor.deadline_calls[0][1]
    assert chat_job.deadline_at == request_deadline
    assert not any(seconds == 5.0 for seconds, _ in supervisor.deadline_calls)


def test_agent_chat_bypasses_pipeline_readiness_and_embedder(
    monkeypatch, agent_components
):
    set_agent_env(monkeypatch)
    api = agent_components

    def fail(*args, **kwargs):
        raise AssertionError("pipeline readiness must not be called for agent chat")

    monkeypatch.setattr(api, "_require_ready", fail)
    monkeypatch.setattr(api, "_database_readiness", fail)

    with TestClient(api.app) as client:
        supervisor = FakeSupervisor.instances[0]
        supervisor.chat_script = [make_result()]
        response = client.post("/chat", json={"query": "Câu hỏi"})

    assert response.status_code == 200
    assert response.json()["answer"] == "Trả lời có căn cứ."
    assert len(supervisor.chat_jobs) == 1


def test_agent_chat_ignores_old_tuning_fields_and_generates_ids(
    monkeypatch, agent_components
):
    set_agent_env(monkeypatch)
    api = agent_components

    with TestClient(api.app) as client:
        supervisor = FakeSupervisor.instances[0]
        supervisor.chat_script = [make_result(), make_result()]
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
    assert len(supervisor.chat_jobs) == 2
    first_session = supervisor.chat_jobs[0].session_id
    second_session = supervisor.chat_jobs[1].session_id
    assert len(first_session) == 32
    assert len(second_session) == 32
    assert first_session != second_session
    assert first_session.isalnum()
    assert supervisor.chat_jobs[0].request_id != supervisor.chat_jobs[1].request_id
    assert supervisor.probe_jobs == []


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

    with TestClient(api.app) as client:
        supervisor = FakeSupervisor.instances[0]
        response = client.post("/chat", json=payload)

    assert response.status_code == 422
    assert supervisor.probe_jobs == []
    assert supervisor.chat_jobs == []
    assert supervisor.jobs == []


ERROR_CASES = [
    pytest.param(("timeout",), 504, id="timeout"),
    pytest.param(("failure", "timeout"), 504, id="provider_timeout"),
    pytest.param(("failure", "rate_limited"), 429, id="rate_limited"),
    pytest.param(("failure", "protocol_error"), 502, id="protocol_error"),
    pytest.param(("failure", "invalid_tool_call"), 502, id="invalid_tool_call"),
    pytest.param(("failure", "invalid_tool_id"), 502, id="invalid_tool_id"),
    pytest.param(("failure", "truncated"), 502, id="truncated"),
    pytest.param(("failure", "missing_credentials"), 503, id="missing_credentials"),
    pytest.param(("failure", "invalid_model"), 503, id="invalid_model"),
    pytest.param(("failure", "unsupported_model"), 503, id="unsupported_model"),
    pytest.param(("failure", "unauthorized"), 503, id="unauthorized"),
    pytest.param(("failure", "forbidden"), 503, id="forbidden"),
    pytest.param(("failure", "network_error"), 503, id="network_error"),
    pytest.param(("failure", "unexpected_status"), 503, id="unexpected_status"),
    pytest.param(("failure", "graph_unavailable"), 503, id="graph_unavailable"),
    pytest.param(("failure", "internal_error"), 503, id="internal_error"),
]


@pytest.mark.parametrize(("outcome", "expected_status"), ERROR_CASES)
def test_agent_chat_maps_errors_to_fixed_safe_responses(
    monkeypatch, agent_components, outcome, expected_status
):
    set_agent_env(monkeypatch)
    api = agent_components

    with TestClient(api.app, raise_server_exceptions=False) as client:
        supervisor = FakeSupervisor.instances[0]
        supervisor.chat_script = [outcome]
        response = client.post("/chat", json={"query": "Câu hỏi"})
        state_after_reply = supervisor.state()

    assert response.status_code == expected_status
    detail = response.json()["detail"]
    assert isinstance(detail, str)
    assert "secret" not in detail
    assert "unit-opencode-key" not in detail
    assert "answer" not in response.json()
    assert len(supervisor.chat_jobs) == 1
    assert supervisor.probe_jobs == []
    if outcome[0] == "timeout":
        assert state_after_reply == "recovering"
    else:
        assert state_after_reply in {"ready", "recovering"}


def test_agent_chat_hides_raw_provider_error_secret(
    monkeypatch, agent_components, caplog
):
    set_agent_env(monkeypatch)
    api = agent_components

    with TestClient(api.app, raise_server_exceptions=False) as client:
        supervisor = FakeSupervisor.instances[0]
        supervisor.chat_script = [
            ("raise", RuntimeError("secret-provider-body unit-opencode-key"))
        ]
        response = client.post("/chat", json={"query": "Câu hỏi"})
        supervisor.set_state(
            "degraded",
            last_error_code="unauthorized",
            last_error_detail="secret-provider-key",
        )
        health = client.get("/health")
        ready = client.get("/ready")

    assert response.status_code == 503
    assert isinstance(response.json()["detail"], str)
    for text in (response.text, health.text, ready.text):
        assert "secret-provider-body" not in text
        assert "secret-provider-key" not in text
        assert "unit-opencode-key" not in text
    assert "secret-provider-body" not in caplog.text
    assert "secret-provider-key" not in caplog.text
    assert "unauthorized" in health.json()["startup_error"]
    assert ready.status_code == 503


def test_agent_chat_missing_supervisor_returns_503_without_pipeline_fallback(
    monkeypatch, agent_components
):
    from fastapi import HTTPException

    set_agent_env(monkeypatch)
    api = agent_components
    api._components.clear()
    api._components.update(
        {
            "runtime": "agent",
            "settings": object(),
            "provider": "opencode-go",
            "model_name": "glm-test-model",
        }
    )
    called: list[bool] = []

    def fail_if_called(*args, **kwargs):
        called.append(True)
        raise AssertionError("pipeline path must not run")

    monkeypatch.setattr(api, "_require_ready", fail_if_called)

    with pytest.raises(HTTPException) as exc_info:
        api.chat(api.ChatRequest(query="Câu hỏi"))

    assert exc_info.value.status_code == 503
    assert isinstance(exc_info.value.detail, str)
    assert "research agent" in exc_info.value.detail
    assert called == []


def test_agent_chat_rejects_oversized_history_bounds(monkeypatch, agent_components):
    set_agent_env(monkeypatch)
    api = agent_components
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
        supervisor = FakeSupervisor.instances[0]
        responses = [
            client.post("/chat", json=payload)
            for payload in (oversized_message, oversized_list, oversized_total)
        ]

    assert [response.status_code for response in responses] == [422, 422, 422]
    assert supervisor.probe_jobs == []
    assert supervisor.chat_jobs == []


def test_agent_chat_rejects_extra_history_metadata_before_run(
    monkeypatch, agent_components
):
    set_agent_env(monkeypatch)
    api = agent_components

    with TestClient(api.app) as client:
        supervisor = FakeSupervisor.instances[0]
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
    assert supervisor.probe_jobs == []
    assert supervisor.chat_jobs == []


def test_agent_chat_rejects_blank_query_before_run(monkeypatch, agent_components):
    set_agent_env(monkeypatch)
    api = agent_components

    with TestClient(api.app) as client:
        supervisor = FakeSupervisor.instances[0]
        response = client.post("/chat", json={"query": "  \n\t  "})

    assert response.status_code == 422
    assert supervisor.probe_jobs == []
    assert supervisor.chat_jobs == []


def test_agent_chat_busy_and_recovering_return_503_and_ready_retry_after(
    monkeypatch, agent_components
):
    set_agent_env(monkeypatch)
    api = agent_components

    with TestClient(api.app) as client:
        supervisor = FakeSupervisor.instances[0]
        for state in ("busy", "recovering"):
            supervisor.set_state(state)
            chat = client.post("/chat", json={"query": "Câu hỏi"})
            ready = client.get("/ready")
            health = client.get("/health")
            assert chat.status_code == 503
            assert isinstance(chat.json()["detail"], str)
            assert ready.status_code == 503
            assert ready.headers["retry-after"] == "2"
            assert health.status_code == 200
            assert health.json()["ready"] is False
        assert supervisor.probe_jobs == []
        assert supervisor.chat_jobs == []


@pytest.mark.parametrize(
    ("mutate_database", "expected_detail"),
    [
        pytest.param(
            {"documents": 0},
            "Neo4j is empty; run scripts/bootstrap_neo4j.py",
            id="empty_db",
        ),
        pytest.param(
            {"missing_indexes": ["Point_embedding_index"]},
            {
                "message": "Retrieval indexes are not ready",
                "missing_indexes": ["Point_embedding_index"],
                "offline_indexes": [],
            },
            id="missing_indexes",
        ),
        pytest.param(
            {"offline_indexes": ["Point_embedding_index"]},
            {
                "message": "Retrieval indexes are not ready",
                "missing_indexes": [],
                "offline_indexes": ["Point_embedding_index"],
            },
            id="offline_indexes",
        ),
        pytest.param(
            {"incomplete_embeddings": ["Point"]},
            {
                "message": "Retrieval embeddings are incomplete",
                "labels": ["Point"],
            },
            id="incomplete_embeddings",
        ),
    ],
)
def test_ready_probe_classifier_maps_database_errors(
    monkeypatch, agent_components, mutate_database, expected_detail
):
    set_agent_env(monkeypatch)
    api = agent_components

    with TestClient(api.app) as client:
        supervisor = FakeSupervisor.instances[0]
        supervisor.database.update(mutate_database)
        response = client.get("/ready")
        assert response.status_code == 503
        assert response.json()["detail"] == expected_detail
        assert len(supervisor.probe_jobs) == 1
        assert supervisor.state() == "ready"
        assert supervisor.generation == 1
        assert supervisor.close_calls == 0


def test_agent_chat_db_failure_maps_503_without_retry(monkeypatch, agent_components):
    set_agent_env(monkeypatch)
    api = agent_components

    with TestClient(api.app, raise_server_exceptions=False) as client:
        supervisor = FakeSupervisor.instances[0]
        supervisor.chat_script = [("failure", "graph_unavailable")]
        response = client.post("/chat", json={"query": "Câu hỏi"})
        state_after_reply = supervisor.state()

    assert response.status_code == 503
    assert isinstance(response.json()["detail"], str)
    assert "secret" not in response.json()["detail"]
    assert len(supervisor.chat_jobs) == 1
    assert supervisor.probe_jobs == []
    assert state_after_reply == "ready"
    assert supervisor.generation == 1


def test_agent_chat_discards_late_chat_result_after_deadline(
    monkeypatch, agent_components
):
    set_agent_env(monkeypatch)
    api = agent_components

    with TestClient(api.app, raise_server_exceptions=False) as client:
        supervisor = FakeSupervisor.instances[0]
        supervisor.chat_script = [
            ("late_result", make_result().model_dump(mode="json"))
        ]
        response = client.post("/chat", json={"query": "Câu hỏi"})

    assert response.status_code == 504
    assert response.json()["detail"] == "The research agent timed out."
    assert "answer" not in response.json()
    assert len(supervisor.chat_jobs) == 1
    request_deadline = next(
        value for seconds, value in supervisor.deadline_calls if seconds == 120.0
    )
    assert supervisor.chat_jobs[0].deadline_at == request_deadline


@pytest.mark.parametrize(
    "behaviour", ["stale_generation", "wrong_request", "wrong_kind"]
)
def test_agent_chat_discards_mismatched_generation_request_or_kind_as_504(
    monkeypatch, agent_components, behaviour
):
    set_agent_env(monkeypatch)
    api = agent_components

    with TestClient(api.app, raise_server_exceptions=False) as client:
        supervisor = FakeSupervisor.instances[0]
        supervisor.chat_script = [(behaviour, make_result().model_dump(mode="json"))]
        response = client.post("/chat", json={"query": "Câu hỏi"})

    assert response.status_code == 504
    assert response.json()["detail"] == "The research agent timed out."
    assert "answer" not in response.json()
    assert len(supervisor.chat_jobs) == 1


def test_health_reads_parent_state_only_and_never_ready_when_worker_dead(
    monkeypatch, agent_components
):
    set_agent_env(monkeypatch)
    api = agent_components

    with TestClient(api.app) as client:
        supervisor = FakeSupervisor.instances[0]
        supervisor.probe_behaviour = (
            "raise",
            AssertionError("health must not execute worker jobs"),
        )
        jobs_before = len(supervisor.jobs)
        deadlines_before = len(supervisor.deadline_calls)

        healthy = client.get("/health")
        assert healthy.status_code == 200
        assert healthy.json()["ready"] is True
        assert healthy.json()["status"] == "ok"
        assert len(supervisor.jobs) == jobs_before
        assert len(supervisor.deadline_calls) == deadlines_before

        supervisor.set_state("recovering")
        recovering = client.get("/health")
        assert recovering.status_code == 200
        assert recovering.json()["ready"] is False
        assert recovering.json()["status"] == "degraded"
        assert len(supervisor.jobs) == jobs_before

        supervisor.set_state(
            "degraded", last_error_code="worker_crashed", last_error_detail=None
        )
        dead = client.get("/health")
        assert dead.status_code == 200
        assert dead.json()["ready"] is False
        assert dead.json()["status"] == "degraded"
        assert "worker_crashed" in dead.json()["startup_error"]
        assert len(supervisor.jobs) == jobs_before

        supervisor.set_state("closed")
        closed = client.get("/health")
        assert closed.status_code == 200
        assert closed.json()["ready"] is False
        closed_ready = client.get("/ready")
        assert closed_ready.status_code == 503
        assert len(supervisor.jobs) == jobs_before


def test_ready_probe_uses_five_second_deadline_and_shared_classifier(
    monkeypatch, agent_components
):
    set_agent_env(monkeypatch)
    api = agent_components

    with TestClient(api.app) as client:
        supervisor = FakeSupervisor.instances[0]
        response = client.get("/ready")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    assert body["mode"] == "real"
    assert body["runtime"] == "agent"
    assert body["documents"] == 2
    assert len(supervisor.probe_jobs) == 1
    probe_job = supervisor.probe_jobs[0]
    assert probe_job.kind == "probe"
    assert probe_job.session_id == "probe"
    assert probe_job.question is None
    assert probe_job.history == []
    assert probe_job.generation == 1
    assert supervisor.deadline_calls[0][0] == 5.0
    assert probe_job.deadline_at == supervisor.deadline_calls[0][1]
    assert supervisor.chat_jobs == []


def test_ready_probe_timeout_triggers_recovery_retry_after_and_recovers(
    monkeypatch, agent_components
):
    set_agent_env(monkeypatch)
    api = agent_components

    with TestClient(api.app) as client:
        supervisor = FakeSupervisor.instances[0]
        supervisor.probe_behaviour = ("timeout",)
        first = client.get("/ready")
        assert first.status_code == 503
        assert first.headers["retry-after"] == "2"
        assert supervisor.state() == "recovering"
        assert len(supervisor.probe_jobs) == 1

        second = client.get("/ready")
        assert second.status_code == 503
        assert second.headers["retry-after"] == "2"
        assert len(supervisor.probe_jobs) == 1

        supervisor.mark_ready(generation=2)
        supervisor.probe_behaviour = None
        third = client.get("/ready")

    assert third.status_code == 200
    assert third.json()["status"] == "ready"
    assert len(supervisor.probe_jobs) == 2
    assert supervisor.probe_jobs[-1].generation == 2


def test_ready_busy_probe_race_still_returns_retry_after(monkeypatch, agent_components):
    set_agent_env(monkeypatch)
    api = agent_components

    with TestClient(api.app, raise_server_exceptions=False) as client:
        supervisor = FakeSupervisor.instances[0]

        def busy_probe(job: WorkerJob) -> WorkerReply:
            return WorkerReply(
                generation=job.generation,
                request_id=job.request_id,
                kind=job.kind,
                status="failure",
                code="busy",
            )

        supervisor.probe_behaviour = busy_probe
        response = client.get("/ready")
        state_after = supervisor.state()

    assert response.status_code == 503
    assert response.headers["retry-after"] == "2"
    assert state_after == "ready"
    assert len(supervisor.probe_jobs) == 1


def test_ready_probe_discards_late_probe_result(monkeypatch, agent_components):
    set_agent_env(monkeypatch)
    api = agent_components

    with TestClient(api.app, raise_server_exceptions=False) as client:
        supervisor = FakeSupervisor.instances[0]
        supervisor.probe_behaviour = (
            "late_result",
            copy.deepcopy(READY_DATABASE),
        )
        response = client.get("/ready")

    assert response.status_code == 503
    assert "status" not in response.json() or response.json()["status"] != "ready"
    assert len(supervisor.probe_jobs) == 1


def test_ready_probe_normal_db_error_does_not_replace_healthy_worker(
    monkeypatch, agent_components
):
    set_agent_env(monkeypatch)
    api = agent_components

    with TestClient(api.app) as client:
        supervisor = FakeSupervisor.instances[0]
        supervisor.database.update({"documents": 0})
        empty = client.get("/ready")
        assert empty.status_code == 503
        assert (
            empty.json()["detail"] == "Neo4j is empty; run scripts/bootstrap_neo4j.py"
        )
        assert supervisor.state() == "ready"
        assert supervisor.generation == 1
        assert supervisor.close_calls == 0
        assert len(supervisor.probe_jobs) == 1

        supervisor.database = copy.deepcopy(READY_DATABASE)
        supervisor.probe_behaviour = ("failure", "graph_unavailable")
        offline = client.get("/ready")
        assert offline.status_code == 503
        assert (
            offline.json()["detail"]
            == "Neo4j is unavailable; start or configure the database"
        )
        assert supervisor.state() == "ready"
        assert supervisor.generation == 1
        assert supervisor.close_calls == 0
        assert len(supervisor.probe_jobs) == 2

        supervisor.probe_behaviour = None
        recovered = client.get("/ready")
        assert recovered.status_code == 200
        assert len(supervisor.probe_jobs) == 3
        assert supervisor.state() == "ready"
        assert supervisor.generation == 1


def test_chat_after_hung_worker_uses_same_conversation(monkeypatch, agent_components):
    set_agent_env(monkeypatch)
    api = agent_components

    with TestClient(api.app, raise_server_exceptions=False) as client:
        supervisor = FakeSupervisor.instances[0]
        supervisor.chat_script = [
            make_result(evidence_hex="11111111", answer="Trả lời đầu."),
            ("timeout",),
            make_result(evidence_hex="22222222", answer="Trả lời sau phục hồi."),
        ]
        conversation_id = "conv_12345678"
        warm = client.post(
            "/chat",
            json={"query": "Câu mở đầu", "conversation_id": conversation_id},
        )
        assert warm.status_code == 200
        warm_source_ids = [source["evidence_id"] for source in warm.json()["sources"]]
        assert warm_source_ids

        failed = client.post(
            "/chat",
            json={"query": "Câu A", "conversation_id": conversation_id},
        )
        assert failed.status_code == 504
        assert failed.json()["detail"] == "The research agent timed out."

        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["runtime"] == "agent"
        assert health.json()["ready"] is False

        ready_recovering = client.get("/ready")
        assert ready_recovering.status_code == 503
        assert ready_recovering.headers["retry-after"] == "2"
        probes_while_recovering = len(supervisor.probe_jobs)

        supervisor.mark_ready(generation=2)
        ready_after = client.get("/ready")
        assert ready_after.status_code == 200
        assert ready_after.json()["runtime"] == "agent"
        assert len(supervisor.probe_jobs) == probes_while_recovering + 1
        assert supervisor.probe_jobs[-1].generation == 2

        second = client.post(
            "/chat",
            json={
                "query": "Câu B",
                "conversation_id": conversation_id,
                "chat_history": [
                    {"role": "user", "content": "Câu mở đầu"},
                    {"role": "assistant", "content": "Trả lời đầu."},
                ],
            },
        )
        assert second.status_code == 200
        second_source_ids = [
            source["evidence_id"] for source in second.json()["sources"]
        ]
        assert second_source_ids
        assert set(second_source_ids).isdisjoint(warm_source_ids)

        assert [job.question for job in supervisor.chat_jobs] == [
            "Câu mở đầu",
            "Câu A",
            "Câu B",
        ]
        assert all(job.session_id == conversation_id for job in supervisor.chat_jobs)
        assert supervisor.chat_jobs[1].generation == 1
        assert supervisor.chat_jobs[2].generation == 2
        assert sum(job.question == "Câu A" for job in supervisor.chat_jobs) == 1


def test_recovery_does_not_replay_failed_chat(monkeypatch, agent_components):
    set_agent_env(monkeypatch)
    api = agent_components

    with TestClient(api.app, raise_server_exceptions=False) as client:
        supervisor = FakeSupervisor.instances[0]
        supervisor.chat_script = [
            ("timeout",),
            make_result(evidence_hex="22222222", answer="Trả lời B."),
        ]
        conversation_id = "conv_hung_12345"
        failed = client.post(
            "/chat",
            json={"query": "Câu A hỏng", "conversation_id": conversation_id},
        )
        assert failed.status_code == 504
        assert len(supervisor.posts) == 1

        for _ in range(2):
            while_recovering = client.get("/ready")
            assert while_recovering.status_code == 503
        supervisor.mark_ready(generation=2)
        ready_after = client.get("/ready")
        assert ready_after.status_code == 200
        assert len(supervisor.posts) == 1

        history = [
            {"role": "user", "content": "Câu trước"},
            {"role": "assistant", "content": "Trả lời trước"},
        ]
        second = client.post(
            "/chat",
            json={
                "query": "Câu B",
                "conversation_id": conversation_id,
                "chat_history": history,
            },
        )
        assert second.status_code == 200
        assert len(supervisor.posts) == 2
        second_job = supervisor.posts[1]
        assert second_job.session_id == conversation_id
        payload = [message.model_dump() for message in second_job.history]
        assert payload == history
        assert all("Câu A hỏng" not in item["content"] for item in payload)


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

    class SimpleEmbedder:
        def get_database_status(self):
            return dict(READY_DATABASE)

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
            "embedder": SimpleEmbedder(),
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

    class SimpleEmbedder:
        def get_database_status(self):
            return dict(READY_DATABASE)

    api._components.clear()
    api._components.update(
        {
            "runtime": "pipeline",
            "demo_mode": False,
            "settings": object(),
            "embedder": SimpleEmbedder(),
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
