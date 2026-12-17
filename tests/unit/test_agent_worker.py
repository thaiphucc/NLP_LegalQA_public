from __future__ import annotations

import json
import multiprocessing as mp
import threading
from multiprocessing.connection import Connection
from typing import Any

import pytest
from pydantic import ValidationError

from legal_scraper.research_agent.contracts import AgentResult, Usage
from legal_scraper.research_agent.opencode_go import ProviderError
from legal_scraper.research_agent.snapshot_identity import (
    SnapshotIdentityError,
    build_snapshot_identity,
    canonical_json_sha256,
    query_live_snapshot_identity,
    text_sha256,
)
from legal_scraper.research_agent.worker import (
    MAX_FRAME_BYTES,
    EvalRunOutcome,
    FailurePacket,
    FrameTooLargeError,
    ProgressPacket,
    ProtocolError,
    ReadyPacket,
    ResultPacket,
    ShutdownCommand,
    WorkerComponents,
    WorkerInitFailure,
    WorkerJob,
    WorkerJobError,
    WorkerReply,
    WorkerRuntime,
    WorkerSession,
    database_readiness_problem,
    decode_command,
    decode_worker_packet,
    encode_packet,
    initialize_components,
    worker_main,
)


def make_history(*pairs: tuple[str, str]) -> list[dict[str, str]]:
    return [{"role": role, "content": content} for role, content in pairs]


def make_job(**overrides: Any) -> WorkerJob:
    values: dict[str, Any] = {
        "generation": 1,
        "request_id": "req_abcdef0123456789",
        "kind": "chat",
        "question": "Câu hỏi pháp luật.",
        "history": make_history(
            ("user", "Câu trước."), ("assistant", "Trả lời trước.")
        ),
        "session_id": "session_abc123",
        "deadline_at": 1000.5,
    }
    values.update(overrides)
    return WorkerJob(**values)


def make_agent_result(question: str = "Câu hỏi pháp luật.") -> AgentResult:
    return AgentResult(
        status="answered",
        answer=f"Câu trả lời cho: {question}",
        claims=[],
        evidence=[],
        trace=[],
        stop_reason="verified",
        usage=Usage(
            model_calls=1,
            tool_calls=0,
            input_tokens=3,
            output_tokens=2,
            elapsed_ms=5,
        ),
    )


class FakeEmbedder:
    def __init__(self) -> None:
        self.close_calls = 0
        self.status_calls = 0
        self.database = {
            "documents": 2,
            "retrieval_nodes": 4,
            "missing_indexes": [],
            "offline_indexes": [],
            "incomplete_embeddings": [],
        }

    def get_database_status(self) -> dict[str, Any]:
        self.status_calls += 1
        return dict(self.database)

    def close(self) -> None:
        self.close_calls += 1


class FakeProvider:
    def __init__(self, config: Any = None) -> None:
        self.config = config
        self.close_calls = 0

    def close(self) -> None:
        self.close_calls += 1


class FakeReranker:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.close_calls = 0


class FakeMetrics:
    def __init__(
        self,
        generation: int,
        request_id: str,
        on_event: Any,
    ) -> None:
        self.generation = generation
        self.request_id = request_id
        self.on_event = on_event
        self.snapshot_value: dict[str, Any] = {
            "schema_version": 1,
            "last_observed_phase": "finish",
            "events": [],
        }

    def emit(self, event: dict[str, Any]) -> None:
        self.on_event(event)

    def snapshot(self) -> dict[str, Any]:
        return dict(self.snapshot_value)


class FakeRunner:
    def __init__(self, responses: list[Any] | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self.responses = list(responses or [])

    def __call__(
        self,
        question: str,
        history: Any,
        model: Any,
        tools: Any,
        limits: Any,
        *,
        session_id: str | None = None,
        metrics: Any = None,
        deadline_at: float | None = None,
        allow_follow: bool = True,
    ) -> AgentResult:
        self.calls.append(
            {
                "question": question,
                "history": history,
                "model": model,
                "tools": tools,
                "limits": limits,
                "session_id": session_id,
                "metrics": metrics,
                "deadline_at": deadline_at,
                "allow_follow": allow_follow,
            }
        )
        if self.responses:
            response = self.responses.pop(0)
            if isinstance(response, BaseException):
                raise response
            if callable(response):
                return response(question, metrics)
            return response
        return make_agent_result(question)


def make_runtime(
    *,
    generation: int = 1,
    runner: Any = None,
    metrics_factory: Any = None,
    toolbox_factory: Any = None,
    probe_fn: Any = None,
    provider: Any = None,
    embedder: Any = None,
    reranker: Any = None,
    clock: Any = None,
    eval_runner: Any = None,
    snapshot_identity_fn: Any = None,
) -> tuple[WorkerRuntime, dict[str, Any]]:
    components = WorkerComponents(
        embedder=embedder or FakeEmbedder(),
        reranker=reranker or FakeReranker(),
        provider=provider or FakeProvider(),
    )
    state: dict[str, Any] = {"components": components}
    if toolbox_factory is None:
        toolboxes: list[dict[str, Any]] = []
        state["toolboxes"] = toolboxes

        def toolbox_factory(embedder_arg, reranker_arg, *, run_id, metrics):
            entry = {
                "embedder": embedder_arg,
                "reranker": reranker_arg,
                "run_id": run_id,
                "metrics": metrics,
            }
            toolboxes.append(entry)
            return entry

    if metrics_factory is None:
        metrics_instances: list[FakeMetrics] = []
        state["metrics_instances"] = metrics_instances

        def metrics_factory(generation_arg, request_id_arg, on_event):
            instance = FakeMetrics(generation_arg, request_id_arg, on_event)
            metrics_instances.append(instance)
            return instance

    runtime = WorkerRuntime(
        components,
        generation=generation,
        run_agent_fn=runner or FakeRunner(),
        toolbox_factory=toolbox_factory,
        metrics_factory=metrics_factory,
        probe_fn=probe_fn,
        eval_runner=eval_runner,
        snapshot_identity_fn=snapshot_identity_fn,
        clock=clock if clock is not None else (lambda: 0.0),
    )
    return runtime, state


def _recv_packet(conn: Connection, timeout: float = 3.0) -> Any:
    assert conn.poll(timeout), "timed out waiting for worker packet"
    return decode_worker_packet(conn.recv_bytes())


def _run_session(
    conn: Connection, session: WorkerSession
) -> tuple[threading.Thread, list[BaseException]]:
    errors: list[BaseException] = []

    def target() -> None:
        try:
            session.serve()
        except BaseException as exc:  # noqa: BLE001 - test captures thread failure
            errors.append(exc)

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    return thread, errors


def test_worker_job_forbids_unknown_and_forbidden_fields():
    base = make_job()
    forbidden_values = {
        "gold_uids": ["168/2024/NĐ-CP::article::6"],
        "answers": ["Đáp án"],
        "case_id": "penalty_01",
        "url": "https://example.test/arbitrary",
        "api_key": "secret-key",
        "client": object(),
        "allowed_follow": True,
    }
    for field, value in forbidden_values.items():
        with pytest.raises(ValidationError):
            WorkerJob(**{**base.model_dump(), field: value})


def test_worker_job_requires_conditional_question_and_variant():
    with pytest.raises(ValidationError):
        make_job(kind="chat", question=None)
    with pytest.raises(ValidationError):
        make_job(kind="chat", question="   ")
    with pytest.raises(ValidationError):
        make_job(kind="chat", variant="agent")
    with pytest.raises(ValidationError):
        make_job(kind="eval", variant=None)
    with pytest.raises(ValidationError):
        make_job(kind="eval", variant="agent", question=None)
    with pytest.raises(ValidationError):
        make_job(kind="probe", question="Không được có câu hỏi.")
    with pytest.raises(ValidationError):
        make_job(kind="probe", variant="agent")
    with pytest.raises(ValidationError):
        make_job(kind="probe", history=[{"role": "user", "content": "x"}])
    with pytest.raises(ValidationError):
        make_job(kind="chat", review=True)
    with pytest.raises(ValidationError):
        make_job(
            kind="probe",
            question=None,
            history=[],
            session_id="probe",
            review=True,
        )
    with pytest.raises(ValidationError):
        make_job(kind="eval", variant="agent", review="yes")
    probe = make_job(kind="probe", question=None, history=[], session_id="probe")
    assert probe.kind == "probe"
    assert probe.review is False
    eval_job = make_job(kind="eval", variant="agent_no_amendments")
    assert eval_job.variant == "agent_no_amendments"
    assert eval_job.review is False
    assert make_job(kind="eval", variant="agent", review=True).review is True
    assert (
        make_job(
            kind="probe", question=None, history=[], session_id="probe"
        ).snapshot_probe
        is False
    )
    snapshot_probe = make_job(
        kind="probe",
        question=None,
        history=[],
        session_id="probe",
        snapshot_probe=True,
    )
    assert snapshot_probe.snapshot_probe is True
    with pytest.raises(ValidationError):
        make_job(snapshot_probe=True)
    with pytest.raises(ValidationError):
        make_job(kind="eval", variant="agent", snapshot_probe=True)
    with pytest.raises(ValidationError):
        make_job(
            kind="probe",
            question=None,
            history=[],
            session_id="probe",
            snapshot_probe="yes",
        )


def test_worker_job_validates_history_deadline_and_identity():
    with pytest.raises(ValidationError):
        make_job(history=[{"role": "system", "content": "x"}])
    with pytest.raises(ValidationError):
        make_job(history=[{"role": "user", "content": "x", "extra": "no"}])
    with pytest.raises(ValidationError):
        make_job(history=[{"role": "user", "content": "x" * 50000}])
    with pytest.raises(ValidationError):
        make_job(history=[{"role": "user", "content": "x"}] * 101)
    with pytest.raises(ValidationError):
        make_job(history=[{"role": "user", "content": "x" * 1000}] * 50)
    for bad_deadline in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            make_job(deadline_at=bad_deadline)
    with pytest.raises(ValidationError):
        make_job(session_id="")
    with pytest.raises(ValidationError):
        make_job(session_id="bad\nsession")
    with pytest.raises(ValidationError):
        make_job(generation=0)
    with pytest.raises(ValidationError):
        make_job(generation=True)
    with pytest.raises(ValidationError):
        make_job(request_id="bad id with spaces")


def test_frame_codec_roundtrip_and_limits():
    job = make_job()
    encoded = encode_packet(job)
    decoded = decode_command(encoded)
    assert isinstance(decoded, WorkerJob)
    assert decoded == job

    ready = encode_packet(ReadyPacket(type="ready", generation=3))
    packet = decode_worker_packet(ready)
    assert isinstance(packet, ReadyPacket)
    assert packet.generation == 3

    huge = ResultPacket(
        type="result",
        generation=1,
        request_id=job.request_id,
        result={"payload": "x" * (MAX_FRAME_BYTES + 1)},
    )
    with pytest.raises(FrameTooLargeError):
        encode_packet(huge)
    with pytest.raises(FrameTooLargeError):
        decode_worker_packet(b"x" * (MAX_FRAME_BYTES + 1))
    with pytest.raises(ProtocolError):
        decode_worker_packet(b"{not-json")
    with pytest.raises(ProtocolError):
        decode_worker_packet(
            json.dumps(
                {
                    "type": "result",
                    "generation": 1,
                    "request_id": job.request_id,
                    "result": {"ok": True},
                    "extra": "forbidden",
                }
            ).encode()
        )
    with pytest.raises(ProtocolError):
        decode_command(json.dumps({"type": "unknown"}).encode())
    with pytest.raises(ProtocolError):
        decode_command(
            json.dumps({"type": "job", **job.model_dump(), "gold_uids": ["x"]}).encode()
        )
    with pytest.raises(ProtocolError):
        encode_packet(
            ResultPacket(
                type="result",
                generation=1,
                request_id=job.request_id,
                result={"bad": float("nan")},
            )
        )
    nested: Any = 0
    for _ in range(2000):
        nested = [nested]
    deep_frame = (
        b'{"type":"result","generation":1,"request_id":"'
        + job.request_id.encode()
        + b'","result":{"nested":'
        + b"[" * 2000
        + b"0"
        + b"]" * 2000
        + b"}}}"
    )
    assert len(deep_frame) < MAX_FRAME_BYTES
    with pytest.raises(ProtocolError):
        decode_worker_packet(deep_frame)
    with pytest.raises(ProtocolError):
        encode_packet(
            ResultPacket(
                type="result",
                generation=1,
                request_id=job.request_id,
                result={"nested": nested},
            )
        )


def test_worker_reply_schema_enforces_terminal_shape():
    reply = WorkerReply(
        generation=1,
        request_id="req_abcdef0123456789",
        kind="chat",
        status="result",
        result={"status": "abstained"},
    )
    assert reply.status == "result"
    with pytest.raises(ValidationError):
        WorkerReply(
            generation=1,
            request_id="req_abcdef0123456789",
            kind="chat",
            status="result",
            result=None,
        )
    with pytest.raises(ValidationError):
        WorkerReply(
            generation=1,
            request_id="req_abcdef0123456789",
            kind="chat",
            status="failure",
            result={"x": 1},
            code="worker_crashed",
        )
    with pytest.raises(ValidationError):
        WorkerReply(
            generation=1,
            request_id="req_abcdef0123456789",
            kind="chat",
            status="failure",
            code=None,
        )
    with pytest.raises(ValidationError):
        WorkerReply(
            generation=1,
            request_id="req_abcdef0123456789",
            kind="chat",
            status="result",
            result={"x": 1},
            code="ok",
        )


def test_worker_runtime_chat_uses_fresh_metrics_toolbox_and_run_agent_arguments():
    runner = FakeRunner()
    provider = FakeProvider()
    embedder = FakeEmbedder()
    reranker = FakeReranker()
    runtime, state = make_runtime(
        generation=7,
        runner=runner,
        provider=provider,
        embedder=embedder,
        reranker=reranker,
    )
    job_one = make_job(
        generation=7,
        request_id="req_one",
        question="Câu một.",
        deadline_at=2000.0,
    )
    job_two = make_job(
        generation=7,
        request_id="req_two",
        question="Câu hai.",
        deadline_at=3000.0,
    )

    first = runtime.execute(job_one, emit_progress=lambda _event: None)
    second = runtime.execute(job_two, emit_progress=lambda _event: None)

    assert first["answer"] == "Câu trả lời cho: Câu một."
    assert second["answer"] == "Câu trả lời cho: Câu hai."
    assert len(runner.calls) == 2
    assert runner.calls[0]["question"] == "Câu một."
    assert runner.calls[0]["history"] == make_history(
        ("user", "Câu trước."), ("assistant", "Trả lời trước.")
    )
    assert runner.calls[0]["session_id"] == "session_abc123"
    assert runner.calls[0]["deadline_at"] == 2000.0
    assert runner.calls[0]["allow_follow"] is True
    assert runner.calls[1]["question"] == "Câu hai."
    assert runner.calls[0]["model"] is provider
    toolboxes = state["toolboxes"]
    metrics = state["metrics_instances"]
    assert len(toolboxes) == 2
    assert len(metrics) == 2
    assert len({entry["run_id"] for entry in toolboxes}) == 2
    assert all(len(entry["run_id"]) == 8 for entry in toolboxes)
    assert toolboxes[0]["metrics"] is metrics[0]
    assert toolboxes[1]["metrics"] is metrics[1]
    assert metrics[0] is not metrics[1]
    assert metrics[0].generation == 7
    assert metrics[0].request_id == "req_one"
    assert metrics[1].request_id == "req_two"
    assert toolboxes[0]["embedder"] is embedder
    assert toolboxes[0]["reranker"] is reranker
    assert runner.calls[0]["tools"] is toolboxes[0]
    assert runner.calls[1]["tools"] is not runner.calls[0]["tools"]


def test_worker_runtime_eval_returns_metrics_and_respects_allow_follow():
    evidence_uid = "168/2024/NĐ-CP::article::6"
    result = AgentResult(
        status="answered",
        answer="Câu trả lời riêng.",
        claims=[],
        evidence=[
            {
                "evidence_id": "ev_0123abcd_1",
                "uid": evidence_uid,
                "label": "Article",
                "uid_formatted": "Điều 6",
                "quote": "Trích đoạn.",
            }
        ],
        trace=[],
        stop_reason="verified",
        usage=Usage(
            model_calls=2,
            tool_calls=1,
            input_tokens=10,
            output_tokens=4,
            elapsed_ms=12,
        ),
    )
    runner = FakeRunner([result])
    metrics_instances: list[FakeMetrics] = []

    def metrics_factory(generation, request_id, on_event):
        instance = FakeMetrics(generation, request_id, on_event)
        instance.snapshot_value["uids"] = {
            "read": [evidence_uid],
            "visible": [evidence_uid, "168/2024/NĐ-CP::article::7"],
        }
        metrics_instances.append(instance)
        return instance

    runtime, state = make_runtime(
        generation=4,
        runner=runner,
        metrics_factory=metrics_factory,
    )
    job = make_job(
        generation=4,
        request_id="req_eval",
        kind="eval",
        question="Câu đánh giá.",
        variant="agent_no_amendments",
    )

    reply_payload = runtime.execute(job, emit_progress=lambda _event: None)

    assert runner.calls[0]["allow_follow"] is False
    assert reply_payload["status"] == "answered"
    assert reply_payload["stop_reason"] == "verified"
    assert reply_payload["usage"]["model_calls"] == 2
    assert reply_payload["metrics"] == metrics_instances[0].snapshot_value
    assert reply_payload["observed_uids"] == [
        "168/2024/NĐ-CP::article::6",
        "168/2024/NĐ-CP::article::7",
    ]
    assert "answer" not in reply_payload
    assert "claims" not in reply_payload
    assert "review_result" not in reply_payload

    runner_agent = FakeRunner()
    runtime_agent, _ = make_runtime(generation=4, runner=runner_agent)
    runtime_agent.execute(
        make_job(
            generation=4,
            request_id="req_eval2",
            kind="eval",
            question="Câu đánh giá.",
            variant="agent",
        ),
        emit_progress=lambda _event: None,
    )
    assert runner_agent.calls[0]["allow_follow"] is True


def test_worker_runtime_eval_rejects_unsupported_variant_without_running():
    runner = FakeRunner()
    runtime, state = make_runtime(runner=runner)
    job = make_job(kind="eval", variant="mystery_arm")

    with pytest.raises(WorkerJobError) as exc_info:
        runtime.execute(job, emit_progress=lambda _event: None)

    assert exc_info.value.code == "unsupported_variant"
    assert exc_info.value.fatal is False
    assert runner.calls == []
    assert state["metrics_instances"] == []


def test_worker_runtime_eval_observed_uids_come_from_observation_metrics():
    read_uid = "168/2024/NĐ-CP::article::6"
    visible_uid = "168/2024/NĐ-CP::article::7"
    result = AgentResult(
        status="abstained",
        answer="Chưa đủ căn cứ.",
        claims=[],
        evidence=[],
        trace=[],
        stop_reason="abstained",
        usage=Usage(
            model_calls=1,
            tool_calls=0,
            input_tokens=3,
            output_tokens=2,
            elapsed_ms=4,
        ),
    )
    metrics_instances: list[FakeMetrics] = []

    def metrics_factory(generation, request_id, on_event):
        instance = FakeMetrics(generation, request_id, on_event)
        instance.snapshot_value["uids"] = {
            "read": [visible_uid, read_uid],
            "visible": [visible_uid],
        }
        metrics_instances.append(instance)
        return instance

    runtime, _ = make_runtime(
        runner=FakeRunner([result]),
        metrics_factory=metrics_factory,
    )
    payload = runtime.execute(
        make_job(kind="eval", variant="agent"),
        emit_progress=lambda _event: None,
    )

    assert payload["status"] == "abstained"
    assert payload["observed_uids"] == sorted([read_uid, visible_uid])
    assert payload["metrics"]["uids"] == {
        "read": [visible_uid, read_uid],
        "visible": [visible_uid],
    }
    assert "review_result" not in payload


def test_worker_runtime_eval_dispatches_all_four_variants():
    result = make_agent_result("eval")
    runner = FakeRunner([result, result])
    eval_calls: list[dict[str, Any]] = []

    def fake_eval_runner(variant: str, **kwargs: Any) -> AgentResult:
        eval_calls.append({"variant": variant, **kwargs})
        return result

    runtime, state = make_runtime(runner=runner, eval_runner=fake_eval_runner)
    variants = ("agent", "agent_no_amendments", "legacy_pipeline", "one_shot")
    for variant in variants:
        job = make_job(
            kind="eval",
            question=f"q-{variant}",
            request_id=f"req_{variant}",
            variant=variant,
        )
        payload = runtime.execute(job, emit_progress=lambda _event: None)
        assert payload["status"] == "answered"

    assert [call["question"] for call in runner.calls] == [
        "q-agent",
        "q-agent_no_amendments",
    ]
    assert runner.calls[0]["allow_follow"] is True
    assert runner.calls[1]["allow_follow"] is False
    assert [call["variant"] for call in eval_calls] == ["legacy_pipeline", "one_shot"]
    for call in eval_calls:
        assert call["session_id"] == "session_abc123"
        assert call["history"] == make_history(
            ("user", "Câu trước."), ("assistant", "Trả lời trước.")
        )
        assert call["embedder"] is state["components"].embedder
        assert call["reranker"] is state["components"].reranker
        assert call["provider"] is state["components"].provider
        assert call["deadline_at"] == 1000.5
        assert call["limits"] is not None
        assert call["toolbox"]["metrics"] is call["metrics"]
        assert isinstance(call["metrics"], FakeMetrics)
    assert len(state["metrics_instances"]) == 4
    assert len(state["toolboxes"]) == 4
    assert len({id(item) for item in state["metrics_instances"]}) == 4
    assert len({item["run_id"] for item in state["toolboxes"]}) == 4


@pytest.mark.parametrize(
    "variant",
    ["agent", "agent_no_amendments", "legacy_pipeline", "one_shot"],
)
def test_worker_runtime_eval_deadline_applies_to_every_variant(variant):
    runner = FakeRunner()
    eval_calls: list[Any] = []
    runtime, _ = make_runtime(
        runner=runner,
        eval_runner=lambda *args, **kwargs: eval_calls.append((args, kwargs)),
        clock=lambda: 10.0,
    )
    job = make_job(kind="eval", variant=variant, deadline_at=5.0)

    with pytest.raises(WorkerJobError) as exc_info:
        runtime.execute(job, emit_progress=lambda _event: None)

    assert exc_info.value.code == "timeout"
    assert exc_info.value.fatal is True
    assert runner.calls == []
    assert eval_calls == []


def test_worker_runtime_eval_review_result_only_when_requested():
    result = make_agent_result("review")
    runtime, _ = make_runtime(runner=FakeRunner([result, result]))
    reviewed = runtime.execute(
        make_job(kind="eval", variant="agent", review=True, request_id="req_review1"),
        emit_progress=lambda _event: None,
    )
    normal = runtime.execute(
        make_job(kind="eval", variant="agent", review=False, request_id="req_review2"),
        emit_progress=lambda _event: None,
    )

    assert reviewed["review_result"] == result.model_dump(mode="json")
    assert "review_result" not in normal

    hook_result = make_agent_result("hook")
    hook_runtime, _ = make_runtime(
        eval_runner=lambda variant, **kwargs: EvalRunOutcome(
            result={"status": "answered", "legacy_field": True},
            agent_result=hook_result,
        )
    )
    hook_payload = hook_runtime.execute(
        make_job(
            kind="eval",
            variant="legacy_pipeline",
            review=True,
            request_id="req_review3",
        ),
        emit_progress=lambda _event: None,
    )
    assert hook_payload["legacy_field"] is True
    assert hook_payload["review_result"] == hook_result.model_dump(mode="json")
    assert hook_payload["observed_uids"] == []
    hook_payload_without_review = hook_runtime.execute(
        make_job(
            kind="eval",
            variant="legacy_pipeline",
            review=False,
            request_id="req_review4",
        ),
        emit_progress=lambda _event: None,
    )
    assert "review_result" not in hook_payload_without_review


def test_worker_runtime_external_eval_unsupported_only_when_module_missing(
    monkeypatch,
):
    import sys

    monkeypatch.setitem(sys.modules, "legal_scraper.research_agent.eval_runtime", None)
    runner = FakeRunner()
    runtime, _ = make_runtime(runner=runner)
    with pytest.raises(WorkerJobError) as exc_info:
        runtime.execute(
            make_job(kind="eval", variant="one_shot"),
            emit_progress=lambda _event: None,
        )
    assert exc_info.value.code == "unsupported_variant"
    assert exc_info.value.fatal is False
    assert runner.calls == []


def test_database_readiness_problem_matches_api_classifier():
    ready = {
        "documents": 2,
        "retrieval_nodes": 4,
        "missing_indexes": [],
        "offline_indexes": [],
        "incomplete_embeddings": [],
    }
    assert database_readiness_problem(ready) is None
    assert (
        database_readiness_problem({**ready, "documents": 0})
        == "Neo4j is empty; run scripts/bootstrap_neo4j.py"
    )
    assert (
        database_readiness_problem({**ready, "retrieval_nodes": 0})
        == "Neo4j is empty; run scripts/bootstrap_neo4j.py"
    )
    assert database_readiness_problem(
        {
            **ready,
            "missing_indexes": ["Article_embedding_index"],
            "offline_indexes": ["Clause_fulltext_index"],
        }
    ) == {
        "message": "Retrieval indexes are not ready",
        "missing_indexes": ["Article_embedding_index"],
        "offline_indexes": ["Clause_fulltext_index"],
    }
    assert database_readiness_problem({**ready, "offline_indexes": ["Point"]}) == {
        "message": "Retrieval indexes are not ready",
        "missing_indexes": [],
        "offline_indexes": ["Point"],
    }
    assert database_readiness_problem(
        {**ready, "incomplete_embeddings": ["Clause"]}
    ) == {
        "message": "Retrieval embeddings are incomplete",
        "labels": ["Clause"],
    }
    assert database_readiness_problem(None) == "Neo4j readiness status is invalid"
    assert (
        database_readiness_problem({**ready, "documents": True})
        == "Neo4j readiness status is invalid"
    )
    assert (
        database_readiness_problem({**ready, "missing_indexes": "no"})
        == "Neo4j readiness status is invalid"
    )


@pytest.mark.parametrize("kind", ["chat", "eval"])
def test_worker_runtime_chat_and_eval_block_on_unready_database(kind):
    embedder = FakeEmbedder()
    embedder.database = {
        "documents": 0,
        "retrieval_nodes": 0,
        "missing_indexes": ["Article_embedding_index"],
        "offline_indexes": [],
        "incomplete_embeddings": [],
    }
    runner = FakeRunner()
    eval_calls: list[str] = []
    runtime, state = make_runtime(
        embedder=embedder,
        runner=runner,
        eval_runner=lambda variant, **kwargs: eval_calls.append(variant),
    )
    job = make_job(kind=kind, variant="agent" if kind == "eval" else None)

    with pytest.raises(WorkerJobError) as exc_info:
        runtime.execute(job, emit_progress=lambda _event: None)

    assert exc_info.value.code == "graph_unavailable"
    assert exc_info.value.fatal is False
    assert embedder.status_calls == 1
    assert runner.calls == []
    assert eval_calls == []
    assert state["metrics_instances"] == []
    assert state["toolboxes"] == []


def test_worker_runtime_probe_returns_unready_database_status_unchanged():
    embedder = FakeEmbedder()
    embedder.database = {
        "documents": 0,
        "retrieval_nodes": 0,
        "missing_indexes": ["Article_embedding_index"],
        "offline_indexes": [],
        "incomplete_embeddings": ["Clause"],
    }
    runtime, _ = make_runtime(embedder=embedder)
    result = runtime.execute(
        make_job(
            kind="probe",
            question=None,
            history=[],
            session_id="probe",
            request_id="req_probe_unready",
        ),
        emit_progress=lambda _event: None,
    )
    assert result == embedder.database


def test_worker_runtime_unauthorized_and_forbidden_are_fatal_configuration():
    runtime, _ = make_runtime(
        runner=FakeRunner([ProviderError("unauthorized"), ProviderError("forbidden")])
    )
    for code in ("unauthorized", "forbidden"):
        with pytest.raises(WorkerJobError) as exc_info:
            runtime.execute(make_job(), emit_progress=lambda _event: None)
        assert exc_info.value.code == code
        assert exc_info.value.fatal is True
        assert exc_info.value.detail == "OPENCODE_API_KEY"


_SNAPSHOT_IDENTITY_FIXTURE_ROWS = {
    "all_documents": [
        {"identity": "DOC-A", "guid": "g1"},
        {"identity": "DOC-B", "guid": "g2"},
        {"identity": "DOC-C", "guid": "g3"},
        {"identity": None, "guid": "g4"},
    ],
    "loaded_documents": [
        {"identity": "DOC-A", "guid": "g1"},
        {"identity": "DOC-B", "guid": "g2"},
    ],
    "provisions": [
        {"label": "Point", "uid": "uid1", "content": None},
        {"label": "Article", "uid": "uid2", "content": "noi dung"},
        {"label": "Clause", "uid": "uid3", "content": ""},
    ],
    "amendments": [
        {"source_uid": "uid2", "target_uid": "uid3", "amend_type": "replace"},
    ],
}

_SNAPSHOT_IDENTITY_FIXTURE = {
    "documents_loaded": 2,
    "empty_reference_documents": 1,
    "document_identity_digest": "f2c14a27bff8b2537eb5837e64b1522115a8b095f7caae0baffd05c50329247f",
    "empty_reference_document_identities_digest": "53b7066caca1de15bc3ba822ba000cafaea5ff17ad1ce8cf0bdfb0c071ac46c6",
    "provision_identity_digest": "1e0e1e28e07434fb22f2b968381c243364f55a017d2aef377103d61422a0fc22",
    "amendment_relation_digest": "f7941563cae41161e43902cbe271ade9fff7a878d8321aed70259fbdc98f950c",
}


def test_snapshot_identity_digest_helpers_match_eval_algorithm():
    assert (
        canonical_json_sha256({"b": 1, "a": "đ"})
        == "5950c28c27be6ecc01c79561f7cf373afdd5cc7ee5dda1d848b49b7e01e0b46a"
    )
    assert (
        text_sha256(None)
        == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    )
    assert text_sha256("") == text_sha256(None)
    assert (
        text_sha256("noi dung")
        == "0cc998edcd0b083b373fce8243291503b86f9053e8ba97857c734f672c67400e"
    )


def test_build_snapshot_identity_matches_eval_digests_and_empty_reference():
    identity = build_snapshot_identity(**_SNAPSHOT_IDENTITY_FIXTURE_ROWS)

    assert identity == _SNAPSHOT_IDENTITY_FIXTURE
    assert identity["documents_loaded"] == 2
    assert identity["empty_reference_documents"] == 1


def test_live_snapshot_identity_rejects_duplicates_and_unexpected_edges():
    base = {
        "all_documents": [{"identity": "DOC-A", "guid": "g1"}],
        "loaded_documents": [{"identity": "DOC-A", "guid": "g1"}],
        "provisions": [{"label": "Article", "uid": "uid1", "content": "a"}],
        "amendments": [],
    }
    duplicate_provisions = {
        **base,
        "provisions": base["provisions"]
        + [{"label": "Article", "uid": "uid1", "content": "b"}],
    }
    with pytest.raises(SnapshotIdentityError):
        build_snapshot_identity(**duplicate_provisions)

    duplicate_edges = {
        **base,
        "provisions": base["provisions"]
        + [{"label": "Clause", "uid": "uid2", "content": "b"}],
        "amendments": [
            {
                "source_uid": "uid1",
                "target_uid": "uid2",
                "amend_type": "sửa đổi",
                "source_labels": ["Article"],
                "target_labels": ["Clause"],
            }
        ]
        * 2,
    }
    with pytest.raises(SnapshotIdentityError):
        build_snapshot_identity(**duplicate_edges)

    unexpected_endpoint = {
        **base,
        "amendments": [
            {
                "source_uid": "uid1",
                "target_uid": "missing",
                "amend_type": "sửa đổi",
                "source_labels": ["Article"],
                "target_labels": ["Document"],
            }
        ],
    }
    with pytest.raises(SnapshotIdentityError):
        build_snapshot_identity(**unexpected_endpoint)


def test_manifest_snapshot_mode_canonicalizes_duplicates_and_unresolved_edges():
    canonical = build_snapshot_identity(
        canonicalize_manifest=True,
        all_documents=[{"identity": "DOC-A", "guid": "g1"}],
        loaded_documents=[{"identity": "DOC-A", "guid": "g1"}],
        provisions=[
            {"label": "Article", "uid": "uid1", "content": "first"},
            {"label": "Article", "uid": "uid1", "content": "last"},
        ],
        amendments=[
            {"source_uid": "uid1", "target_uid": "uid1", "amend_type": "sửa đổi"},
            {
                "source_uid": "uid1",
                "target_uid": "missing",
                "amend_type": "sửa đổi",
            },
        ],
    )
    assert canonical["documents_loaded"] == 1
    assert canonical["provision_identity_digest"] == canonical_json_sha256(
        [["Article", "uid1", text_sha256("last")]]
    )
    assert canonical["amendment_relation_digest"] == canonical_json_sha256(
        [["uid1", "uid1", "sửa đổi"]]
    )


def test_query_live_snapshot_identity_uses_embedder_driver_and_read_access(
    monkeypatch,
):
    import neo4j

    monkeypatch.setenv("NEO4J_URI", "bolt://should-not-be-used")
    monkeypatch.setenv("NEO4J_USER", "should-not-be-used")
    monkeypatch.setenv("NEO4J_PASSWORD", "should-not-be-used")

    def forbidden_driver(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("separate Neo4j driver must not be opened")

    monkeypatch.setattr(neo4j.GraphDatabase, "driver", forbidden_driver)

    class FakeSession:
        def __init__(self, driver: Any) -> None:
            self._driver = driver

        def __enter__(self) -> "FakeSession":
            return self

        def __exit__(self, *args: Any) -> bool:
            return False

        def run(self, query: str) -> list[dict[str, Any]]:
            self._driver.queries.append(query)
            if "HAS_ARTICLE|HAS_CHAPTER" in query:
                return list(self._driver.rows["loaded_documents"])
            if ":AMENDS" in query:
                return list(self._driver.rows["amendments"])
            if "n:Article OR n:Clause OR n:Point" in query:
                return list(self._driver.rows["provisions"])
            return list(self._driver.rows["all_documents"])

    class FakeDriver:
        def __init__(self, rows: dict[str, Any]) -> None:
            self.rows = rows
            self.session_calls: list[dict[str, Any]] = []
            self.queries: list[str] = []

        def session(self, **kwargs: Any) -> FakeSession:
            self.session_calls.append(kwargs)
            return FakeSession(self)

    class FakeEmbedder:
        database = "unitdb"

        def __init__(self, driver: FakeDriver) -> None:
            self._driver = driver

        def _get_driver(self) -> FakeDriver:
            return self._driver

    driver = FakeDriver(_SNAPSHOT_IDENTITY_FIXTURE_ROWS)
    embedder = FakeEmbedder(driver)

    identity = query_live_snapshot_identity(embedder)

    assert identity == _SNAPSHOT_IDENTITY_FIXTURE
    assert driver.session_calls == [
        {"database": "unitdb", "default_access_mode": neo4j.READ_ACCESS}
    ]
    assert len(driver.queries) == 4
    assert any(
        "MATCH (d:Document) RETURN d.doc_identity AS identity" in query
        for query in driver.queries
    )
    assert any(
        "DISTINCT d.doc_identity AS identity" in query
        and "HAS_ARTICLE|HAS_CHAPTER|HAS_PART|HAS_SECTION|HAS_CLAUSE|HAS_POINT" in query
        for query in driver.queries
    )
    assert any("n:Article OR n:Clause OR n:Point" in query for query in driver.queries)
    assert any("MATCH (s)-[r:AMENDS]->(t)" in query for query in driver.queries)


def test_query_live_snapshot_identity_errors_are_safe_and_typed():
    canary = "RAW_DB_CANARY"

    class RaisingDriver:
        def session(self, **kwargs: Any) -> Any:
            raise RuntimeError(canary)

    class RaisingEmbedder:
        database = "unitdb"

        def _get_driver(self) -> RaisingDriver:
            return RaisingDriver()

    with pytest.raises(SnapshotIdentityError) as exc_info:
        query_live_snapshot_identity(RaisingEmbedder())
    assert str(exc_info.value) == "Live snapshot identity is unavailable."
    assert canary not in str(exc_info.value)
    assert exc_info.value.code == "snapshot_identity_unavailable"

    class MalformedRowSession:
        def __enter__(self) -> "MalformedRowSession":
            return self

        def __exit__(self, *args: Any) -> bool:
            return False

        def run(self, query: str) -> list[dict[str, Any]]:
            return [{}]

    class MalformedRowDriver:
        def session(self, **kwargs: Any) -> MalformedRowSession:
            return MalformedRowSession()

    class MalformedRowEmbedder:
        database = "unitdb"

        def _get_driver(self) -> MalformedRowDriver:
            return MalformedRowDriver()

    with pytest.raises(SnapshotIdentityError):
        query_live_snapshot_identity(MalformedRowEmbedder())


def test_worker_runtime_probe_snapshot_probe_returns_status_and_identity():
    identity = dict(_SNAPSHOT_IDENTITY_FIXTURE)
    embedder = FakeEmbedder()
    runner = FakeRunner()
    identity_calls: list[Any] = []

    def snapshot_identity_fn(embedder_arg: Any) -> dict[str, Any]:
        identity_calls.append(embedder_arg)
        return dict(identity)

    runtime, state = make_runtime(
        embedder=embedder,
        runner=runner,
        snapshot_identity_fn=snapshot_identity_fn,
    )
    job = make_job(
        kind="probe",
        question=None,
        history=[],
        session_id="probe",
        request_id="req_probe_snapshot",
        snapshot_probe=True,
    )

    result = runtime.execute(job, emit_progress=lambda _event: None)

    assert result == {**embedder.database, **identity}
    assert len(identity_calls) == 1
    assert identity_calls[0] is embedder
    assert embedder.status_calls == 1
    assert runner.calls == []
    assert state["metrics_instances"] == []
    assert state["toolboxes"] == []


def test_worker_runtime_probe_snapshot_probe_default_false_skips_identity():
    identity_calls: list[Any] = []

    def snapshot_identity_fn(embedder_arg: Any) -> dict[str, Any]:
        identity_calls.append(embedder_arg)
        return dict(_SNAPSHOT_IDENTITY_FIXTURE)

    runtime, _ = make_runtime(snapshot_identity_fn=snapshot_identity_fn)
    result = runtime.execute(
        make_job(
            kind="probe",
            question=None,
            history=[],
            session_id="probe",
            request_id="req_probe_plain",
        ),
        emit_progress=lambda _event: None,
    )
    assert "documents_loaded" not in result
    assert identity_calls == []


def test_worker_runtime_probe_snapshot_identity_failures_and_deadline():
    probe_job = make_job(
        kind="probe",
        question=None,
        history=[],
        session_id="probe",
        request_id="req_probe_bad_snapshot",
        snapshot_probe=True,
    )

    def raising_identity(embedder_arg: Any) -> Any:
        raise SnapshotIdentityError()

    runtime, _ = make_runtime(snapshot_identity_fn=raising_identity)
    with pytest.raises(WorkerJobError) as missing:
        runtime.execute(probe_job, emit_progress=lambda _event: None)
    assert missing.value.code == "snapshot_identity_unavailable"
    assert missing.value.fatal is False

    canary = "RAW_IDENTITY_CANARY"

    def raw_error_identity(embedder_arg: Any) -> Any:
        raise RuntimeError(canary)

    runtime2, _ = make_runtime(snapshot_identity_fn=raw_error_identity)
    with pytest.raises(WorkerJobError) as raw_error:
        runtime2.execute(probe_job, emit_progress=lambda _event: None)
    assert raw_error.value.code == "snapshot_identity_unavailable"
    assert raw_error.value.fatal is False
    assert canary not in str(raw_error.value)
    assert canary not in (raw_error.value.detail or "")

    runtime3, _ = make_runtime(snapshot_identity_fn=lambda _embedder: ["not", "dict"])
    with pytest.raises(WorkerJobError) as invalid:
        runtime3.execute(probe_job, emit_progress=lambda _event: None)
    assert invalid.value.code == "snapshot_identity_unavailable"
    assert invalid.value.fatal is False

    clock_state = {"now": 0.0}

    def late_identity(embedder_arg: Any) -> dict[str, Any]:
        clock_state["now"] = 10.0
        return dict(_SNAPSHOT_IDENTITY_FIXTURE)

    runtime4, _ = make_runtime(
        clock=lambda: clock_state["now"],
        snapshot_identity_fn=late_identity,
    )
    late_job = make_job(
        kind="probe",
        question=None,
        history=[],
        session_id="probe",
        request_id="req_probe_late_snapshot",
        snapshot_probe=True,
        deadline_at=5.0,
    )
    with pytest.raises(WorkerJobError) as timeout:
        runtime4.execute(late_job, emit_progress=lambda _event: None)
    assert timeout.value.code == "timeout"
    assert timeout.value.fatal is True


def test_worker_runtime_probe_returns_database_status_without_model_work():
    embedder = FakeEmbedder()
    runner = FakeRunner()
    runtime, state = make_runtime(embedder=embedder, runner=runner)
    job = make_job(
        kind="probe",
        question=None,
        history=[],
        session_id="probe",
        request_id="req_probe",
    )

    result = runtime.execute(job, emit_progress=lambda _event: None)

    assert result == embedder.database
    assert embedder.status_calls == 1
    assert runner.calls == []
    assert state["metrics_instances"] == []
    assert state["toolboxes"] == []


def test_worker_runtime_maps_provider_error_nonfatal_and_raw_errors_safely():
    canary = "SECRET_PROMPT_TEXT_CANARY"
    runner = FakeRunner(
        [
            ProviderError("rate_limited"),
            RuntimeError(canary),
        ]
    )
    runtime, _ = make_runtime(runner=runner)
    job = make_job(request_id="req_err1")

    with pytest.raises(WorkerJobError) as provider_error:
        runtime.execute(job, emit_progress=lambda _event: None)
    assert provider_error.value.code == "rate_limited"
    assert provider_error.value.fatal is False
    assert canary not in str(provider_error.value)

    with pytest.raises(WorkerJobError) as internal_error:
        runtime.execute(
            make_job(request_id="req_err2"), emit_progress=lambda _event: None
        )
    assert internal_error.value.code == "internal_error"
    assert internal_error.value.fatal is True
    assert canary not in str(internal_error.value)
    assert canary not in (internal_error.value.detail or "")


def test_worker_runtime_eval_hook_errors_use_safe_translation():
    runtime, _ = make_runtime(
        eval_runner=lambda variant, **kwargs: (_ for _ in ()).throw(
            ProviderError("rate_limited")
        )
    )
    with pytest.raises(WorkerJobError) as exc_info:
        runtime.execute(
            make_job(kind="eval", variant="one_shot"),
            emit_progress=lambda _event: None,
        )
    assert exc_info.value.code == "rate_limited"
    assert exc_info.value.fatal is False


def test_worker_runtime_maps_agent_timeout_to_fatal_timeout():
    from legal_scraper.research_agent.loop import AgentTimeoutError

    runtime, _ = make_runtime(runner=FakeRunner([AgentTimeoutError()]))
    with pytest.raises(WorkerJobError) as exc_info:
        runtime.execute(make_job(), emit_progress=lambda _event: None)
    assert exc_info.value.code == "timeout"
    assert exc_info.value.fatal is True


def test_worker_session_ready_progress_result_shutdown_and_cleanup():
    metrics_event = {
        "schema_version": 1,
        "event": "phase_start",
        "phase": "research_model",
        "sequence": 1,
    }

    def runner(question: str, metrics: Any) -> AgentResult:
        if metrics is not None:
            metrics.emit(metrics_event)
        return make_agent_result(question)

    runtime, state = make_runtime(generation=5, runner=FakeRunner([runner]))
    client_conn, worker_conn = mp.Pipe(duplex=True)
    session = WorkerSession(worker_conn, runtime, generation=5)
    thread, errors = _run_session(worker_conn, session)

    assert _recv_packet(client_conn) == ReadyPacket(type="ready", generation=5)
    job = make_job(generation=5, request_id="req_session")
    client_conn.send_bytes(encode_packet(job))

    progress = _recv_packet(client_conn)
    assert isinstance(progress, ProgressPacket)
    assert progress.generation == 5
    assert progress.request_id == "req_session"
    assert progress.event == metrics_event

    result = _recv_packet(client_conn)
    assert isinstance(result, ResultPacket)
    assert result.generation == 5
    assert result.request_id == "req_session"
    assert result.result["answer"] == "Câu trả lời cho: Câu hỏi pháp luật."

    client_conn.send_bytes(
        encode_packet(ShutdownCommand(type="shutdown", generation=5))
    )
    thread.join(timeout=3.0)
    assert not thread.is_alive()
    assert errors == []
    assert state["components"].provider.close_calls == 1
    assert state["components"].embedder.close_calls == 1
    client_conn.close()
    worker_conn.close()


def test_worker_session_nonfatal_failure_keeps_worker_available():
    runtime, _ = make_runtime(
        generation=2, runner=FakeRunner([ProviderError("rate_limited")])
    )
    client_conn, worker_conn = mp.Pipe(duplex=True)
    session = WorkerSession(worker_conn, runtime, generation=2)
    thread, errors = _run_session(worker_conn, session)

    assert _recv_packet(client_conn) == ReadyPacket(type="ready", generation=2)
    first = make_job(generation=2, request_id="req_fail")
    client_conn.send_bytes(encode_packet(first))
    failure = _recv_packet(client_conn)
    assert isinstance(failure, FailurePacket)
    assert failure.stage == "job"
    assert failure.request_id == "req_fail"
    assert failure.code == "rate_limited"
    assert failure.fatal is False

    second = make_job(generation=2, request_id="req_ok")
    client_conn.send_bytes(encode_packet(second))
    result = _recv_packet(client_conn)
    assert isinstance(result, ResultPacket)
    assert result.result["status"] == "answered"

    client_conn.send_bytes(
        encode_packet(ShutdownCommand(type="shutdown", generation=2))
    )
    thread.join(timeout=3.0)
    assert not thread.is_alive()
    assert errors == []
    client_conn.close()
    worker_conn.close()


def test_worker_session_fatal_job_failure_exits_and_closes_resources():
    from legal_scraper.research_agent.loop import AgentTimeoutError

    runtime, state = make_runtime(
        generation=9, runner=FakeRunner([AgentTimeoutError()])
    )
    client_conn, worker_conn = mp.Pipe(duplex=True)
    session = WorkerSession(worker_conn, runtime, generation=9)
    thread, errors = _run_session(worker_conn, session)

    assert _recv_packet(client_conn) == ReadyPacket(type="ready", generation=9)
    client_conn.send_bytes(encode_packet(make_job(generation=9, request_id="req_t")))
    failure = _recv_packet(client_conn)
    assert isinstance(failure, FailurePacket)
    assert failure.stage == "job"
    assert failure.code == "timeout"
    assert failure.fatal is True
    thread.join(timeout=3.0)
    assert not thread.is_alive()
    assert errors == []
    assert state["components"].provider.close_calls == 1
    assert state["components"].embedder.close_calls == 1
    client_conn.close()
    worker_conn.close()


def test_worker_session_rejects_wrong_generation_without_execution():
    runner = FakeRunner()
    runtime, _ = make_runtime(runner=runner)
    client_conn, worker_conn = mp.Pipe(duplex=True)
    session = WorkerSession(worker_conn, runtime, generation=3)
    thread, errors = _run_session(worker_conn, session)

    assert _recv_packet(client_conn) == ReadyPacket(type="ready", generation=3)
    client_conn.send_bytes(
        encode_packet(make_job(generation=4, request_id="req_stale"))
    )
    failure = _recv_packet(client_conn)
    assert isinstance(failure, FailurePacket)
    assert failure.code == "stale_generation"
    assert failure.fatal is True
    thread.join(timeout=3.0)
    assert not thread.is_alive()
    assert errors == []
    assert runner.calls == []
    client_conn.close()
    worker_conn.close()


def test_worker_session_malformed_and_oversize_frames_never_execute():
    runner = FakeRunner()
    runtime, state = make_runtime(runner=runner)
    client_conn, worker_conn = mp.Pipe(duplex=True)
    session = WorkerSession(worker_conn, runtime, generation=1)
    thread, errors = _run_session(worker_conn, session)

    assert _recv_packet(client_conn) == ReadyPacket(type="ready", generation=1)
    client_conn.send_bytes(b"{not-json")
    failure = _recv_packet(client_conn)
    assert isinstance(failure, FailurePacket)
    assert failure.code == "protocol_error"
    assert failure.fatal is True
    thread.join(timeout=3.0)
    assert not thread.is_alive()
    assert errors == []
    assert runner.calls == []
    assert state["components"].provider.close_calls == 1
    client_conn.close()
    worker_conn.close()

    runner2 = FakeRunner()
    runtime2, _ = make_runtime(runner=runner2)
    client2, worker2 = mp.Pipe(duplex=True)
    session2 = WorkerSession(worker2, runtime2, generation=1, frame_limit_bytes=128)
    thread2, errors2 = _run_session(worker2, session2)
    assert _recv_packet(client2) == ReadyPacket(type="ready", generation=1)
    large_job = make_job(question="x" * 500)
    payload = encode_packet(large_job)
    assert len(payload) > 128
    client2.send_bytes(payload)
    thread2.join(timeout=3.0)
    assert not thread2.is_alive()
    assert errors2 == []
    assert runner2.calls == []
    client2.close()
    worker2.close()


def test_worker_session_real_metrics_progress_and_parent_eof_cleanup():
    from legal_scraper.research_agent.metrics import RunMetrics

    components = WorkerComponents(
        embedder=FakeEmbedder(),
        reranker=FakeReranker(),
        provider=FakeProvider(),
    )
    toolboxes: list[dict[str, Any]] = []

    def toolbox_factory(embedder_arg, reranker_arg, *, run_id, metrics):
        entry = {"run_id": run_id, "metrics": metrics}
        toolboxes.append(entry)
        return entry

    def runner(question: str, metrics: Any) -> AgentResult:
        assert isinstance(metrics, RunMetrics)
        span = metrics.start("research_model")
        metrics.end(
            span, code="ok", usage_reported=True, input_tokens=3, output_tokens=2
        )
        return make_agent_result(question)

    runtime = WorkerRuntime(
        components,
        generation=12,
        run_agent_fn=FakeRunner([runner]),
        toolbox_factory=toolbox_factory,
        clock=lambda: 0.0,
    )
    client_conn, worker_conn = mp.Pipe(duplex=True)
    session = WorkerSession(worker_conn, runtime, generation=12)
    thread, errors = _run_session(worker_conn, session)

    assert _recv_packet(client_conn) == ReadyPacket(type="ready", generation=12)
    client_conn.send_bytes(
        encode_packet(make_job(generation=12, request_id="req_real_metrics"))
    )
    progress_start = _recv_packet(client_conn)
    progress_end = _recv_packet(client_conn)
    assert isinstance(progress_start, ProgressPacket)
    assert isinstance(progress_end, ProgressPacket)
    assert progress_start.event["event"] == "phase_start"
    assert progress_start.event["phase"] == "research_model"
    assert progress_end.event["event"] == "phase_end"
    assert progress_end.event["code"] == "ok"
    assert progress_start.request_id == "req_real_metrics"
    result = _recv_packet(client_conn)
    assert isinstance(result, ResultPacket)
    assert len(toolboxes) == 1
    assert isinstance(toolboxes[0]["metrics"], RunMetrics)

    client_conn.close()
    thread.join(timeout=3.0)
    assert not thread.is_alive()
    assert errors == []
    assert components.provider.close_calls == 1
    assert components.embedder.close_calls == 1
    worker_conn.close()


def test_worker_session_oversize_result_sends_failure_and_closes():
    from legal_scraper.research_agent.loop import AgentLimits

    assert AgentLimits is not None
    big_result = AgentResult(
        status="answered",
        answer="x" * 4000,
        claims=[],
        evidence=[],
        trace=[],
        stop_reason="verified",
        usage=Usage(
            model_calls=1,
            tool_calls=0,
            input_tokens=3,
            output_tokens=2,
            elapsed_ms=5,
        ),
    )
    runtime, state = make_runtime(generation=13, runner=FakeRunner([big_result]))
    client_conn, worker_conn = mp.Pipe(duplex=True)
    session = WorkerSession(worker_conn, runtime, generation=13, frame_limit_bytes=1024)
    thread, errors = _run_session(worker_conn, session)
    assert _recv_packet(client_conn) == ReadyPacket(type="ready", generation=13)
    job = make_job(
        generation=13,
        request_id="req_big",
        question="q",
        history=[],
        session_id="sess_big",
        deadline_at=1000.5,
    )
    job_payload = encode_packet(job)
    assert len(job_payload) < 1024
    client_conn.send_bytes(job_payload)

    failure = _recv_packet(client_conn, timeout=10.0)

    assert isinstance(failure, FailurePacket)
    assert failure.stage == "job"
    assert failure.request_id == "req_big"
    assert failure.code == "frame_too_large"
    assert failure.fatal is True
    thread.join(timeout=2.0)
    assert not thread.is_alive()
    assert errors == []
    assert state["components"].provider.close_calls == 1
    assert state["components"].embedder.close_calls == 1
    try:
        assert client_conn.poll(1.0)
    except OSError:
        pass
    with pytest.raises((EOFError, OSError)):
        client_conn.recv_bytes()
    client_conn.close()
    worker_conn.close()


def test_worker_session_terminal_ready_encode_failure_closes_connection():
    runtime, state = make_runtime(generation=1)
    client_conn, worker_conn = mp.Pipe(duplex=True)
    session = WorkerSession(worker_conn, runtime, generation=1, frame_limit_bytes=16)
    thread, errors = _run_session(worker_conn, session)

    try:
        assert client_conn.poll(2.0)
    except OSError:
        pass
    with pytest.raises((EOFError, OSError)):
        client_conn.recv_bytes()
    thread.join(timeout=2.0)
    assert not thread.is_alive()
    assert errors == []
    assert state["components"].provider.close_calls == 1
    assert state["components"].embedder.close_calls == 1
    client_conn.close()
    worker_conn.close()


def test_worker_runtime_default_agent_path_uses_metrics_and_deadline_contract():
    from legal_scraper.research_agent.contracts import AskClarificationAction
    from legal_scraper.research_agent.opencode_go import ModelTurn

    class ClarifyProvider:
        def complete(
            self,
            messages: Any,
            tools: Any = None,
            *,
            session_id: str,
            max_tokens: int,
            timeout_seconds: float,
            temperature: float = 0,
        ) -> ModelTurn:
            question = "Cần bổ sung loại xe?"
            arguments = json.dumps({"question": question}, ensure_ascii=False)
            return ModelTurn(
                assistant_message={
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_clarify",
                            "type": "function",
                            "function": {
                                "name": "ask_clarification",
                                "arguments": arguments,
                            },
                        }
                    ],
                },
                action=AskClarificationAction(question=question),
                arguments=arguments,
                input_tokens=4,
                output_tokens=2,
            )

    events: list[dict[str, Any]] = []
    components = WorkerComponents(
        embedder=FakeEmbedder(),
        reranker=FakeReranker(),
        provider=ClarifyProvider(),
    )
    runtime = WorkerRuntime(components, generation=3, clock=lambda: 0.0)
    job = make_job(
        generation=3,
        request_id="req_default_agent",
        deadline_at=60.0,
    )

    payload = runtime.execute(job, emit_progress=events.append)

    assert payload["status"] == "clarification"
    assert payload["stop_reason"] == "clarification_requested"
    assert any(event["event"] == "phase_start" for event in events)
    assert any(event["phase"] == "research_model" for event in events)
    assert all(event["generation"] == 3 for event in events)
    assert all(event["request_id"] == "req_default_agent" for event in events)
    assert any(event["phase"] == "finish" for event in events)

    eval_events: list[dict[str, Any]] = []
    eval_payload = runtime.execute(
        make_job(
            generation=3,
            request_id="req_default_eval",
            kind="eval",
            question="Câu đánh giá mặc định.",
            variant="agent",
            review=True,
            deadline_at=60.0,
        ),
        emit_progress=eval_events.append,
    )
    assert eval_payload["status"] == "clarification"
    assert eval_payload["observed_uids"] == []
    assert eval_payload["review_result"]["status"] == "clarification"
    assert any(event["phase"] == "research_model" for event in eval_events)
    encoded = encode_packet(
        ResultPacket(
            type="result",
            generation=3,
            request_id="req_default_eval",
            result=eval_payload,
        )
    )
    assert decode_worker_packet(encoded).result["status"] == "clarification"


def test_worker_main_reports_startup_failure_and_closes_connection(monkeypatch):
    def fail_components():
        raise WorkerInitFailure(
            "missing_credentials", fatal=True, detail="OPENCODE_API_KEY"
        )

    monkeypatch.setattr(
        "legal_scraper.research_agent.worker.initialize_components", fail_components
    )
    client_conn, worker_conn = mp.Pipe(duplex=True)
    errors: list[BaseException] = []

    def target() -> None:
        try:
            worker_main(worker_conn, 4)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    failure = _recv_packet(client_conn)
    assert isinstance(failure, FailurePacket)
    assert failure.stage == "startup"
    assert failure.generation == 4
    assert failure.code == "missing_credentials"
    assert failure.detail == "OPENCODE_API_KEY"
    assert failure.fatal is True
    thread.join(timeout=3.0)
    assert not thread.is_alive()
    assert errors == []
    client_conn.close()
    worker_conn.close()


def test_worker_main_sends_ready_once_and_shutdown_closes_components(monkeypatch):
    embedder = FakeEmbedder()
    provider = FakeProvider()
    components = WorkerComponents(
        embedder=embedder, reranker=FakeReranker(), provider=provider
    )
    calls = {"count": 0}

    def load_components():
        calls["count"] += 1
        return components

    monkeypatch.setattr(
        "legal_scraper.research_agent.worker.initialize_components", load_components
    )
    client_conn, worker_conn = mp.Pipe(duplex=True)
    errors: list[BaseException] = []

    def target() -> None:
        try:
            worker_main(worker_conn, 6)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    assert _recv_packet(client_conn) == ReadyPacket(type="ready", generation=6)
    client_conn.send_bytes(
        encode_packet(ShutdownCommand(type="shutdown", generation=6))
    )
    thread.join(timeout=3.0)
    assert not thread.is_alive()
    assert errors == []
    assert calls["count"] == 1
    assert provider.close_calls == 1
    assert embedder.close_calls == 1
    client_conn.close()
    worker_conn.close()


def test_initialize_components_reads_env_once_and_verifies_model(monkeypatch):
    import legal_scraper.embedder as embedder_module
    import legal_scraper.reranker as reranker_module
    import legal_scraper.research_agent.opencode_go as opencode_module

    monkeypatch.delenv("LEGALQA_CHAT_RUNTIME", raising=False)
    monkeypatch.setenv("NEO4J_URI", "neo4j://localhost:7687")
    monkeypatch.setenv("NEO4J_USER", "neo4j")
    monkeypatch.setenv("NEO4J_PASSWORD", "unit-password")
    monkeypatch.setenv("NEO4J_DATABASE", "unitdb")
    monkeypatch.setenv("OPENCODE_API_KEY", "unit-key")
    monkeypatch.setenv("OPENCODE_GO_MODEL", "unit-model")

    created: dict[str, list[Any]] = {
        "embedders": [],
        "rerankers": [],
        "providers": [],
        "verify": [],
    }

    class RecordingEmbedder(FakeEmbedder):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__()
            self.args = args
            self.kwargs = kwargs
            created["embedders"].append(self)

    class RecordingReranker(FakeReranker):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            created["rerankers"].append(self)

    class RecordingProvider(FakeProvider):
        def __init__(self, config: Any = None) -> None:
            super().__init__(config)
            created["providers"].append(self)

        def verify_model(self, *, timeout_seconds: float = 10.0) -> dict[str, Any]:
            created["verify"].append((self, timeout_seconds))
            return {"id": self.config.model}

    monkeypatch.setattr(embedder_module, "Neo4jEmbedder", RecordingEmbedder)
    monkeypatch.setattr(reranker_module, "VietnameseReranker", RecordingReranker)
    monkeypatch.setattr(opencode_module, "OpenCodeGoProvider", RecordingProvider)

    components = initialize_components()

    assert len(created["embedders"]) == 1
    assert created["embedders"][0].kwargs == {
        "uri": "neo4j://localhost:7687",
        "user": "neo4j",
        "password": "unit-password",
        "database": "unitdb",
    }
    assert len(created["rerankers"]) == 1
    assert len(created["providers"]) == 1
    assert created["providers"][0].config.model == "unit-model"
    assert created["providers"][0].config.api_key == "unit-key"
    assert len(created["verify"]) == 1
    assert components.provider is created["providers"][0]
    assert components.embedder is created["embedders"][0]
    assert components.reranker is created["rerankers"][0]


def test_initialize_components_reports_configuration_errors_without_loading(
    monkeypatch,
):
    import legal_scraper.embedder as embedder_module
    import legal_scraper.reranker as reranker_module
    import legal_scraper.research_agent.opencode_go as opencode_module

    created: list[str] = []

    class RecordingEmbedder(FakeEmbedder):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            created.append("embedder")
            super().__init__()

    class RecordingReranker(FakeReranker):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            created.append("reranker")
            super().__init__()

    class RecordingProvider(FakeProvider):
        def __init__(self, config: Any = None) -> None:
            created.append("provider")
            super().__init__(config)

        def verify_model(self, *, timeout_seconds: float = 10.0) -> dict[str, Any]:
            raise ProviderError("unauthorized")

    monkeypatch.setattr(embedder_module, "Neo4jEmbedder", RecordingEmbedder)
    monkeypatch.setattr(reranker_module, "VietnameseReranker", RecordingReranker)
    monkeypatch.setattr(opencode_module, "OpenCodeGoProvider", RecordingProvider)
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    monkeypatch.setenv("OPENCODE_GO_MODEL", "unit-model")
    monkeypatch.setenv("NEO4J_URI", "neo4j://localhost:7687")
    monkeypatch.setenv("NEO4J_USER", "neo4j")
    monkeypatch.setenv("NEO4J_PASSWORD", "unit-password")

    with pytest.raises(WorkerInitFailure) as missing_key:
        initialize_components()
    assert missing_key.value.code == "missing_credentials"
    assert missing_key.value.fatal is True
    assert created == []

    monkeypatch.setenv("OPENCODE_API_KEY", "unit-key")
    monkeypatch.delenv("NEO4J_URI", raising=False)
    with pytest.raises(WorkerInitFailure) as missing_uri:
        initialize_components()
    assert missing_uri.value.code == "configuration_error"
    assert missing_uri.value.detail == "NEO4J_URI"
    assert missing_uri.value.fatal is True
    assert created == []

    monkeypatch.setenv("NEO4J_URI", "neo4j://localhost:7687")
    with pytest.raises(WorkerInitFailure) as rejected_key:
        initialize_components()
    assert rejected_key.value.code == "unauthorized"
    assert rejected_key.value.fatal is True
    assert created == ["embedder", "provider"]


def test_initialize_components_retries_transient_verify_failure_after_cleanup(
    monkeypatch,
):
    import legal_scraper.embedder as embedder_module
    import legal_scraper.reranker as reranker_module
    import legal_scraper.research_agent.opencode_go as opencode_module

    monkeypatch.setenv("NEO4J_URI", "neo4j://localhost:7687")
    monkeypatch.setenv("NEO4J_USER", "neo4j")
    monkeypatch.setenv("NEO4J_PASSWORD", "unit-password")
    monkeypatch.setenv("OPENCODE_API_KEY", "unit-key")
    monkeypatch.setenv("OPENCODE_GO_MODEL", "unit-model")
    instances: list[Any] = []

    class TransientProvider(FakeProvider):
        def __init__(self, config: Any = None) -> None:
            super().__init__(config)
            instances.append(self)

        def verify_model(self, *, timeout_seconds: float = 10.0) -> dict[str, Any]:
            raise ProviderError("timeout")

    embedders: list[Any] = []

    class TrackingEmbedder(FakeEmbedder):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__()
            embedders.append(self)

    monkeypatch.setattr(embedder_module, "Neo4jEmbedder", TrackingEmbedder)
    monkeypatch.setattr(reranker_module, "VietnameseReranker", FakeReranker)
    monkeypatch.setattr(opencode_module, "OpenCodeGoProvider", TransientProvider)

    with pytest.raises(WorkerInitFailure) as exc_info:
        initialize_components()

    assert exc_info.value.code == "timeout"
    assert exc_info.value.fatal is False
    assert len(embedders) == 1
    assert embedders[0].close_calls == 1
    assert len(instances) == 1
    assert instances[0].close_calls == 1
