from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from legal_scraper.research_agent_scoring import (
    Aspect,
    EvalCase,
    load_cases as h_load_cases,
)

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "eval_research_agent.py"
_SPEC = importlib.util.spec_from_file_location("eval_research_agent", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
eval_research_agent = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = eval_research_agent
_SPEC.loader.exec_module(eval_research_agent)

ROOT = Path(__file__).resolve().parents[2]
V1_PATH = ROOT / "qa_dataset" / "research_agent_freeze_v1.jsonl"
V2_PATH = ROOT / "qa_dataset" / "research_agent_diagnostic_v2.jsonl"
V1_SHA256 = "0a3a3506c6aa326ba6d7cd770b2fe85e0f2cca008a9ecf50f790f0e2de1be696"
V2_SHA256 = "534ecf407f4ca586dd7951b4ad6bf6af0133ea7793721c9e1f292dff1644b431"


def _v1_rows() -> list[dict[str, Any]]:
    return [
        {
            "case_id": "case_a",
            "group": "g1",
            "question": "Question A?",
            "required_evidence": ["DOC::article::1"],
            "expected_status": "answered",
            "source": "test",
            "review_note": "test",
        },
        {
            "case_id": "case_b",
            "group": "g1",
            "question": "Question B?",
            "required_evidence": ["DOC::article::2"],
            "expected_status": "answered",
            "source": "test",
            "review_note": "test",
        },
        {
            "case_id": "case_c",
            "group": "g2",
            "question": "Question C?",
            "required_evidence": [],
            "expected_status": "clarification",
            "source": "test",
            "review_note": "test",
        },
    ]


def _write_v1_dataset(tmp_path: Path, rows: list[dict[str, Any]] | None = None) -> Path:
    path = tmp_path / "dataset.jsonl"
    rows = rows if rows is not None else _v1_rows()
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return path


def _case(
    *,
    case_id: str = "case",
    aspects: tuple[Aspect, ...] | None = None,
    expected_status: str = "answered",
) -> EvalCase:
    if aspects is None:
        aspects = (Aspect("a1", (("UID_A",),), "criterion"),)
    return EvalCase(
        case_id=case_id,
        group="g",
        question="Question?",
        expected_status=expected_status,
        as_of=None,
        aspects=aspects,
        source="test",
        review_note="test",
    )


def test_uses_h_loader_for_v1_and_v2() -> None:
    assert eval_research_agent.load_cases is h_load_cases
    assert not hasattr(eval_research_agent, "_Case")
    assert not hasattr(eval_research_agent, "_load_cases")

    v1_cases, v1_digest = eval_research_agent.load_cases(V1_PATH)
    assert len(v1_cases) == 11
    assert v1_digest == V1_SHA256
    assert all(isinstance(case, EvalCase) for case in v1_cases)

    v2_cases, v2_digest = eval_research_agent.load_cases(V2_PATH)
    assert len(v2_cases) == 14
    assert v2_digest == V2_SHA256
    by_id = {case.case_id: case for case in v2_cases}
    assert len(by_id) == 14
    assert by_id["diag_05"].expected_status == "clarification"
    assert by_id["diag_14"].expected_status == "abstained"


def test_score_record_routes_through_h_and_exact_uid() -> None:
    case = _case()
    record = {
        "status": "answered",
        "delivered_uids": ["UID_A::child"],
        "elapsed_ms": 10,
    }
    scored = eval_research_agent._score_record(case, record)
    assert scored["answered_complete"] is False
    assert scored["delivered_uids"] == ["UID_A::child"]

    exact = eval_research_agent._score_record(
        case, {"status": "answered", "delivered_uids": ["UID_A"], "elapsed_ms": 10}
    )
    assert exact["answered_complete"] is True
    assert exact["status_correct"] is True
    assert exact["delivered_uids"] == ["UID_A"]


def test_coverage_helper_keeps_exact_uid_semantics() -> None:
    required = (
        "36/2024/QH15::article::11::clause::2",
        "168/2024/NĐ-CP::article::6::clause::3::point::đ",
    )
    observed = [
        "36/2024/QH15::article::11",
        "36/2024/QH15::article::11::clause::2::point::a",
        "168/2024/NĐ-CP::article::6::clause::3::point::đ",
    ]
    assert eval_research_agent._coverage(required, observed) == (1, 2)


def _scored(
    case: EvalCase | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    case = case or _case()
    record: dict[str, Any] = {
        "variant": "default",
        "repeat": 1,
        "case_id": case.case_id,
        "group": case.group,
        "arm": "agent",
        "expected_status": case.expected_status,
        "status": "answered",
        "stop_reason": "submitted",
        "error_code": None,
        "delivered_uids": ["UID_A"],
        "claims_submitted": 1,
        "claims_supported": 1,
        "model_calls": 2,
        "tool_calls": 1,
        "input_tokens": 10,
        "output_tokens": 5,
        "usage_status": "complete",
        "elapsed_ms": 100,
    }
    record.update(overrides)
    return eval_research_agent._score_record(case, record)


def test_summary_primary_point_requires_answered_and_all_aspects() -> None:
    case = _case(
        aspects=(
            Aspect("a1", (("UID_A",),), "c1"),
            Aspect("a2", (("UID_B",),), "c2"),
        )
    )
    complete = _scored(case, case_id="complete", delivered_uids=["UID_A", "UID_B"])
    partial = _scored(
        case,
        case_id="partial",
        status="answered",
        stop_reason="partial_verification",
        delivered_uids=["UID_A", "UID_B"],
    )
    abstained_case = _case(
        case_id="abstained",
        aspects=(),
        expected_status="abstained",
    )
    abstained = _scored(
        abstained_case,
        status="abstained",
        stop_reason="verification_failed",
        delivered_uids=[],
    )
    clarification_case = _case(
        case_id="clarify",
        aspects=(),
        expected_status="clarification",
    )
    clarification = _scored(
        clarification_case,
        status="clarification",
        stop_reason="clarification_requested",
        delivered_uids=[],
    )

    records = [complete, partial, abstained, clarification]
    summary = eval_research_agent._summarize(records, "agent")
    assert summary["cases"] == 4
    assert summary["answered_complete_cases"] == 1
    assert summary["answered_complete_rate"] == 1 / 4
    assert summary["answered_partial_verification_cases"] == 1
    assert summary["status_correct_cases"] == 4
    assert summary["clarification_expected_cases"] == 1
    assert summary["clarification_correct_cases"] == 1
    assert summary["clarification_correct_rate"] == 1.0
    assert summary["abstention_expected_cases"] == 1
    assert summary["abstention_correct_cases"] == 1
    assert summary["abstention_correct_rate"] == 1.0


def test_summary_keeps_system_errors_distinct_from_refusals() -> None:
    expected_abstain = _case(
        case_id="abstain",
        aspects=(),
        expected_status="abstained",
    )
    correct_refusal = _scored(
        expected_abstain,
        status="abstained",
        stop_reason="abstained",
        delivered_uids=[],
    )
    errored = _scored(
        expected_abstain,
        case_id="timeout",
        status="error",
        stop_reason="",
        error_code="timeout",
        delivered_uids=[],
        model_calls=None,
        tool_calls=None,
        input_tokens=None,
        output_tokens=None,
        usage_status="unknown",
        elapsed_ms=120000,
    )
    summary = eval_research_agent._summarize([correct_refusal, errored], "agent")
    assert summary["errors"] == 1
    assert summary["timeouts"] == 1
    assert summary["abstained"] == 1
    assert summary["abstention_expected_cases"] == 2
    assert summary["abstention_correct_cases"] == 1
    assert summary["abstention_correct_rate"] == 0.5


def test_summary_usage_unknown_is_not_zero() -> None:
    known = _scored(
        model_calls=4,
        tool_calls=2,
        input_tokens=10,
        output_tokens=5,
        usage_status="complete",
    )
    unknown = _scored(
        case_id="timeout",
        status="error",
        error_code="timeout",
        delivered_uids=[],
        model_calls=None,
        tool_calls=None,
        input_tokens=None,
        output_tokens=None,
        usage_status="unknown",
        elapsed_ms=300,
    )
    summary = eval_research_agent._summarize([known, unknown], "agent")
    assert summary["cases"] == 2
    assert summary["errors"] == 1
    assert summary["timeouts"] == 1
    assert summary["usage_known_cases"] == 1
    assert summary["usage_unknown_cases"] == 1
    assert summary["usage_missing_cases"] == 1
    assert summary["usage_available_cases"] == 1
    assert summary["avg_model_calls"] == 4
    assert summary["avg_tool_calls"] == 2
    assert summary["total_input_tokens"] == 10
    assert summary["total_output_tokens"] == 5

    all_unknown = eval_research_agent._summarize([unknown], "agent")
    assert all_unknown["total_input_tokens"] is None
    assert all_unknown["total_output_tokens"] is None
    assert all_unknown["avg_model_calls"] is None
    assert all_unknown["avg_tool_calls"] is None


def test_timeout_included_in_latency() -> None:
    records = [
        _scored(elapsed_ms=100),
        _scored(
            case_id="timeout",
            status="error",
            error_code="timeout",
            delivered_uids=[],
            elapsed_ms=120000,
            usage_status="unknown",
            model_calls=None,
            tool_calls=None,
            input_tokens=None,
            output_tokens=None,
        ),
        _scored(elapsed_ms=300, case_id="other"),
        _scored(
            case_id="refusal",
            status="abstained",
            expected_status="abstained",
            delivered_uids=[],
            elapsed_ms=50,
            usage_status="complete",
        ),
    ]
    summary = eval_research_agent._summarize(records, "agent")
    assert summary["latency_ms_n"] == 4
    assert summary["latency_ms_median"] == 200
    assert summary["latency_ms_p95"] == 120000
    assert summary["latency_ms_p95"] == eval_research_agent._p95([100, 120000, 300, 50])


def test_group_summary_keeps_empty_required_group_at_none_coverage() -> None:
    refusal_case = _case(case_id="r", aspects=(), expected_status="abstained")
    refusal = _scored(
        refusal_case,
        group="refusal",
        status="abstained",
        delivered_uids=[],
    )
    direct = _scored(group="direct_definition")
    groups = eval_research_agent._summarize_groups([refusal, direct], "agent")
    assert groups["refusal"]["cases_all_required_evidence"] == 0
    assert groups["refusal"]["required_evidence_coverage"] is None
    assert groups["direct_definition"]["cases_all_required_evidence"] == 1


def test_group_summary_preserves_unknown_legacy_coverage_as_none() -> None:
    legacy = {
        "case_id": "legacy",
        "group": "legacy_group",
        "arm": "legacy_pipeline",
        "status": "answered",
        "expected_status": "answered",
        "aspect_count": 2,
        "required_evidence_count": 2,
        "satisfied_aspect_count": None,
        "covered_evidence_count": None,
        "all_aspects_satisfied": None,
        "answered_complete": None,
        "elapsed_ms": 100,
        "model_calls": 1,
        "tool_calls": 0,
        "input_tokens": 10,
        "output_tokens": 5,
        "usage_status": "complete",
    }
    groups = eval_research_agent._summarize_groups([legacy], "legacy_pipeline")
    assert groups["legacy_group"]["required_evidence_coverage"] is None
    assert groups["legacy_group"]["cases_all_required_evidence"] is None


def test_abstention_never_counts_as_delivered() -> None:
    case = _case()
    scored = eval_research_agent._score_record(
        case,
        {
            "case_id": case.case_id,
            "group": case.group,
            "arm": "agent",
            "status": "abstained",
            "stop_reason": "verification_failed",
            "delivered_uids": ["UID_A"],
            "elapsed_ms": 50,
        },
    )
    assert scored["delivered_uids"] == []
    assert scored["emitted_uids"] == []
    assert scored["score"]["delivered_count"] == 0
    assert scored["answered_complete"] is False
    assert scored["status_correct"] is False

    expected_abstain = _case(case_id="abstain", aspects=(), expected_status="abstained")
    refusal = eval_research_agent._score_record(
        expected_abstain,
        {
            "case_id": expected_abstain.case_id,
            "group": expected_abstain.group,
            "arm": "agent",
            "status": "abstained",
            "stop_reason": "verification_failed",
            "delivered_uids": ["UID_A"],
            "elapsed_ms": 50,
        },
    )
    assert refusal["delivered_uids"] == []
    assert refusal["status_correct"] is True
    summary = eval_research_agent._summarize([refusal], "agent")
    assert summary["abstention_correct_cases"] == 1
    assert summary["answered_complete_cases"] == 0


def test_partial_is_not_complete() -> None:
    case = _case(
        aspects=(
            Aspect("a1", (("UID_A",),), "c1"),
            Aspect("a2", (("UID_B",),), "c2"),
        )
    )
    scored = eval_research_agent._score_record(
        case,
        {
            "case_id": case.case_id,
            "group": case.group,
            "arm": "agent",
            "status": "answered",
            "stop_reason": "partial_verification",
            "delivered_uids": ["UID_A", "UID_B"],
            "elapsed_ms": 100,
        },
    )
    assert scored["delivered_uids"] == ["UID_A", "UID_B"]
    assert scored["all_aspects_satisfied"] is False
    assert scored["answered_complete"] is False
    assert scored["status_correct"] is True
    summary = eval_research_agent._summarize([scored], "agent")
    assert summary["answered_complete_cases"] == 0
    assert summary["answered_complete_rate"] == 0.0
    assert summary["answered_partial_verification_cases"] == 1


def test_case_id_applied_before_limit_and_missing_ids_reported_individually(
    tmp_path: Path,
) -> None:
    cases, _ = eval_research_agent.load_cases(_write_v1_dataset(tmp_path))
    selected = eval_research_agent.select_cases(cases, ["case_c"], 1)
    assert [case.case_id for case in selected] == ["case_c"]

    with pytest.raises(eval_research_agent.SelectionError) as excinfo:
        eval_research_agent.select_cases(
            cases, ["missing_one", "case_b", "missing_two"], 1
        )
    message = str(excinfo.value)
    assert "Unknown --case-id: missing_one" in message
    assert "Unknown --case-id: missing_two" in message
    assert "case_b" not in message


def test_order_plan_rotates_arms_and_reverses_even_repeats() -> None:
    cases = [_case(case_id=f"c{index}") for index in range(3)]
    forward = eval_research_agent._execution_plan(
        cases, ["agent", "one_shot"], repeat=1, order="forward"
    )
    assert [(case.case_id, arm) for _, case, arm in forward] == [
        ("c0", "agent"),
        ("c0", "one_shot"),
        ("c1", "agent"),
        ("c1", "one_shot"),
        ("c2", "agent"),
        ("c2", "one_shot"),
    ]
    rotated = eval_research_agent._execution_plan(
        cases, ["agent", "one_shot"], repeat=1, order="rotate"
    )
    assert [(case.case_id, arm) for _, case, arm in rotated][:4] == [
        ("c0", "one_shot"),
        ("c0", "agent"),
        ("c1", "agent"),
        ("c1", "one_shot"),
    ]
    even = eval_research_agent._execution_plan(
        cases, ["agent", "one_shot"], repeat=2, order="forward"
    )
    assert [case.case_id for _, case, _ in even[::2]] == ["c2", "c1", "c0"]


class _FakeSupervisor:
    def __init__(
        self,
        *,
        responses: list[Any] | None = None,
        clock: Any | None = None,
        wait_ready_results: list[bool] | None = None,
    ) -> None:
        self.responses = list(responses or [])
        self.clock = clock or time.monotonic
        self.generation_value = 1
        self.state_value = "closed"
        self.started = False
        self.closed = False
        self.jobs: list[Any] = []
        self.execute_calls: list[tuple[Any, float]] = []
        self.wait_ready_calls: list[float] = []
        self.wait_ready_results = (
            list(wait_ready_results) if wait_ready_results is not None else None
        )
        self.on_wait_ready: Any = None
        self.on_execute: Any = None

    @property
    def generation(self) -> int:
        return self.generation_value

    def set_generation(self, value: int) -> None:
        self.generation_value = value

    def start(self) -> None:
        self.started = True
        self.state_value = "starting"

    def wait_ready(self, timeout: float) -> bool:
        self.wait_ready_calls.append(timeout)
        if self.on_wait_ready is not None:
            self.on_wait_ready(self)
        if self.wait_ready_results is not None:
            ready = self.wait_ready_results.pop(0) if self.wait_ready_results else True
        else:
            ready = True
        if ready:
            self.state_value = "ready"
        return ready

    def state(self) -> str:
        return self.state_value

    def deadline_after(self, timeout: float) -> float:
        return self.clock() + float(timeout)

    def execute(self, job: Any, *, deadline_at: float) -> Any:
        self.jobs.append(job)
        self.execute_calls.append((job, deadline_at))
        if self.state_value != "ready":
            raise AssertionError("eval job started while supervisor was not ready")
        if self.on_execute is not None:
            self.on_execute(self, job)
        if not self.responses:
            raise AssertionError("unexpected supervisor execute")
        response = self.responses.pop(0)
        if callable(response):
            response = response(self, job)
        if isinstance(response, BaseException):
            raise response
        return response

    def close(self) -> None:
        self.closed = True
        self.state_value = "closed"


class _FakeClock:
    def __init__(self, value: float = 100.0) -> None:
        self.value = value

    def __call__(self) -> float:
        return self.value

    def advance(self, seconds: float) -> None:
        self.value += seconds


def _fail_constructor(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("provider/client construction must not start")


def _block_live_components(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(eval_research_agent, "_build_supervisor", _fail_constructor)
    monkeypatch.setattr(eval_research_agent, "load_dotenv", lambda: None)
    monkeypatch.delenv("NEO4J_URI", raising=False)
    monkeypatch.delenv("LEGALQA_EVAL_DATA_DIR", raising=False)


def _install_supervisor(
    monkeypatch: pytest.MonkeyPatch, supervisor: _FakeSupervisor
) -> _FakeSupervisor:
    _block_live_components(monkeypatch)
    monkeypatch.setattr(
        eval_research_agent,
        "_build_supervisor",
        lambda limits, *, clock: supervisor,
    )
    return supervisor


def _worker_reply(
    job: Any,
    *,
    status: str = "result",
    result: dict[str, Any] | None = None,
    code: str | None = None,
    progress: dict[str, Any] | None = None,
    generation: int | None = None,
) -> Any:
    from legal_scraper.research_agent.worker import WorkerReply

    return WorkerReply(
        generation=job.generation if generation is None else generation,
        request_id=job.request_id,
        kind=job.kind,
        status=status,
        result=result if status == "result" else None,
        code=code if status != "result" else None,
        progress=progress,
    )


def _eval_payload(
    *,
    status: str = "answered",
    stop_reason: str = "submitted",
    emitted_uids: list[str] | None = None,
    claims_submitted: int | None = 1,
    claims_supported: int | None = 1,
    claims_emitted: int | None = 1,
    input_tokens: int | None = 10,
    output_tokens: int | None = 5,
    model_started: int | None = 1,
    tool_started: int | None = 0,
    usage_completeness: str = "complete",
    review_result: dict[str, Any] | None = None,
    uids: dict[str, list[str]] | None = None,
    usage_reported: bool = True,
) -> dict[str, Any]:
    emitted = list(emitted_uids) if emitted_uids is not None else []
    uid_map = {
        "candidate": [],
        "read": list(emitted),
        "visible": list(emitted),
        "submitted": list(emitted),
        "supported": list(emitted),
        "emitted": list(emitted),
    }
    if uids is not None:
        uid_map.update(uids)
    metric_usage: dict[str, Any] = {
        "input_tokens": input_tokens if usage_completeness != "unknown" else None,
        "output_tokens": output_tokens if usage_completeness != "unknown" else None,
        "reported_calls": 1 if usage_completeness != "unknown" else 0,
        "unreported_calls": 0 if usage_completeness == "complete" else 1,
        "unfinished_calls": 0,
        "completeness": usage_completeness,
    }
    metrics: dict[str, Any] = {
        "schema_version": 1,
        "generation": 1,
        "last_observed_phase": "finish",
        "model_started": model_started,
        "model_completed": model_started,
        "tool_started": tool_started,
        "tool_completed": tool_started,
        "usage_reported": usage_reported,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "usage": metric_usage,
        "uids": uid_map,
        "claims_submitted": claims_submitted,
        "claims_supported": claims_supported,
        "claims_emitted": claims_emitted,
        "claims_hard_passed": claims_submitted,
        "claims_verified": claims_supported,
        "submissions": [],
        "phases": {},
        "events": [],
    }
    payload: dict[str, Any] = {
        "status": status,
        "stop_reason": stop_reason,
        "usage": {
            "model_calls": model_started,
            "tool_calls": tool_started,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        },
        "metrics": metrics,
    }
    if review_result is not None:
        payload["review_result"] = review_result
    return payload


def _legacy_payload(
    *,
    retrieved_uids: list[str] | None = None,
    nonempty_generation: bool = True,
    usage_status: str = "complete",
    input_tokens: int | None = 12,
    output_tokens: int | None = 7,
) -> dict[str, Any]:
    retrieved = (
        list(retrieved_uids) if retrieved_uids is not None else ["DOC::article::1"]
    )
    return {
        "status": "answered" if nonempty_generation else "error",
        "stop_reason": "legacy_generation",
        "nonempty_generation": nonempty_generation,
        "retrieved_uids": retrieved,
        "retrieved_evidence_items": len(retrieved),
        "usage": {
            "model_calls": 1,
            "tool_calls": 0,
            "input_tokens": input_tokens if usage_status != "unknown" else None,
            "output_tokens": output_tokens if usage_status != "unknown" else None,
            "usage_status": usage_status,
            "usage_missing_turns": 0 if usage_status == "complete" else 1,
        },
        "claims_submitted": None,
        "claims_supported": None,
        "metrics": {
            "schema_version": 1,
            "last_observed_phase": "research_model",
            "events": [],
        },
    }


def _review_result(
    answer: str = "CANARY_ANSWER_TEXT_DO_NOT_PERSIST",
    *,
    status: str = "answered",
) -> dict[str, Any]:
    return {
        "status": status,
        "answer": answer,
        "claims": [],
        "evidence": [],
        "trace": [],
        "stop_reason": "submitted",
        "usage": {
            "model_calls": 1,
            "tool_calls": 0,
            "input_tokens": 10,
            "output_tokens": 5,
            "elapsed_ms": 5,
        },
    }


def test_invalid_selection_never_starts_provider(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _block_live_components(monkeypatch)
    dataset = _write_v1_dataset(tmp_path)
    existing_output = tmp_path / "existing.json"
    existing_output.write_text("{}", encoding="utf-8")
    summarize_input = tmp_path / "legacy.json"
    summarize_input.write_text(
        json.dumps(
            {
                "dataset_sha256": "x",
                "model": "m",
                "arms": {},
                "cases": [],
            }
        ),
        encoding="utf-8",
    )

    invalid_commands: list[list[str]] = [
        [
            "--dataset",
            str(dataset),
            "--arms",
            "agent,unknown",
            "--output",
            str(tmp_path / "a.json"),
        ],
        ["--dataset", str(dataset), "--arms", "", "--output", str(tmp_path / "b.json")],
        [
            "--dataset",
            str(dataset),
            "--arms",
            "agent,,one_shot",
            "--output",
            str(tmp_path / "c.json"),
        ],
        [
            "--dataset",
            str(dataset),
            "--arms",
            "agent,agent",
            "--output",
            str(tmp_path / "d.json"),
        ],
        [
            "--dataset",
            str(dataset),
            "--arms",
            "agent",
            "--repeat",
            "0",
            "--output",
            str(tmp_path / "e.json"),
        ],
        [
            "--dataset",
            str(dataset),
            "--arms",
            "agent",
            "--order",
            "random",
            "--output",
            str(tmp_path / "f.json"),
        ],
        [
            "--dataset",
            str(dataset),
            "--arms",
            "agent",
            "--limit",
            "-1",
            "--output",
            str(tmp_path / "g.json"),
        ],
        [
            "--dataset",
            str(dataset),
            "--arms",
            "agent",
            "--output",
            str(existing_output),
        ],
        [
            "--dataset",
            str(dataset),
            "--arms",
            "agent",
            "--output",
            str(tmp_path / "h.json"),
            "--resume",
        ],
        [
            "--dataset",
            str(dataset),
            "--arms",
            "agent",
            "--variant",
            "",
            "--output",
            str(tmp_path / "i.json"),
        ],
        ["--summarize-only", str(summarize_input)],
        ["--summarize-only", str(summarize_input), "--output", str(summarize_input)],
        [
            "--summarize-only",
            str(summarize_input),
            "--output",
            str(tmp_path / "j.json"),
            "--review",
        ],
        [
            "--summarize-only",
            str(summarize_input),
            "--output",
            str(tmp_path / "k.json"),
            "--dataset",
            str(dataset),
        ],
        [
            "--compare",
            str(tmp_path),
            str(tmp_path),
            "--output",
            str(tmp_path / "l.json"),
            "--review",
        ],
        ["--compare", str(tmp_path), str(tmp_path), "--output", str(existing_output)],
        [
            "--summarize-only",
            str(summarize_input),
            "--compare",
            str(tmp_path),
            str(tmp_path),
            "--output",
            str(tmp_path / "m.json"),
        ],
    ]
    for command in invalid_commands:
        with pytest.raises(SystemExit):
            eval_research_agent.main(command)

    with pytest.raises(SystemExit) as excinfo:
        eval_research_agent.main(
            [
                "--dataset",
                str(dataset),
                "--arms",
                "agent",
                "--case-id",
                "missing_one",
                "--case-id",
                "missing_two",
                "--output",
                str(tmp_path / "missing.json"),
            ]
        )
    message = str(excinfo.value)
    assert "Unknown --case-id: missing_one" in message
    assert "Unknown --case-id: missing_two" in message


def test_checkpoint_survives_worker_exit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = _write_v1_dataset(tmp_path, _v1_rows()[:2])
    output = tmp_path / "out.json"
    supervisor = _FakeSupervisor(
        responses=[
            lambda sup, job: _worker_reply(
                job,
                result=_eval_payload(emitted_uids=["DOC::article::1"]),
            ),
            RuntimeError("simulated worker exit"),
        ]
    )
    _install_supervisor(monkeypatch, supervisor)
    with pytest.raises(RuntimeError, match="simulated worker exit"):
        eval_research_agent.main(
            [
                "--dataset",
                str(dataset),
                "--arms",
                "agent",
                "--output",
                str(output),
            ]
        )
    assert supervisor.closed
    assert supervisor.started
    checkpoint = json.loads(output.read_text(encoding="utf-8"))
    assert checkpoint["schema_version"] == 2
    assert checkpoint["state"] == "interrupted"
    assert checkpoint["status"] == "interrupted"
    assert len(checkpoint["records"]) == 1
    assert checkpoint["records"][0]["case_id"] == "case_a"
    assert checkpoint["records"][0]["variant"] == "default"
    assert checkpoint["records"][0]["repeat"] == 1
    assert (
        checkpoint["metadata"]["dataset_sha256"]
        == hashlib.sha256(dataset.read_bytes()).hexdigest()
    )
    assert checkpoint["timing"]["startup_ms"] >= 0
    workdir_files = {path.name for path in tmp_path.iterdir()}
    assert not any(name.endswith(".tmp") for name in workdir_files)

    resumed = _FakeSupervisor(
        responses=[
            lambda sup, job: _worker_reply(
                job,
                result=_eval_payload(emitted_uids=["DOC::article::2"]),
            )
        ]
    )
    _install_supervisor(monkeypatch, resumed)
    eval_research_agent.main(
        [
            "--dataset",
            str(dataset),
            "--arms",
            "agent",
            "--output",
            str(output),
            "--resume",
        ]
    )
    assert resumed.closed
    assert [job.question for job in resumed.jobs] == ["Question B?"]
    completed = json.loads(output.read_text(encoding="utf-8"))
    assert completed["state"] == "complete"
    assert len(completed["records"]) == 2
    assert [(record["case_id"], record["arm"]) for record in completed["records"]] == [
        ("case_a", "agent"),
        ("case_b", "agent"),
    ]


def test_resume_skips_completed_timeouts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = _write_v1_dataset(tmp_path, _v1_rows()[:2])
    output = tmp_path / "out.json"
    first_supervisor = _FakeSupervisor(
        responses=[
            lambda sup, job: _worker_reply(job, status="timeout", code="timeout")
        ]
    )
    _install_supervisor(monkeypatch, first_supervisor)
    eval_research_agent.main(
        [
            "--dataset",
            str(dataset),
            "--arms",
            "agent",
            "--limit",
            "1",
            "--output",
            str(output),
        ]
    )
    first = json.loads(output.read_text(encoding="utf-8"))
    assert first["state"] == "complete"
    assert len(first["records"]) == 1
    assert first["records"][0]["error_code"] == "timeout"
    assert first["records"][0]["input_tokens"] is None
    assert first["records"][0]["output_tokens"] is None
    assert first["records"][0]["usage_status"] == "unknown"

    resumed_supervisor = _FakeSupervisor(
        responses=[
            lambda sup, job: _worker_reply(
                job,
                result=_eval_payload(emitted_uids=["DOC::article::2"]),
            )
        ]
    )
    _install_supervisor(monkeypatch, resumed_supervisor)
    eval_research_agent.main(
        [
            "--dataset",
            str(dataset),
            "--arms",
            "agent",
            "--output",
            str(output),
            "--resume",
        ]
    )
    assert [job.question for job in resumed_supervisor.jobs] == ["Question B?"]
    resumed = json.loads(output.read_text(encoding="utf-8"))
    assert resumed["state"] == "complete"
    assert len(resumed["records"]) == 2
    timeout_records = [
        record for record in resumed["records"] if record["error_code"] == "timeout"
    ]
    assert len(timeout_records) == 1
    assert timeout_records[0]["case_id"] == "case_a"

    # Once every key is recorded, resume must not construct a supervisor.
    monkeypatch.setattr(eval_research_agent, "_build_supervisor", _fail_constructor)
    eval_research_agent.main(
        [
            "--dataset",
            str(dataset),
            "--arms",
            "agent",
            "--output",
            str(output),
            "--resume",
        ]
    )
    final = json.loads(output.read_text(encoding="utf-8"))
    assert final["state"] == "complete"
    assert len(final["records"]) == 2


def _legacy_artifact() -> dict[str, Any]:
    return {
        "dataset": "qa_dataset/research_agent_freeze_v1.jsonl",
        "dataset_sha256": V1_SHA256,
        "snapshot_docs": 12,
        "model": "deepseek-v4.1-flash",
        "provider": "opencode-go",
        "dataset_cases": 2,
        "limits": {
            "max_tool_calls": 8,
            "max_model_calls": 12,
            "timeout_seconds": 120.0,
            "max_output_tokens": 8192,
            "max_observation_chars": 24000,
        },
        "arms": {"agent": {"cases": 2}},
        "groups": {},
        "elapsed_seconds": 1.0,
        "cases": [
            {
                "case_id": "case_a",
                "group": "g1",
                "arm": "agent",
                "expected_status": "answered",
                "status": "answered",
                "stop_reason": "submitted",
                "error_code": None,
                "required_evidence_count": 1,
                "covered_evidence_count": 1,
                "claims_submitted": 1,
                "claims_supported": 1,
                "model_calls": 2,
                "tool_calls": 1,
                "input_tokens": 10,
                "output_tokens": 5,
                "elapsed_ms": 100,
                "used_amendments": True,
            },
            {
                "case_id": "case_b",
                "group": "g1",
                "arm": "agent",
                "expected_status": "answered",
                "status": "error",
                "stop_reason": "",
                "error_code": "timeout",
                "required_evidence_count": 1,
                "covered_evidence_count": 0,
                "claims_submitted": 0,
                "claims_supported": 0,
                "model_calls": 0,
                "tool_calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "elapsed_ms": 120000,
                "used_amendments": True,
            },
        ],
    }


def test_offline_summary_preserves_unknowns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _block_live_components(monkeypatch)
    source = tmp_path / "legacy.json"
    source.write_text(
        json.dumps(_legacy_artifact(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    before = source.read_bytes()
    output = tmp_path / "summary.json"

    eval_research_agent.main(["--summarize-only", str(source), "--output", str(output)])

    assert source.read_bytes() == before
    summary = json.loads(output.read_text(encoding="utf-8"))
    assert summary["schema_version"] == 2
    assert summary["state"] == "complete"
    assert summary["status"] == "complete"
    legacy_metrics = summary["legacy_metrics"]
    assert legacy_metrics["source_schema"] == "legacy"
    arm = legacy_metrics["arms"]["agent"]
    assert arm["cases"] == 2
    assert arm["errors"] == 1
    assert arm["timeouts"] == 1
    assert arm["answered_complete_cases"] is None
    assert arm["answered_complete_rate"] is None
    assert arm["status_correct_cases"] == 1
    assert arm["status_correct_rate"] == 0.5
    assert arm["clarification_correct_rate"] is None
    assert arm["abstention_correct_rate"] is None
    assert arm["usage_known_cases"] == 1
    assert arm["usage_unknown_cases"] == 1
    assert arm["usage_missing_cases"] == 1
    assert arm["total_input_tokens"] == 10
    assert arm["total_output_tokens"] == 5
    assert arm["avg_model_calls"] == 2
    assert arm["latency_ms_n"] == 2
    assert arm["latency_ms_p95"] == 120000
    assert summary["metadata"]["variant"] is None
    assert summary["metadata"]["repeat"] is None
    assert summary["metadata"]["order"] is None
    assert summary["metadata"]["code_version"] is None
    assert summary["metadata"]["code_hash"] is None
    timeout_record = next(
        record for record in summary["records"] if record["case_id"] == "case_b"
    )
    assert timeout_record["usage_status"] == "unknown"
    assert timeout_record["input_tokens"] is None
    assert timeout_record["output_tokens"] is None
    assert timeout_record["delivered_uids"] is None
    assert timeout_record["answered_complete"] is None


def test_offline_summary_reads_v2_artifact_without_touching_input(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _block_live_components(monkeypatch)
    artifact = _v2_artifact(
        variant="M",
        code_version="abc123",
        snapshot={"id": "snap-a", "documents": 12, "nodes": None, "edges": None},
        records=[
            _v2_record(
                case_id="case_a",
                arm="agent",
                status="answered",
                delivered_uids=["UID_A"],
                input_tokens=10,
                output_tokens=5,
                model_calls=1,
                tool_calls=0,
                elapsed_ms=100,
            )
        ],
    )
    source = tmp_path / "v2.json"
    source.write_text(json.dumps(artifact), encoding="utf-8")
    before = source.read_bytes()
    output = tmp_path / "v2-summary.json"
    eval_research_agent.main(["--summarize-only", str(source), "--output", str(output)])
    assert source.read_bytes() == before
    summary = json.loads(output.read_text(encoding="utf-8"))
    assert summary["schema_version"] == 2
    assert summary["source"]["schema"] == "v2"
    assert summary["legacy_metrics"]["source_schema"] == "v2"
    assert summary["legacy_metrics"]["arms"]["agent"]["cases"] == 1
    assert summary["metadata"]["variant"] == "M"


def test_offline_summary_rejects_missing_and_mixed_schema(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _block_live_components(monkeypatch)
    valid = _legacy_artifact()
    missing = dict(valid)
    del missing["cases"]
    missing_path = tmp_path / "missing.json"
    missing_path.write_text(json.dumps(missing), encoding="utf-8")

    mixed_with_version = tmp_path / "mixed-version.json"
    mixed_with_version.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "state": "complete",
                "status": "complete",
                "metadata": {},
                "records": [],
                "cases": [],
            }
        ),
        encoding="utf-8",
    )
    mixed_unversioned = tmp_path / "mixed-unversioned.json"
    mixed_unversioned.write_text(
        json.dumps({"records": [], "cases": []}), encoding="utf-8"
    )
    bad_record = _legacy_artifact()
    del bad_record["cases"][0]["elapsed_ms"]
    bad_record_path = tmp_path / "bad-record.json"
    bad_record_path.write_text(json.dumps(bad_record), encoding="utf-8")

    for source in (
        missing_path,
        mixed_with_version,
        mixed_unversioned,
        bad_record_path,
    ):
        output = tmp_path / f"{source.stem}-out.json"
        with pytest.raises(SystemExit):
            eval_research_agent.main(
                ["--summarize-only", str(source), "--output", str(output)]
            )
        assert not output.exists()


def _v2_record(
    *,
    case_id: str,
    arm: str,
    variant: str = "A0",
    repeat: int = 1,
    group: str = "g1",
    expected_status: str = "answered",
    status: str = "answered",
    stop_reason: str = "submitted",
    error_code: str | None = None,
    delivered_uids: list[str] | None = None,
    elapsed_ms: int = 100,
    model_calls: int | None = 1,
    tool_calls: int | None = 0,
    input_tokens: int | None = 10,
    output_tokens: int | None = 5,
    usage_status: str = "complete",
) -> dict[str, Any]:
    record = {
        "variant": variant,
        "repeat": repeat,
        "case_id": case_id,
        "group": group,
        "arm": arm,
        "expected_status": expected_status,
        "status": status,
        "stop_reason": stop_reason,
        "error_code": error_code,
        "delivered_uids": delivered_uids if delivered_uids is not None else ["UID_A"],
        "emitted_uids": delivered_uids if delivered_uids is not None else ["UID_A"],
        "claims_submitted": 1,
        "claims_supported": 1,
        "model_calls": model_calls,
        "tool_calls": tool_calls,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "usage_status": usage_status,
        "usage_missing_turns": 0 if usage_status == "complete" else 1,
        "elapsed_ms": elapsed_ms,
        "aspect_count": 1,
        "satisfied_aspect_count": 1 if delivered_uids else 0,
        "all_aspects_satisfied": bool(status == "answered" and delivered_uids),
        "answered_complete": bool(
            status == "answered"
            and delivered_uids
            and stop_reason not in {"partial_verification"}
        ),
        "status_correct": status == expected_status,
        "required_evidence_count": 1,
        "covered_evidence_count": 1 if delivered_uids else 0,
        "score": {
            "case_id": case_id,
            "expected_status": expected_status,
            "status": status,
            "status_correct": status == expected_status,
            "answered_complete": bool(status == "answered" and delivered_uids),
            "aspect_count": 1,
            "satisfied_aspect_count": 1 if delivered_uids else 0,
            "all_aspects_satisfied": bool(status == "answered" and delivered_uids),
            "aspect_satisfaction_rate": 1.0 if delivered_uids else 0.0,
            "delivered_uids": delivered_uids or [],
            "delivered_count": len(delivered_uids or []),
            "emitted_uids": delivered_uids or [],
            "emitted_count": len(delivered_uids or []),
        },
    }
    return record


def _v2_artifact(
    *,
    variant: str,
    code_version: str,
    snapshot: dict[str, Any],
    records: list[dict[str, Any]],
    repeat: int = 1,
    order: str = "rotate",
    state: str = "complete",
    dataset_sha256: str = "dataset-sha",
    model: str = "test-model",
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if config is None:
        config = {"limits": {"timeout_seconds": 120}, "embedding_model": "e"}
    metadata: dict[str, Any] = {
        "dataset": "qa_dataset/test.jsonl",
        "dataset_sha256": dataset_sha256,
        "variant": variant,
        "repeat": repeat,
        "order": order,
        "arms": sorted({record["arm"] for record in records}),
        "model": model,
        "provider": "opencode-go",
        "config": config,
        "snapshot": snapshot,
        "code_version": code_version,
        "code_hash": f"hash-{code_version}",
        "uv_lock_sha256": None,
        "review_requested": False,
    }
    metadata["fingerprint"] = eval_research_agent._fingerprint_hash(
        eval_research_agent._fingerprint_fields(metadata)
    )
    return {
        "schema_version": 2,
        "kind": "eval_run",
        "state": state,
        "status": state,
        "metadata": metadata,
        "records": records,
        "arms": {},
        "groups": {},
        "elapsed_seconds": 1.0,
    }


def test_pairing_rejects_mixed_snapshots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _block_live_components(monkeypatch)
    dir1 = tmp_path / "A0"
    dir2 = tmp_path / "B1"
    dir1.mkdir()
    dir2.mkdir()
    snapshot_a = {"id": "snap-a", "documents": 12, "nodes": None, "edges": None}
    snapshot_b = {"id": "snap-b", "documents": 12, "nodes": None, "edges": None}
    records_a = [
        _v2_record(case_id="case_a", arm="agent", variant="A0"),
        _v2_record(case_id="case_b", arm="agent", variant="A0"),
    ]
    records_b = [
        _v2_record(case_id="case_a", arm="agent", variant="B1"),
        _v2_record(case_id="case_b", arm="agent", variant="B1"),
    ]
    (dir1 / "r1.json").write_text(
        json.dumps(
            _v2_artifact(
                variant="A0", code_version="aaa", snapshot=snapshot_a, records=records_a
            )
        ),
        encoding="utf-8",
    )
    (dir2 / "r1.json").write_text(
        json.dumps(
            _v2_artifact(
                variant="B1", code_version="bbb", snapshot=snapshot_b, records=records_b
            )
        ),
        encoding="utf-8",
    )
    output = tmp_path / "paired.json"
    with pytest.raises(SystemExit):
        eval_research_agent.main(
            ["--compare", str(dir1), str(dir2), "--output", str(output)]
        )
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["compatible"] is False
    assert any("snapshot" in issue for issue in report["issues"])


def test_pairing_reports_missing_interrupted_and_usage_unknowns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _block_live_components(monkeypatch)
    dir1 = tmp_path / "A0"
    dir2 = tmp_path / "B1"
    dir1.mkdir()
    dir2.mkdir()
    snapshot = {"id": "snap-a", "documents": 12, "nodes": None, "edges": None}
    records_a = [
        _v2_record(case_id="case_a", arm="agent", variant="A0", elapsed_ms=100),
        _v2_record(
            case_id="case_b",
            arm="agent",
            variant="A0",
            status="error",
            stop_reason="",
            error_code="timeout",
            delivered_uids=[],
            elapsed_ms=120000,
            model_calls=None,
            tool_calls=None,
            input_tokens=None,
            output_tokens=None,
            usage_status="unknown",
        ),
        _v2_record(case_id="case_c", arm="one_shot", variant="A0"),
    ]
    records_b = [
        _v2_record(case_id="case_a", arm="agent", variant="B1", elapsed_ms=80),
        _v2_record(
            case_id="case_b",
            arm="agent",
            variant="B1",
            status="answered",
            elapsed_ms=50000,
        ),
    ]
    (dir1 / "r1.json").write_text(
        json.dumps(
            _v2_artifact(
                variant="A0",
                code_version="aaa",
                snapshot=snapshot,
                records=records_a,
                state="interrupted",
            )
        ),
        encoding="utf-8",
    )
    (dir2 / "r1.json").write_text(
        json.dumps(
            _v2_artifact(
                variant="B1",
                code_version="bbb",
                snapshot=snapshot,
                records=records_b,
            )
        ),
        encoding="utf-8",
    )
    output = tmp_path / "paired.json"
    with pytest.raises(SystemExit):
        eval_research_agent.main(
            ["--compare", str(dir1), str(dir2), "--output", str(output)]
        )
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["compatible"] is False
    assert report["missing_pairs"]
    assert report["interrupted_artifacts"]
    arm = report["arms"]["agent"]
    assert arm["dir1"]["timeouts"] == 1
    assert arm["dir1"]["usage_unknown_cases"] == 1
    assert arm["dir1"]["usage_missing_cases"] == 1
    assert arm["dir1"]["total_input_tokens"] == 10
    assert arm["dir2"]["latency_ms_n"] == 2
    paired = report["paired"]["arms"]["agent"]
    assert paired["pairs"] == 2
    assert paired["both_completed_pairs"] == 1
    assert paired["latency_ms_both_completed"]["n"] == 1
    assert paired["latency_ms_both_completed"]["dir1_median_ms"] == 100
    assert paired["latency_ms_both_completed"]["dir2_median_ms"] == 80
    assert paired["latency_ms_all"]["n"] == 2


def test_pairing_accepts_matching_metadata_across_code_versions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _block_live_components(monkeypatch)
    dir1 = tmp_path / "A0"
    dir2 = tmp_path / "B1"
    dir1.mkdir()
    dir2.mkdir()
    snapshot = {"id": "snap-a", "documents": 12, "nodes": None, "edges": None}
    records_a = [
        _v2_record(case_id="case_a", arm="agent", variant="A0", elapsed_ms=150),
        _v2_record(case_id="case_b", arm="agent", variant="A0", elapsed_ms=100),
    ]
    records_b = [
        _v2_record(case_id="case_a", arm="agent", variant="B1", elapsed_ms=120),
        _v2_record(case_id="case_b", arm="agent", variant="B1", elapsed_ms=80),
    ]
    (dir1 / "r1.json").write_text(
        json.dumps(
            _v2_artifact(
                variant="A0", code_version="aaa", snapshot=snapshot, records=records_a
            )
        ),
        encoding="utf-8",
    )
    (dir2 / "r1.json").write_text(
        json.dumps(
            _v2_artifact(
                variant="B1", code_version="bbb", snapshot=snapshot, records=records_b
            )
        ),
        encoding="utf-8",
    )
    output = tmp_path / "paired.json"
    eval_research_agent.main(
        ["--compare", str(dir1), str(dir2), "--output", str(output)]
    )
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["compatible"] is True
    assert report["issues"] == []
    assert report["missing_pairs"] == []
    assert report["interrupted_artifacts"] == []
    assert report["metadata"]["dir1"][0]["code_version"] == "aaa"
    assert report["metadata"]["dir2"][0]["code_version"] == "bbb"
    paired = report["paired"]["arms"]["agent"]
    assert paired["pairs"] == 2
    assert paired["both_completed_pairs"] == 2
    assert paired["latency_ms_both_completed"]["dir1_median_ms"] == 125
    assert paired["latency_ms_both_completed"]["dir2_median_ms"] == 100
    assert paired["latency_ms_both_completed"]["paired_delta_median_ms"] == -25
    assert paired["usage"]["dir1"]["usage_known_cases"] == 2


def test_review_is_excluded_from_timer_and_artifact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = _write_v1_dataset(tmp_path, _v1_rows()[:1])
    output = tmp_path / "out.json"
    clock = _FakeClock(100.0)
    canary = "CANARY_ANSWER_TEXT_DO_NOT_PERSIST"

    def execute(sup: _FakeSupervisor, job: Any) -> Any:
        clock.advance(0.1)
        return _worker_reply(
            job,
            result=_eval_payload(
                emitted_uids=["DOC::article::1"],
                review_result=_review_result(canary),
            ),
        )

    supervisor = _FakeSupervisor(responses=[execute], clock=clock)
    _install_supervisor(monkeypatch, supervisor)
    observed: dict[str, Any] = {}

    def review_callback(prompt: Any) -> dict[int, str]:
        artifact = json.loads(output.read_text(encoding="utf-8"))
        observed["placeholder_review"] = artifact["records"][0]["review"]
        observed["prompt"] = prompt
        assert not hasattr(prompt, "arm")
        assert not hasattr(prompt, "latency_ms")
        assert not hasattr(prompt, "variant")
        assert prompt.content is not None
        assert prompt.content["answer"] == canary
        assert prompt.delivered_uids == ("DOC::article::1",)
        assert prompt.aspects[0]["satisfied"] is True
        clock.advance(100.0)
        return {0: "correct"}

    eval_research_agent.main(
        [
            "--dataset",
            str(dataset),
            "--arms",
            "agent",
            "--review",
            "--output",
            str(output),
        ],
        clock=clock,
        review_callback=review_callback,
    )
    assert observed["placeholder_review"] == {
        "status": "unreviewed",
        "aspects": [{"index": 0, "code": "unreviewed"}],
    }
    artifact_text = output.read_text(encoding="utf-8")
    assert canary not in artifact_text
    artifact = json.loads(artifact_text)
    record = artifact["records"][0]
    assert record["review"] == {
        "status": "reviewed",
        "aspects": [{"index": 0, "code": "correct"}],
    }
    assert record["request_ms"] == record["elapsed_ms"] == 100
    assert artifact["timing"]["request_ms"] == 100
    assert artifact["timing"]["session_ms"] == 100
    assert artifact["timing"]["recovery_ms"] == 0
    assert "answer" not in record
    job = supervisor.jobs[0]
    assert job.review is True
    assert job.variant == "agent"
    assert job.history == []


def test_review_interruption_keeps_unreviewed_and_never_reruns_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = _write_v1_dataset(tmp_path, _v1_rows()[:1])
    output = tmp_path / "out.json"
    clock = _FakeClock(100.0)
    canary = "CANARY_INTERRUPTED_REVIEW"
    supervisor = _FakeSupervisor(
        responses=[
            lambda sup, job: _worker_reply(
                job,
                result=_eval_payload(
                    emitted_uids=["DOC::article::1"],
                    review_result=_review_result(canary),
                ),
            )
        ],
        clock=clock,
    )
    _install_supervisor(monkeypatch, supervisor)
    placeholder_seen: list[dict[str, Any]] = []

    def interrupt_review(prompt: Any) -> dict[int, str]:
        artifact = json.loads(output.read_text(encoding="utf-8"))
        placeholder_seen.append(artifact["records"][0]["review"])
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        eval_research_agent.main(
            [
                "--dataset",
                str(dataset),
                "--arms",
                "agent",
                "--review",
                "--output",
                str(output),
            ],
            clock=clock,
            review_callback=interrupt_review,
        )
    assert placeholder_seen == [
        {
            "status": "unreviewed",
            "aspects": [{"index": 0, "code": "unreviewed"}],
        }
    ]
    assert supervisor.closed
    interrupted = json.loads(output.read_text(encoding="utf-8"))
    assert interrupted["state"] == "interrupted"
    assert interrupted["records"][0]["review"]["status"] == "unreviewed"
    assert canary not in output.read_text(encoding="utf-8")

    monkeypatch.setattr(eval_research_agent, "_build_supervisor", _fail_constructor)
    eval_research_agent.main(
        [
            "--dataset",
            str(dataset),
            "--arms",
            "agent",
            "--review",
            "--output",
            str(output),
            "--resume",
        ],
        clock=clock,
        review_callback=interrupt_review,
    )
    resumed = json.loads(output.read_text(encoding="utf-8"))
    assert resumed["state"] == "complete"
    assert len(resumed["records"]) == 1
    assert resumed["records"][0]["review"] == {
        "status": "unreviewed",
        "aspects": [{"index": 0, "code": "unreviewed"}],
    }


def test_resume_rejects_changed_dataset_or_fingerprint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = _write_v1_dataset(tmp_path, _v1_rows()[:1])
    output = tmp_path / "out.json"
    supervisor = _FakeSupervisor(
        responses=[
            lambda sup, job: _worker_reply(
                job,
                result=_eval_payload(emitted_uids=["DOC::article::1"]),
            )
        ]
    )
    _install_supervisor(monkeypatch, supervisor)
    eval_research_agent.main(
        ["--dataset", str(dataset), "--arms", "agent", "--output", str(output)]
    )
    changed = _write_v1_dataset(
        tmp_path,
        [
            {
                **_v1_rows()[0],
                "question": "A changed question changes the dataset hash?",
            }
        ],
    )
    monkeypatch.setattr(eval_research_agent, "_build_supervisor", _fail_constructor)
    with pytest.raises(SystemExit):
        eval_research_agent.main(
            [
                "--dataset",
                str(changed),
                "--arms",
                "agent",
                "--output",
                str(output),
                "--resume",
            ]
        )


def test_supervisor_dispatches_all_arms_without_gold_and_records_ablation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = _write_v1_dataset(tmp_path, _v1_rows()[:1])
    output = tmp_path / "out.json"

    def respond(sup: _FakeSupervisor, job: Any) -> Any:
        if job.variant == "legacy_pipeline":
            return _worker_reply(job, result=_legacy_payload())
        return _worker_reply(
            job,
            result=_eval_payload(
                emitted_uids=["DOC::article::1"],
                claims_submitted=2,
                claims_supported=1,
                claims_emitted=1,
            ),
        )

    supervisor = _FakeSupervisor(responses=[respond, respond, respond, respond])
    _install_supervisor(monkeypatch, supervisor)
    eval_research_agent.main(
        [
            "--dataset",
            str(dataset),
            "--arms",
            "legacy_pipeline,one_shot,agent,agent_no_amendments",
            "--order",
            "forward",
            "--output",
            str(output),
        ]
    )
    assert supervisor.started and supervisor.closed
    assert [job.variant for job in supervisor.jobs] == [
        "legacy_pipeline",
        "one_shot",
        "agent",
        "agent_no_amendments",
    ]
    session_ids = [job.session_id for job in supervisor.jobs]
    assert len(set(session_ids)) == 4
    assert all("case_a" not in session_id for session_id in session_ids)
    for job in supervisor.jobs:
        assert job.kind == "eval"
        assert job.question == "Question A?"
        assert job.history == []
        assert job.review is False
        dumped_keys = set(job.model_dump().keys())
        assert "case_id" not in dumped_keys
        assert "required_evidence" not in dumped_keys
        assert "gold" not in dumped_keys

    artifact = json.loads(output.read_text(encoding="utf-8"))
    records = {record["arm"]: record for record in artifact["records"]}
    legacy = records["legacy_pipeline"]
    assert legacy["retrieved_uids"] == ["DOC::article::1"]
    assert legacy["nonempty_generation"] is True
    assert legacy["delivered_uids"] is None
    assert legacy["emitted_uids"] is None
    assert legacy["claims_submitted"] is None
    assert legacy["claims_supported"] is None
    assert legacy["support_applicable"] is False
    assert legacy["score_applicable"] is False
    assert not any("used_amendments" in record for record in records.values())
    assert records["agent_no_amendments"]["ablation_version"] == 2
    assert records["agent"]["ablation_version"] is None
    for arm in ("one_shot", "agent", "agent_no_amendments"):
        record = records[arm]
        assert record["delivered_uids"] == ["DOC::article::1"]
        assert record["claims_submitted"] == 2
        assert record["claims_supported"] == 1
        assert record["claims_emitted"] == 1
        assert record["answered_complete"] is True
        assert record["metrics"]["uids"]["emitted"] == ["DOC::article::1"]
    assert artifact["arms"]["agent"]["claims_submitted"] == 2
    assert artifact["arms"]["agent"]["claims_supported"] == 1


def test_supervisor_waits_after_timeout_recovery_and_records_timing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = _write_v1_dataset(tmp_path, _v1_rows()[:2])
    output = tmp_path / "out.json"
    clock = _FakeClock(100.0)

    def timeout_then_recover(sup: _FakeSupervisor, job: Any) -> Any:
        clock.advance(0.1)
        sup.state_value = "recovering"
        sup.set_generation(2)
        return _worker_reply(job, status="timeout", code="timeout", generation=1)

    def success(sup: _FakeSupervisor, job: Any) -> Any:
        clock.advance(0.1)
        return _worker_reply(
            job,
            result=_eval_payload(emitted_uids=["DOC::article::2"]),
            generation=2,
        )

    def wait_hook(sup: _FakeSupervisor) -> None:
        if sup.state_value == "recovering":
            clock.advance(0.5)

    supervisor = _FakeSupervisor(responses=[timeout_then_recover, success], clock=clock)
    supervisor.on_wait_ready = wait_hook
    _install_supervisor(monkeypatch, supervisor)
    eval_research_agent.main(
        [
            "--dataset",
            str(dataset),
            "--arms",
            "agent",
            "--order",
            "forward",
            "--output",
            str(output),
        ],
        clock=clock,
    )
    assert len(supervisor.wait_ready_calls) == 2
    assert [job.generation for job in supervisor.jobs] == [1, 2]
    artifact = json.loads(output.read_text(encoding="utf-8"))
    assert artifact["state"] == "complete"
    assert len(artifact["records"]) == 2
    assert artifact["records"][0]["error_code"] == "timeout"
    assert artifact["records"][0]["request_ms"] == 100
    assert artifact["records"][1]["request_ms"] == 100
    assert artifact["timing"]["startup_ms"] == 0
    assert artifact["timing"]["recovery_ms"] >= 500
    assert artifact["timing"]["request_ms"] >= 200
    assert artifact["timing"]["session_ms"] >= 700


def test_supervisor_readiness_failure_marks_interrupted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = _write_v1_dataset(tmp_path, _v1_rows()[:2])
    output = tmp_path / "out.json"
    clock = _FakeClock(100.0)

    def timeout_then_recover(sup: _FakeSupervisor, job: Any) -> Any:
        sup.state_value = "recovering"
        sup.set_generation(2)
        return _worker_reply(job, status="timeout", code="timeout", generation=1)

    supervisor = _FakeSupervisor(
        responses=[timeout_then_recover],
        clock=clock,
        wait_ready_results=[True, False],
    )
    _install_supervisor(monkeypatch, supervisor)
    with pytest.raises(SystemExit):
        eval_research_agent.main(
            [
                "--dataset",
                str(dataset),
                "--arms",
                "agent",
                "--order",
                "forward",
                "--output",
                str(output),
            ],
            clock=clock,
        )
    assert supervisor.closed
    assert len(supervisor.jobs) == 1
    artifact = json.loads(output.read_text(encoding="utf-8"))
    assert artifact["state"] == "interrupted"
    assert len(artifact["records"]) == 1
    assert artifact["records"][0]["error_code"] == "timeout"


def test_supervisor_startup_failure_marks_interrupted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = _write_v1_dataset(tmp_path, _v1_rows()[:1])
    output = tmp_path / "out.json"
    supervisor = _FakeSupervisor(wait_ready_results=[False])
    _install_supervisor(monkeypatch, supervisor)
    with pytest.raises(SystemExit):
        eval_research_agent.main(
            [
                "--dataset",
                str(dataset),
                "--arms",
                "agent",
                "--output",
                str(output),
            ]
        )
    assert supervisor.started and supervisor.closed
    assert supervisor.jobs == []
    artifact = json.loads(output.read_text(encoding="utf-8"))
    assert artifact["state"] == "interrupted"
    assert artifact["records"] == []


def test_live_probe_verifies_snapshot_and_updates_db_counts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = _snapshot_fixture(tmp_path / "snap", documents=1)
    dataset = _write_v1_dataset(tmp_path, _v1_rows()[:1])
    output = tmp_path / "out.json"
    expected_snapshot = eval_research_agent.verify_manifest_snapshot(
        fixture["data_dir"]
    )
    probe_status = {
        "documents": 3,
        "retrieval_nodes": 2,
        "node_counts": {"Document": 3, "Article": 1, "Clause": 1, "Point": 0},
        "relationship_counts": {"HAS_ARTICLE": 1, "AMENDS": 1},
        "documents_loaded": expected_snapshot["documents_loaded"],
        "empty_reference_documents": expected_snapshot[
            "documents_empty_reference_expected"
        ],
        "document_identity_digest": expected_snapshot["document_identity_digest"],
        "empty_reference_document_identities_digest": expected_snapshot[
            "empty_reference_document_identities_digest"
        ],
        "provision_identity_digest": expected_snapshot["provision_identity_digest"],
        "amendment_relation_digest": expected_snapshot["amendment_relation_digest"],
    }

    def respond(sup: _FakeSupervisor, job: Any) -> Any:
        if job.kind == "probe":
            return _worker_reply(job, result=probe_status)
        return _worker_reply(
            job,
            result=_eval_payload(emitted_uids=["DOC::article::1"]),
        )

    supervisor = _FakeSupervisor(responses=[respond, respond])
    _install_supervisor(monkeypatch, supervisor)
    monkeypatch.setenv("NEO4J_URI", "bolt://example.invalid")
    eval_research_agent.main(
        [
            "--dataset",
            str(dataset),
            "--arms",
            "agent",
            "--output",
            str(output),
        ],
        data_dir=fixture["data_dir"],
    )
    assert [job.kind for job in supervisor.jobs] == ["probe", "eval"]
    assert supervisor.jobs[0].question is None
    assert supervisor.jobs[0].variant is None
    assert supervisor.jobs[0].snapshot_probe is True
    assert supervisor.jobs[1].snapshot_probe is False
    artifact = json.loads(output.read_text(encoding="utf-8"))
    snapshot = artifact["metadata"]["snapshot"]
    assert snapshot["verification"]["live"] == "verified"
    assert snapshot["db"]["documents_total"] == 3
    assert snapshot["db"]["documents_loaded"] == 1
    assert snapshot["db"]["documents_empty_reference"] == 2
    assert artifact["snapshot_docs"] == 1

    mismatch_output = tmp_path / "mismatch.json"
    supervisor2 = _FakeSupervisor(
        responses=[
            lambda sup, job: _worker_reply(
                job,
                result={
                    **probe_status,
                    "documents": 0,
                    "node_counts": {
                        "Document": 0,
                        "Article": 1,
                        "Clause": 1,
                        "Point": 0,
                    },
                },
            )
        ]
    )
    _install_supervisor(monkeypatch, supervisor2)
    monkeypatch.setenv("NEO4J_URI", "bolt://example.invalid")
    with pytest.raises(SystemExit):
        eval_research_agent.main(
            [
                "--dataset",
                str(dataset),
                "--arms",
                "agent",
                "--output",
                str(mismatch_output),
            ],
            data_dir=fixture["data_dir"],
        )
    assert supervisor2.closed
    artifact2 = json.loads(mismatch_output.read_text(encoding="utf-8"))
    assert artifact2["state"] == "interrupted"
    assert artifact2["records"] == []


def test_live_probe_without_identity_is_unavailable_not_verified(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import neo4j

    fixture = _snapshot_fixture(tmp_path / "snap", documents=1)
    dataset = _write_v1_dataset(tmp_path, _v1_rows()[:1])
    output = tmp_path / "out.json"
    counts_only_probe = {
        "documents": 3,
        "retrieval_nodes": 2,
        "node_counts": {"Document": 3, "Article": 1, "Clause": 1, "Point": 0},
        "relationship_counts": {"HAS_ARTICLE": 1, "AMENDS": 1},
    }
    driver_calls: list[str] = []

    def fail_driver(*args: Any, **kwargs: Any) -> Any:
        driver_calls.append("driver")
        raise AssertionError("parent must not open a Neo4j driver")

    monkeypatch.setattr(neo4j.GraphDatabase, "driver", fail_driver)

    def respond(sup: _FakeSupervisor, job: Any) -> Any:
        if job.kind == "probe":
            assert job.snapshot_probe is True
            return _worker_reply(job, result=counts_only_probe)
        return _worker_reply(
            job,
            result=_eval_payload(emitted_uids=["DOC::article::1"]),
        )

    supervisor = _FakeSupervisor(responses=[respond, respond])
    _install_supervisor(monkeypatch, supervisor)
    monkeypatch.setenv("NEO4J_URI", "bolt://example.invalid")
    eval_research_agent.main(
        [
            "--dataset",
            str(dataset),
            "--arms",
            "agent",
            "--output",
            str(output),
        ],
        data_dir=fixture["data_dir"],
    )
    artifact = json.loads(output.read_text(encoding="utf-8"))
    snapshot = artifact["metadata"]["snapshot"]
    assert snapshot["verification"]["live"] == "unavailable"
    assert snapshot["verification"]["live_reason"] == "snapshot_identity_unavailable"
    assert snapshot["db"] is None
    assert [job.kind for job in supervisor.jobs] == ["probe", "eval"]
    assert supervisor.jobs[0].snapshot_probe is True
    assert driver_calls == []
    assert not hasattr(eval_research_agent, "_query_live_snapshot_identity")
    assert artifact["state"] == "complete"


def test_probe_timeout_marks_unavailable_and_waits_for_recovery_before_eval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import neo4j

    fixture = _snapshot_fixture(tmp_path / "snap", documents=1)
    dataset = _write_v1_dataset(tmp_path, _v1_rows()[:1])
    output = tmp_path / "out.json"
    driver_calls: list[str] = []

    def fail_driver(*args: Any, **kwargs: Any) -> Any:
        driver_calls.append("driver")
        raise AssertionError("parent must not open a Neo4j driver")

    monkeypatch.setattr(neo4j.GraphDatabase, "driver", fail_driver)

    def probe_timeout(sup: _FakeSupervisor, job: Any) -> Any:
        assert job.kind == "probe"
        assert job.snapshot_probe is True
        sup.state_value = "recovering"
        sup.set_generation(2)
        return _worker_reply(job, status="timeout", code="timeout", generation=1)

    def eval_success(sup: _FakeSupervisor, job: Any) -> Any:
        assert job.snapshot_probe is False
        return _worker_reply(
            job,
            result=_eval_payload(emitted_uids=["DOC::article::1"]),
            generation=2,
        )

    supervisor = _FakeSupervisor(responses=[probe_timeout, eval_success])
    _install_supervisor(monkeypatch, supervisor)
    monkeypatch.setenv("NEO4J_URI", "bolt://example.invalid")
    eval_research_agent.main(
        [
            "--dataset",
            str(dataset),
            "--arms",
            "agent",
            "--output",
            str(output),
        ],
        data_dir=fixture["data_dir"],
    )
    assert supervisor.closed
    assert len(supervisor.wait_ready_calls) == 2
    assert [job.kind for job in supervisor.jobs] == ["probe", "eval"]
    assert [job.generation for job in supervisor.jobs] == [1, 2]
    artifact = json.loads(output.read_text(encoding="utf-8"))
    snapshot = artifact["metadata"]["snapshot"]
    assert snapshot["verification"]["live"] == "unavailable"
    assert snapshot["verification"]["live_reason"] == "probe_timeout"
    assert snapshot["db"] is None
    assert artifact["state"] == "complete"
    assert len(artifact["records"]) == 1
    assert driver_calls == []


def test_eval_uses_shared_snapshot_identity_digest_helpers() -> None:
    import legal_scraper.research_agent.snapshot_identity as snapshot_identity

    assert (
        eval_research_agent.canonical_json_sha256
        is snapshot_identity.canonical_json_sha256
    )
    assert (
        eval_research_agent.build_snapshot_identity
        is snapshot_identity.build_snapshot_identity
    )
    assert not hasattr(eval_research_agent, "_query_live_snapshot_identity")
    assert (
        "GraphDatabase"
        not in open(eval_research_agent.__file__, encoding="utf-8").read()
    )


def test_failed_job_with_review_does_not_inflate_recovery_ms(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = _write_v1_dataset(tmp_path, _v1_rows()[:3])
    output = tmp_path / "out.json"
    clock = _FakeClock(100.0)

    def failed_job(sup: _FakeSupervisor, job: Any) -> Any:
        clock.advance(0.1)
        return _worker_reply(job, status="failure", code="rate_limited")

    def timeout_then_recover(sup: _FakeSupervisor, job: Any) -> Any:
        clock.advance(0.1)
        sup.state_value = "recovering"
        sup.set_generation(2)
        return _worker_reply(job, status="timeout", code="timeout", generation=1)

    def success(sup: _FakeSupervisor, job: Any) -> Any:
        clock.advance(0.1)
        return _worker_reply(
            job,
            result=_eval_payload(
                status="clarification",
                stop_reason="clarification_requested",
                emitted_uids=[],
                claims_submitted=0,
                claims_supported=0,
                claims_emitted=0,
            ),
            generation=2,
        )

    supervisor = _FakeSupervisor(
        responses=[failed_job, timeout_then_recover, success], clock=clock
    )

    def wait_hook(sup: _FakeSupervisor) -> None:
        if sup.state_value == "recovering":
            clock.advance(0.5)

    supervisor.on_wait_ready = wait_hook
    _install_supervisor(monkeypatch, supervisor)
    review_calls = 0

    def review_callback(prompt: Any) -> dict[Any, str]:
        nonlocal review_calls
        if review_calls == 0:
            clock.advance(100.0)
        review_calls += 1
        return {}

    eval_research_agent.main(
        [
            "--dataset",
            str(dataset),
            "--arms",
            "agent",
            "--order",
            "forward",
            "--review",
            "--output",
            str(output),
        ],
        clock=clock,
        review_callback=review_callback,
    )
    artifact = json.loads(output.read_text(encoding="utf-8"))
    assert len(supervisor.jobs) == 3
    assert len(supervisor.wait_ready_calls) == 2
    assert [record["error_code"] for record in artifact["records"]] == [
        "rate_limited",
        "timeout",
        None,
    ]
    assert artifact["timing"]["recovery_ms"] == 500
    assert artifact["timing"]["request_ms"] == 300
    assert artifact["timing"]["session_ms"] == 800


def test_code_metadata_hashes_runtime_modules_and_excludes_docs_tests(
    tmp_path: Path,
) -> None:
    root = tmp_path / "repo"
    (root / "scripts").mkdir(parents=True)
    package = root / "src" / "legal_scraper" / "research_agent"
    package.mkdir(parents=True)
    (root / "scripts" / "eval_research_agent.py").write_text(
        "eval script v1\n", encoding="utf-8"
    )
    required_modules = (
        "contracts.py",
        "loop.py",
        "one_shot.py",
        "metrics.py",
        "supervisor.py",
        "worker.py",
        "graph_tools.py",
        "observations.py",
        "evidence.py",
        "eval_runtime.py",
        "opencode_go.py",
    )
    for name in required_modules:
        (package / name).write_text(f"{name} v1\n", encoding="utf-8")
    (root / "src" / "legal_scraper" / "research_agent_scoring.py").write_text(
        "scoring v1\n", encoding="utf-8"
    )
    (root / "docs").mkdir()
    (root / "docs" / "evaluation.md").write_text("docs v1\n", encoding="utf-8")
    (root / "tests").mkdir()
    (root / "tests" / "test_eval.py").write_text("tests v1\n", encoding="utf-8")

    first = eval_research_agent._code_metadata(root)
    hash_files = set(first["code_hash_files"])
    assert "scripts/eval_research_agent.py" in hash_files
    for name in required_modules:
        assert f"src/legal_scraper/research_agent/{name}" in hash_files
    assert "src/legal_scraper/research_agent_scoring.py" in hash_files
    assert "docs/evaluation.md" not in hash_files
    assert "tests/test_eval.py" not in hash_files
    assert len(first["code_hash"]) == 64
    assert first["code_hash"][:12] in first["code_version"]
    assert first["git_commit"] is None

    (package / "loop.py").write_text("loop changed\n", encoding="utf-8")
    changed = eval_research_agent._code_metadata(root)
    assert changed["code_hash"] != first["code_hash"]
    assert changed["code_version"] != first["code_version"]

    (root / "docs" / "evaluation.md").write_text("docs changed\n", encoding="utf-8")
    (root / "tests" / "test_eval.py").write_text("tests changed\n", encoding="utf-8")
    docs_changed = eval_research_agent._code_metadata(root)
    assert docs_changed["code_hash"] == changed["code_hash"]
    assert docs_changed["code_version"] == changed["code_version"]

    real_metadata = eval_research_agent._code_metadata()
    real_files = set(real_metadata["code_hash_files"])
    assert "scripts/eval_research_agent.py" in real_files
    for name in required_modules:
        assert f"src/legal_scraper/research_agent/{name}" in real_files


def test_run_uses_derived_snapshot_docs_not_hardcoded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = _snapshot_fixture(tmp_path / "snap", documents=1)
    dataset = _write_v1_dataset(tmp_path, _v1_rows()[:1])
    output = tmp_path / "out.json"
    supervisor = _FakeSupervisor(
        responses=[
            lambda sup, job: _worker_reply(
                job,
                result=_eval_payload(emitted_uids=["DOC::article::1"]),
            )
        ]
    )
    _install_supervisor(monkeypatch, supervisor)
    eval_research_agent.main(
        [
            "--dataset",
            str(dataset),
            "--arms",
            "agent",
            "--output",
            str(output),
        ],
        data_dir=fixture["data_dir"],
    )
    artifact = json.loads(output.read_text(encoding="utf-8"))
    assert artifact["snapshot_docs"] == 1
    assert artifact["metadata"]["snapshot"]["documents_loaded"] == 1
    assert artifact["metadata"]["snapshot"]["db"] is None
    assert artifact["metadata"]["snapshot"]["verification"]["live"] == "skipped"


def _eval_runtime_module() -> Any:
    import legal_scraper.research_agent.eval_runtime as module

    return module


class _FailingMetrics:
    def start(self, phase: str, *, tool: str | None = None) -> int:
        return 7

    def end(self, span_id: int, *, code: str, **fields: object) -> None:
        raise RuntimeError("metrics backend failed")


class _FakeLegacyProvider:
    def __init__(self, turn: Any, clock: Any | None = None) -> None:
        self.turn = turn
        self.clock = clock
        self.calls: list[dict[str, Any]] = []

    def complete(self, messages: Any, tools: Any, **kwargs: Any) -> Any:
        self.calls.append({"messages": messages, "tools": tools, **kwargs})
        if self.clock is not None:
            self.clock[0] += 2.0
        if isinstance(self.turn, BaseException):
            raise self.turn
        return self.turn


def _turn(
    content: str | None = "Câu trả lời legacy.",
    *,
    usage_reported: bool = True,
    input_tokens: int = 12,
    output_tokens: int = 7,
) -> Any:
    from legal_scraper.research_agent.opencode_go import ModelTurn

    return ModelTurn(
        assistant_message={"role": "assistant", "content": content},
        action=None,
        arguments=None,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        usage_reported=usage_reported,
    )


def _retrieval():
    from types import SimpleNamespace

    return SimpleNamespace(
        final_results=[
            SimpleNamespace(uid="DOC::article::1"),
            SimpleNamespace(uid="DOC::article::2"),
            SimpleNamespace(uid="DOC::article::1"),
        ],
        context_str="[context]",
    )


def test_eval_runtime_legacy_uses_deadline_usage_and_retrieved_uids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from legal_scraper.research_agent.loop import AgentLimits
    from legal_scraper.research_agent.metrics import RunMetrics

    runtime = _eval_runtime_module()
    now = [100.0]

    def clock() -> float:
        return now[0]

    retrieval_calls: list[dict[str, Any]] = []

    def fake_retrieve(**kwargs: Any) -> Any:
        retrieval_calls.append(kwargs)
        return _retrieval()

    monkeypatch.setattr(runtime, "retrieve_and_build_context", fake_retrieve)
    provider = _FakeLegacyProvider(
        _turn(
            "Nội dung trả lời.", usage_reported=True, input_tokens=12, output_tokens=7
        )
    )
    metrics = RunMetrics(generation=1, request_id="req_legacy", clock=clock)
    limits = AgentLimits(clock=clock)
    embedder = object()
    reranker = object()

    outcome = runtime.run_eval_variant(
        "legacy_pipeline",
        question="Câu hỏi tham chiếu?",
        history=[],
        session_id="session-ok",
        embedder=embedder,
        reranker=reranker,
        provider=provider,
        toolbox=object(),
        limits=limits,
        metrics=metrics,
        deadline_at=100.25,
    )

    assert retrieval_calls == [
        {
            "embedder": embedder,
            "reranker": reranker,
            "query": "Câu hỏi tham chiếu?",
            "decompose": False,
        }
    ]
    assert len(provider.calls) == 1
    assert provider.calls[0]["timeout_seconds"] == 0.25
    assert provider.calls[0]["session_id"] == "session-ok"
    assert provider.calls[0]["temperature"] == 0.1
    payload = outcome.result
    assert payload["status"] == "answered"
    assert payload["stop_reason"] == "legacy_generation"
    assert payload["nonempty_generation"] is True
    assert payload["retrieved_uids"] == ["DOC::article::1", "DOC::article::2"]
    assert payload["retrieved_evidence_items"] == 3
    assert payload["usage"]["model_calls"] == 1
    assert payload["usage"]["tool_calls"] == 0
    assert payload["usage"]["input_tokens"] == 12
    assert payload["usage"]["output_tokens"] == 7
    assert payload["usage"]["usage_status"] == "complete"
    assert payload["claims_submitted"] is None
    assert payload["claims_supported"] is None
    assert outcome.agent_result is not None
    assert outcome.agent_result.answer == "Nội dung trả lời."
    snapshot = metrics.snapshot()
    assert snapshot["model_started"] == 1
    assert snapshot["usage"]["input_tokens"] == 12
    assert snapshot["usage"]["output_tokens"] == 7
    assert snapshot["usage"]["completeness"] == "complete"


def test_eval_runtime_metrics_failure_on_success_propagates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from legal_scraper.research_agent.loop import AgentLimits

    runtime = _eval_runtime_module()
    monkeypatch.setattr(
        runtime, "retrieve_and_build_context", lambda **kwargs: _retrieval()
    )
    provider = _FakeLegacyProvider(_turn())

    with pytest.raises(RuntimeError, match="metrics backend failed"):
        runtime.run_eval_variant(
            "legacy_pipeline",
            question="Câu hỏi?",
            history=[],
            session_id="session-metrics-error",
            embedder=object(),
            reranker=object(),
            provider=provider,
            toolbox=object(),
            limits=AgentLimits(clock=lambda: 1.0),
            metrics=_FailingMetrics(),
            deadline_at=10.0,
        )


def test_eval_runtime_metrics_failure_during_provider_error_preserves_original(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from legal_scraper.research_agent.loop import AgentLimits

    runtime = _eval_runtime_module()
    monkeypatch.setattr(
        runtime, "retrieve_and_build_context", lambda **kwargs: _retrieval()
    )
    failure = RuntimeError("provider failed")
    provider = _FakeLegacyProvider(failure)

    with pytest.raises(RuntimeError) as caught:
        runtime.run_eval_variant(
            "legacy_pipeline",
            question="Câu hỏi?",
            history=[],
            session_id="session-metrics-provider-error",
            embedder=object(),
            reranker=object(),
            provider=provider,
            toolbox=object(),
            limits=AgentLimits(clock=lambda: 1.0),
            metrics=_FailingMetrics(),
            deadline_at=10.0,
        )

    assert caught.value is failure
    assert "metrics recording failed during error handling: RuntimeError" in (
        caught.value.__notes__
    )


def test_eval_runtime_metrics_failure_during_timeout_preserves_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from legal_scraper.research_agent.loop import AgentLimits, AgentTimeoutError

    runtime = _eval_runtime_module()
    monkeypatch.setattr(
        runtime, "retrieve_and_build_context", lambda **kwargs: _retrieval()
    )
    now = [10.0]
    provider = _FakeLegacyProvider(_turn(), clock=now)
    limits = AgentLimits(clock=lambda: now[0])

    with pytest.raises(AgentTimeoutError) as caught:
        runtime.run_eval_variant(
            "legacy_pipeline",
            question="Câu hỏi?",
            history=[],
            session_id="session-metrics-timeout",
            embedder=object(),
            reranker=object(),
            provider=provider,
            toolbox=object(),
            limits=limits,
            metrics=_FailingMetrics(),
            deadline_at=11.0,
        )

    assert "metrics recording failed during error handling: RuntimeError" in (
        caught.value.__notes__
    )


def test_eval_runtime_legacy_unknown_usage_is_not_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from legal_scraper.research_agent.loop import AgentLimits
    from legal_scraper.research_agent.metrics import RunMetrics

    runtime = _eval_runtime_module()
    monkeypatch.setattr(
        runtime,
        "retrieve_and_build_context",
        lambda **kwargs: _retrieval(),
    )
    provider = _FakeLegacyProvider(
        _turn(
            "Nội dung.",
            usage_reported=False,
            input_tokens=999,
            output_tokens=999,
        )
    )
    metrics = RunMetrics(generation=1, request_id="req_unknown", clock=lambda: 1.0)
    outcome = runtime.run_eval_variant(
        "legacy_pipeline",
        question="Câu hỏi?",
        history=[],
        session_id="session-unknown",
        embedder=object(),
        reranker=object(),
        provider=provider,
        toolbox=object(),
        limits=AgentLimits(clock=lambda: 1.0),
        metrics=metrics,
        deadline_at=2.0,
    )
    usage = outcome.result["usage"]
    assert usage["usage_status"] == "unknown"
    assert usage["input_tokens"] is None
    assert usage["output_tokens"] is None
    assert usage["usage_missing_turns"] == 1
    snapshot = metrics.snapshot()
    assert snapshot["usage"]["completeness"] == "unknown"
    assert snapshot["usage"]["input_tokens"] is None
    assert snapshot["usage"]["output_tokens"] is None


def test_eval_runtime_legacy_respects_deadline_before_and_after_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from legal_scraper.research_agent.loop import AgentLimits, AgentTimeoutError

    runtime = _eval_runtime_module()
    now = [10.0]

    def retrieve_advances(**kwargs: Any) -> Any:
        now[0] = 10.5
        return _retrieval()

    monkeypatch.setattr(runtime, "retrieve_and_build_context", retrieve_advances)
    provider = _FakeLegacyProvider(_turn())
    with pytest.raises(AgentTimeoutError):
        runtime.run_eval_variant(
            "legacy_pipeline",
            question="Câu hỏi?",
            history=[],
            session_id="session-deadline",
            embedder=object(),
            reranker=object(),
            provider=provider,
            toolbox=object(),
            limits=AgentLimits(clock=lambda: now[0]),
            metrics=None,
            deadline_at=10.25,
        )
    assert provider.calls == []

    now[0] = 10.0
    monkeypatch.setattr(
        runtime, "retrieve_and_build_context", lambda **kwargs: _retrieval()
    )
    advancing_provider = _FakeLegacyProvider(_turn(), clock=now)
    with pytest.raises(AgentTimeoutError):
        runtime.run_eval_variant(
            "legacy_pipeline",
            question="Câu hỏi?",
            history=[],
            session_id="session-deadline2",
            embedder=object(),
            reranker=object(),
            provider=advancing_provider,
            toolbox=object(),
            limits=AgentLimits(clock=lambda: now[0]),
            metrics=None,
            deadline_at=10.25,
        )
    assert len(advancing_provider.calls) == 1


def test_eval_runtime_one_shot_delegates_to_shared_run_one_shot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from legal_scraper.research_agent.contracts import AgentResult, Usage

    runtime = _eval_runtime_module()
    shared_result = AgentResult(
        status="answered",
        answer="Câu trả lời one-shot.",
        claims=[],
        evidence=[],
        trace=[],
        stop_reason="submitted",
        usage=Usage(
            model_calls=1, tool_calls=1, input_tokens=3, output_tokens=2, elapsed_ms=4
        ),
    )
    calls: list[dict[str, Any]] = []

    def fake_run_one_shot(
        question: str,
        model: Any,
        tools: Any,
        limits: Any,
        *,
        session_id: str,
        metrics: Any,
        deadline_at: float,
    ) -> AgentResult:
        calls.append(
            {
                "question": question,
                "model": model,
                "tools": tools,
                "limits": limits,
                "session_id": session_id,
                "metrics": metrics,
                "deadline_at": deadline_at,
            }
        )
        return shared_result

    monkeypatch.setattr(runtime, "_load_run_one_shot", lambda: fake_run_one_shot)
    provider = object()
    toolbox = object()
    limits = object()
    metrics = object()
    result = runtime.run_eval_variant(
        "one_shot",
        question="Câu hỏi one-shot?",
        history=[],
        session_id="session-one-shot",
        embedder=object(),
        reranker=object(),
        provider=provider,
        toolbox=toolbox,
        limits=limits,
        metrics=metrics,
        deadline_at=123.5,
    )
    assert result is shared_result
    assert calls == [
        {
            "question": "Câu hỏi one-shot?",
            "model": provider,
            "tools": toolbox,
            "limits": limits,
            "session_id": "session-one-shot",
            "metrics": metrics,
            "deadline_at": 123.5,
        }
    ]
    with pytest.raises(ValueError):
        runtime.run_eval_variant(
            "not_an_arm",
            question="?",
            history=[],
            session_id="s",
            embedder=object(),
            reranker=object(),
            provider=object(),
            toolbox=object(),
            limits=limits,
            metrics=metrics,
            deadline_at=1.0,
        )


def _normalized_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _snapshot_fixture(
    tmp_path: Path,
    *,
    documents: int = 1,
    with_amendment: bool = True,
) -> dict[str, Any]:
    data_dir = tmp_path / "data"
    parsed_dir = data_dir / "parsed"
    amendments_dir = data_dir / "amendments"
    parsed_dir.mkdir(parents=True)
    amendments_dir.mkdir(parents=True)
    rows: list[dict[str, str]] = []
    for index in range(documents):
        doc_id = f"doc-{index:02d}"
        number = f"10{index}/2024/NĐ-CP"
        parsed = {
            "doc_stem": doc_id,
            "nodes": {
                "document": {
                    "doc_guid": doc_id,
                    "doc_identity": number,
                    "doc_name": f"Document {index}",
                },
                "articles": [{"number": "1", "content": "Article one content"}],
                "clauses": [
                    {
                        "number": "1",
                        "parent_article": "1",
                        "content": "Clause one content",
                    }
                ],
                "points": [],
                "related_documents": [
                    {"doc_guid": "ref-99", "doc_identity": "99/2020/QH14"},
                    {"doc_guid": "ref-98", "doc_identity": "98/2020/QH14"},
                ],
            },
            "relationships": [
                {
                    "type": "HAS_ARTICLE",
                    "from_id": number,
                    "to_id": f"{number}::article::1",
                }
            ],
        }
        parsed_path = parsed_dir / f"{doc_id}.json"
        parsed_path.write_text(
            json.dumps(parsed, ensure_ascii=False, sort_keys=True), encoding="utf-8"
        )
        row = {
            "document_id": doc_id,
            "document_number": number,
            "parsed_path": f"data/parsed/{doc_id}.json",
            "parsed_sha256": _normalized_sha(parsed_path),
            "amendment_path": "",
            "amendment_sha256": "",
        }
        if with_amendment and index == 0:
            amendment = {
                "doc_identity": number,
                "amends": [
                    {
                        "amend_type": "sửa đổi",
                        "amending_doc_identity": number,
                        "amending_article": "1",
                        "target_doc_identity": number,
                        "target_article": "1",
                    }
                ],
            }
            amendment_path = amendments_dir / f"{doc_id}.json"
            amendment_path.write_text(
                json.dumps(amendment, ensure_ascii=False, sort_keys=True),
                encoding="utf-8",
            )
            row["amendment_path"] = f"data/amendments/{doc_id}.json"
            row["amendment_sha256"] = _normalized_sha(amendment_path)
        rows.append(row)
    manifest_path = data_dir / "manifest.csv"
    _write_snapshot_manifest(manifest_path, rows)
    return {
        "data_dir": data_dir,
        "rows": rows,
        "manifest_path": manifest_path,
    }


def _write_snapshot_manifest(path: Path, rows: list[dict[str, str]]) -> None:
    fieldnames = [
        "document_id",
        "document_number",
        "parsed_path",
        "parsed_sha256",
        "amendment_path",
        "amendment_sha256",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def test_snapshot_manifest_verifies_files_and_derives_counts(tmp_path: Path) -> None:
    fixture = _snapshot_fixture(tmp_path, documents=2)
    snapshot = eval_research_agent.verify_manifest_snapshot(fixture["data_dir"])
    assert snapshot["documents_loaded"] == 2
    assert snapshot["documents_manifest_rows"] == 2
    assert snapshot["documents_empty_reference_in_files"] == 0
    assert snapshot["documents_empty_reference_expected"] == 2
    assert snapshot["documents_expected_total"] == 4
    assert len(snapshot["document_identity_digest"]) == 64
    assert len(snapshot["empty_reference_document_identities_digest"]) == 64
    assert len(snapshot["provision_identity_digest"]) == 64
    assert len(snapshot["amendment_relation_digest"]) == 64
    assert snapshot["parsed_files"] == 2
    assert snapshot["amendment_files"] == 1
    assert snapshot["content_nodes"]["articles"] == 2
    assert snapshot["content_nodes"]["clauses"] == 2
    assert snapshot["content_nodes"]["points"] == 0
    assert snapshot["relationships"]["HAS_ARTICLE"] == 2
    assert snapshot["db"] is None
    assert snapshot["verification"]["files"] == "ok"
    assert snapshot["verification"]["live"] == "skipped"
    assert snapshot["id"].startswith("files-")
    assert len(snapshot["fingerprint"]) == 64

    one_doc = _snapshot_fixture(tmp_path / "one", documents=1)
    snapshot_one = eval_research_agent.verify_manifest_snapshot(one_doc["data_dir"])
    assert snapshot_one["documents_loaded"] == 1
    assert snapshot_one["fingerprint"] != snapshot["fingerprint"]


def test_snapshot_manifest_rejects_hash_identity_and_amendment_mismatches(
    tmp_path: Path,
) -> None:
    fixture = _snapshot_fixture(tmp_path / "hash", documents=1)
    parsed_path = fixture["data_dir"] / "parsed" / "doc-00.json"
    parsed_path.write_text(
        parsed_path.read_text(encoding="utf-8") + "\n", encoding="utf-8"
    )
    with pytest.raises(eval_research_agent.SnapshotError):
        eval_research_agent.verify_manifest_snapshot(fixture["data_dir"])

    fixture = _snapshot_fixture(tmp_path / "identity", documents=1)
    parsed_path = fixture["data_dir"] / "parsed" / "doc-00.json"
    parsed = json.loads(parsed_path.read_text(encoding="utf-8"))
    parsed["nodes"]["document"]["doc_identity"] = "WRONG/2024/NĐ-CP"
    parsed_path.write_text(
        json.dumps(parsed, ensure_ascii=False, sort_keys=True), encoding="utf-8"
    )
    fixture["rows"][0]["parsed_sha256"] = _normalized_sha(parsed_path)
    _write_snapshot_manifest(fixture["manifest_path"], fixture["rows"])
    with pytest.raises(eval_research_agent.SnapshotError):
        eval_research_agent.verify_manifest_snapshot(fixture["data_dir"])

    fixture = _snapshot_fixture(tmp_path / "amendment", documents=1)
    amendment_path = fixture["data_dir"] / "amendments" / "doc-00.json"
    amendment = json.loads(amendment_path.read_text(encoding="utf-8"))
    amendment["doc_identity"] = "WRONG/2024/NĐ-CP"
    amendment_path.write_text(
        json.dumps(amendment, ensure_ascii=False, sort_keys=True), encoding="utf-8"
    )
    fixture["rows"][0]["amendment_sha256"] = _normalized_sha(amendment_path)
    _write_snapshot_manifest(fixture["manifest_path"], fixture["rows"])
    with pytest.raises(eval_research_agent.SnapshotError):
        eval_research_agent.verify_manifest_snapshot(fixture["data_dir"])

    fixture = _snapshot_fixture(tmp_path / "missing", documents=1)
    (fixture["data_dir"] / "parsed" / "doc-00.json").unlink()
    with pytest.raises(eval_research_agent.SnapshotError):
        eval_research_agent.verify_manifest_snapshot(fixture["data_dir"])


def test_snapshot_live_probe_separates_empty_reference_docs_and_rejects_mismatch(
    tmp_path: Path,
) -> None:
    fixture = _snapshot_fixture(tmp_path / "live", documents=1)
    snapshot = eval_research_agent.verify_manifest_snapshot(fixture["data_dir"])
    probe = {
        "documents": 3,
        "retrieval_nodes": 2,
        "node_counts": {"Document": 3, "Article": 1, "Clause": 1, "Point": 0},
        "relationship_counts": {"HAS_ARTICLE": 1, "AMENDS": 1},
        "documents_loaded": snapshot["documents_loaded"],
        "empty_reference_documents": snapshot["documents_empty_reference_expected"],
        "document_identity_digest": snapshot["document_identity_digest"],
        "empty_reference_document_identities_digest": snapshot[
            "empty_reference_document_identities_digest"
        ],
        "provision_identity_digest": snapshot["provision_identity_digest"],
        "amendment_relation_digest": snapshot["amendment_relation_digest"],
    }
    verified = eval_research_agent.verify_live_snapshot(snapshot, probe)
    assert verified["verification"]["live"] == "verified"
    assert verified["db"]["documents_total"] == 3
    assert verified["db"]["documents_loaded"] == 1
    assert verified["db"]["documents_empty_reference"] == 2
    assert verified["db"]["node_counts"] == probe["node_counts"]
    assert (
        verified["db"]["document_identity_digest"]
        == snapshot["document_identity_digest"]
    )

    bad_docs = {
        **probe,
        "documents": 0,
        "node_counts": {"Document": 0, "Article": 1, "Clause": 1, "Point": 0},
    }
    with pytest.raises(eval_research_agent.SnapshotError):
        eval_research_agent.verify_live_snapshot(snapshot, bad_docs)

    bad_nodes = {
        **probe,
        "node_counts": {"Document": 3, "Article": 2, "Clause": 1, "Point": 0},
    }
    with pytest.raises(eval_research_agent.SnapshotError):
        eval_research_agent.verify_live_snapshot(snapshot, bad_nodes)

    bad_relationships = {
        **probe,
        "relationship_counts": {"HAS_ARTICLE": 2, "AMENDS": 1},
    }
    with pytest.raises(eval_research_agent.SnapshotError):
        eval_research_agent.verify_live_snapshot(snapshot, bad_relationships)

    foreign_equal_counts = {
        **probe,
        "document_identity_digest": "0" * 64,
    }
    with pytest.raises(eval_research_agent.SnapshotError):
        eval_research_agent.verify_live_snapshot(snapshot, foreign_equal_counts)

    foreign_provisions = {
        **probe,
        "provision_identity_digest": "1" * 64,
    }
    with pytest.raises(eval_research_agent.SnapshotError):
        eval_research_agent.verify_live_snapshot(snapshot, foreign_provisions)

    foreign_amendments = {
        **probe,
        "amendment_relation_digest": "2" * 64,
    }
    with pytest.raises(eval_research_agent.SnapshotError):
        eval_research_agent.verify_live_snapshot(snapshot, foreign_amendments)

    bad_empty_count = {**probe, "documents": 4, "empty_reference_documents": 3}
    with pytest.raises(eval_research_agent.SnapshotError):
        eval_research_agent.verify_live_snapshot(snapshot, bad_empty_count)

    bad_empty_identity = {
        **probe,
        "empty_reference_document_identities_digest": "3" * 64,
    }
    with pytest.raises(eval_research_agent.SnapshotError):
        eval_research_agent.verify_live_snapshot(snapshot, bad_empty_identity)

    missing_identity = {
        key: value
        for key, value in probe.items()
        if key
        not in {
            "documents_loaded",
            "empty_reference_documents",
            "document_identity_digest",
            "empty_reference_document_identities_digest",
            "provision_identity_digest",
            "amendment_relation_digest",
        }
    }
    with pytest.raises(eval_research_agent.SnapshotError):
        eval_research_agent.verify_live_snapshot(snapshot, missing_identity)

    same_counts_other = _snapshot_fixture(tmp_path / "other", documents=1)
    other_path = same_counts_other["data_dir"] / "parsed" / "doc-00.json"
    other = json.loads(other_path.read_text(encoding="utf-8"))
    other["nodes"]["document"]["doc_name"] = "Changed content"
    other["nodes"]["articles"][0]["content"] = "Changed provision content"
    other_path.write_text(
        json.dumps(other, ensure_ascii=False, sort_keys=True), encoding="utf-8"
    )
    same_counts_other["rows"][0]["parsed_sha256"] = _normalized_sha(other_path)
    _write_snapshot_manifest(
        same_counts_other["manifest_path"], same_counts_other["rows"]
    )
    other_snapshot = eval_research_agent.verify_manifest_snapshot(
        same_counts_other["data_dir"]
    )
    assert other_snapshot["content_nodes"] == snapshot["content_nodes"]
    assert (
        other_snapshot["provision_identity_digest"]
        != snapshot["provision_identity_digest"]
    )
    assert other_snapshot["fingerprint"] != snapshot["fingerprint"]


def test_pairing_rejects_duplicate_record_keys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _block_live_components(monkeypatch)
    dir1 = tmp_path / "A0"
    dir2 = tmp_path / "B1"
    dir1.mkdir()
    dir2.mkdir()
    snapshot = {"id": "snap-a", "documents": 12, "nodes": None, "edges": None}
    record = _v2_record(case_id="case_a", arm="agent", variant="A0")
    artifact = _v2_artifact(
        variant="A0", code_version="aaa", snapshot=snapshot, records=[record]
    )
    (dir1 / "r1.json").write_text(json.dumps(artifact), encoding="utf-8")
    (dir1 / "r2.json").write_text(json.dumps(artifact), encoding="utf-8")
    (dir2 / "r1.json").write_text(
        json.dumps(
            _v2_artifact(
                variant="B1",
                code_version="bbb",
                snapshot=snapshot,
                records=[_v2_record(case_id="case_a", arm="agent", variant="B1")],
            )
        ),
        encoding="utf-8",
    )
    output = tmp_path / "paired.json"
    with pytest.raises((SystemExit, ValueError)):
        eval_research_agent.main(
            ["--compare", str(dir1), str(dir2), "--output", str(output)]
        )
