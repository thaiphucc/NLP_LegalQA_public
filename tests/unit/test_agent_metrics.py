from __future__ import annotations

import json
from typing import Any

import pytest

from legal_scraper.research_agent.metrics import RunMetrics


class FakeClock:
    def __init__(self, now: float = 100.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_counts_phase_lifecycle_and_emits_safe_events() -> None:
    clock = FakeClock()
    events: list[dict[str, Any]] = []
    metrics = RunMetrics(
        on_event=events.append,
        generation=7,
        request_id="req_test",
        clock=clock,
    )

    readiness = metrics.start("readiness")
    clock.advance(0.010)
    metrics.end(readiness, code="ok", follow_enabled=True)
    model = metrics.start("research_model", tool="search_provisions")
    clock.advance(0.100)
    metrics.end(
        model,
        code="ok",
        usage_reported=True,
        input_tokens=11,
        output_tokens=7,
        chars_sent=123,
    )
    clock.advance(0.025)

    snapshot = metrics.snapshot()

    assert snapshot["generation"] == 7
    assert snapshot["request_id"] == "req_test"
    assert snapshot["sequence"] == 4
    assert snapshot["elapsed_ms"] == 135
    assert snapshot["last_observed_phase"] == "research_model"
    assert snapshot["model_started"] == 1
    assert snapshot["model_completed"] == 1
    assert snapshot["tool_started"] == 0
    assert snapshot["tool_completed"] == 0
    assert snapshot["follow_enabled"] is True
    assert snapshot["chars_sent"] == 123
    assert snapshot["phases"]["readiness"]["started"] == 1
    assert snapshot["phases"]["readiness"]["completed"] == 1
    assert snapshot["phases"]["readiness"]["total_ms"] == 10
    assert snapshot["phases"]["research_model"]["started"] == 1
    assert snapshot["phases"]["research_model"]["completed"] == 1
    assert snapshot["phases"]["research_model"]["total_ms"] == 100
    assert snapshot["phases"]["research_model"]["last_code"] == "ok"
    assert snapshot["usage"]["completeness"] == "complete"
    assert snapshot["usage"]["reported_calls"] == 1
    assert snapshot["usage"]["input_tokens"] == 11
    assert snapshot["usage"]["output_tokens"] == 7

    assert len(events) == 4
    for index, event in enumerate(events, start=1):
        assert event["sequence"] == index
        assert event["generation"] == 7
        assert event["request_id"] == "req_test"
        assert set(event) == {
            "schema_version",
            "event",
            "sequence",
            "generation",
            "request_id",
            "relative_ms",
            "phase",
            "tool",
            "span_id",
            "code",
            "duration_ms",
            "model_started",
            "model_completed",
            "tool_started",
            "tool_completed",
        }
    assert events[0]["event"] == "phase_start"
    assert events[0]["phase"] == "readiness"
    assert events[0]["relative_ms"] == 0
    assert events[1]["event"] == "phase_end"
    assert events[1]["duration_ms"] == 10
    assert events[1]["phase"] == "readiness"
    assert events[1]["code"] == "ok"
    assert events[2]["phase"] == "research_model"
    assert events[2]["tool"] == "search_provisions"
    assert events[2]["model_started"] == 1
    assert events[2]["model_completed"] == 0
    assert events[3]["model_completed"] == 1
    assert events[3]["relative_ms"] == 110
    assert events[3]["duration_ms"] == 100
    json.dumps(events, ensure_ascii=False, allow_nan=False)


def test_timeout_keeps_last_acknowledged_phase() -> None:
    clock = FakeClock()
    events: list[dict[str, Any]] = []
    metrics = RunMetrics(on_event=events.append, clock=clock)

    model = metrics.start("research_model")
    clock.advance(0.200)
    metrics.end(
        model,
        code="ok",
        usage_reported=True,
        input_tokens=100,
        output_tokens=20,
    )
    tool = metrics.start("read", tool="read_provision")
    clock.advance(0.500)

    snapshot = metrics.snapshot()

    assert snapshot["model_completed"] == 1
    assert snapshot["tool_started"] == 1
    assert snapshot["tool_completed"] == 0
    assert snapshot["claims_emitted"] == 0
    assert snapshot["submissions"] == []
    assert snapshot["last_observed_phase"] == "read"
    assert snapshot["phases"]["read"]["started"] == 1
    assert snapshot["phases"]["read"]["completed"] == 0
    assert snapshot["elapsed_ms"] == 700
    assert events[-1]["event"] == "phase_start"
    assert events[-1]["phase"] == "read"
    assert events[-1]["model_completed"] == 1
    assert events[-1]["tool_started"] == 1
    assert events[-1]["tool_completed"] == 0
    assert tool > model


def test_missing_usage_is_not_zero() -> None:
    clock = FakeClock()

    missing = RunMetrics(clock=clock)
    missing_model = missing.start("research_model")
    missing.end(
        missing_model,
        code="ok",
        usage_reported=False,
        input_tokens=0,
        output_tokens=0,
    )
    missing_usage = missing.snapshot()["usage"]

    zero = RunMetrics(clock=clock)
    zero_model = zero.start("research_model")
    zero.end(
        zero_model,
        code="ok",
        usage_reported=True,
        input_tokens=0,
        output_tokens=0,
    )
    zero_usage = zero.snapshot()["usage"]

    assert missing_usage["completeness"] == "unknown"
    assert missing_usage["input_tokens"] is None
    assert missing_usage["output_tokens"] is None
    assert missing_usage["reported_calls"] == 0
    assert missing_usage["unreported_calls"] == 1
    assert missing_usage["average_denominator"] == 0
    assert missing_usage["average_input_tokens"] is None
    assert zero_usage["completeness"] == "complete"
    assert zero_usage["input_tokens"] == 0
    assert zero_usage["output_tokens"] == 0
    assert zero_usage["reported_calls"] == 1
    assert zero_usage["unreported_calls"] == 0
    assert zero_usage["average_denominator"] == 1
    assert zero_usage["average_input_tokens"] == 0.0
    assert zero_usage["average_output_tokens"] == 0.0
    assert missing_usage != zero_usage


def test_partial_and_unfinished_usage_are_not_complete() -> None:
    clock = FakeClock()
    metrics = RunMetrics(clock=clock)
    first = metrics.start("research_model")
    metrics.end(
        first,
        code="ok",
        usage_reported=True,
        input_tokens=10,
        output_tokens=5,
    )
    second = metrics.start("verify_model")
    metrics.end(second, code="ok", usage_reported=False)
    partial = metrics.snapshot()["usage"]

    assert partial["completeness"] == "partial"
    assert partial["input_tokens"] == 10
    assert partial["output_tokens"] == 5
    assert partial["reported_calls"] == 1
    assert partial["unreported_calls"] == 1
    assert partial["average_denominator"] == 1
    assert partial["average_input_tokens"] == 10.0

    third = RunMetrics(clock=clock)
    third.start("research_model")
    unfinished = third.snapshot()["usage"]
    assert unfinished["completeness"] == "unknown"
    assert unfinished["input_tokens"] is None
    assert unfinished["output_tokens"] is None
    assert unfinished["unfinished_calls"] == 1


def test_safe_metrics_reject_raw_fields() -> None:
    clock = FakeClock()
    events: list[dict[str, Any]] = []
    canary_prompt = "CANARY_PROMPT_7f3a9b"
    canary_error = "CANARY_ERROR_4c2d8e"
    canary_locator = "CANARY_LOCATOR_1a6f0c"
    canary_reasoning = "CANARY_REASONING_9d5e2b"
    canaries = (
        canary_prompt,
        canary_error,
        canary_locator,
        canary_reasoning,
    )
    metrics = RunMetrics(
        on_event=events.append,
        generation=3,
        request_id="req_safe",
        clock=clock,
    )
    span = metrics.start("research_model")

    attempts = [
        lambda: metrics.start(canary_prompt),
        lambda: metrics.start("read", tool=canary_error),
        lambda: metrics.end(span, code=canary_locator),
        lambda: metrics.end(span, code="error", prompt=canary_prompt),
        lambda: metrics.end(span, code="error", error=canary_error),
        lambda: metrics.end(span, code="error", locator=canary_locator),
        lambda: metrics.end(span, code="ok", reasoning=canary_reasoning),
        lambda: metrics.end(span, code="ok", hard_codes=[canary_error]),
        lambda: metrics.end(span, code="ok", semantic_outcome=canary_locator),
        lambda: metrics.end(span, code="ok", candidate_uids=[canary_prompt]),
    ]
    for attempt in attempts:
        with pytest.raises(ValueError) as error:
            attempt()
        for canary in canaries:
            assert canary not in str(error.value)

    nested_span = metrics.start("finish")
    with pytest.raises(ValueError):
        metrics.end(
            nested_span,
            code="submitted",
            submission_index=0,
            claims=[
                {
                    "claim_index": 0,
                    "hard_codes": [],
                    "prompt": canary_prompt,
                    "error": canary_error,
                    "locator": canary_locator,
                }
            ],
        )
    with pytest.raises(ValueError):
        metrics.end(
            nested_span,
            code="submitted",
            submission_index=0,
            claim_index=0,
            hard_codes=[canary_error],
        )

    metrics.end(
        span,
        code="ok",
        usage_reported=True,
        input_tokens=0,
        output_tokens=0,
    )
    metrics.end(nested_span, code="submitted")

    snapshot_json = json.dumps(metrics.snapshot(), ensure_ascii=False, allow_nan=False)
    events_json = json.dumps(events, ensure_ascii=False, allow_nan=False)
    for canary in canaries:
        assert canary not in snapshot_json
        assert canary not in events_json


def test_search_child_phases_do_not_double_count_tool_calls() -> None:
    clock = FakeClock()
    metrics = RunMetrics(clock=clock)
    search = metrics.start("search", tool="search_provisions")
    hybrid = metrics.start("hybrid")
    clock.advance(0.020)
    metrics.end(hybrid, code="ok")
    rerank = metrics.start("rerank")
    clock.advance(0.030)
    metrics.end(rerank, code="ok")
    clock.advance(0.005)
    metrics.end(search, code="ok")

    snapshot = metrics.snapshot()

    assert snapshot["tool_started"] == 1
    assert snapshot["tool_completed"] == 1
    assert snapshot["phases"]["search"]["total_ms"] == 55
    assert snapshot["phases"]["hybrid"]["total_ms"] == 20
    assert snapshot["phases"]["rerank"]["total_ms"] == 30
    assert snapshot["elapsed_ms"] == 55


def test_last_observed_phase_preserves_unfinished_span_after_finish() -> None:
    clock = FakeClock()
    events: list[dict[str, Any]] = []
    metrics = RunMetrics(on_event=events.append, clock=clock)
    verifier = metrics.start("verify_model")
    finish = metrics.start("finish")
    clock.advance(0.005)
    metrics.end(finish, code="submitted")

    snapshot = metrics.snapshot()

    assert snapshot["last_observed_phase"] == "verify_model"
    assert snapshot["verifier_started"] == 1
    assert snapshot["verifier_completed"] == 0
    assert snapshot["phases"]["verify_model"]["started"] == 1
    assert snapshot["phases"]["verify_model"]["completed"] == 0
    assert snapshot["phases"]["finish"]["completed"] == 1
    assert events[-1]["phase"] == "finish"

    clock.advance(0.005)
    metrics.end(verifier, code="timeout")
    finished = metrics.snapshot()
    assert finished["last_observed_phase"] == "verify_model"
    assert finished["verifier_completed"] == 1


def test_hard_validation_error_code_is_allowlisted() -> None:
    metrics = RunMetrics(clock=FakeClock())
    span = metrics.start("finish")
    metrics.end(
        span,
        code="submitted",
        submission_index=0,
        claim_index=0,
        hard_codes=["hard_validation_error"],
        semantic_outcome="hard_failed",
        reused=False,
        emitted=False,
    )

    snapshot = metrics.snapshot()
    assert snapshot["submissions"][0]["hard_codes"] == ["hard_validation_error"]
    assert snapshot["claims_submitted"] == 1
    assert snapshot["claims_hard_passed"] == 0

    rejected = metrics.start("finish")
    with pytest.raises(ValueError):
        metrics.end(
            rejected,
            code="submitted",
            submission_index=1,
            claim_index=0,
            hard_codes=["unknown_hard_code"],
            semantic_outcome="hard_failed",
        )
    assert metrics.snapshot()["claims_submitted"] == 1


def test_record_outcomes_updates_state_without_phase_event_or_sequence() -> None:
    clock = FakeClock()
    events: list[dict[str, Any]] = []
    metrics = RunMetrics(on_event=events.append, clock=clock)
    metrics.start("verify_model")
    before = metrics.snapshot()

    metrics.record_outcomes(
        submission_index=0,
        claims=[
            {
                "claim_index": 0,
                "hard_codes": [],
                "semantic_outcome": "supported",
                "reused": False,
                "emitted": True,
            },
            {
                "claim_index": 1,
                "hard_codes": ["hard_validation_error"],
                "semantic_outcome": "hard_failed",
                "reused": False,
                "emitted": False,
            },
        ],
        submitted_uids=["doc::article::1", "doc::article::2"],
        supported_uids=["doc::article::1"],
        emitted_uids=["doc::article::1"],
    )

    after = metrics.snapshot()

    assert after["last_observed_phase"] == "verify_model"
    assert after["verifier_started"] == 1
    assert after["verifier_completed"] == 0
    assert after["sequence"] == before["sequence"] == 1
    assert len(events) == 1
    assert after["events"] == before["events"]
    assert after["submission_count"] == 1
    assert after["claims_submitted"] == 2
    assert after["claims_hard_passed"] == 1
    assert after["claims_verified"] == 1
    assert after["claims_supported"] == 1
    assert after["claims_emitted"] == 1
    assert after["claim_outcomes"] == {"hard_failed": 1, "supported": 1}
    assert after["submissions"] == [
        {
            "submission_index": 0,
            "claim_index": 0,
            "hard_codes": [],
            "semantic_outcome": "supported",
            "reused": False,
            "emitted": True,
        },
        {
            "submission_index": 0,
            "claim_index": 1,
            "hard_codes": ["hard_validation_error"],
            "semantic_outcome": "hard_failed",
            "reused": False,
            "emitted": False,
        },
    ]
    assert after["uids"]["submitted"] == [
        "doc::article::1",
        "doc::article::2",
    ]
    assert after["uids"]["supported"] == ["doc::article::1"]
    assert after["uids"]["emitted"] == ["doc::article::1"]


def test_record_outcomes_rejects_duplicates_unknown_and_invalid_atomically() -> None:
    metrics = RunMetrics(clock=FakeClock())
    metrics.start("verify_model")
    metrics.record_outcomes(
        submission_index=0,
        claims=[
            {
                "claim_index": 0,
                "hard_codes": [],
                "semantic_outcome": "supported",
                "reused": False,
                "emitted": True,
            }
        ],
        emitted_uids=["doc::article::1"],
    )
    before = metrics.snapshot()

    with pytest.raises(ValueError):
        metrics.record_outcomes(
            submission_index=0,
            claims=[
                {
                    "claim_index": 0,
                    "hard_codes": [],
                    "semantic_outcome": "supported",
                    "reused": False,
                    "emitted": True,
                }
            ],
            submitted_uids=["doc::article::2"],
        )
    with pytest.raises(ValueError):
        metrics.record_outcomes(
            submission_index=1,
            claims=[{"claim_index": 0, "prompt": "raw-field"}],
            submitted_uids=["doc::article::2"],
        )
    with pytest.raises(ValueError):
        metrics.record_outcomes(
            submission_index=1,
            claims=[{"claim_index": 0, "hard_codes": ["unknown_hard_code"]}],
            submitted_uids=["doc::article::2"],
        )
    with pytest.raises(ValueError):
        metrics.record_outcomes(
            submission_index=1,
            claims=[{"claim_index": 0, "hard_codes": []}],
            submitted_uids=["not-a-uid"],
        )

    assert metrics.snapshot() == before


def test_follow_calls_count_once_and_reject_explicit_end_field() -> None:
    clock = FakeClock()
    metrics = RunMetrics(clock=clock)
    follow = metrics.start("follow", tool="follow_amendments")
    with pytest.raises(ValueError):
        metrics.end(follow, code="ok", follow_calls=1)
    metrics.end(follow, code="ok")

    assert metrics.snapshot()["follow_calls"] == 1


def test_uids_following_and_submission_counters() -> None:
    clock = FakeClock()
    metrics = RunMetrics(clock=clock)
    read = metrics.start("read", tool="read_provision")
    metrics.end(
        read,
        code="ok",
        candidate_uids=["doc::article::1", "doc::article::2"],
        read_uids=["doc::article::1"],
        visible_uids=["doc::article::1"],
        partial_visible_uids=["doc::article::2"],
        dropped_segments=3,
        chars_sent=100,
    )
    follow = metrics.start("follow", tool="follow_amendments")
    metrics.end(
        follow,
        code="ok",
        follow_enabled=True,
        relations_seen=4,
        relations_visible=2,
    )
    first_submit = metrics.start("finish")
    metrics.end(
        first_submit,
        code="submitted",
        emitted_uids=["doc::article::1"],
        submission_index=0,
        claims=[
            {
                "claim_index": 0,
                "hard_codes": [],
                "semantic_outcome": "supported",
                "reused": False,
                "emitted": True,
            },
            {
                "claim_index": 1,
                "hard_codes": ["amount_mismatch"],
                "semantic_outcome": "hard_failed",
                "reused": False,
                "emitted": False,
            },
        ],
    )
    second_submit = metrics.start("finish")
    metrics.end(
        second_submit,
        code="submitted",
        emitted_uids=["doc::article::1"],
        submission_index=1,
        claim_index=0,
        hard_codes=[],
        semantic_outcome="supported",
        reused=True,
        emitted=True,
    )

    snapshot = metrics.snapshot()

    assert snapshot["follow_enabled"] is True
    assert snapshot["follow_calls"] == 1
    assert snapshot["relations_seen"] == 4
    assert snapshot["relations_visible"] == 2
    assert snapshot["dropped_segments"] == 3
    assert snapshot["chars_sent"] == 100
    assert snapshot["uids"] == {
        "candidate": ["doc::article::1", "doc::article::2"],
        "read": ["doc::article::1"],
        "visible": ["doc::article::1"],
        "partial_visible": ["doc::article::2"],
        "submitted": [],
        "supported": [],
        "emitted": ["doc::article::1"],
    }
    assert snapshot["submission_count"] == 2
    assert snapshot["claims_submitted"] == 3
    assert snapshot["claims_hard_passed"] == 2
    assert snapshot["claims_verified"] == 2
    assert snapshot["claims_supported"] == 2
    assert snapshot["claims_emitted"] == 2
    assert snapshot["claim_outcomes"] == {"hard_failed": 1, "supported": 2}
    assert snapshot["submissions"] == [
        {
            "submission_index": 0,
            "claim_index": 0,
            "hard_codes": [],
            "semantic_outcome": "supported",
            "reused": False,
            "emitted": True,
        },
        {
            "submission_index": 0,
            "claim_index": 1,
            "hard_codes": ["amount_mismatch"],
            "semantic_outcome": "hard_failed",
            "reused": False,
            "emitted": False,
        },
        {
            "submission_index": 1,
            "claim_index": 0,
            "hard_codes": [],
            "semantic_outcome": "supported",
            "reused": True,
            "emitted": True,
        },
    ]


def test_snapshot_and_events_are_detached_and_json_safe() -> None:
    clock = FakeClock()
    events: list[dict[str, Any]] = []
    metrics = RunMetrics(on_event=events.append, clock=clock)
    span = metrics.start("read", tool="read_provision")
    metrics.end(span, code="ok", read_uids=["doc::article::1"])
    metrics.end(
        metrics.start("research_model"),
        code="ok",
        usage_reported=True,
        input_tokens=1,
        output_tokens=2,
    )

    snapshot = metrics.snapshot()
    snapshot["uids"]["read"].append("doc::article::999")
    snapshot["submissions"].append({"raw": "value"})
    snapshot["events"].clear()
    snapshot["usage"]["completeness"] = "broken"
    events[0]["phase"] = "broken"
    events.clear()

    fresh = metrics.snapshot()

    assert fresh["uids"]["read"] == ["doc::article::1"]
    assert fresh["submissions"] == []
    assert len(fresh["events"]) == 4
    assert fresh["events"][0]["phase"] == "read"
    assert fresh["usage"]["completeness"] == "complete"
    json.dumps(fresh, ensure_ascii=False, allow_nan=False)


def test_rejects_invalid_phases_codes_fields_spans_and_duplicate_claims() -> None:
    clock = FakeClock()
    metrics = RunMetrics(clock=clock)

    with pytest.raises(ValueError):
        metrics.start("unknown_phase")
    with pytest.raises(ValueError):
        metrics.start("read", tool="unknown_tool")
    span = metrics.start("read")
    with pytest.raises(ValueError):
        metrics.end(span, code="raw_model_error")
    for field_name, value in [
        ("chars_sent", -1),
        ("chars_sent", True),
        ("relations_seen", "4"),
        ("follow_enabled", "yes"),
        ("follow_calls", 1),
        ("usage_reported", "yes"),
        ("input_tokens", 1),
    ]:
        with pytest.raises(ValueError):
            metrics.end(span, code="ok", **{field_name: value})
    with pytest.raises(ValueError):
        metrics.end(span, code="ok", uids={"raw": ["doc::article::1"]})
    with pytest.raises(ValueError):
        metrics.end(span, code="ok", read_uids=["doc::article::1\nraw"])
    with pytest.raises(ValueError):
        metrics.end(span, code="ok", read_uids="doc::article::1")
    with pytest.raises(ValueError):
        metrics.end(span, code="ok", usage_reported=True)
    metrics.end(span, code="ok")
    with pytest.raises(ValueError):
        metrics.end(span, code="ok")
    with pytest.raises(ValueError):
        metrics.end(999999, code="ok")

    first = metrics.start("finish")
    metrics.end(
        first,
        code="submitted",
        submission_index=0,
        claim_index=0,
        hard_codes=[],
        semantic_outcome="supported",
        reused=False,
        emitted=True,
    )
    second = metrics.start("finish")
    with pytest.raises(ValueError):
        metrics.end(
            second,
            code="submitted",
            submission_index=0,
            claim_index=0,
            hard_codes=[],
            semantic_outcome="supported",
            reused=False,
            emitted=True,
        )
    with pytest.raises(ValueError):
        metrics.end(
            second,
            code="submitted",
            submission_index=0,
            claims=[
                {
                    "claim_index": 0,
                    "hard_codes": [],
                    "semantic_outcome": "unknown_outcome",
                }
            ],
        )
    metrics.end(second, code="submitted")
    assert metrics.snapshot()["claims_submitted"] == 1
