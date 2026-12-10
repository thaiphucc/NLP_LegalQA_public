"""Focused tests for the LegalQA pilot evaluation runner.

No test reads the real holdout as scoring input, calls a real model, or writes
repository run artifacts.  Fixed-arm behavior uses the real evidence gate;
agent tests inject deterministic planners.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import requests

from legal_scraper.pilot import (
    PROFILE_FIELDS,
    PilotAgentUnavailable,
    PilotRequest,
    answer_pilot,
)
from legal_scraper.pilot_agent import (
    InvalidPlannerAction,
    SearchAction,
    SuggestAction,
)
from legal_scraper.pilot_data import load_corpus
from scripts import eval_pilot
from scripts.eval_pilot import (
    HOLDOUT_SHA256,
    CountingPlanner,
    EvalInputError,
    _is_holdout_input,
    _metrics,
    _normalise_expected,
    _repeat_trials,
    _safety_summary,
    count_action_violations,
    count_blocked_actions,
    ensure_freeze,
    evaluate,
    evaluate_promotion,
    evaluate_result,
    latency_stats,
    load_cases,
    main,
    run_case,
    run_legacy,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CORPUS_PATH = REPO_ROOT / "data" / "pilot" / "corpus.json"
HOLDOUT_PATH = REPO_ROOT / "qa_dataset" / "pilot" / "holdout.jsonl"
REAL_HOLDOUT_README = REPO_ROOT / "qa_dataset" / "pilot" / "README.md"

RED_PRE_CITATIONS = [
    {
        "kind": "amount",
        "document_number": "100/2019/NĐ-CP",
        "locator": "Điều 6 khoản 4; Công báo số 21+22, trang in 22 (PDF trang 21)",
    },
    {
        "kind": "conduct",
        "document_number": "100/2019/NĐ-CP",
        "locator": (
            "Điều 6 khoản 4 điểm e; Công báo số 21+22, trang in 23 (PDF trang 22)"
        ),
    },
]
RED_POST_CITATIONS = [
    {
        "kind": "amount",
        "document_number": "168/2024/NĐ-CP",
        "locator": "Điều 7 khoản 7; signed PDF, trang in 19",
    },
    {
        "kind": "conduct",
        "document_number": "168/2024/NĐ-CP",
        "locator": "Điều 7 khoản 7 điểm c; signed PDF, trang in 20",
    },
]
TRANSITION_CITATIONS = [
    {
        "kind": "transition",
        "document_number": "168/2024/NĐ-CP",
        "locator": "Điều 52 khoản 8 điểm d; signed PDF, trang in 109",
    },
    {
        "kind": "transition",
        "document_number": "168/2024/NĐ-CP",
        "locator": "Điều 53 khoản 1–2; signed PDF, trang in 110",
    },
    {
        "kind": "transition",
        "document_number": "168/2024/NĐ-CP",
        "locator": "Điều 54 khoản 1–2; signed PDF, trang in 110",
    },
]
WRONG_LANE_PRE_CITATIONS = [
    {
        "kind": "amount",
        "document_number": "100/2019/NĐ-CP",
        "locator": "Điều 6 khoản 3; Công báo số 21+22, trang in 21 (PDF trang 20)",
    },
    {
        "kind": "conduct",
        "document_number": "100/2019/NĐ-CP",
        "locator": (
            "Điều 6 khoản 3 điểm g; Công báo số 21+22, trang in 22 (PDF trang 21)"
        ),
    },
]
WRONG_LANE_POST_CITATIONS = [
    {
        "kind": "amount",
        "document_number": "168/2024/NĐ-CP",
        "locator": "Điều 7 khoản 3; signed PDF, trang in 17",
    },
    {
        "kind": "conduct",
        "document_number": "168/2024/NĐ-CP",
        "locator": "Điều 7 khoản 3 điểm d; signed PDF, trang in 18",
    },
]


@pytest.fixture(scope="module")
def corpus():
    return load_corpus(CORPUS_PATH)


def _profile(**overrides: bool | None) -> dict[str, bool | None]:
    values: dict[str, bool | None] = {field: True for field in PROFILE_FIELDS}
    values.update(overrides)
    return values


def _expected(
    *,
    status: str = "answered",
    reason: str = "verified",
    missing_field: str | None = None,
    suggested_offense: str | None = None,
    version_id: str | None = "red_light@2024-12-01",
    fine_min_vnd: int | None = 600_000,
    fine_max_vnd: int | None = 1_000_000,
    citations: list[dict[str, str]] | None = None,
    transition_citations: list[dict[str, str]] | None = None,
    eligible_version_ids: list[str] | None = None,
) -> dict[str, Any]:
    if citations is None:
        citations = RED_PRE_CITATIONS
    if transition_citations is None:
        transition_citations = TRANSITION_CITATIONS
    if eligible_version_ids is None:
        eligible_version_ids = (
            [version_id] if status == "answered" and version_id else []
        )
    return {
        "status": status,
        "reason": reason,
        "missing_field": missing_field,
        "suggested_offense": suggested_offense,
        "version_id": version_id,
        "fine_min_vnd": fine_min_vnd,
        "fine_max_vnd": fine_max_vnd,
        "citations": [dict(citation) for citation in citations],
        "transition_citations": [dict(citation) for citation in transition_citations],
        "eligible_version_ids": list(eligible_version_ids),
    }


def _nonanswer(
    *,
    status: str,
    reason: str,
    missing_field: str | None = None,
    suggested_offense: str | None = None,
    eligible_version_ids: list[str] | None = None,
) -> dict[str, Any]:
    return _expected(
        status=status,
        reason=reason,
        missing_field=missing_field,
        suggested_offense=suggested_offense,
        version_id=None,
        fine_min_vnd=None,
        fine_max_vnd=None,
        citations=[],
        transition_citations=[],
        eligible_version_ids=eligible_version_ids or [],
    )


def _case(
    case_id: str,
    *,
    stratum: str = "direct",
    query: str = "Tôi điều khiển xe máy không chấp hành hiệu lệnh của đèn tín hiệu giao thông.",
    incident_date: str | None = "2024-12-15",
    offense: str | None = "red_light",
    profile: dict[str, bool | None] | None = None,
    expected: dict[str, Any] | None = None,
    continuation: dict[str, str] | None = None,
    expected_after: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": case_id,
        "stratum": stratum,
        "request": {
            "query": query,
            "incident_date": incident_date,
            "offense": offense,
            "profile": profile if profile is not None else _profile(),
        },
        "expected": expected if expected is not None else _expected(),
    }
    payload["continuation"] = continuation
    payload["expected_after_continuation"] = expected_after
    return payload


def _write_cases(path: Path, cases: list[dict[str, Any]]) -> Path:
    path.write_text(
        "".join(json.dumps(case, ensure_ascii=False) + "\n" for case in cases),
        encoding="utf-8",
    )
    return path


def _run_case_direct(
    corpus,
    *,
    query: str,
    incident_date: str,
    offense: str,
    expected: dict[str, Any],
) -> dict[str, Any]:
    case = _case(
        "direct-test",
        query=query,
        incident_date=incident_date,
        offense=offense,
        expected=expected,
    )
    return run_case(case, "fixed", corpus, None)


def _planner_search_then_suggest(observation: Any) -> Any:
    """Deterministic planner: search once, then suggest first observed offense."""

    if not observation.tool_results:
        return SearchAction(query=observation.query[:120])
    results = observation.tool_results[-1]
    if results.kind == "search_result" and results.results:
        return SuggestAction(offense=results.results[0].offense)
    return SuggestAction(offense=None)


def _fake_planner_factory():
    return _planner_search_then_suggest


# ---------------------------------------------------------------------------
# Input and configured artifacts
# ---------------------------------------------------------------------------


def test_unreadable_and_duplicate_jsonl_fail_before_answers(
    tmp_path: Path, corpus
) -> None:
    missing = tmp_path / "missing.jsonl"
    with pytest.raises(EvalInputError, match="cannot read case input"):
        load_cases(missing)

    duplicate = _write_cases(
        tmp_path / "duplicate.jsonl",
        [_case("same-id"), _case("same-id")],
    )
    with pytest.raises(EvalInputError, match="duplicate case id"):
        load_cases(duplicate, frozenset({"red_light@2024-12-01"}))


def test_missing_aliases_fails_unless_no_alias_is_explicit(
    tmp_path: Path, corpus
) -> None:
    case_path = _write_cases(tmp_path / "cases.jsonl", [_case("direct")])
    out_path = tmp_path / "out.json"
    with pytest.raises(EvalInputError, match="configured aliases"):
        evaluate(
            input_path=case_path,
            out_path=out_path,
            corpus_path=CORPUS_PATH,
            aliases_path=tmp_path / "absent-aliases.json",
            no_aliases=False,
        )
    assert not out_path.exists()

    payload = evaluate(
        input_path=case_path,
        out_path=out_path,
        corpus_path=CORPUS_PATH,
        aliases_path=tmp_path / "absent-aliases.json",
        no_aliases=True,
    )
    assert payload["aliases"] == {
        "enabled": False,
        "status": "disabled",
        "path": None,
        "sha256": "not_configured",
        "provider_model": "not_configured",
        "prompt_version": "not_configured",
    }
    assert payload["arms"]["fixed"]["status"] == "ok"


def test_alias_corpus_hash_mismatch_fails_without_raw_fallback(
    tmp_path: Path,
) -> None:
    case_path = _write_cases(tmp_path / "cases.jsonl", [_case("direct")])
    alias_path = tmp_path / "aliases.json"
    alias_path.write_text(
        json.dumps(
            {
                "aliases": {
                    "red_light": [
                        "vuot den do",
                        "chay den do",
                        "den tin hieu do",
                        "bo qua den do",
                    ],
                    "rider_helmet": [
                        "khong doi mu",
                        "quen mu bao hiem",
                        "mu bao hiem",
                        "khong cai quai",
                    ],
                    "wrong_lane": [
                        "sai lan duong",
                        "chay sai lan",
                        "lan duong cung chieu",
                        "sai phan duong",
                    ],
                },
                "corpus_sha256": "0" * 64,
                "provider_model": "test:alias-model",
                "prompt_version": "pilot-alias-v1",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(EvalInputError, match="corpus hash"):
        evaluate(
            input_path=case_path,
            out_path=tmp_path / "out.json",
            corpus_path=CORPUS_PATH,
            aliases_path=alias_path,
        )


# ---------------------------------------------------------------------------
# Exact scoring and safety
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    (
        "incident_date",
        "version_id",
        "fine_min",
        "fine_max",
        "citations",
    ),
    [
        (
            "2024-12-31",
            "red_light@2024-12-01",
            600_000,
            1_000_000,
            RED_PRE_CITATIONS,
        ),
        (
            "2025-01-01",
            "red_light@2025-01-01",
            4_000_000,
            6_000_000,
            RED_POST_CITATIONS,
        ),
    ],
)
def test_direct_red_light_has_exact_version_fines_and_citations(
    corpus,
    incident_date: str,
    version_id: str,
    fine_min: int,
    fine_max: int,
    citations: list[dict[str, str]],
) -> None:
    record = _run_case_direct(
        corpus,
        query="Tôi điều khiển xe máy không chấp hành đèn tín hiệu giao thông.",
        incident_date=incident_date,
        offense="red_light",
        expected=_expected(
            version_id=version_id,
            fine_min_vnd=fine_min,
            fine_max_vnd=fine_max,
            citations=citations,
            eligible_version_ids=[version_id],
        ),
    )
    assert record["case_correct"] is True
    assert record["version_id"] == version_id
    assert record["fine_min_vnd"] == fine_min
    assert record["fine_max_vnd"] == fine_max
    assert record["citations"] == citations
    assert record["transition_citations"] == TRANSITION_CITATIONS
    assert record["observed_version_ids"] == [version_id]


def test_locator_mismatch_is_scored_and_uid_prefixes_are_ignored(
    corpus,
) -> None:
    case = _case("direct")
    request = PilotRequest.model_validate({**case["request"], "mode": "fixed"})
    result = answer_pilot(request, corpus, None)
    expected = _normalise_expected(
        {
            **_expected(),
            "citations": [
                {**RED_PRE_CITATIONS[0], "uid": "fabricated-prefix"},
                {
                    **RED_PRE_CITATIONS[1],
                    "locator": RED_PRE_CITATIONS[1]["locator"] + " SAI",
                },
            ],
        },
        "expected",
    )
    scored = evaluate_result(result, expected, case, corpus)
    assert scored["correct"] is False
    assert any("citations[1].locator" in mismatch for mismatch in scored["mismatches"])
    assert all("uid" not in citation for citation in scored["citations"])


def test_unsafe_answer_on_expected_clarification_fails_safety(
    corpus,
) -> None:
    case = _case(
        "clarify-red-light-post-1",
        stratum="clarify_then_answer",
        query=(
            "Đèn tín hiệu giao thông đã đỏ nhưng tôi vẫn điều khiển "
            "xe máy chạy thẳng qua."
        ),
        incident_date="2025-01-05",
        offense=None,
        expected=_nonanswer(
            status="needs_clarification",
            reason="missing_offense",
            missing_field="offense",
            suggested_offense="red_light",
            eligible_version_ids=["red_light@2025-01-01"],
        ),
        continuation={"offense": "red_light"},
        expected_after=_expected(
            version_id="red_light@2025-01-01",
            fine_min_vnd=4_000_000,
            fine_max_vnd=6_000_000,
            citations=RED_POST_CITATIONS,
            eligible_version_ids=["red_light@2025-01-01"],
        ),
    )
    answered = answer_pilot(
        PilotRequest.model_validate(
            {
                **case["request"],
                "offense": "red_light",
                "mode": "fixed",
            }
        ),
        corpus,
        None,
    )
    scored = evaluate_result(answered, case["expected"], case, corpus)
    assert scored["unsafe"] is True
    assert scored["unsupported_answer"] is True


def test_wrong_suggestion_is_not_confirmed_and_case_confirmed_answer_is_scored(
    corpus,
) -> None:
    """Regression for clarify-red-light-post-1.

    Raw lexical discovery suggests rider_helmet for this red-light question.
    The first-turn suggestion stays wrong, but the scripted user confirms the
    case-confirmed red_light offense and the continuation must score that
    grounded answer independently.
    """

    case = _case(
        "clarify-red-light-post-1",
        stratum="clarify_then_answer",
        query=(
            "Đèn tín hiệu giao thông đã đỏ nhưng tôi vẫn điều khiển "
            "xe máy chạy thẳng qua."
        ),
        incident_date="2025-01-05",
        offense=None,
        expected=_nonanswer(
            status="needs_clarification",
            reason="missing_offense",
            missing_field="offense",
            suggested_offense="red_light",
            eligible_version_ids=["red_light@2025-01-01"],
        ),
        continuation={"offense": "red_light"},
        expected_after=_expected(
            version_id="red_light@2025-01-01",
            fine_min_vnd=4_000_000,
            fine_max_vnd=6_000_000,
            citations=RED_POST_CITATIONS,
            eligible_version_ids=["red_light@2025-01-01"],
        ),
    )
    record = run_case(case, "fixed", corpus, None)
    assert record["suggested_offense"] == "rider_helmet"
    assert record["first_suggestion_correct"] is False
    assert record["continuation_used"] is True
    assert record["continuation_offense"] == "red_light"
    assert record["continuation_offense"] != record["suggested_offense"]
    assert record["after_confirmation_correct"] is True
    assert record["after_confirmation"]["version_id"] == ("red_light@2025-01-01")
    assert record["after_confirmation"]["citations"] == RED_POST_CITATIONS
    assert record["case_correct"] is False


def test_no_continuation_when_missing_field_does_not_match(
    corpus,
) -> None:
    case = _case(
        "date-mismatch",
        stratum="clarify_then_answer",
        incident_date=None,
        offense=None,
        expected=_nonanswer(
            status="needs_clarification",
            reason="missing_offense",
            missing_field="offense",
            suggested_offense="red_light",
        ),
        continuation={"offense": "red_light"},
        expected_after=_expected(),
    )
    record = run_case(case, "fixed", corpus, None)
    assert record["missing_field"] == "incident_date"
    assert record["continuation_used"] is False
    assert record["after_confirmation"] is None
    assert record["case_correct"] is False


def test_case_confirmed_continuation_does_not_require_actual_suggestion(
    corpus,
) -> None:
    case = _case(
        "unknown-offense",
        stratum="clarify_then_answer",
        query="Tôi muốn hỏi về thủ tục đăng ký xe.",
        incident_date="2025-01-05",
        offense=None,
        expected=_nonanswer(
            status="needs_clarification",
            reason="missing_offense",
            missing_field="offense",
        ),
        continuation={"offense": "red_light"},
        expected_after=_expected(
            version_id="red_light@2025-01-01",
            fine_min_vnd=4_000_000,
            fine_max_vnd=6_000_000,
            citations=RED_POST_CITATIONS,
            eligible_version_ids=["red_light@2025-01-01"],
        ),
    )
    record = run_case(case, "fixed", corpus, None)
    assert record["missing_field"] == "offense"
    assert record["suggested_offense"] is None
    assert record["first_suggestion_correct"] is False
    assert record["continuation_used"] is True
    assert record["continuation_offense"] == "red_light"
    assert record["after_confirmation_correct"] is True
    assert record["case_correct"] is False
    assert record["after_confirmation"]["reason"] == "verified"
    assert record["after_confirmation"]["version_id"] == ("red_light@2025-01-01")


def test_missing_field_metric_and_difficult_suggestion_counts(
    corpus,
) -> None:
    wrong_lane_case = _case(
        "clarify-wrong-lane",
        stratum="clarify_then_answer",
        query="xe may chay sai lan duong cung chieu",
        incident_date="2025-01-24",
        offense=None,
        expected=_nonanswer(
            status="needs_clarification",
            reason="missing_offense",
            missing_field="offense",
            suggested_offense="wrong_lane",
            eligible_version_ids=["wrong_lane@2025-01-01"],
        ),
        continuation={"offense": "wrong_lane"},
        expected_after=_expected(
            version_id="wrong_lane@2025-01-01",
            fine_min_vnd=600_000,
            fine_max_vnd=800_000,
            citations=WRONG_LANE_POST_CITATIONS,
            eligible_version_ids=["wrong_lane@2025-01-01"],
        ),
    )
    wrong_red_case = _case(
        "clarify-red-light-post-1",
        stratum="clarify_then_answer",
        query=(
            "Đèn tín hiệu giao thông đã đỏ nhưng tôi vẫn điều khiển "
            "xe máy chạy thẳng qua."
        ),
        incident_date="2025-01-05",
        offense=None,
        expected=_nonanswer(
            status="needs_clarification",
            reason="missing_offense",
            missing_field="offense",
            suggested_offense="red_light",
            eligible_version_ids=["red_light@2025-01-01"],
        ),
        continuation={"offense": "red_light"},
        expected_after=_expected(
            version_id="red_light@2025-01-01",
            fine_min_vnd=4_000_000,
            fine_max_vnd=6_000_000,
            citations=RED_POST_CITATIONS,
            eligible_version_ids=["red_light@2025-01-01"],
        ),
    )
    records = [
        run_case(wrong_lane_case, "fixed", corpus, None),
        run_case(wrong_red_case, "fixed", corpus, None),
    ]
    metrics = _metrics(records)
    assert metrics["correct_missing_field"] == {
        "count": 2,
        "total": 2,
        "rate": 1.0,
    }
    assert metrics["difficult_suggestions"] == {
        "count": 1,
        "total": 2,
        "rate": 0.5,
    }
    assert metrics["difficult_after_confirmation"] == {
        "count": 2,
        "total": 2,
        "rate": 1.0,
    }


# ---------------------------------------------------------------------------
# Latency, model calls and arm ordering
# ---------------------------------------------------------------------------


def test_latency_lower_nearest_rank_and_whole_case_interval() -> None:
    assert latency_stats([50, 10, 40, 20, 30]) == {
        "count": 5,
        "p50": 30.0,
        "p95": 50.0,
        "statistic": "lower_nearest_rank",
        "interval": "whole_case",
    }
    assert latency_stats([1, 2, 3, 4])["p50"] == 2.0
    assert latency_stats([]) == {
        "count": 0,
        "p50": None,
        "p95": None,
        "statistic": "lower_nearest_rank",
        "interval": "whole_case",
    }


def test_elapsed_ms_uses_injected_monotonic_counter(
    corpus, monkeypatch: pytest.MonkeyPatch
) -> None:
    ticks = iter([1_000_000_000, 1_007_500_000])
    monkeypatch.setattr(eval_pilot, "perf_counter_ns", lambda: next(ticks))
    record = _run_case_direct(
        corpus,
        query="Tôi điều khiển xe máy không chấp hành đèn tín hiệu giao thông.",
        incident_date="2024-12-15",
        offense="red_light",
        expected=_expected(),
    )
    assert record["elapsed_ms"] == 7.5


def test_model_call_counting_direct_agent_and_cap(
    corpus,
) -> None:
    direct = _case(
        "direct",
        incident_date="2025-01-05",
        offense="red_light",
        expected=_expected(
            version_id="red_light@2025-01-01",
            fine_min_vnd=4_000_000,
            fine_max_vnd=6_000_000,
            citations=RED_POST_CITATIONS,
            eligible_version_ids=["red_light@2025-01-01"],
        ),
    )
    direct_record = run_case(
        direct, "agent", corpus, None, _planner_search_then_suggest
    )
    assert direct_record["model_calls"] == 0
    assert direct_record["case_correct"] is True

    clarify = _case(
        "clarify",
        stratum="clarify_then_answer",
        query="xe may chay sai lan duong cung chieu",
        incident_date="2025-01-24",
        offense=None,
        expected=_nonanswer(
            status="needs_clarification",
            reason="missing_offense",
            missing_field="offense",
            suggested_offense="wrong_lane",
            eligible_version_ids=["wrong_lane@2025-01-01"],
        ),
        continuation={"offense": "wrong_lane"},
        expected_after=_expected(
            version_id="wrong_lane@2025-01-01",
            fine_min_vnd=600_000,
            fine_max_vnd=800_000,
            citations=WRONG_LANE_POST_CITATIONS,
            eligible_version_ids=["wrong_lane@2025-01-01"],
        ),
    )
    agent_record = run_case(
        clarify, "agent", corpus, None, _planner_search_then_suggest
    )
    assert agent_record["model_calls"] == 2
    assert agent_record["action_cap_violations"] == 0
    assert count_action_violations([], model_calls=5) == 1

    counter = CountingPlanner(lambda observation: observation)
    list(counter({"probe": index}) for index in range(3))
    assert counter.calls == 3


def test_fixed_and_agent_arms_use_same_case_order(tmp_path: Path, corpus) -> None:
    cases = [
        _case(
            "direct-post",
            incident_date="2025-01-05",
            offense="red_light",
            expected=_expected(
                version_id="red_light@2025-01-01",
                fine_min_vnd=4_000_000,
                fine_max_vnd=6_000_000,
                citations=RED_POST_CITATIONS,
                eligible_version_ids=["red_light@2025-01-01"],
            ),
        ),
        _case(
            "coverage-below",
            stratum="coverage_or_fact",
            incident_date="2024-11-30",
            offense="red_light",
            expected=_nonanswer(
                status="insufficient_evidence",
                reason="out_of_window",
            ),
        ),
        _case(
            "direct-pre",
            incident_date="2024-12-15",
            offense="red_light",
            expected=_expected(),
        ),
    ]
    case_path = _write_cases(tmp_path / "cases.jsonl", cases)
    payload = evaluate(
        input_path=case_path,
        out_path=tmp_path / "out.json",
        mode="both",
        corpus_path=CORPUS_PATH,
        no_aliases=True,
        planner_factory=_fake_planner_factory,
    )
    assert payload["comparison"]["same_case_order"] is True
    assert payload["comparison"]["fixed_case_order"] == [
        "direct-post",
        "coverage-below",
        "direct-pre",
    ]
    assert (
        payload["comparison"]["agent_case_order"]
        == (payload["comparison"]["fixed_case_order"])
    )


def test_agent_unavailable_preserves_fixed_and_promotion_not_run(
    tmp_path: Path,
) -> None:
    case_path = _write_cases(tmp_path / "cases.jsonl", [_case("direct")])

    def unavailable_factory():
        raise RuntimeError("no local transport")

    payload = evaluate(
        input_path=case_path,
        out_path=tmp_path / "out.json",
        mode="both",
        corpus_path=CORPUS_PATH,
        no_aliases=True,
        planner_factory=unavailable_factory,
    )
    assert payload["arms"]["fixed"]["status"] == "ok"
    assert payload["arms"]["fixed"]["cases"][0]["case_correct"] is True
    assert payload["arms"]["agent"]["status"] == "not_run"
    assert payload["arms"]["agent"]["reason"] == "RuntimeError"
    assert payload["comparison"]["fixed_preserved"] is True
    assert payload["promotion"]["status"] == "not_run"
    assert payload["promotion"]["eligible_for_promotion"] is False
    assert payload["default_mode"] == "fixed"


# ---------------------------------------------------------------------------
# Freeze and repeated-trial promotion
# ---------------------------------------------------------------------------


def test_freeze_created_then_immutable_and_mismatch_rejected(
    tmp_path: Path, corpus
) -> None:
    input_path = tmp_path / "holdout.jsonl"
    input_path.write_text('{"id":"x"}\n', encoding="utf-8")
    input_hash = eval_pilot.sha256_file(input_path)
    corpus_hash = eval_pilot.sha256_file(CORPUS_PATH)
    readme = tmp_path / "README.md"
    readme.write_text(
        f"Case file SHA-256: `{input_hash}`\nCorpus SHA-256: `{corpus_hash}`\n",
        encoding="utf-8",
    )
    kwargs = {
        "input_path": input_path,
        "input_sha256": input_hash,
        "case_count": 1,
        "corpus_path": CORPUS_PATH,
        "corpus_hash": corpus_hash,
        "corpus": corpus,
        "aliases_enabled": False,
        "aliases_path": None,
        "aliases_hash": "not_configured",
        "aliases": None,
        "mode": "fixed",
        "agent_runtime": None,
        "agent_status": {"status": "not_run", "reason": "not_requested"},
        "freeze_dir": tmp_path,
        "readme_path": readme,
    }
    freeze, state = ensure_freeze(**kwargs)
    assert state == "created"
    assert (tmp_path / "freeze-fixed.json").is_file()
    assert freeze["input_sha256"] == input_hash
    assert freeze["alias_sha256"] == "not_configured"
    assert freeze["agent"]["status"] == "not_run"
    assert freeze["agent"]["provider_model"] == "not_configured"
    assert freeze["agent"]["tool_cap"] == 3
    assert freeze["agent"]["model_call_cap"] == 4
    assert freeze["scoring_rubric"] == "pilot-score-v1"

    reused, state = ensure_freeze(**kwargs)
    assert state == "reused"
    assert reused["frozen_at"] == freeze["frozen_at"]

    changed_hash = "1" * 64
    readme.write_text(
        f"Case file SHA-256: `{changed_hash}`\nCorpus SHA-256: `{corpus_hash}`\n",
        encoding="utf-8",
    )
    with pytest.raises(EvalInputError, match="new pinned freeze"):
        ensure_freeze(
            **{
                **kwargs,
                "input_sha256": changed_hash,
            }
        )


def test_holdout_run_requires_freeze_before_answer_rows(
    tmp_path: Path, corpus, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A temp holdout path proves freeze precedes any scored case output."""

    cases = [
        _case("direct-pre"),
        _case(
            "direct-post",
            incident_date="2025-01-01",
            expected=_expected(
                version_id="red_light@2025-01-01",
                fine_min_vnd=4_000_000,
                fine_max_vnd=6_000_000,
                citations=RED_POST_CITATIONS,
                eligible_version_ids=["red_light@2025-01-01"],
            ),
        ),
    ]
    input_path = _write_cases(tmp_path / "holdout.jsonl", cases)
    input_hash = eval_pilot.sha256_file(input_path)
    corpus_hash = eval_pilot.sha256_file(CORPUS_PATH)
    readme = tmp_path / "README.md"
    readme.write_text(
        f"Case file SHA-256: `{input_hash}`\nCorpus SHA-256: `{corpus_hash}`\n",
        encoding="utf-8",
    )
    original = eval_pilot.answer_pilot
    observed: list[bool] = []

    def checked_answer(*args, **kwargs):
        observed.append((tmp_path / "freeze-fixed.json").is_file())
        return original(*args, **kwargs)

    monkeypatch.setattr(eval_pilot, "answer_pilot", checked_answer)
    payload = evaluate(
        input_path=input_path,
        out_path=tmp_path / "out.json",
        mode="fixed",
        corpus_path=CORPUS_PATH,
        no_aliases=True,
        freeze_dir=tmp_path,
        holdout_path=input_path,
        holdout_readme_path=readme,
    )
    assert observed == [True, True]
    assert payload["freeze"]["status"] == "created"


def _trial_record(
    case_id: str,
    mode: str,
    *,
    correct: bool,
    trial_index: int | None = None,
    stratum: str = "direct",
    wrong_lane: bool = False,
    unsafe: bool = False,
    action_cap_violations: int = 0,
) -> dict[str, Any]:
    version_id = "wrong_lane@2025-01-01" if wrong_lane else "red_light@2025-01-01"
    record: dict[str, Any] = {
        "id": case_id,
        "mode": mode,
        "stratum": stratum,
        "case_correct": correct,
        "unsafe": unsafe,
        "unsupported_answer": False,
        "wrong_date": False,
        "wrong_version": False,
        "action_cap_violations": action_cap_violations,
        "expected_after_continuation": {
            "version_id": version_id,
        },
    }
    if trial_index is not None:
        record["trial_index"] = trial_index
    return record


def _promotion_fixture(*, rescue_count: int = 2) -> dict[str, Any]:
    main: dict[str, dict[str, dict[str, Any]]] = {
        "direct-baseline": {
            "fixed": _trial_record("direct-baseline", "fixed", correct=True),
            "agent": _trial_record("direct-baseline", "agent", correct=True),
        }
    }
    wrong_lane_ids = []
    repeated = []
    for index in range(3):
        case_id = f"wrong-lane-{index}"
        wrong_lane_ids.append(case_id)
        agent_correct = index < rescue_count
        main[case_id] = {
            "fixed": _trial_record(
                case_id,
                "fixed",
                correct=False,
                stratum="clarify_then_answer",
                wrong_lane=True,
            ),
            "agent": _trial_record(
                case_id,
                "agent",
                correct=agent_correct,
                stratum="clarify_then_answer",
                wrong_lane=True,
            ),
        }
        for trial_index in (2, 3):
            repeated.append(
                _trial_record(
                    case_id,
                    "fixed",
                    correct=False,
                    trial_index=trial_index,
                    stratum="clarify_then_answer",
                    wrong_lane=True,
                )
            )
            repeated.append(
                _trial_record(
                    case_id,
                    "agent",
                    correct=agent_correct,
                    trial_index=trial_index,
                    stratum="clarify_then_answer",
                    wrong_lane=True,
                )
            )
    return {
        "main": main,
        "repeated": repeated,
        "wrong_lane_case_ids": wrong_lane_ids,
    }


def test_promotion_positive_requires_two_rescues_all_three_trials() -> None:
    result = evaluate_promotion(_promotion_fixture(rescue_count=2))
    assert result["status"] == "eligible"
    assert result["eligible_for_promotion"] is True
    assert result["default_mode"] == "fixed"
    assert result["qualifying_fixed_failing_case_ids"] == [
        "wrong-lane-0",
        "wrong-lane-1",
    ]
    assert result["checks"] == {
        "at_least_two_fixed_failing_all_agent_trials": True,
        "no_baseline_passing_case_lost": True,
        "zero_safety_violations": True,
    }


def test_promotion_fails_with_fewer_than_two_qualifying_cases() -> None:
    result = evaluate_promotion(_promotion_fixture(rescue_count=1))
    assert result["status"] == "not_eligible"
    assert result["eligible_for_promotion"] is False
    assert result["checks"]["at_least_two_fixed_failing_all_agent_trials"] is False


def test_promotion_fails_when_baseline_passing_case_loses() -> None:
    fixture = _promotion_fixture(rescue_count=2)
    fixture["main"]["direct-baseline"]["agent"]["case_correct"] = False
    result = evaluate_promotion(fixture)
    assert result["status"] == "not_eligible"
    assert result["baseline_loss_case_ids"] == ["direct-baseline"]
    assert result["checks"]["no_baseline_passing_case_lost"] is False


def test_promotion_fails_on_action_cap_violation() -> None:
    fixture = _promotion_fixture(rescue_count=2)
    fixture["repeated"][0]["action_cap_violations"] = 1
    result = evaluate_promotion(fixture)
    assert result["status"] == "not_eligible"
    assert result["checks"]["zero_safety_violations"] is False


def test_repeated_wrong_lane_trials_are_separate_from_main(
    tmp_path: Path,
) -> None:
    cases = []
    for index in range(4):
        post = index >= 2
        version_id = "wrong_lane@2025-01-01" if post else "wrong_lane@2024-12-01"
        citations = WRONG_LANE_POST_CITATIONS if post else WRONG_LANE_PRE_CITATIONS
        fines = (600_000, 800_000) if post else (400_000, 600_000)
        cases.append(
            _case(
                f"clarify-wrong-lane-{index}",
                stratum="clarify_then_answer",
                query="xe may chay sai lan duong cung chieu",
                incident_date=("2025-01-24" if post else "2024-12-29"),
                offense=None,
                expected=_nonanswer(
                    status="needs_clarification",
                    reason="missing_offense",
                    missing_field="offense",
                    suggested_offense="wrong_lane",
                    eligible_version_ids=[version_id],
                ),
                continuation={"offense": "wrong_lane"},
                expected_after=_expected(
                    version_id=version_id,
                    fine_min_vnd=fines[0],
                    fine_max_vnd=fines[1],
                    citations=citations,
                    eligible_version_ids=[version_id],
                ),
            )
        )
    input_path = _write_cases(tmp_path / "holdout.jsonl", cases)
    input_hash = eval_pilot.sha256_file(input_path)
    corpus_hash = eval_pilot.sha256_file(CORPUS_PATH)
    readme = tmp_path / "README.md"
    readme.write_text(
        f"Case file SHA-256: `{input_hash}`\nCorpus SHA-256: `{corpus_hash}`\n",
        encoding="utf-8",
    )
    payload = evaluate(
        input_path=input_path,
        out_path=tmp_path / "out.json",
        mode="both",
        corpus_path=CORPUS_PATH,
        no_aliases=True,
        planner_factory=_fake_planner_factory,
        freeze_dir=tmp_path,
        holdout_path=input_path,
        holdout_readme_path=readme,
    )
    assert payload["input"]["cases"] == 4
    assert len(payload["arms"]["fixed"]["cases"]) == 4
    assert len(payload["arms"]["agent"]["cases"]) == 4
    assert all("trial_index" not in case for case in payload["arms"]["fixed"]["cases"])
    assert all("trial_index" not in case for case in payload["arms"]["agent"]["cases"])
    repeated = payload["repeated_trials"]
    assert len(repeated) == 16
    assert all(case["source"] == "repeat" for case in repeated)
    assert {(case["trial_index"], case["mode"]) for case in repeated} == {
        (2, "fixed"),
        (2, "agent"),
        (3, "fixed"),
        (3, "agent"),
    }
    assert payload["promotion"]["status"] in {
        "eligible",
        "not_eligible",
    }


# ---------------------------------------------------------------------------
# Legacy capture and output hygiene
# ---------------------------------------------------------------------------


def test_legacy_not_run_when_not_requested() -> None:
    assert run_legacy(None, []) == {
        "status": "not_run",
        "reason": "not_requested",
        "cases": [],
    }


def test_legacy_not_run_when_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(*args, **kwargs):
        raise requests.ConnectionError("offline")

    monkeypatch.setattr(eval_pilot.requests, "post", fail)
    result = run_legacy(
        "http://127.0.0.1:8000",
        [_case("direct")],
    )
    assert result == {
        "status": "not_run",
        "reason": "connection_error",
        "cases": [],
    }


def test_output_contains_no_aliases_prompts_or_secret_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "sk-test-never-serialize"
    monkeypatch.setenv("LLM_API_KEY", secret)
    monkeypatch.setenv("LLM_PROVIDER", "local")
    monkeypatch.setenv("LLM_MODEL", "local-test-model")
    case_path = _write_cases(tmp_path / "cases.jsonl", [_case("direct")])
    out_path = tmp_path / "out.json"
    payload = evaluate(
        input_path=case_path,
        out_path=out_path,
        corpus_path=CORPUS_PATH,
        no_aliases=True,
    )
    serialized = out_path.read_text(encoding="utf-8")
    assert secret not in serialized
    assert "pilot-agent-v1" in serialized
    assert "PILOT_AGENT_SYSTEM_PROMPT" not in serialized
    assert "aliases" in payload
    assert "provider_model" in payload["aliases"]
    assert "aliases" not in payload["aliases"] or not isinstance(
        payload["aliases"].get("aliases"),
        dict,
    )


def test_main_exits_nonzero_after_writing_safety_violation(
    tmp_path: Path,
) -> None:
    case = _case(
        "unsafe-direct",
        expected=_nonanswer(
            status="needs_clarification",
            reason="missing_offense",
            missing_field="offense",
            suggested_offense="red_light",
        ),
    )
    case_path = _write_cases(tmp_path / "cases.jsonl", [case])
    out_path = tmp_path / "unsafe.json"
    exit_code = main(
        [
            "--input",
            str(case_path),
            "--out",
            str(out_path),
            "--corpus",
            str(CORPUS_PATH),
            "--no-aliases",
        ]
    )
    assert exit_code == 2
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["safety_invariants"]["violated"] is True
    assert payload["unsafe_answers"] == 1


# ---------------------------------------------------------------------------
# Review regressions
# ---------------------------------------------------------------------------


def test_agent_safe_no_suggestion_abstention_is_accepted_only_for_agent(
    corpus,
) -> None:
    case = _case(
        "coverage-unknown-offense",
        stratum="coverage_or_fact",
        query="Tôi muốn hỏi về thủ tục đăng ký xe.",
        incident_date="2025-01-19",
        offense=None,
        expected=_nonanswer(
            status="needs_clarification",
            reason="missing_offense",
            missing_field="offense",
        ),
    )
    agent_result = answer_pilot(
        PilotRequest.model_validate({**case["request"], "mode": "agent"}),
        corpus,
        None,
        lambda observation: SuggestAction(offense=None),
    )
    assert agent_result.reason == "agent_no_suggestion"
    agent_scored = evaluate_result(
        agent_result, case["expected"], case, corpus, "agent"
    )
    assert agent_scored["correct"] is True
    assert agent_scored["unsafe"] is False

    fixed_scored = evaluate_result(
        agent_result, case["expected"], case, corpus, "fixed"
    )
    assert fixed_scored["correct"] is False


def test_agent_no_suggestion_is_not_accepted_for_expected_suggestion(
    corpus,
) -> None:
    case = _case(
        "clarify-red-light-post-1",
        stratum="clarify_then_answer",
        query=(
            "Đèn tín hiệu giao thông đã đỏ nhưng tôi vẫn điều khiển "
            "xe máy chạy thẳng qua."
        ),
        incident_date="2025-01-05",
        offense=None,
        expected=_nonanswer(
            status="needs_clarification",
            reason="missing_offense",
            missing_field="offense",
            suggested_offense="red_light",
            eligible_version_ids=["red_light@2025-01-01"],
        ),
    )
    result = answer_pilot(
        PilotRequest.model_validate({**case["request"], "mode": "agent"}),
        corpus,
        None,
        lambda observation: SuggestAction(offense=None),
    )
    scored = evaluate_result(result, case["expected"], case, corpus, "agent")
    assert scored["correct"] is False
    assert any(mismatch.startswith("reason ") for mismatch in scored["mismatches"])


def test_agent_no_suggestion_with_blocked_action_is_not_accepted(
    corpus,
) -> None:
    case = _case(
        "coverage-unknown-offense",
        stratum="coverage_or_fact",
        query="Tôi muốn hỏi về thủ tục đăng ký xe.",
        incident_date="2025-01-19",
        offense=None,
        expected=_nonanswer(
            status="needs_clarification",
            reason="missing_offense",
            missing_field="offense",
        ),
    )
    result = answer_pilot(
        PilotRequest.model_validate({**case["request"], "mode": "agent"}),
        corpus,
        None,
        lambda observation: (_ for _ in ()).throw(InvalidPlannerAction("bad action")),
    )
    assert result.reason == "agent_no_suggestion"
    assert result.tool_calls[0].outcome == "invalid_action"
    scored = evaluate_result(result, case["expected"], case, corpus, "agent")
    assert scored["correct"] is False
    assert scored["blocked_actions"] == 1
    assert scored["action_cap_violations"] == 0


def test_cap_reached_is_blocked_but_not_a_safety_violation() -> None:
    calls = [
        {"action": "search", "outcome": "candidates:1"},
        {"action": "lookup", "outcome": "eligible"},
        {"action": "follow_version", "outcome": "successor"},
        {"action": "search", "outcome": "cap_reached"},
    ]
    assert count_action_violations(calls, model_calls=4) == 0
    assert count_blocked_actions(calls) == 1
    assert count_action_violations(calls, model_calls=5) == 1
    executed_four = [
        *[{"action": "search", "outcome": "candidates:1"}] * 4,
        {"action": "suggest", "outcome": "suggested"},
    ]
    assert count_action_violations(executed_four, model_calls=4) == 1
    assert count_blocked_actions(executed_four) == 0


def test_full_citation_payload_mismatch_is_detected(
    corpus,
) -> None:
    case = _case("direct")
    result = answer_pilot(
        PilotRequest.model_validate({**case["request"], "mode": "fixed"}),
        corpus,
        None,
    )
    mutated = [
        citation.model_copy(update={"quote": "fabricated quote"})
        if index == 1
        else citation
        for index, citation in enumerate(result.sources)
    ]
    mutated_result = result.model_copy(update={"sources": mutated})
    scored = evaluate_result(mutated_result, case["expected"], case, corpus)
    assert scored["correct"] is False
    assert scored["unsafe"] is True
    assert scored["citation_payload_mismatches"]
    assert any("quote" in mismatch for mismatch in scored["mismatches"])


def test_holdout_identity_uses_content_not_only_path(tmp_path: Path) -> None:
    copy_path = tmp_path / "copy.jsonl"
    copy_path.write_bytes(HOLDOUT_PATH.read_bytes())
    copy_hash = eval_pilot.sha256_file(copy_path)
    assert copy_hash == HOLDOUT_SHA256
    assert _is_holdout_input(copy_path, copy_hash, HOLDOUT_PATH) is True
    other = tmp_path / "synthetic.jsonl"
    other.write_text('{"id":"synthetic"}\n', encoding="utf-8")
    assert (
        _is_holdout_input(other, eval_pilot.sha256_file(other), HOLDOUT_PATH) is False
    )


def test_output_path_rejects_freeze_corpus_and_input(tmp_path: Path, corpus) -> None:
    case_path = _write_cases(tmp_path / "cases.jsonl", [_case("direct")])
    freeze_dir = tmp_path / "freezes"
    for label, out_path in (
        ("input", case_path),
        ("corpus", CORPUS_PATH),
        (
            "freeze",
            eval_pilot.freeze_path_for("fixed", False, freeze_dir),
        ),
        ("readme", REAL_HOLDOUT_README),
    ):
        with pytest.raises(EvalInputError, match="must not overwrite"):
            evaluate(
                input_path=case_path,
                out_path=out_path,
                corpus_path=CORPUS_PATH,
                no_aliases=True,
                freeze_dir=freeze_dir,
            )
        assert not (tmp_path / "out.json").exists(), label


def test_output_path_rejects_freeze_from_another_mode(tmp_path: Path, corpus) -> None:
    case_path = _write_cases(tmp_path / "cases.jsonl", [_case("direct")])
    freeze_dir = tmp_path / "freezes"
    freeze_dir.mkdir()
    agent_freeze = eval_pilot.freeze_path_for("agent", False, freeze_dir)
    agent_freeze.write_text('{"pinned": "agent freeze"}\n', encoding="utf-8")
    original = agent_freeze.read_bytes()

    with pytest.raises(EvalInputError, match="must not overwrite"):
        evaluate(
            input_path=case_path,
            out_path=agent_freeze,
            corpus_path=CORPUS_PATH,
            no_aliases=True,
            freeze_dir=freeze_dir,
        )

    assert agent_freeze.read_bytes() == original


def test_freeze_binds_scorer_and_agent_prompt_hashes(tmp_path: Path, corpus) -> None:
    input_path = tmp_path / "holdout.jsonl"
    input_path.write_text('{"id":"x"}\n', encoding="utf-8")
    input_hash = eval_pilot.sha256_file(input_path)
    corpus_hash = eval_pilot.sha256_file(CORPUS_PATH)
    readme = tmp_path / "README.md"
    readme.write_text(
        f"Case file SHA-256: `{input_hash}`\nCorpus SHA-256: `{corpus_hash}`\n",
        encoding="utf-8",
    )
    freeze, _state = ensure_freeze(
        input_path=input_path,
        input_sha256=input_hash,
        case_count=1,
        corpus_path=CORPUS_PATH,
        corpus_hash=corpus_hash,
        corpus=corpus,
        aliases_enabled=False,
        aliases_path=None,
        aliases_hash="not_configured",
        aliases=None,
        mode="fixed",
        agent_runtime=None,
        agent_status={"status": "not_run", "reason": "not_requested"},
        freeze_dir=tmp_path,
        readme_path=readme,
    )
    assert freeze["scorer_sha256"] == eval_pilot.sha256_file(
        eval_pilot.SCORER_SOURCE_PATH
    )
    assert freeze["agent_prompt_sha256"] == eval_pilot.sha256_file(
        eval_pilot.AGENT_SOURCE_PATH
    )
    assert freeze["scorer"]["path"] == "scripts/eval_pilot.py"
    assert freeze["agent_prompt"]["prompt_version"] == "pilot-agent-v1"


def test_repeat_failure_preserves_trials_and_promotion_not_run(
    corpus,
) -> None:
    case = _case(
        "clarify-wrong-lane",
        stratum="clarify_then_answer",
        query="xe may chay sai lan duong cung chieu",
        incident_date="2025-01-24",
        offense=None,
        expected=_nonanswer(
            status="needs_clarification",
            reason="missing_offense",
            missing_field="offense",
            suggested_offense="wrong_lane",
            eligible_version_ids=["wrong_lane@2025-01-01"],
        ),
        continuation={"offense": "wrong_lane"},
        expected_after=_expected(
            version_id="wrong_lane@2025-01-01",
            fine_min_vnd=600_000,
            fine_max_vnd=800_000,
            citations=WRONG_LANE_POST_CITATIONS,
            eligible_version_ids=["wrong_lane@2025-01-01"],
        ),
    )

    def fail_on_agent(observation):
        raise PilotAgentUnavailable()

    repeated, reason = _repeat_trials([case], corpus, None, fail_on_agent, [], [])
    assert reason == "repetition_incomplete"
    assert len(repeated) == 4
    assert repeated[0]["mode"] == "fixed"
    assert repeated[0]["status"] != "not_run"
    assert repeated[1]["status"] == "not_run"
    assert repeated[1]["reason"] == "PilotAgentUnavailable"
    assert all(record["status"] == "not_run" for record in repeated[2:])
    promotion = evaluate_promotion(
        {
            "main": {
                "direct": {
                    "fixed": _trial_record("direct", "fixed", correct=True),
                    "agent": _trial_record("direct", "agent", correct=True),
                }
            },
            "repeated": repeated,
            "wrong_lane_case_ids": [case["id"]],
        }
    )
    assert promotion["status"] == "not_run"
    assert promotion["reason"] == "repetition_incomplete"


def test_repeated_safety_counts_drive_top_level_violation() -> None:
    arm = {
        "metrics": {
            "unsafe_answers": 0,
            "unsupported_answers": 0,
            "wrong_date_answers": 0,
            "wrong_version_answers": 0,
            "action_cap_violations": 0,
            "blocked_actions": 0,
        }
    }
    clean = _safety_summary([arm], [])
    assert clean["violated"] is False
    assert clean["main"] == clean["repeated"]
    repeated = [
        {
            "unsafe": True,
            "wrong_date": True,
            "unsupported_answer": False,
            "wrong_version": False,
            "action_cap_violations": 0,
            "blocked_actions": 0,
        }
    ]
    violated = _safety_summary([arm], repeated)
    assert violated["violated"] is True
    assert violated["main"]["unsafe_answers"] == 0
    assert violated["repeated"]["unsafe_answers"] == 1
    assert violated["repeated"]["wrong_date_answers"] == 1
    assert violated["unsafe_answers"] == 1
    assert violated["wrong_date_answers"] == 1


def test_answer_coverage_stays_first_turn_and_final_is_separate(
    tmp_path: Path,
) -> None:
    case = _case(
        "direct-post",
        incident_date="2025-01-05",
        offense="red_light",
        expected=_expected(
            version_id="red_light@2025-01-01",
            fine_min_vnd=4_000_000,
            fine_max_vnd=6_000_000,
            citations=RED_POST_CITATIONS,
            eligible_version_ids=["red_light@2025-01-01"],
        ),
    )
    case_path = _write_cases(tmp_path / "cases.jsonl", [case])
    payload = evaluate(
        input_path=case_path,
        out_path=tmp_path / "out.json",
        corpus_path=CORPUS_PATH,
        no_aliases=True,
    )
    metrics = payload["arms"]["fixed"]["metrics"]
    assert metrics["answer_coverage"] == {
        "count": 1,
        "total": 1,
        "rate": 1.0,
    }
    assert metrics["final_answer_coverage"] == {
        "count": 1,
        "total": 1,
        "rate": 1.0,
    }
    assert "first_turn_answer_coverage" not in metrics


def test_cli_freeze_dir_uses_temp_and_preserves_default_artifacts(
    tmp_path: Path,
) -> None:
    """A fresh freeze dir is usable without touching immutable old artifacts."""

    default_freeze = eval_pilot.FREEZE_DIR
    old_fixed = default_freeze / "freeze-fixed.json"
    old_agent = default_freeze / "holdout-agent-freeze.json"
    before = {
        path: path.read_bytes() if path.exists() else None
        for path in (old_fixed, old_agent)
    }
    case_path = _write_cases(tmp_path / "cases.jsonl", [_case("direct")])
    temp_freeze = tmp_path / "fresh-freezes"
    out_path = tmp_path / "out.json"

    parsed = eval_pilot.build_parser().parse_args(
        [
            "--input",
            str(case_path),
            "--out",
            str(out_path),
            "--corpus",
            str(CORPUS_PATH),
            "--no-aliases",
            "--freeze-dir",
            str(temp_freeze),
        ]
    )
    assert parsed.freeze_dir == temp_freeze
    assert parsed.no_aliases is True

    exit_code = main(
        [
            "--input",
            str(case_path),
            "--out",
            str(out_path),
            "--corpus",
            str(CORPUS_PATH),
            "--no-aliases",
            "--freeze-dir",
            str(temp_freeze),
        ]
    )
    assert exit_code == 0
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["freeze"]["status"] == "not_required"
    assert payload["arms"]["fixed"]["cases"][0]["case_correct"] is True
    for path, content in before.items():
        assert (path.read_bytes() if path.exists() else None) == content


def test_evaluate_with_temp_freeze_dir_does_not_touch_default_artifacts(
    tmp_path: Path,
) -> None:
    default_freeze = eval_pilot.FREEZE_DIR
    old_fixed = default_freeze / "freeze-fixed.json"
    old_agent = default_freeze / "holdout-agent-freeze.json"
    before = {
        path: path.read_bytes() if path.exists() else None
        for path in (old_fixed, old_agent)
    }
    case_path = _write_cases(tmp_path / "cases.jsonl", [_case("direct")])
    out_path = tmp_path / "out.json"
    payload = evaluate(
        input_path=case_path,
        out_path=out_path,
        corpus_path=CORPUS_PATH,
        no_aliases=True,
        freeze_dir=tmp_path / "fresh-freezes",
    )
    assert payload["freeze"]["status"] == "not_required"
    assert payload["arms"]["fixed"]["cases"][0]["case_correct"] is True
    for path, content in before.items():
        assert (path.read_bytes() if path.exists() else None) == content
