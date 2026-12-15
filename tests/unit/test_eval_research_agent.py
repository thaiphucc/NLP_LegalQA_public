from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "eval_research_agent.py"
_SPEC = importlib.util.spec_from_file_location("eval_research_agent", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
eval_research_agent = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = eval_research_agent
_SPEC.loader.exec_module(eval_research_agent)


def test_coverage_requires_exact_uid_not_parent_child_or_substring() -> None:
    required = (
        "36/2024/QH15::article::11::clause::2",
        "168/2024/NĐ-CP::article::6::clause::3::point::đ",
    )
    observed = [
        "36/2024/QH15::article::11",
        "36/2024/QH15::article::11::clause::2::point::a",
        "36/2024/QH15::article::110::clause::2",
        "168/2024/NĐ-CP::article::6::clause::3::point::đ",
    ]

    covered, total = eval_research_agent._coverage(required, observed)

    assert (covered, total) == (1, 2)


def test_coverage_handles_empty_and_duplicate_required() -> None:
    required = (
        "36/2024/QH15::article::11::clause::2",
        "36/2024/QH15::article::11::clause::2",
    )

    covered, total = eval_research_agent._coverage(
        required, ["36/2024/QH15::article::11::clause::2"]
    )

    assert (covered, total) == (2, 2)
    assert eval_research_agent._coverage((), []) == (0, 0)


def _record(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "arm": "agent",
        "group": "direct_definition",
        "expected_status": "answered",
        "status": "answered",
        "error_code": None,
        "required_evidence_count": 2,
        "covered_evidence_count": 2,
        "claims_submitted": 1,
        "claims_supported": 1,
        "model_calls": 2,
        "tool_calls": 1,
        "input_tokens": 10,
        "output_tokens": 5,
        "elapsed_ms": 100,
    }
    base.update(overrides)
    return base


def test_summary_counts_cases_with_all_required_evidence() -> None:
    records = [
        _record(),
        _record(status="abstained"),
        _record(required_evidence_count=1, covered_evidence_count=0),
        _record(required_evidence_count=0, covered_evidence_count=0),
    ]

    summary = eval_research_agent._summarize(records, "agent")

    assert summary["cases_with_required_evidence"] == 3
    assert summary["cases_all_required_evidence"] == 2
    assert summary["cases_answered_all_required_evidence"] == 1
    assert summary["all_required_evidence_rate"] == 2 / 3


def test_summary_call_averages_use_usage_available_cases() -> None:
    records = [
        _record(model_calls=4, tool_calls=2),
        _record(
            status="error",
            error_code="timeout",
            model_calls=0,
            tool_calls=0,
        ),
    ]

    summary = eval_research_agent._summarize(records, "agent")

    assert summary["cases"] == 2
    assert summary["errors"] == 1
    assert summary["usage_available_cases"] == 1
    assert summary["avg_model_calls"] == 4
    assert summary["avg_tool_calls"] == 2


def test_group_summary_keeps_required_empty_group_at_none_coverage() -> None:
    records = [
        _record(group="refusal", required_evidence_count=0, covered_evidence_count=0),
        _record(group="direct_definition"),
    ]

    groups = eval_research_agent._summarize_groups(records, "agent")

    assert groups["refusal"]["cases_all_required_evidence"] == 0
    assert groups["refusal"]["required_evidence_coverage"] is None
    assert groups["direct_definition"]["cases_all_required_evidence"] == 1
