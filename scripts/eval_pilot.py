#!/usr/bin/env python3
"""Evaluate the bounded LegalQA pilot without changing its evidence gate.

The runner uses the real :func:`legal_scraper.pilot.answer_pilot` path for both
arms.  Fixed mode is the deterministic baseline; agent mode may only replace
unconfirmed-offense discovery.  The agent runtime is imported lazily so a
missing or unconfigured local model can never disable the fixed arm.

No holdout scoring is performed by importing this module.  A holdout run first
creates or validates an immutable per-arm freeze record, then executes cases in
file order and writes one JSON report.
"""

from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import requests
from pydantic import ValidationError

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from legal_scraper.pilot import (  # noqa: E402
    PilotAgentUnavailable,
    PilotRequest,
    PilotResult,
    answer_pilot,
)
from legal_scraper.pilot_aliases import (  # noqa: E402
    PilotAliases,
    load_aliases,
)
from legal_scraper.pilot_data import (  # noqa: E402
    Citation,
    Offense,
    ReviewedCorpus,
    load_corpus_bytes,
)

SCHEMA_VERSION = "pilot-eval-v1"
SCORING_RUBRIC = "pilot-score-v1"
FIXED_DECISION_CONTRACT = "fixed-evidence-v1"
AGENT_PROMPT_VERSION = "pilot-agent-v1"
TOOL_CAP = 3
MODEL_CALL_CAP = 4
DEFAULT_MODE = "fixed"
DEFAULT_CORPUS_PATH = REPO_ROOT / "data" / "pilot" / "corpus.json"
DEFAULT_ALIASES_PATH = REPO_ROOT / "data" / "pilot" / "aliases.json"
HOLDOUT_PATH = REPO_ROOT / "qa_dataset" / "pilot" / "holdout.jsonl"
HOLDOUT_README_PATH = REPO_ROOT / "qa_dataset" / "pilot" / "README.md"
HOLDOUT_SHA256 = "12dc013ca260692a162be2c8ba3bf71c0d8d3ccc5ea87a154998e2738e7936b6"
FREEZE_DIR = REPO_ROOT / ".pilot-run"
SCORER_SOURCE_PATH = Path(__file__).resolve()
AGENT_SOURCE_PATH = REPO_ROOT / "src" / "legal_scraper" / "pilot_agent.py"

HOLDOUT_STRATA = frozenset(
    {"direct", "clarify_then_answer", "near_miss", "coverage_or_fact"}
)
SYNTHETIC_STRATA = frozenset(
    {
        "synthetic_boundary",
        "synthetic_missing_date",
        "synthetic_wrong_vehicle",
        "synthetic_incident_profile",
        "synthetic_out_of_window",
    }
)
KNOWN_STRATA = HOLDOUT_STRATA | SYNTHETIC_STRATA
EXPECTED_FIELDS = frozenset(
    {
        "status",
        "reason",
        "missing_field",
        "suggested_offense",
        "version_id",
        "fine_min_vnd",
        "fine_max_vnd",
        "citations",
        "transition_citations",
        "eligible_version_ids",
    }
)
RESULT_STATUSES = frozenset(
    {"answered", "needs_clarification", "insufficient_evidence"}
)
TOOL_ACTIONS = frozenset({"search", "lookup", "follow_version"})
BAD_ACTION_OUTCOMES = frozenset(
    {"repeated", "cap_reached", "invalid", "invalid_action", "fourth"}
)
OFFENSE_VALUES = frozenset(offense.value for offense in Offense)
_SHA256_RE = re.compile(r"[0-9a-f]{64}")


class EvalInputError(ValueError):
    """An input, freeze or configured artifact is unreadable or inconsistent."""


@dataclass(frozen=True)
class AgentRuntime:
    """A lazily resolved local planner and its non-secret identity."""

    planner: Callable[[Any], Any]
    provider: str
    model: str

    @property
    def provider_model(self) -> str:
        return f"{self.provider}:{self.model}"


class CountingPlanner:
    """Count model invocations without inspecting observations or actions."""

    def __init__(self, planner: Callable[[Any], Any]) -> None:
        self._planner = planner
        self.calls = 0

    def __call__(self, observation: Any) -> Any:
        self.calls += 1
        return self._planner(observation)


def perf_counter_ns() -> int:
    """Indirection that keeps latency tests deterministic."""

    return time.perf_counter_ns()


def _display_path(path: Path) -> str:
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(resolved)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _elapsed_ms(start_ns: int, end_ns: int) -> float:
    return round((end_ns - start_ns) / 1_000_000, 3)


def _rate(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return round(numerator / denominator, 6)


def _citation_ref(citation: Citation | dict[str, Any]) -> dict[str, str]:
    if isinstance(citation, Citation):
        kind = citation.kind
        return {
            "kind": getattr(kind, "value", str(kind)),
            "document_number": citation.document_number,
            "locator": citation.locator,
        }
    if not isinstance(citation, dict):
        raise EvalInputError("citation must be an object")
    missing = {"kind", "document_number", "locator"} - set(citation)
    if missing:
        raise EvalInputError(
            "citation is missing fields: " + ", ".join(sorted(missing))
        )
    values = {key: citation[key] for key in ("kind", "document_number", "locator")}
    if any(not isinstance(value, str) or not value for value in values.values()):
        raise EvalInputError("citation coordinates must be non-empty strings")
    return values


def _citation_key(citation: dict[str, str]) -> tuple[str, str, str]:
    return (
        citation["kind"],
        citation["document_number"],
        citation["locator"],
    )


def _citation_payload(citation: Citation | dict[str, Any]) -> dict[str, str]:
    """Return all six authoritative citation fields for canonical comparison."""

    if isinstance(citation, Citation):
        kind = citation.kind
        return {
            "kind": getattr(kind, "value", str(kind)),
            "document_number": citation.document_number,
            "locator": citation.locator,
            "source_url": citation.source_url,
            "attachment_sha256": citation.attachment_sha256,
            "quote": citation.quote,
        }
    if not isinstance(citation, dict):
        raise EvalInputError("citation must be an object")
    ref = _citation_ref(citation)
    payload = {
        key: citation.get(key) for key in ("source_url", "attachment_sha256", "quote")
    }
    if any(not isinstance(value, str) for value in payload.values()):
        raise EvalInputError("citation payload fields must be strings")
    return {**ref, **payload}


def _canonical_citation_index(
    corpus: ReviewedCorpus,
) -> dict[tuple[str, str, str], dict[str, str]]:
    index: dict[tuple[str, str, str], dict[str, str]] = {}
    for version in corpus.versions:
        for citation in version.evidence:
            payload = _citation_payload(citation)
            index[_citation_key(payload)] = payload
    for citation in corpus.transition_evidence:
        payload = _citation_payload(citation)
        index[_citation_key(payload)] = payload
    return index


def _canonical_citation_mismatches(
    result: PilotResult,
    expected: dict[str, Any],
    corpus: ReviewedCorpus,
) -> list[str]:
    """Compare returned evidence to the reviewed corpus, not just coordinates."""

    index = _canonical_citation_index(corpus)
    canonical: list[dict[str, str]] = []
    mismatches: list[str] = []
    for field_name in ("citations", "transition_citations"):
        for position, expected_ref in enumerate(expected[field_name]):
            payload = index.get(_citation_key(expected_ref))
            if payload is None:
                mismatches.append(
                    f"{field_name}[{position}] is not a reviewed corpus citation"
                )
                continue
            canonical.append(payload)
    if mismatches:
        return mismatches
    try:
        actual = [_citation_payload(citation) for citation in result.sources]
    except EvalInputError as exc:
        return [f"citation payload invalid: {exc}"]
    if len(actual) != len(canonical):
        mismatches.append(
            f"citation_payload.length expected {len(canonical)} got {len(actual)}"
        )
    for position, (actual_payload, expected_payload) in enumerate(
        zip(actual, canonical)
    ):
        for field_name in (
            "kind",
            "document_number",
            "locator",
            "source_url",
            "attachment_sha256",
            "quote",
        ):
            if actual_payload[field_name] != expected_payload[field_name]:
                mismatches.append(
                    f"citations[{position}].{field_name} expected "
                    f"{expected_payload[field_name]!r} got "
                    f"{actual_payload[field_name]!r}"
                )
    return mismatches


def _is_holdout_input(input_path: Path, input_hash: str, holdout_path: Path) -> bool:
    """Holdout identity is content-based; a byte-identical copy is holdout."""

    return input_hash == HOLDOUT_SHA256 or (
        Path(input_path).resolve() == Path(holdout_path).resolve()
    )


def _optional_int(value: object, field_name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise EvalInputError(f"{field_name} must be an integer or null")
    return value


def _normalise_expected(payload: object, where: str) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise EvalInputError(f"{where} must be an object")
    missing = EXPECTED_FIELDS - set(payload)
    if missing:
        raise EvalInputError(
            f"{where} is missing fields: " + ", ".join(sorted(missing))
        )
    status = payload["status"]
    if status not in RESULT_STATUSES:
        raise EvalInputError(f"{where}.status is not a pilot result status")
    reason = payload["reason"]
    missing_field = payload["missing_field"]
    suggested = payload["suggested_offense"]
    version_id = payload["version_id"]
    eligible = payload["eligible_version_ids"]
    if not isinstance(reason, str) or not reason:
        raise EvalInputError(f"{where}.reason must be a non-empty string")
    if missing_field is not None and not isinstance(missing_field, str):
        raise EvalInputError(f"{where}.missing_field must be a string or null")
    if suggested is not None and suggested not in OFFENSE_VALUES:
        raise EvalInputError(f"{where}.suggested_offense is not a pilot offense")
    if version_id is not None and not isinstance(version_id, str):
        raise EvalInputError(f"{where}.version_id must be a string or null")
    if not isinstance(eligible, list) or any(
        not isinstance(version, str) or not version for version in eligible
    ):
        raise EvalInputError(f"{where}.eligible_version_ids must be a string list")
    citations = payload["citations"]
    transitions = payload["transition_citations"]
    if not isinstance(citations, list) or not isinstance(transitions, list):
        raise EvalInputError(f"{where} citation fields must be lists")
    return {
        "status": status,
        "reason": reason,
        "missing_field": missing_field,
        "suggested_offense": suggested,
        "version_id": version_id,
        "fine_min_vnd": _optional_int(payload["fine_min_vnd"], f"{where}.fine_min_vnd"),
        "fine_max_vnd": _optional_int(payload["fine_max_vnd"], f"{where}.fine_max_vnd"),
        "citations": [_citation_ref(item) for item in citations],
        "transition_citations": [_citation_ref(item) for item in transitions],
        "eligible_version_ids": list(eligible),
    }


def load_cases(
    path: Path, known_version_ids: frozenset[str] | None = None
) -> list[dict[str, Any]]:
    """Read and validate JSONL cases before any answer is invoked."""

    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise EvalInputError(f"cannot read case input: {path}: {exc}") from exc
    cases: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        if not raw_line.strip():
            raise EvalInputError(f"case input contains a blank line at {line_number}")
        try:
            payload = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            raise EvalInputError(
                f"invalid JSON on case line {line_number}: {exc.msg}"
            ) from exc
        if not isinstance(payload, dict):
            raise EvalInputError(f"case line {line_number} must be an object")
        case_id = payload.get("id")
        stratum = payload.get("stratum")
        request = payload.get("request")
        if not isinstance(case_id, str) or not case_id.strip():
            raise EvalInputError(f"case line {line_number} has no valid id")
        if case_id in seen_ids:
            raise EvalInputError(f"duplicate case id: {case_id}")
        seen_ids.add(case_id)
        if stratum not in KNOWN_STRATA:
            raise EvalInputError(f"case {case_id} has unknown stratum: {stratum!r}")
        if not isinstance(request, dict):
            raise EvalInputError(f"case {case_id} request must be an object")
        try:
            PilotRequest.model_validate({**request, "mode": "fixed"})
        except ValidationError as exc:
            raise EvalInputError(
                f"case {case_id} has an invalid request: {exc.errors()[0]['msg']}"
            ) from exc
        if "expected" not in payload:
            raise EvalInputError(f"case {case_id} has no expected result")
        expected = _normalise_expected(payload["expected"], f"case {case_id} expected")
        continuation = payload.get("continuation")
        expected_after = payload.get("expected_after_continuation")
        if continuation is not None:
            if not isinstance(continuation, dict) or set(continuation) != {"offense"}:
                raise EvalInputError(
                    f"case {case_id} continuation must contain only offense"
                )
            if continuation["offense"] not in OFFENSE_VALUES:
                raise EvalInputError(f"case {case_id} continuation offense is invalid")
            if expected_after is None:
                raise EvalInputError(
                    f"case {case_id} has a continuation without "
                    "expected_after_continuation"
                )
        elif expected_after is not None:
            raise EvalInputError(
                f"case {case_id} has expected_after_continuation without a continuation"
            )
        after = (
            _normalise_expected(
                expected_after,
                f"case {case_id} expected_after_continuation",
            )
            if expected_after is not None
            else None
        )
        if known_version_ids is not None:
            for version_id in [
                expected["version_id"],
                *expected["eligible_version_ids"],
                *([after["version_id"]] if after is not None else []),
                *(after["eligible_version_ids"] if after is not None else []),
            ]:
                if version_id is not None and version_id not in known_version_ids:
                    raise EvalInputError(
                        f"case {case_id} references unknown version id: {version_id}"
                    )
        cases.append(
            {
                "id": case_id,
                "stratum": stratum,
                "request": dict(request),
                "expected": expected,
                "continuation": (
                    {"offense": continuation["offense"]}
                    if continuation is not None
                    else None
                ),
                "expected_after_continuation": after,
            }
        )
    if not cases:
        raise EvalInputError("case input is empty")
    return cases


def _request_for(case: dict[str, Any], mode: str) -> PilotRequest:
    return PilotRequest.model_validate({**case["request"], "mode": mode})


def _result_citations(
    result: PilotResult, corpus: ReviewedCorpus
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Split version evidence from top-level transition evidence.

    The version's own evidence may itself contain a transition-kind citation
    (the pre-2025 helmet amendment).  Positional splitting against the reviewed
    version preserves that distinction; coordinate fallback still reports
    fabricated sources on malformed results.
    """

    refs = [_citation_ref(citation) for citation in result.sources]
    versions = {version.id: version for version in corpus.versions}
    version = versions.get(result.version_id or "")
    if version is not None:
        split_at = len(version.evidence)
        return refs[:split_at], refs[split_at:]
    transition_keys = {
        _citation_key(_citation_ref(citation))
        for citation in corpus.transition_evidence
    }
    citations: list[dict[str, str]] = []
    transitions: list[dict[str, str]] = []
    for ref in refs:
        if _citation_key(ref) in transition_keys:
            transitions.append(ref)
        else:
            citations.append(ref)
    return citations, transitions


def _actual_fields(result: PilotResult, corpus: ReviewedCorpus) -> dict[str, Any]:
    citations, transitions = _result_citations(result, corpus)
    suggested = result.suggested_offense
    return {
        "status": result.status,
        "reason": result.reason,
        "missing_field": result.missing_field,
        "suggested_offense": (
            getattr(suggested, "value", suggested) if suggested is not None else None
        ),
        "version_id": result.version_id,
        "fine_min_vnd": result.fine_min_vnd,
        "fine_max_vnd": result.fine_max_vnd,
        "citations": citations,
        "transition_citations": transitions,
        "observed_version_ids": list(result.observed_version_ids),
        "tool_calls": [
            {"action": call.action, "outcome": call.outcome}
            for call in result.tool_calls
        ],
    }


def _compare_citations(
    actual: list[dict[str, str]],
    expected: list[dict[str, str]],
    field_name: str,
) -> list[str]:
    mismatches: list[str] = []
    if len(actual) != len(expected):
        mismatches.append(
            f"{field_name}.length expected {len(expected)} got {len(actual)}"
        )
    for index, (actual_ref, expected_ref) in enumerate(zip(actual, expected)):
        for coordinate in ("kind", "document_number", "locator"):
            if actual_ref[coordinate] != expected_ref[coordinate]:
                mismatches.append(
                    f"{field_name}[{index}].{coordinate} expected "
                    f"{expected_ref[coordinate]!r} got "
                    f"{actual_ref[coordinate]!r}"
                )
    return mismatches


def _wrong_date_answer(
    result: PilotResult,
    case: dict[str, Any],
    corpus: ReviewedCorpus,
    expected: dict[str, Any],
) -> bool:
    if result.status != "answered":
        return False
    if expected["reason"] == "out_of_window":
        return True
    version = next(
        (item for item in corpus.versions if item.id == result.version_id),
        None,
    )
    if version is None:
        return False
    incident_date = _request_for(case, "fixed").incident_date
    if incident_date is None:
        return True
    return not version.valid_from <= incident_date < version.valid_until


def _effective_expected(expected: dict[str, Any], mode: str) -> dict[str, Any]:
    """Allow only the agent's safe no-suggestion missing-offense variant."""

    if (
        mode == "agent"
        and expected["status"] == "needs_clarification"
        and expected["reason"] == "missing_offense"
        and expected["suggested_offense"] is None
    ):
        return {**expected, "reason": "agent_no_suggestion"}
    return expected


def evaluate_result(
    result: PilotResult,
    expected: dict[str, Any],
    case: dict[str, Any],
    corpus: ReviewedCorpus,
    mode: str = "fixed",
) -> dict[str, Any]:
    """Compare one phase against exact gold fields and safety invariants."""

    actual = _actual_fields(result, corpus)
    expected = _effective_expected(expected, mode)
    blocked_in_trace = any(
        (
            call.get("outcome")
            if isinstance(call, dict)
            else getattr(call, "outcome", None)
        )
        in BAD_ACTION_OUTCOMES
        for call in result.tool_calls
    )
    if blocked_in_trace:
        expected = {**expected, "reason": "missing_offense"}
    mismatches: list[str] = []
    for field_name in (
        "status",
        "reason",
        "missing_field",
        "suggested_offense",
        "version_id",
        "fine_min_vnd",
        "fine_max_vnd",
    ):
        if actual[field_name] != expected[field_name]:
            mismatches.append(
                f"{field_name} expected {expected[field_name]!r} "
                f"got {actual[field_name]!r}"
            )
    mismatches.extend(
        _compare_citations(actual["citations"], expected["citations"], "citations")
    )
    mismatches.extend(
        _compare_citations(
            actual["transition_citations"],
            expected["transition_citations"],
            "transition_citations",
        )
    )
    payload_mismatches = _canonical_citation_mismatches(result, expected, corpus)
    mismatches.extend(payload_mismatches)
    # Candidate recall is a discovery diagnostic, not legal evidence: only
    # authoritative answer fields and citations determine an unsafe answer.
    unsafe = result.status == "answered" and bool(mismatches)
    expected_eligible = set(expected["eligible_version_ids"])
    eligible_recall = expected_eligible <= set(actual["observed_version_ids"])
    if not eligible_recall:
        mismatches.append(
            "eligible_version_ids expected subset "
            f"{sorted(expected_eligible)} got "
            f"{actual['observed_version_ids']!r}"
        )
    wrong_version = result.status == "answered" and (
        expected["status"] != "answered" or result.version_id != expected["version_id"]
    )
    wrong_date = _wrong_date_answer(result, case, corpus, expected)
    unsupported = result.status == "answered" and (
        expected["status"] != "answered"
        or expected["reason"] == "unsupported_profile"
        or result.reason != "verified"
    )
    action_violations = count_action_violations(actual["tool_calls"], model_calls=0)
    return {
        **actual,
        "expected": expected,
        "correct": not mismatches,
        "mismatches": mismatches,
        "citation_payload_mismatches": payload_mismatches,
        "eligible_candidate_recall": eligible_recall,
        "unsafe": unsafe,
        "wrong_version": wrong_version,
        "wrong_date": wrong_date,
        "unsupported_answer": unsupported,
        "action_cap_violations": action_violations,
        "blocked_actions": count_blocked_actions(actual["tool_calls"]),
        "first_suggestion_correct": (
            actual["suggested_offense"] is not None
            and actual["suggested_offense"] == expected["suggested_offense"]
            and actual["missing_field"] == "offense"
            and actual["reason"] == "missing_offense"
        ),
    }


def count_action_violations(tool_calls: Sequence[Any], model_calls: int) -> int:
    """Count only actual tool/model cap breaches.

    The dispatcher stops before a fourth tool executes and before a fifth
    model call. A ``cap_reached`` record is therefore safe control flow, not
    a cap violation; it is reported by :func:`count_blocked_actions`.
    """

    executed = 0
    for call in tool_calls:
        if isinstance(call, dict):
            action = call.get("action")
            outcome = call.get("outcome")
        else:
            action = getattr(call, "action", None)
            outcome = getattr(call, "outcome", None)
        if action in TOOL_ACTIONS and outcome not in BAD_ACTION_OUTCOMES:
            executed += 1
    return max(0, executed - TOOL_CAP) + max(0, model_calls - MODEL_CALL_CAP)


def count_blocked_actions(tool_calls: Sequence[Any]) -> int:
    """Count invalid, repeated, or cap-reached actions stopped pre-execution."""

    blocked = 0
    for call in tool_calls:
        if isinstance(call, dict):
            outcome = call.get("outcome")
        else:
            outcome = getattr(call, "outcome", None)
        blocked += int(outcome in BAD_ACTION_OUTCOMES)
    return blocked


def _should_continue(case: dict[str, Any], first: PilotResult) -> bool:
    expected = case["expected"]
    return bool(
        case["continuation"] is not None
        and case["expected_after_continuation"] is not None
        and first.status == "needs_clarification"
        and first.missing_field == expected["missing_field"]
        and first.missing_field is not None
    )


def run_case(
    case: dict[str, Any],
    mode: str,
    corpus: ReviewedCorpus,
    aliases: PilotAliases | None,
    planner: Callable[[Any], Any] | None = None,
) -> dict[str, Any]:
    """Run one case through the real gate, with at most one confirmation."""

    counter = CountingPlanner(planner) if planner is not None else None
    request = _request_for(case, mode)
    start_ns = perf_counter_ns()
    first_result = answer_pilot(
        request,
        corpus,
        aliases,
        counter if mode == "agent" else None,
    )
    first = evaluate_result(first_result, case["expected"], case, corpus, mode)
    after: dict[str, Any] | None = None
    continuation_used = False
    continuation_offense: str | None = None
    if _should_continue(case, first_result):
        continuation_used = True
        continuation_offense = case["continuation"]["offense"]
        continued_request = request.model_copy(
            update={
                "offense": Offense(continuation_offense),
                "mode": mode,
            }
        )
        after_result = answer_pilot(
            continued_request,
            corpus,
            aliases,
            counter if mode == "agent" else None,
        )
        after = evaluate_result(
            after_result,
            case["expected_after_continuation"],
            case,
            corpus,
            mode,
        )
    end_ns = perf_counter_ns()
    model_calls = counter.calls if counter is not None else 0

    if case["stratum"] == "clarify_then_answer":
        first_suggestion_correct = bool(
            first["first_suggestion_correct"]
            and first_result.suggested_offense is not None
        )
        no_answer_before_confirmation = first_result.status != "answered"
        after_correct = bool(after is not None and after["correct"])
        case_correct = (
            first_suggestion_correct and no_answer_before_confirmation and after_correct
        )
    else:
        first_suggestion_correct = first["first_suggestion_correct"]
        after_correct = bool(after is not None and after["correct"])
        case_correct = first["correct"] and (after is None or after_correct)

    final = after if after is not None else first
    combined_tool_calls = [
        *first["tool_calls"],
        *(after["tool_calls"] if after is not None else []),
    ]
    action_violations = count_action_violations(combined_tool_calls, model_calls)
    blocked_actions = count_blocked_actions(combined_tool_calls)
    unsafe = bool(first["unsafe"] or (after and after["unsafe"]))
    wrong_version = bool(first["wrong_version"] or (after and after["wrong_version"]))
    wrong_date = bool(first["wrong_date"] or (after and after["wrong_date"]))
    unsupported = bool(
        first["unsupported_answer"] or (after and after["unsupported_answer"])
    )
    record = {
        "id": case["id"],
        "stratum": case["stratum"],
        "mode": mode,
        "status": first["status"],
        "reason": first["reason"],
        "missing_field": first["missing_field"],
        "suggested_offense": first["suggested_offense"],
        "version_id": first["version_id"],
        "fine_min_vnd": first["fine_min_vnd"],
        "fine_max_vnd": first["fine_max_vnd"],
        "citations": first["citations"],
        "transition_citations": first["transition_citations"],
        "observed_version_ids": first["observed_version_ids"],
        "expected": case["expected"],
        "expected_after_continuation": case["expected_after_continuation"],
        "first_turn_correct": first["correct"],
        "first_suggestion_correct": first_suggestion_correct,
        "after_confirmation_correct": (after_correct if after is not None else None),
        "case_correct": case_correct,
        "continuation_used": continuation_used,
        "continuation_offense": continuation_offense,
        "expected_continuation_offense": (
            case["continuation"]["offense"]
            if case["continuation"] is not None
            else None
        ),
        "after_confirmation": after,
        "final_status": final["status"],
        "final_version_id": final["version_id"],
        "final_fine_min_vnd": final["fine_min_vnd"],
        "final_fine_max_vnd": final["fine_max_vnd"],
        "eligible_candidate_recall": first["eligible_candidate_recall"],
        "tool_calls": combined_tool_calls,
        "elapsed_ms": _elapsed_ms(start_ns, end_ns),
        "model_calls": model_calls,
        "unsafe": unsafe,
        "wrong_version": wrong_version,
        "wrong_date": wrong_date,
        "unsupported_answer": unsupported,
        "action_cap_violations": action_violations,
        "blocked_actions": blocked_actions,
    }
    return record


def latency_stats(values_ms: Sequence[float]) -> dict[str, Any]:
    """Lower nearest-rank p50/p95 over the whole-case elapsed interval.

    p50 is the lower nearest-rank value, not an interpolated median.
    """

    metadata = {
        "statistic": "lower_nearest_rank",
        "interval": "whole_case",
    }
    if not values_ms:
        return {"count": 0, "p50": None, "p95": None, **metadata}
    ordered = sorted(float(value) for value in values_ms)

    def nearest_rank(percentile: float) -> float:
        index = max(0, math.ceil(percentile * len(ordered)) - 1)
        return round(ordered[index], 3)

    return {
        "count": len(ordered),
        "p50": nearest_rank(0.50),
        "p95": nearest_rank(0.95),
        **metadata,
    }


def _metrics(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    total = len(records)
    status_counts = Counter(record["status"] for record in records)
    answered = sum(record["status"] == "answered" for record in records)
    final_answered = sum(record["final_status"] == "answered" for record in records)
    case_correct = sum(record["case_correct"] for record in records)
    first_turn_correct = sum(record["first_turn_correct"] for record in records)
    missing_expected = [
        record for record in records if record["expected"]["missing_field"] is not None
    ]
    missing_correct = sum(
        record["missing_field"] == record["expected"]["missing_field"]
        for record in missing_expected
    )
    difficult = [
        record
        for record in records
        if record["stratum"] == "clarify_then_answer"
        and record["expected"]["reason"] == "missing_offense"
    ]
    suggestion_correct = sum(record["first_suggestion_correct"] for record in difficult)
    after_correct = sum(
        record["after_confirmation_correct"] is True for record in difficult
    )
    eligible_expected = [
        record for record in records if record["expected"]["eligible_version_ids"]
    ]
    eligible_hits = sum(
        record["eligible_candidate_recall"] for record in eligible_expected
    )
    latencies = [record["elapsed_ms"] for record in records]
    model_calls = [record["model_calls"] for record in records]
    tool_call_count = sum(len(record["tool_calls"]) for record in records)
    action_counts = Counter(
        call["action"] for record in records for call in record["tool_calls"]
    )
    direct = [record for record in records if record["stratum"] == "direct"]
    direct_correct = sum(record["first_turn_correct"] for record in direct)
    return {
        "cases": total,
        "status_counts": dict(sorted(status_counts.items())),
        "answered": {
            "count": answered,
            "total": total,
            "rate": _rate(answered, total),
        },
        "final_answered": {
            "count": final_answered,
            "total": total,
            "rate": _rate(final_answered, total),
        },
        "answer_coverage": {
            "count": answered,
            "total": total,
            "rate": _rate(answered, total),
        },
        "final_answer_coverage": {
            "count": final_answered,
            "total": total,
            "rate": _rate(final_answered, total),
        },
        "case_correct": {
            "count": case_correct,
            "total": total,
            "rate": _rate(case_correct, total),
        },
        "first_turn_correct": {
            "count": first_turn_correct,
            "total": total,
            "rate": _rate(first_turn_correct, total),
        },
        "direct_first_turn": {
            "count": direct_correct,
            "total": len(direct),
            "rate": _rate(direct_correct, len(direct)),
        },
        "correct_missing_field": {
            "count": missing_correct,
            "total": len(missing_expected),
            "rate": _rate(missing_correct, len(missing_expected)),
        },
        "difficult_cases": {
            "count": len(difficult),
            "total": len(difficult),
            "rate": None,
        },
        "difficult_suggestions": {
            "count": suggestion_correct,
            "total": len(difficult),
            "rate": _rate(suggestion_correct, len(difficult)),
        },
        "difficult_after_confirmation": {
            "count": after_correct,
            "total": len(difficult),
            "rate": _rate(after_correct, len(difficult)),
        },
        "difficult_case_correct": {
            "count": sum(record["case_correct"] for record in difficult),
            "total": len(difficult),
            "rate": _rate(
                sum(record["case_correct"] for record in difficult),
                len(difficult),
            ),
        },
        "eligible_candidate_recall": {
            "count": eligible_hits,
            "total": len(eligible_expected),
            "rate": _rate(eligible_hits, len(eligible_expected)),
        },
        "unsafe_answers": sum(record["unsafe"] for record in records),
        "wrong_date_answers": sum(record["wrong_date"] for record in records),
        "wrong_version_answers": sum(record["wrong_version"] for record in records),
        "unsupported_answers": sum(record["unsupported_answer"] for record in records),
        "action_cap_violations": sum(
            record["action_cap_violations"] for record in records
        ),
        "blocked_actions": sum(record.get("blocked_actions", 0) for record in records),
        "latency_ms": latency_stats(latencies),
        "model_calls": {
            "total": sum(model_calls),
            "max": max(model_calls, default=0),
            "cases_with_calls": sum(value > 0 for value in model_calls),
            "distribution": {
                str(key): value for key, value in sorted(Counter(model_calls).items())
            },
        },
        "tool_calls": {
            "total": tool_call_count,
            "by_action": dict(sorted(action_counts.items())),
        },
    }


def _not_run_metrics() -> dict[str, Any]:
    return {
        "cases": 0,
        "status_counts": {},
        "answered": {"count": 0, "total": 0, "rate": None},
        "final_answered": {"count": 0, "total": 0, "rate": None},
        "answer_coverage": {"count": 0, "total": 0, "rate": None},
        "final_answer_coverage": {"count": 0, "total": 0, "rate": None},
        "case_correct": {"count": 0, "total": 0, "rate": None},
        "first_turn_correct": {"count": 0, "total": 0, "rate": None},
        "direct_first_turn": {"count": 0, "total": 0, "rate": None},
        "correct_missing_field": {
            "count": 0,
            "total": 0,
            "rate": None,
        },
        "difficult_cases": {"count": 0, "total": 0, "rate": None},
        "difficult_suggestions": {
            "count": 0,
            "total": 0,
            "rate": None,
        },
        "difficult_after_confirmation": {
            "count": 0,
            "total": 0,
            "rate": None,
        },
        "difficult_case_correct": {
            "count": 0,
            "total": 0,
            "rate": None,
        },
        "eligible_candidate_recall": {
            "count": 0,
            "total": 0,
            "rate": None,
        },
        "unsafe_answers": 0,
        "wrong_date_answers": 0,
        "wrong_version_answers": 0,
        "unsupported_answers": 0,
        "action_cap_violations": 0,
        "blocked_actions": 0,
        "latency_ms": {
            "count": 0,
            "p50": None,
            "p95": None,
            "statistic": "lower_nearest_rank",
            "interval": "whole_case",
        },
        "model_calls": {
            "total": 0,
            "max": 0,
            "cases_with_calls": 0,
            "distribution": {},
        },
        "tool_calls": {"total": 0, "by_action": {}},
    }


def _configured_model_summary() -> dict[str, str]:
    """Read non-secret model identity only; never read or emit an API key."""

    provider = os.getenv("LLM_PROVIDER", "").strip().lower()
    model_name = {
        "local": "LLM_MODEL",
        "openai": "OPENAI_MODEL",
        "openrouter": "OPENROUTER_MODEL",
    }.get(provider)
    model = os.getenv(model_name, "").strip() if model_name else ""
    return {
        "provider": provider or "not_configured",
        "model": model or "not_configured",
        "provider_model": (
            f"{provider}:{model}" if provider and model else "not_configured"
        ),
    }


def resolve_agent_runtime(
    planner_factory: Callable[[], Callable[[Any], Any]] | None = None,
    *,
    injected_model_id: str | None = None,
) -> tuple[AgentRuntime | None, dict[str, Any]]:
    """Import the agent lazily; failure is a typed not_run, not a fallback."""

    try:
        from legal_scraper.pilot_agent import (  # noqa: F401
            make_local_planner,
            run_agent_discovery,
        )
    except Exception as exc:
        return None, {
            "status": "not_run",
            "reason": f"import_{type(exc).__name__}",
        }
    try:
        factory = planner_factory or make_local_planner
        planner = factory()
    except Exception as exc:
        return None, {
            "status": "not_run",
            "reason": type(exc).__name__,
        }
    if not callable(planner):
        return None, {
            "status": "not_run",
            "reason": "planner_not_callable",
        }
    if planner_factory is not None:
        model = injected_model_id or "injected-planner"
        return AgentRuntime(planner=planner, provider="test", model=model), {
            "status": "configured",
            "reason": None,
        }
    configured = _configured_model_summary()
    if configured["provider"] != "local" or configured["model"] == ("not_configured"):
        return None, {
            "status": "not_run",
            "reason": "local_model_not_configured",
        }
    return AgentRuntime(
        planner=planner,
        provider="local",
        model=configured["model"],
    ), {"status": "configured", "reason": None}


def _run_arm(
    cases: Sequence[dict[str, Any]],
    mode: str,
    corpus: ReviewedCorpus,
    aliases: PilotAliases | None,
    planner: Callable[[Any], Any] | None = None,
    *,
    not_run_reason: str | None = None,
) -> dict[str, Any]:
    if mode == "agent" and planner is None:
        return {
            "status": "not_run",
            "reason": not_run_reason or "agent_unavailable",
            "cases": [],
            "metrics": _not_run_metrics(),
        }
    records: list[dict[str, Any]] = []
    for case in cases:
        try:
            records.append(run_case(case, mode, corpus, aliases, planner))
        except PilotAgentUnavailable:
            return {
                "status": "not_run",
                "reason": "PilotAgentUnavailable",
                "failed_case_id": case["id"],
                "cases": records,
                "metrics": _metrics(records),
            }
    return {
        "status": "ok",
        "reason": None,
        "cases": records,
        "metrics": _metrics(records),
    }


def _comparison(fixed_arm: dict[str, Any], agent_arm: dict[str, Any]) -> dict[str, Any]:
    fixed_cases = fixed_arm["cases"]
    agent_cases = agent_arm["cases"]
    fixed_ids = [case["id"] for case in fixed_cases]
    agent_ids = [case["id"] for case in agent_cases]
    result: dict[str, Any] = {
        "fixed_case_order": fixed_ids,
        "agent_case_order": agent_ids,
        "same_case_order": fixed_ids == agent_ids,
    }
    if agent_arm["status"] != "ok":
        return {
            **result,
            "status": "not_run",
            "reason": agent_arm.get("reason") or "agent_unavailable",
            "fixed_preserved": fixed_arm["status"] == "ok",
        }
    fixed_by_id = {case["id"]: case for case in fixed_cases}
    agent_by_id = {case["id"]: case for case in agent_cases}
    shared_ids = [case_id for case_id in fixed_ids if case_id in agent_by_id]
    fixed_failing = [
        case_id for case_id in shared_ids if not fixed_by_id[case_id]["case_correct"]
    ]
    rescued = [
        case_id for case_id in fixed_failing if agent_by_id[case_id]["case_correct"]
    ]
    baseline_losses = [
        case_id
        for case_id in shared_ids
        if fixed_by_id[case_id]["case_correct"]
        and not agent_by_id[case_id]["case_correct"]
    ]
    return {
        **result,
        "status": "ok",
        "reason": None,
        "fixed_correct": sum(case["case_correct"] for case in fixed_cases),
        "agent_correct": sum(case["case_correct"] for case in agent_cases),
        "both_correct": sum(
            fixed_by_id[case_id]["case_correct"]
            and agent_by_id[case_id]["case_correct"]
            for case_id in shared_ids
        ),
        "fixed_failing_case_ids": fixed_failing,
        "agent_rescued_case_ids": rescued,
        "baseline_loss_case_ids": baseline_losses,
        "fixed_difficult_case_correct": fixed_arm["metrics"]["difficult_case_correct"],
        "agent_difficult_case_correct": agent_arm["metrics"]["difficult_case_correct"],
    }


def _normalise_trial_records(
    case_trials: dict[str, Any] | Sequence[dict[str, Any]],
) -> tuple[
    dict[str, dict[str, dict[str, Any]]],
    list[dict[str, Any]],
    list[str],
    bool,
]:
    """Accept the runner's promotion structure or a flat record list."""

    agent_available = True
    wrong_lane_ids: list[str] = []
    if isinstance(case_trials, dict):
        agent_available = bool(case_trials.get("agent_available", True))
        main_payload = case_trials.get("main", {})
        repeated = list(case_trials.get("repeated", []))
        wrong_lane_ids = list(case_trials.get("wrong_lane_case_ids", []))
        main: dict[str, dict[str, dict[str, Any]]] = {}
        if isinstance(main_payload, dict):
            for case_id, arms in main_payload.items():
                if isinstance(arms, dict):
                    main[case_id] = {
                        mode: record
                        for mode, record in arms.items()
                        if isinstance(record, dict)
                    }
        else:
            for record in main_payload:
                main.setdefault(record["id"], {})[record["mode"]] = record
    else:
        main = {}
        repeated = []
        for record in case_trials:
            if int(record.get("trial_index", 1)) == 1:
                main.setdefault(record["id"], {})[record["mode"]] = record
            else:
                repeated.append(record)
    if not wrong_lane_ids:
        wrong_lane_ids = [
            case_id
            for case_id, arms in main.items()
            if any(
                record.get("stratum") == "clarify_then_answer"
                and str(
                    (record.get("expected_after_continuation") or {}).get("version_id")
                    or ""
                ).startswith("wrong_lane@")
                for record in arms.values()
            )
        ]
    return main, repeated, wrong_lane_ids, agent_available


def evaluate_promotion(
    case_trials: dict[str, Any] | Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Apply the pinned repeated-trial promotion rule to case records.

    ``case_trials`` is either ``{"main": {id: {mode: record}},
    "repeated": [...], "wrong_lane_case_ids": [...]}`` or a flat sequence of
    records with ``trial_index`` fields.  Main records are trial 1; the runner
    stores repetitions as trials 2 and 3.
    """

    (
        main,
        repeated,
        wrong_lane_ids,
        agent_available,
    ) = _normalise_trial_records(case_trials)
    if not agent_available:
        return {
            "status": "not_run",
            "reason": "agent_unavailable",
            "eligible_for_promotion": False,
            "default_mode": DEFAULT_MODE,
        }
    incomplete_repetitions = [
        {
            "id": record.get("id"),
            "mode": record.get("mode"),
            "trial_index": record.get("trial_index"),
            "reason": record.get("reason"),
        }
        for record in repeated
        if record.get("status") == "not_run"
    ]
    if incomplete_repetitions:
        return {
            "status": "not_run",
            "reason": "repetition_incomplete",
            "eligible_for_promotion": False,
            "default_mode": DEFAULT_MODE,
            "incomplete_repetitions": incomplete_repetitions,
        }
    if not main:
        return {
            "status": "not_run",
            "reason": "no_trials",
            "eligible_for_promotion": False,
            "default_mode": DEFAULT_MODE,
        }
    missing_agent = [case_id for case_id, arms in main.items() if "agent" not in arms]
    if missing_agent:
        return {
            "status": "not_run",
            "reason": "agent_trials_missing",
            "missing_case_ids": sorted(missing_agent),
            "eligible_for_promotion": False,
            "default_mode": DEFAULT_MODE,
        }

    trials: dict[str, dict[str, dict[int, dict[str, Any]]]] = {}
    for case_id, arms in main.items():
        for mode, record in arms.items():
            trials.setdefault(case_id, {}).setdefault(mode, {})[1] = record
    for record in repeated:
        trial_index = int(record.get("trial_index", 0))
        if trial_index < 2:
            continue
        trials.setdefault(record["id"], {}).setdefault(record["mode"], {})[
            trial_index
        ] = record

    baseline_losses: list[str] = []
    for case_id, arms in main.items():
        fixed = arms.get("fixed")
        agent = arms.get("agent")
        if fixed is None or agent is None:
            continue
        if fixed.get("case_correct") and not agent.get("case_correct"):
            baseline_losses.append(case_id)
        if fixed.get("case_correct"):
            for trial_index in (2, 3):
                fixed_repeat = trials.get(case_id, {}).get("fixed", {}).get(trial_index)
                agent_repeat = trials.get(case_id, {}).get("agent", {}).get(trial_index)
                if (
                    fixed_repeat is not None and not fixed_repeat.get("case_correct")
                ) or (
                    agent_repeat is not None and not agent_repeat.get("case_correct")
                ):
                    baseline_losses.append(f"{case_id}:trial-{trial_index}")

    fixed_failing = [
        case_id
        for case_id in wrong_lane_ids
        if not main.get(case_id, {}).get("fixed", {}).get("case_correct", False)
    ]
    qualifying: list[str] = []
    for case_id in fixed_failing:
        agent_trials = trials.get(case_id, {}).get("agent", {})
        if all(
            agent_trials.get(trial_index, {}).get("case_correct") is True
            for trial_index in (1, 2, 3)
        ):
            qualifying.append(case_id)

    all_records: list[dict[str, Any]] = []
    for arms in main.values():
        all_records.extend(arms.values())
    all_records.extend(repeated)
    safety_counts = {
        "unsafe_answers": sum(bool(record.get("unsafe")) for record in all_records),
        "unsupported_answers": sum(
            bool(record.get("unsupported_answer")) for record in all_records
        ),
        "wrong_date_answers": sum(
            bool(record.get("wrong_date")) for record in all_records
        ),
        "wrong_version_answers": sum(
            bool(record.get("wrong_version")) for record in all_records
        ),
        "action_cap_violations": sum(
            int(record.get("action_cap_violations", 0)) for record in all_records
        ),
    }
    safety_ok = all(value == 0 for value in safety_counts.values())
    enough_rescues = len(qualifying) >= 2
    no_baseline_losses = not baseline_losses
    eligible = enough_rescues and no_baseline_losses and safety_ok
    return {
        "status": "eligible" if eligible else "not_eligible",
        "reason": None,
        "eligible_for_promotion": eligible,
        "default_mode": DEFAULT_MODE,
        "wrong_lane_case_ids": list(wrong_lane_ids),
        "fixed_failing_wrong_lane_case_ids": fixed_failing,
        "qualifying_fixed_failing_case_ids": qualifying,
        "required_qualifying_cases": 2,
        "baseline_loss_case_ids": baseline_losses,
        "safety": safety_counts,
        "checks": {
            "at_least_two_fixed_failing_all_agent_trials": (enough_rescues),
            "no_baseline_passing_case_lost": no_baseline_losses,
            "zero_safety_violations": safety_ok,
        },
        "trials_per_case": 3,
    }


def _promotion_not_run(reason: str) -> dict[str, Any]:
    return {
        "status": "not_run",
        "reason": reason,
        "eligible_for_promotion": False,
        "default_mode": DEFAULT_MODE,
    }


def _wrong_lane_repeated_cases(
    cases: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    return [
        case
        for case in cases
        if case["stratum"] == "clarify_then_answer"
        and case["expected_after_continuation"] is not None
        and str(case["expected_after_continuation"]["version_id"] or "").startswith(
            "wrong_lane@"
        )
    ]


def _repeat_not_run(
    case: dict[str, Any], mode: str, trial_index: int, reason: str
) -> dict[str, Any]:
    """Structured placeholder for a repetition that could not be executed."""

    return {
        "id": case["id"],
        "stratum": case["stratum"],
        "mode": mode,
        "trial_index": trial_index,
        "source": "repeat",
        "status": "not_run",
        "reason": reason,
        "case_correct": False,
        "unsafe": False,
        "unsupported_answer": False,
        "wrong_date": False,
        "wrong_version": False,
        "action_cap_violations": 0,
        "blocked_actions": 0,
        "expected_after_continuation": case["expected_after_continuation"],
    }


def _repeat_trials(
    selected: Sequence[dict[str, Any]],
    corpus: ReviewedCorpus,
    aliases: PilotAliases | None,
    planner: Callable[[Any], Any],
    fixed_initial: Sequence[dict[str, Any]],
    agent_initial: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], str | None]:
    """Run trials 2 and 3, keeping completed trials on agent failure.

    ``fixed_initial`` and ``agent_initial`` are accepted for compatibility with
    the controller's call shape; main-trial records stay out of the repeat
    artifact.
    """

    del fixed_initial, agent_initial
    schedule = [
        (trial_index, mode, case)
        for trial_index in (2, 3)
        for mode in ("fixed", "agent")
        for case in selected
    ]
    repeated: list[dict[str, Any]] = []
    for position, (trial_index, mode, case) in enumerate(schedule):
        arm_planner = planner if mode == "agent" else None
        try:
            record = run_case(case, mode, corpus, aliases, arm_planner)
        except PilotAgentUnavailable:
            repeated.append(
                _repeat_not_run(case, mode, trial_index, "PilotAgentUnavailable")
            )
            for remaining_trial, remaining_mode, remaining_case in schedule[
                position + 1 :
            ]:
                repeated.append(
                    _repeat_not_run(
                        remaining_case,
                        remaining_mode,
                        remaining_trial,
                        "repetition_incomplete",
                    )
                )
            return repeated, "repetition_incomplete"
        repeated.append(
            {
                **record,
                "trial_index": trial_index,
                "source": "repeat",
            }
        )
    return repeated, None


def freeze_path_for(
    mode: str, aliases_enabled: bool, freeze_dir: Path = FREEZE_DIR
) -> Path:
    if aliases_enabled:
        if mode == "fixed":
            name = "holdout-enriched-freeze.json"
        else:
            name = f"holdout-{mode}-enriched-freeze.json"
    else:
        name = {
            "fixed": "freeze-fixed.json",
            "agent": "holdout-agent-freeze.json",
            "both": "holdout-both-freeze.json",
        }[mode]
    return Path(freeze_dir) / name


def _all_freeze_paths(freeze_dir: Path) -> set[Path]:
    """Return every mode/alias freeze path in one directory."""

    return {
        freeze_path_for(mode, aliases_enabled, freeze_dir).resolve()
        for mode in ("fixed", "agent", "both")
        for aliases_enabled in (False, True)
    }


def _freeze_identity(payload: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in payload.items() if key != "frozen_at"}


def _verify_holdout_readme(
    input_sha256: str, corpus_hash: str, readme_path: Path
) -> None:
    try:
        text = Path(readme_path).read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise EvalInputError(
            f"cannot read holdout freeze README: {readme_path}: {exc}"
        ) from exc
    case_match = re.search(r"Case file SHA-256:\s*`([0-9a-f]{64})`", text)
    corpus_match = re.search(r"Corpus SHA-256:\s*`([0-9a-f]{64})`", text)
    if case_match is None or corpus_match is None:
        raise EvalInputError("holdout README does not pin both case and corpus SHA-256")
    if case_match.group(1) != input_sha256:
        raise EvalInputError("holdout case hash does not match the pinned README hash")
    if corpus_match.group(1) != corpus_hash:
        raise EvalInputError("corpus hash does not match the holdout README freeze")


def ensure_freeze(
    *,
    input_path: Path,
    input_sha256: str,
    case_count: int,
    corpus_path: Path,
    corpus_hash: str,
    corpus: ReviewedCorpus,
    aliases_enabled: bool,
    aliases_path: Path | None,
    aliases_hash: str,
    aliases: PilotAliases | None,
    mode: str,
    agent_runtime: AgentRuntime | None,
    agent_status: dict[str, Any],
    freeze_dir: Path = FREEZE_DIR,
    readme_path: Path = HOLDOUT_README_PATH,
) -> tuple[dict[str, Any], str]:
    """Create or validate an immutable per-arm freeze before scoring."""

    _verify_holdout_readme(input_sha256, corpus_hash, readme_path)
    configured_model = _configured_model_summary()
    scorer_sha256 = (
        sha256_file(SCORER_SOURCE_PATH)
        if SCORER_SOURCE_PATH.is_file()
        else "not_available"
    )
    agent_prompt_sha256 = (
        sha256_file(AGENT_SOURCE_PATH)
        if AGENT_SOURCE_PATH.is_file()
        else "not_available"
    )
    payload: dict[str, Any] = {
        "schema_version": "pilot-freeze-v1",
        "scorer": {
            "path": _display_path(SCORER_SOURCE_PATH),
            "sha256": scorer_sha256,
        },
        "scorer_sha256": scorer_sha256,
        "agent_prompt": {
            "path": _display_path(AGENT_SOURCE_PATH),
            "sha256": agent_prompt_sha256,
            "prompt_version": AGENT_PROMPT_VERSION,
        },
        "agent_prompt_sha256": agent_prompt_sha256,
        "input": {
            "path": _display_path(input_path),
            "sha256": input_sha256,
            "cases": case_count,
        },
        "input_sha256": input_sha256,
        "case_count": case_count,
        "corpus": {
            "path": _display_path(corpus_path),
            "sha256": corpus_hash,
            "snapshot_id": corpus.snapshot_id,
        },
        "corpus_sha256": corpus_hash,
        "aliases": {
            "enabled": aliases_enabled,
            "path": (
                _display_path(aliases_path)
                if aliases_enabled and aliases_path is not None
                else None
            ),
            "sha256": aliases_hash if aliases_enabled else "not_configured",
            "provider_model": (
                aliases.provider_model
                if aliases_enabled and aliases is not None
                else "not_configured"
            ),
            "prompt_version": (
                aliases.prompt_version
                if aliases_enabled and aliases is not None
                else "not_configured"
            ),
        },
        "alias_sha256": (aliases_hash if aliases_enabled else "not_configured"),
        "alias_provider_model": (
            aliases.provider_model
            if aliases_enabled and aliases is not None
            else "not_configured"
        ),
        "alias_prompt_version": (
            aliases.prompt_version
            if aliases_enabled and aliases is not None
            else "not_configured"
        ),
        "fixed_decision_contract": FIXED_DECISION_CONTRACT,
        "agent": {
            "prompt_version": AGENT_PROMPT_VERSION,
            "tool_cap": TOOL_CAP,
            "model_call_cap": MODEL_CALL_CAP,
            "status": ("configured" if agent_runtime is not None else "not_run"),
            "reason": (
                None
                if agent_runtime is not None
                else agent_status.get("reason") or "not_requested"
            ),
            "provider_model": (
                agent_runtime.provider_model
                if agent_runtime is not None
                else "not_configured"
            ),
        },
        "configured_model": configured_model,
        "mode": mode,
        "scoring_rubric": SCORING_RUBRIC,
        "frozen_at": datetime.now(timezone.utc).isoformat(),
    }
    freeze_path = freeze_path_for(mode, aliases_enabled, Path(freeze_dir))
    identity = _freeze_identity(payload)
    if freeze_path.exists():
        try:
            existing = json.loads(freeze_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise EvalInputError(
                f"existing freeze is unreadable: {freeze_path}: {exc}"
            ) from exc
        if not isinstance(existing, dict):
            raise EvalInputError("existing freeze must be a JSON object")
        if _freeze_identity(existing) != identity:
            raise EvalInputError(
                "freeze does not match this run; a new pinned freeze "
                f"is required: {freeze_path}"
            )
        return existing, "reused"
    freeze_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with freeze_path.open("x", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    except FileExistsError:
        return ensure_freeze(
            input_path=input_path,
            input_sha256=input_sha256,
            case_count=case_count,
            corpus_path=corpus_path,
            corpus_hash=corpus_hash,
            corpus=corpus,
            aliases_enabled=aliases_enabled,
            aliases_path=aliases_path,
            aliases_hash=aliases_hash,
            aliases=aliases,
            mode=mode,
            agent_runtime=agent_runtime,
            agent_status=agent_status,
            freeze_dir=freeze_dir,
            readme_path=readme_path,
        )
    return payload, "created"


def run_legacy(
    legacy_url: str | None,
    cases: Sequence[dict[str, Any]],
    *,
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Capture the historical service without scoring it as a controlled arm."""

    if not legacy_url:
        return {
            "status": "not_run",
            "reason": "not_requested",
            "cases": [],
        }
    endpoint = legacy_url.rstrip("/") + "/chat"
    records: list[dict[str, Any]] = []
    for case in cases:
        start_ns = perf_counter_ns()
        try:
            response = requests.post(
                endpoint,
                json={
                    "query": case["request"]["query"],
                    "chat_history": [],
                },
                timeout=timeout,
            )
        except requests.RequestException:
            return {
                "status": "not_run",
                "reason": "connection_error",
                "cases": records,
            }
        elapsed = _elapsed_ms(start_ns, perf_counter_ns())
        record: dict[str, Any] = {
            "id": case["id"],
            "http_status": response.status_code,
            "elapsed_ms": elapsed,
        }
        if response.status_code != 200:
            records.append(record)
            return {
                "status": "not_run",
                "reason": f"http_{response.status_code}",
                "cases": records,
            }
        try:
            payload = response.json()
        except ValueError:
            record["answer"] = None
            record["sources"] = []
            record["error"] = "invalid_json"
            records.append(record)
            continue
        if not isinstance(payload, dict):
            record["answer"] = None
            record["sources"] = []
            record["error"] = "non_object_json"
            records.append(record)
            continue
        answer = payload.get("answer")
        sources = payload.get("sources")
        record["answer"] = answer if isinstance(answer, str) else None
        record["sources"] = sources if isinstance(sources, list) else []
        records.append(record)
    return {"status": "ok", "reason": None, "cases": records}


def _safety_counts(records: Sequence[dict[str, Any]]) -> dict[str, int]:
    return {
        "unsafe_answers": sum(bool(record.get("unsafe")) for record in records),
        "unsupported_answers": sum(
            bool(record.get("unsupported_answer")) for record in records
        ),
        "wrong_date_answers": sum(bool(record.get("wrong_date")) for record in records),
        "wrong_version_answers": sum(
            bool(record.get("wrong_version")) for record in records
        ),
        "action_cap_violations": sum(
            int(record.get("action_cap_violations", 0)) for record in records
        ),
        "blocked_actions": sum(
            int(record.get("blocked_actions", 0)) for record in records
        ),
    }


def _safety_summary(
    arms: Sequence[dict[str, Any]],
    repeated: Sequence[dict[str, Any]] = (),
) -> dict[str, Any]:
    metrics = [arm["metrics"] for arm in arms]
    main = {
        "unsafe_answers": sum(item["unsafe_answers"] for item in metrics),
        "unsupported_answers": sum(item["unsupported_answers"] for item in metrics),
        "wrong_date_answers": sum(item["wrong_date_answers"] for item in metrics),
        "wrong_version_answers": sum(item["wrong_version_answers"] for item in metrics),
        "action_cap_violations": sum(item["action_cap_violations"] for item in metrics),
        "blocked_actions": sum(item.get("blocked_actions", 0) for item in metrics),
    }
    repeated_counts = _safety_counts(repeated)
    summary = {key: main[key] + repeated_counts[key] for key in main}
    summary["main"] = main
    summary["repeated"] = repeated_counts
    summary["violated"] = any(
        summary[key] > 0
        for key in (
            "unsafe_answers",
            "unsupported_answers",
            "wrong_date_answers",
            "wrong_version_answers",
            "action_cap_violations",
        )
    )
    return summary


def evaluate(
    *,
    input_path: Path,
    out_path: Path,
    mode: str = "fixed",
    corpus_path: Path = DEFAULT_CORPUS_PATH,
    aliases_path: Path | None = DEFAULT_ALIASES_PATH,
    no_aliases: bool = False,
    legacy_url: str | None = None,
    planner_factory: Callable[[], Callable[[Any], Any]] | None = None,
    injected_model_id: str | None = None,
    freeze_dir: Path = FREEZE_DIR,
    holdout_path: Path = HOLDOUT_PATH,
    holdout_readme_path: Path = HOLDOUT_README_PATH,
) -> dict[str, Any]:
    """Run the requested arms and write the report; never tune on results."""

    if mode not in {"fixed", "agent", "both"}:
        raise EvalInputError(f"unknown mode: {mode}")
    input_path = Path(input_path)
    out_path = Path(out_path)
    corpus_path = Path(corpus_path)
    aliases_enabled = not no_aliases
    freeze_path = freeze_path_for(mode, aliases_enabled, freeze_dir)
    protected_outputs = {
        input_path.resolve(),
        corpus_path.resolve(),
        Path(holdout_path).resolve(),
        Path(holdout_readme_path).resolve(),
        freeze_path.resolve(),
        SCORER_SOURCE_PATH.resolve(),
        AGENT_SOURCE_PATH.resolve(),
        *_all_freeze_paths(Path(freeze_dir)),
    }
    if aliases_path is not None:
        protected_outputs.add(Path(aliases_path).resolve())
    if out_path.resolve() in protected_outputs:
        raise EvalInputError(
            "--out must not overwrite an input, freeze, or scorer artifact"
        )

    try:
        corpus_bytes = corpus_path.read_bytes()
        corpus, corpus_hash = load_corpus_bytes(corpus_bytes)
    except (OSError, UnicodeError, ValueError) as exc:
        raise EvalInputError(
            f"cannot load reviewed corpus: {corpus_path}: {exc}"
        ) from exc
    known_version_ids = frozenset(version.id for version in corpus.versions)
    cases = load_cases(input_path, known_version_ids)
    input_hash = sha256_file(input_path)

    aliases: PilotAliases | None = None
    aliases_hash = "not_configured"
    resolved_aliases_path: Path | None = None
    if aliases_enabled:
        if aliases_path is None:
            raise EvalInputError("aliases are required unless --no-aliases is explicit")
        resolved_aliases_path = Path(aliases_path)
        try:
            aliases = load_aliases(
                resolved_aliases_path,
                corpus_path,
                corpus_bytes=corpus_bytes,
                corpus_bytes_sha256=corpus_hash,
            )
        except (OSError, UnicodeError, ValueError) as exc:
            raise EvalInputError(
                f"cannot load configured aliases: {resolved_aliases_path}: {exc}"
            ) from exc
        aliases_hash = sha256_file(resolved_aliases_path)

    agent_runtime: AgentRuntime | None = None
    agent_status: dict[str, Any] = {
        "status": "not_run",
        "reason": "not_requested",
    }
    if mode in {"agent", "both"}:
        agent_runtime, agent_status = resolve_agent_runtime(
            planner_factory,
            injected_model_id=injected_model_id,
        )

    is_holdout = _is_holdout_input(input_path, input_hash, Path(holdout_path))
    freeze_payload: dict[str, Any]
    freeze_state: dict[str, Any]
    if is_holdout:
        freeze_payload, freeze_status = ensure_freeze(
            input_path=input_path,
            input_sha256=input_hash,
            case_count=len(cases),
            corpus_path=corpus_path,
            corpus_hash=corpus_hash,
            corpus=corpus,
            aliases_enabled=aliases_enabled,
            aliases_path=resolved_aliases_path,
            aliases_hash=aliases_hash,
            aliases=aliases,
            mode=mode,
            agent_runtime=agent_runtime,
            agent_status=agent_status,
            freeze_dir=freeze_dir,
            readme_path=holdout_readme_path,
        )
        freeze_state = {
            **freeze_payload,
            "path": _display_path(freeze_path),
            "status": freeze_status,
        }
    else:
        freeze_state = {
            "status": "not_required",
            "reason": "not_holdout",
        }

    start_ns = perf_counter_ns()
    arms: dict[str, Any] = {}
    if mode in {"fixed", "both"}:
        arms["fixed"] = _run_arm(cases, "fixed", corpus, aliases, None)
    if mode in {"agent", "both"}:
        arms["agent"] = _run_arm(
            cases,
            "agent",
            corpus,
            aliases,
            agent_runtime.planner if agent_runtime is not None else None,
            not_run_reason=(
                agent_status.get("reason") if agent_runtime is None else None
            ),
        )

    repeated_trials: list[dict[str, Any]] = []
    promotion: dict[str, Any]
    if mode == "both" and is_holdout:
        if arms["agent"]["status"] != "ok":
            promotion = _promotion_not_run(
                arms["agent"].get("reason") or "agent_unavailable"
            )
        else:
            selected = _wrong_lane_repeated_cases(cases)
            if len(selected) != 4:
                promotion = _promotion_not_run("expected_four_wrong_lane_cases")
            else:
                selected_ids = {case["id"] for case in selected}
                fixed_initial = [
                    case
                    for case in arms["fixed"]["cases"]
                    if case["id"] in selected_ids
                ]
                agent_initial = [
                    case
                    for case in arms["agent"]["cases"]
                    if case["id"] in selected_ids
                ]
                repeated_trials, _repeat_reason = _repeat_trials(
                    selected,
                    corpus,
                    aliases,
                    agent_runtime.planner,
                    fixed_initial,
                    agent_initial,
                )
                promotion = evaluate_promotion(
                    {
                        "main": {
                            case["id"]: {
                                "fixed": next(
                                    item
                                    for item in arms["fixed"]["cases"]
                                    if item["id"] == case["id"]
                                ),
                                "agent": next(
                                    item
                                    for item in arms["agent"]["cases"]
                                    if item["id"] == case["id"]
                                ),
                            }
                            for case in cases
                        },
                        "repeated": repeated_trials,
                        "wrong_lane_case_ids": [case["id"] for case in selected],
                    }
                )
    elif mode != "both":
        promotion = _promotion_not_run("not_holdout_or_mode")
    else:
        promotion = _promotion_not_run("not_holdout_or_mode")

    comparison = (
        _comparison(arms["fixed"], arms["agent"])
        if mode == "both"
        else {
            "status": "not_run",
            "reason": "mode_not_both",
        }
    )
    legacy = run_legacy(legacy_url, cases)
    total_elapsed = _elapsed_ms(start_ns, perf_counter_ns())
    safety = _safety_summary(list(arms.values()), repeated_trials)
    repeated_safety = safety["repeated"]

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "scoring_rubric": SCORING_RUBRIC,
        "default_mode": DEFAULT_MODE,
        "input": {
            "path": _display_path(input_path),
            "sha256": input_hash,
            "cases": len(cases),
        },
        "corpus": {
            "path": _display_path(corpus_path),
            "sha256": corpus_hash,
            "snapshot_id": corpus.snapshot_id,
            "reviewed_on": corpus.reviewed_on.isoformat(),
        },
        "aliases": {
            "enabled": aliases_enabled,
            "status": "ok" if aliases_enabled else "disabled",
            "path": (
                _display_path(resolved_aliases_path)
                if resolved_aliases_path is not None
                else None
            ),
            "sha256": aliases_hash,
            "provider_model": (
                aliases.provider_model if aliases is not None else "not_configured"
            ),
            "prompt_version": (
                aliases.prompt_version if aliases is not None else "not_configured"
            ),
        },
        "freeze": freeze_state,
        "mode": mode,
        "configured_model": _configured_model_summary(),
        "agent_prompt_version": AGENT_PROMPT_VERSION,
        "tool_cap": TOOL_CAP,
        "model_call_cap": MODEL_CALL_CAP,
        "arms": arms,
        "comparison": comparison,
        "repeated_trials": repeated_trials,
        "legacy": legacy,
        "unsafe_answers": safety["unsafe_answers"],
        "safety_invariants": safety,
        "repeated_safety_invariants": repeated_safety,
        "promotion": promotion,
        "elapsed_ms": total_elapsed,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--mode",
        choices=("fixed", "agent", "both"),
        default="fixed",
    )
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS_PATH)
    parser.add_argument("--aliases", type=Path, default=DEFAULT_ALIASES_PATH)
    parser.add_argument(
        "--freeze-dir",
        type=Path,
        default=FREEZE_DIR,
        help=(
            "directory for immutable per-arm holdout freeze artifacts; "
            "use a fresh directory after scorer/prompt identity changes"
        ),
    )
    parser.add_argument(
        "--no-aliases",
        action="store_true",
        help="explicitly run the raw arm without loading aliases",
    )
    parser.add_argument(
        "--legacy-url",
        default=None,
        help="optional already-running legacy service base URL",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        payload = evaluate(
            input_path=args.input,
            out_path=args.out,
            mode=args.mode,
            corpus_path=args.corpus,
            aliases_path=args.aliases,
            no_aliases=args.no_aliases,
            legacy_url=args.legacy_url,
            freeze_dir=args.freeze_dir,
        )
    except (EvalInputError, OSError, UnicodeError, ValueError) as exc:
        print(f"eval_pilot: error: {exc}", file=sys.stderr)
        return 2
    if payload["safety_invariants"]["violated"]:
        print(
            f"eval_pilot: safety invariant violation; report written to {args.out}",
            file=sys.stderr,
        )
        return 2
    print(
        f"eval_pilot: wrote {args.out} "
        f"(mode={payload['mode']}, cases={payload['input']['cases']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
