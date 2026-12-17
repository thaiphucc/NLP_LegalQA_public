"""Safe, allowlisted per-run metrics for the research agent.

This module is the single source of truth for the metrics schema. Snapshots and
progress events only contain allowlisted field names, primitive JSON-safe
types, and allowlisted codes. Unknown or raw data is rejected rather than
silently retained, and rejected values never appear in exception messages.
"""

from __future__ import annotations

import copy
import math
import re
import secrets
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

METRICS_SCHEMA_VERSION = 1

_TOP_LEVEL_PHASES = frozenset(
    {
        "readiness",
        "research_model",
        "search",
        "locate",
        "read",
        "follow",
        "render",
        "hard_validate",
        "verify_model",
        "finish",
    }
)
_SEARCH_SUBPHASES = frozenset(
    {
        "hybrid",
        "keyword",
        "fetch_nodes",
        "hierarchy",
        "rerank",
    }
)
_ALL_PHASES = _TOP_LEVEL_PHASES | _SEARCH_SUBPHASES
_MODEL_PHASES = frozenset({"research_model", "verify_model"})
_TOOL_PHASES = frozenset({"search", "locate", "read", "follow"})
_TOOL_NAMES = frozenset(
    {
        "search_provisions",
        "locate_provision",
        "read_provision",
        "follow_amendments",
        "ask_clarification",
        "abstain",
        "submit_answer",
        "hybrid",
        "keyword",
        "fetch_nodes",
        "hierarchy",
        "rerank",
    }
)

_CODES = frozenset(
    {
        "ok",
        "error",
        "failed",
        "passed",
        "skipped",
        "timeout",
        "cancelled",
        "aborted",
        "truncated",
        "started",
        "completed",
        "no_results",
        "not_found",
        "no_relations",
        "read_truncated",
        "relations_truncated",
        "invalid_ref",
        "fulltext_error",
        "invalid_locator",
        "invalid_action",
        "graph_unavailable",
        "observation_truncated",
        "validation_failed",
        "verification_failed",
        "invalid_verification",
        "semantic_contradicted",
        "semantic_insufficient",
        "supported",
        "contradicted",
        "insufficient",
        "submitted",
        "clarification_requested",
        "abstained",
        "partial_verification",
        "max_model_calls",
        "max_tool_calls",
        "no_progress",
        "stopped",
        "budget_shortfall",
        "not_graded",
        "not_run",
        "reused",
        "emitted",
        "not_emitted",
        "tool_error",
        "invalid_response",
        "rate_limited",
        "unauthorized",
        "forbidden",
        "network_error",
        "protocol_error",
        "unexpected_status",
        "missing_credentials",
        "invalid_model",
        "unsupported_model",
    }
)

_HARD_CODES = frozenset(
    {
        "amendment_relation_missing",
        "amendment_target_mismatch",
        "amendment_type_mismatch",
        "amount_mismatch",
        "contradiction_detected",
        "date_mismatch",
        "effect_basis_missing",
        "hard_validation_error",
        "locator_mismatch",
        "metadata_mismatch",
        "subject_amount_mismatch",
        "subject_mismatch",
        "temporal_basis_missing",
        "uid_label_mismatch",
        "unknown_evidence",
    }
)

_SEMANTIC_OUTCOMES = frozenset(
    {
        "supported",
        "contradicted",
        "insufficient",
        "invalid_format",
        "hard_failed",
        "budget_shortfall",
        "timeout",
        "not_attempted",
    }
)
_SEMANTIC_OUTCOME_ALIASES = {
    "invalid_verification": "invalid_format",
    "validation_failed": "hard_failed",
    "not_graded": "hard_failed",
    "max_model_calls": "budget_shortfall",
    "not_run": "not_attempted",
    "unverified": "not_attempted",
    "semantic_contradicted": "contradicted",
    "semantic_insufficient": "insufficient",
}
_VERDICT_OUTCOMES = frozenset({"supported", "contradicted", "insufficient"})

_UID_KEYS = (
    "candidate",
    "read",
    "visible",
    "partial_visible",
    "submitted",
    "supported",
    "emitted",
)
_UID_FIELD_MAP = {
    "candidate_uids": "candidate",
    "read_uids": "read",
    "visible_uids": "visible",
    "partial_visible_uids": "partial_visible",
    "submitted_uids": "submitted",
    "supported_uids": "supported",
    "emitted_uids": "emitted",
}
_FIELD_NAMES = frozenset(
    {
        "usage_reported",
        "input_tokens",
        "output_tokens",
        "chars_sent",
        "dropped_segments",
        "discarded_segments",
        "follow_enabled",
        "relations_seen",
        "relations_visible",
        "uids",
        "submission_index",
        "claim_index",
        "hard_codes",
        "semantic_outcome",
        "reused",
        "emitted",
        "claims",
        "submissions",
        *_UID_FIELD_MAP,
    }
)
_FLAT_CLAIM_FIELDS = frozenset(
    {
        "submission_index",
        "claim_index",
        "hard_codes",
        "semantic_outcome",
        "reused",
        "emitted",
    }
)
_CLAIM_RECORD_FIELDS = _FLAT_CLAIM_FIELDS
_REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")
_UID_PATTERN = re.compile(
    r"^[^\s\x00-\x1f\x7f-\x9f]{1,200}"
    r"(?:::(?:part|chapter|section|article|clause|point)"
    r"::[^\s\x00-\x1f\x7f-\x9f]{1,100})+$"
)
_SAFE_UID_ERROR = "Invalid metrics UID"


class MetricsError(ValueError):
    """A metrics update violated the safe allowlist."""


@dataclass(frozen=True)
class _Span:
    phase: str
    tool: str | None
    started_at: float


class RunMetrics:
    """Per-run allowlisted metrics with monotonic timing and safe progress events."""

    def __init__(
        self,
        on_event: Callable[[dict[str, object]], None] | None = None,
        *,
        generation: int = 0,
        request_id: str | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if on_event is not None and not callable(on_event):
            raise TypeError("on_event must be callable")
        if type(generation) is not int or generation < 0:
            raise MetricsError("generation must be a non-negative integer")
        if request_id is None:
            request_id = f"req_{secrets.token_hex(8)}"
        elif type(request_id) is not str or not _REQUEST_ID_PATTERN.fullmatch(
            request_id
        ):
            raise MetricsError("Invalid metrics request_id")
        if clock is not None and not callable(clock):
            raise TypeError("clock must be callable")

        self._on_event = on_event
        self._generation = generation
        self._request_id = request_id
        self._clock = time.monotonic if clock is None else clock
        self._lock = threading.RLock()
        self._started_at = self._read_clock()
        self._sequence = 0
        self._next_span_id = 1
        self._events: list[dict[str, object]] = []
        self._active: dict[int, _Span] = {}
        self._last_observed_phase: str | None = None
        self._phases: dict[str, dict[str, Any]] = {
            phase: {
                "started": 0,
                "completed": 0,
                "total_ms": 0,
                "max_ms": 0,
                "last_code": None,
                "codes": {},
            }
            for phase in sorted(_ALL_PHASES)
        }
        self._model_started = 0
        self._model_completed = 0
        self._tool_started = 0
        self._tool_completed = 0
        self._verifier_started = 0
        self._verifier_completed = 0
        self._chars_sent = 0
        self._dropped_segments = 0
        self._follow_enabled = False
        self._follow_calls = 0
        self._relations_seen = 0
        self._relations_visible = 0
        self._uid_sets: dict[str, set[str]] = {key: set() for key in _UID_KEYS}
        self._submissions: list[dict[str, Any]] = []
        self._claim_keys: set[tuple[int, int]] = set()
        self._usage_reported_calls = 0
        self._usage_unreported_calls = 0
        self._usage_input_tokens = 0
        self._usage_output_tokens = 0

    def start(self, phase: str, *, tool: str | None = None) -> int:
        with self._lock:
            if type(phase) is not str or phase not in _ALL_PHASES:
                raise MetricsError("Unsupported metrics phase")
            if tool is not None and (type(tool) is not str or tool not in _TOOL_NAMES):
                raise MetricsError("Unsupported metrics tool")
            now = self._read_clock()
            span_id = self._next_span_id
            self._next_span_id += 1
            self._active[span_id] = _Span(phase=phase, tool=tool, started_at=now)
            self._phases[phase]["started"] += 1
            if phase in _MODEL_PHASES:
                self._model_started += 1
            if phase in _TOOL_PHASES:
                self._tool_started += 1
            if phase == "verify_model":
                self._verifier_started += 1
            if phase == "follow":
                self._follow_calls += 1
            self._last_observed_phase = phase
            self._sequence += 1
            event = self._build_event(
                event="phase_start",
                now=now,
                phase=phase,
                tool=tool,
                span_id=span_id,
                code=None,
                duration_ms=None,
            )
            self._events.append(copy.deepcopy(event))
            callback = self._on_event
        if callback is not None:
            callback(event)
        return span_id

    def end(self, span_id: int, *, code: str, **fields: object) -> None:
        with self._lock:
            if type(span_id) is not int:
                raise MetricsError("Unknown metrics span")
            span = self._active.get(span_id)
            if span is None:
                raise MetricsError("Unknown metrics span")
            if type(code) is not str or code not in _CODES:
                raise MetricsError("Unsupported metrics code")
            parsed = self._parse_fields(fields, span.phase)
            batch_keys: set[tuple[int, int]] = set()
            for record in parsed["claims"]:
                key = (record["submission_index"], record["claim_index"])
                if key in self._claim_keys or key in batch_keys:
                    raise MetricsError("Duplicate metrics claim record")
                batch_keys.add(key)

            now = self._read_clock()
            duration = self._duration_ms(span.started_at, now)
            del self._active[span_id]
            phase = span.phase
            stats = self._phases[phase]
            stats["completed"] += 1
            stats["total_ms"] += duration
            stats["max_ms"] = max(stats["max_ms"], duration)
            stats["last_code"] = code
            stats["codes"][code] = stats["codes"].get(code, 0) + 1
            if phase in _MODEL_PHASES:
                self._model_completed += 1
                usage = parsed["usage"]
                if usage is not None and usage[0]:
                    self._usage_reported_calls += 1
                    self._usage_input_tokens += usage[1]
                    self._usage_output_tokens += usage[2]
                else:
                    self._usage_unreported_calls += 1
            if phase in _TOOL_PHASES:
                self._tool_completed += 1
            if phase == "verify_model":
                self._verifier_completed += 1

            if parsed["follow_enabled"] is not None:
                self._follow_enabled = parsed["follow_enabled"]
            self._chars_sent += parsed["chars_sent"]
            self._dropped_segments += parsed["dropped_segments"]
            self._relations_seen += parsed["relations_seen"]
            self._relations_visible += parsed["relations_visible"]
            for key, uids in parsed["uids"].items():
                self._uid_sets[key].update(uids)
            for record in parsed["claims"]:
                self._submissions.append(record)
                self._claim_keys.add(
                    (record["submission_index"], record["claim_index"])
                )
            if self._active:
                newest_active = max(self._active)
                self._last_observed_phase = self._active[newest_active].phase
            else:
                self._last_observed_phase = phase
            self._sequence += 1
            event = self._build_event(
                event="phase_end",
                now=now,
                phase=phase,
                tool=span.tool,
                span_id=span_id,
                code=code,
                duration_ms=duration,
            )
            self._events.append(copy.deepcopy(event))
            callback = self._on_event
        if callback is not None:
            callback(event)

    def snapshot(self) -> dict[str, object]:
        with self._lock:
            now = self._read_clock()
            phases = {
                phase: {
                    "started": stats["started"],
                    "completed": stats["completed"],
                    "total_ms": stats["total_ms"],
                    "max_ms": stats["max_ms"],
                    "last_code": stats["last_code"],
                    "codes": dict(stats["codes"]),
                }
                for phase, stats in (
                    (phase, self._phases[phase]) for phase in sorted(_ALL_PHASES)
                )
            }
            uids = {key: sorted(self._uid_sets[key]) for key in _UID_KEYS}
            submissions = [
                {
                    "submission_index": record["submission_index"],
                    "claim_index": record["claim_index"],
                    "hard_codes": list(record["hard_codes"]),
                    "semantic_outcome": record["semantic_outcome"],
                    "reused": record["reused"],
                    "emitted": record["emitted"],
                }
                for record in sorted(
                    self._submissions,
                    key=lambda item: (
                        item["submission_index"],
                        item["claim_index"],
                    ),
                )
            ]
            claim_outcomes: dict[str, int] = {}
            for record in submissions:
                outcome = record["semantic_outcome"]
                key = "unrecorded" if outcome is None else outcome
                claim_outcomes[key] = claim_outcomes.get(key, 0) + 1
            claim_outcomes = {
                key: claim_outcomes[key] for key in sorted(claim_outcomes)
            }
            unfinished_calls = max(0, self._model_started - self._model_completed)
            effective_missing = self._usage_unreported_calls + unfinished_calls
            if self._model_started == 0:
                completeness = "unknown"
            elif (
                self._usage_reported_calls > 0
                and effective_missing == 0
                and self._usage_reported_calls == self._model_completed
            ):
                completeness = "complete"
            elif self._usage_reported_calls > 0:
                completeness = "partial"
            else:
                completeness = "unknown"
            if self._usage_reported_calls == 0:
                input_tokens: int | None = None
                output_tokens: int | None = None
                average_input: float | None = None
                average_output: float | None = None
                average_denominator = 0
            else:
                input_tokens = self._usage_input_tokens
                output_tokens = self._usage_output_tokens
                average_input = round(
                    self._usage_input_tokens / self._usage_reported_calls, 3
                )
                average_output = round(
                    self._usage_output_tokens / self._usage_reported_calls, 3
                )
                average_denominator = self._usage_reported_calls
            return {
                "schema_version": METRICS_SCHEMA_VERSION,
                "generation": self._generation,
                "request_id": self._request_id,
                "sequence": self._sequence,
                "elapsed_ms": self._relative_ms(now),
                "last_observed_phase": self._last_observed_phase,
                "model_started": self._model_started,
                "model_completed": self._model_completed,
                "tool_started": self._tool_started,
                "tool_completed": self._tool_completed,
                "verifier_started": self._verifier_started,
                "verifier_completed": self._verifier_completed,
                "follow_enabled": self._follow_enabled,
                "follow_calls": self._follow_calls,
                "relations_seen": self._relations_seen,
                "relations_visible": self._relations_visible,
                "chars_sent": self._chars_sent,
                "dropped_segments": self._dropped_segments,
                "usage_reported": completeness == "complete",
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "usage": {
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "reported_calls": self._usage_reported_calls,
                    "unreported_calls": self._usage_unreported_calls,
                    "unfinished_calls": unfinished_calls,
                    "completeness": completeness,
                    "average_input_tokens": average_input,
                    "average_output_tokens": average_output,
                    "average_denominator": average_denominator,
                },
                "uids": uids,
                "submission_count": len(
                    {record["submission_index"] for record in submissions}
                ),
                "claims_submitted": len(submissions),
                "claims_hard_passed": sum(
                    1
                    for record in submissions
                    if not record["hard_codes"]
                    and record["semantic_outcome"] != "hard_failed"
                ),
                "claims_verified": sum(
                    1
                    for record in submissions
                    if record["semantic_outcome"] in _VERDICT_OUTCOMES
                ),
                "claims_supported": sum(
                    1
                    for record in submissions
                    if record["semantic_outcome"] == "supported"
                ),
                "claims_emitted": sum(1 for record in submissions if record["emitted"]),
                "claim_outcomes": claim_outcomes,
                "submissions": submissions,
                "phases": phases,
                "events": copy.deepcopy(self._events),
            }

    def record_outcomes(
        self,
        *,
        submission_index: int,
        claims: object,
        submitted_uids: object = (),
        supported_uids: object = (),
        emitted_uids: object = (),
    ) -> None:
        with self._lock:
            top_submission = _nonneg_int(submission_index)
            records = _validate_claim_records(claims, top_submission)
            uid_updates = {
                "submitted": _validate_uid_collection(submitted_uids),
                "supported": _validate_uid_collection(supported_uids),
                "emitted": _validate_uid_collection(emitted_uids),
            }
            batch_keys: set[tuple[int, int]] = set()
            for record in records:
                key = (record["submission_index"], record["claim_index"])
                if key in self._claim_keys or key in batch_keys:
                    raise MetricsError("Duplicate metrics claim record")
                batch_keys.add(key)
            for record in records:
                self._submissions.append(record)
                self._claim_keys.add(
                    (record["submission_index"], record["claim_index"])
                )
            for key, uids in uid_updates.items():
                self._uid_sets[key].update(uids)

    def _read_clock(self) -> float:
        value = self._clock()
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise RuntimeError("Metrics clock returned an invalid value")
        return float(value)

    def _relative_ms(self, now: float) -> int:
        return max(0, int(round((now - self._started_at) * 1000)))

    def _duration_ms(self, started_at: float, now: float) -> int:
        return max(0, int(round((now - started_at) * 1000)))

    def _build_event(
        self,
        *,
        event: str,
        now: float,
        phase: str,
        tool: str | None,
        span_id: int,
        code: str | None,
        duration_ms: int | None,
    ) -> dict[str, object]:
        return {
            "schema_version": METRICS_SCHEMA_VERSION,
            "event": event,
            "sequence": self._sequence,
            "generation": self._generation,
            "request_id": self._request_id,
            "relative_ms": self._relative_ms(now),
            "phase": phase,
            "tool": tool,
            "span_id": span_id,
            "code": code,
            "duration_ms": duration_ms,
            "model_started": self._model_started,
            "model_completed": self._model_completed,
            "tool_started": self._tool_started,
            "tool_completed": self._tool_completed,
        }

    def _parse_fields(self, fields: dict[str, object], phase: str) -> dict[str, Any]:
        for name in fields:
            if name not in _FIELD_NAMES:
                raise MetricsError("Unsupported metrics field")
        parsed: dict[str, Any] = {
            "uids": {},
            "chars_sent": 0,
            "dropped_segments": 0,
            "follow_enabled": None,
            "relations_seen": 0,
            "relations_visible": 0,
            "usage": None,
            "claims": [],
        }

        if "chars_sent" in fields:
            parsed["chars_sent"] = _nonneg_int(fields["chars_sent"])
        if "dropped_segments" in fields and "discarded_segments" in fields:
            raise MetricsError("Duplicate dropped segment field")
        if "dropped_segments" in fields:
            parsed["dropped_segments"] = _nonneg_int(fields["dropped_segments"])
        if "discarded_segments" in fields:
            parsed["dropped_segments"] = _nonneg_int(fields["discarded_segments"])
        if "follow_enabled" in fields:
            value = fields["follow_enabled"]
            if type(value) is not bool:
                raise MetricsError("follow_enabled must be a bool")
            parsed["follow_enabled"] = value
        if "relations_seen" in fields:
            parsed["relations_seen"] = _nonneg_int(fields["relations_seen"])
        if "relations_visible" in fields:
            parsed["relations_visible"] = _nonneg_int(fields["relations_visible"])

        uid_updates: dict[str, list[str]] = {}
        for field_name, uid_key in _UID_FIELD_MAP.items():
            if field_name not in fields:
                continue
            uid_updates.setdefault(uid_key, []).extend(
                _validate_uid_collection(fields[field_name])
            )
        if "uids" in fields:
            nested = fields["uids"]
            if not isinstance(nested, dict):
                raise MetricsError("uids must be an object")
            for key, value in nested.items():
                if type(key) is not str or key not in _UID_KEYS:
                    raise MetricsError("Unsupported metrics UID set")
                uid_updates.setdefault(key, []).extend(_validate_uid_collection(value))
        parsed["uids"] = uid_updates

        usage_field_present = any(
            name in fields
            for name in ("usage_reported", "input_tokens", "output_tokens")
        )
        if usage_field_present:
            if phase not in _MODEL_PHASES:
                raise MetricsError("Usage fields require a model phase")
            reported = fields.get("usage_reported", False)
            if type(reported) is not bool:
                raise MetricsError("usage_reported must be a bool")
            input_present = "input_tokens" in fields
            output_present = "output_tokens" in fields
            input_tokens = _nonneg_int(fields["input_tokens"]) if input_present else 0
            output_tokens = (
                _nonneg_int(fields["output_tokens"]) if output_present else 0
            )
            if reported and not (input_present and output_present):
                raise MetricsError("Reported usage requires both token counts")
            parsed["usage"] = (
                (
                    True,
                    input_tokens,
                    output_tokens,
                )
                if reported
                else (False, None, None)
            )
        elif phase in _MODEL_PHASES:
            parsed["usage"] = (False, None, None)

        if "claims" in fields and "submissions" in fields:
            raise MetricsError("Duplicate submission records field")
        has_claims = "claims" in fields or "submissions" in fields
        flat_present = _FLAT_CLAIM_FIELDS.intersection(fields)
        if has_claims:
            if flat_present - {"submission_index"}:
                raise MetricsError("Submission fields cannot be mixed with claims")
            top_submission: int | None = None
            if "submission_index" in fields:
                top_submission = _nonneg_int(fields["submission_index"])
            claims_value = (
                fields["claims"] if "claims" in fields else fields["submissions"]
            )
            parsed["claims"] = _validate_claim_records(claims_value, top_submission)
        elif flat_present:
            if "submission_index" not in fields or "claim_index" not in fields:
                raise MetricsError(
                    "Submission record requires submission_index and claim_index"
                )
            record_fields = {
                key: fields[key] for key in _FLAT_CLAIM_FIELDS if key in fields
            }
            parsed["claims"] = [_validate_claim_record(record_fields)]
        return parsed


def _nonneg_int(value: object) -> int:
    if type(value) is not int or value < 0:
        raise MetricsError("Metrics counter must be a non-negative integer")
    return value


def _validate_uid_collection(value: object) -> list[str]:
    if not isinstance(value, (list, tuple, set, frozenset)):
        raise MetricsError("UID set must be a collection of strings")
    validated: list[str] = []
    for item in value:
        if type(item) is not str or not item or not _UID_PATTERN.fullmatch(item):
            raise MetricsError(_SAFE_UID_ERROR)
        validated.append(item)
    return validated


def _validate_hard_codes(value: object) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple, set, frozenset)):
        raise MetricsError("hard_codes must be a collection of codes")
    codes: set[str] = set()
    for item in value:
        if type(item) is not str or item not in _HARD_CODES:
            raise MetricsError("Unsupported hard validation code")
        codes.add(item)
    return tuple(sorted(codes))


def _validate_semantic_outcome(value: object) -> str | None:
    if value is None:
        return None
    if type(value) is not str:
        raise MetricsError("Unsupported semantic outcome")
    if value in _SEMANTIC_OUTCOMES:
        return value
    if value in _SEMANTIC_OUTCOME_ALIASES:
        return _SEMANTIC_OUTCOME_ALIASES[value]
    raise MetricsError("Unsupported semantic outcome")


def _validate_claim_record(raw: object) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise MetricsError("Claim record must be an object")
    for key in raw:
        if type(key) is not str or key not in _CLAIM_RECORD_FIELDS:
            raise MetricsError("Unsupported claim record field")
    if "submission_index" not in raw or "claim_index" not in raw:
        raise MetricsError("Claim record requires submission_index and claim_index")
    submission_index = _nonneg_int(raw["submission_index"])
    claim_index = _nonneg_int(raw["claim_index"])
    hard_codes = _validate_hard_codes(raw.get("hard_codes", []))
    semantic_outcome = _validate_semantic_outcome(raw.get("semantic_outcome"))
    reused = raw.get("reused", False)
    if type(reused) is not bool:
        raise MetricsError("reused must be a bool")
    emitted = raw.get("emitted", False)
    if type(emitted) is not bool:
        raise MetricsError("emitted must be a bool")
    return {
        "submission_index": submission_index,
        "claim_index": claim_index,
        "hard_codes": hard_codes,
        "semantic_outcome": semantic_outcome,
        "reused": reused,
        "emitted": emitted,
    }


def _validate_claim_records(
    value: object, top_submission: int | None
) -> list[dict[str, Any]]:
    if not isinstance(value, (list, tuple)) or not value:
        raise MetricsError("claims must be a non-empty list")
    records: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, dict):
            raise MetricsError("Claim record must be an object")
        for key in item:
            if type(key) is not str or key not in _CLAIM_RECORD_FIELDS:
                raise MetricsError("Unsupported claim record field")
        if "claim_index" not in item:
            raise MetricsError("Claim record requires claim_index")
        if "submission_index" in item:
            nested_submission = _nonneg_int(item["submission_index"])
            if top_submission is not None and nested_submission != top_submission:
                raise MetricsError("Mismatched submission_index")
            resolved_submission = nested_submission
        elif top_submission is not None:
            resolved_submission = top_submission
        else:
            raise MetricsError("Claim record requires submission_index")
        record = dict(item)
        record["submission_index"] = resolved_submission
        records.append(_validate_claim_record(record))
    return records


__all__ = ["METRICS_SCHEMA_VERSION", "MetricsError", "RunMetrics"]
