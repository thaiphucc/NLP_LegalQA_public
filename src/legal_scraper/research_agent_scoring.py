"""Per-aspect scoring for the LegalQA research-agent diagnostic dataset.

The module loads both the frozen v1 JSONL and the v2 diagnostic JSONL and
scores records by exact provision UID coverage.

Dataset conventions:
- v1 rows have ``required_evidence``. In memory, each required UID is adapted
  to one aspect whose single alternative is a single-UID exact bundle:
  ``any_of=((uid,),)``. The v1 file is never edited. v1 ``clarification`` and
  ``abstained`` rows are empty aspects.
- v2 rows have ``case_id``, ``group``, ``question``, ``expected_status``,
  ``as_of`` (ISO date/time or null), ``aspects``, ``source``, and
  ``review_note``. Each aspect has ``name``, ``any_of`` (a list of exact UID
  bundles), and ``criterion``. An aspect is satisfied only when every UID of
  at least one whole alternative bundle is present. An answered case is
  complete only when all aspects are satisfied and the record did not stop
  for an incomplete reason. Matching is exact: no prefix, substring, or
  parent/child UID matching.
- ``clarification`` and ``abstained`` cases must have ``aspects == []`` and
  never count as complete answers.

Scoring conventions:
- ``score_case`` reads ``record["status"]`` and uses
  ``record.get("delivered_uids", [])`` as the published evidence UID list.
  A record without ``delivered_uids`` is treated as having emitted no evidence.
- Coverage, aspect satisfaction, ``delivered_uids``, and ``emitted_uids`` are
  all zero/empty whenever ``status != "answered"``. In particular,
  verified-but-abstained records never count sources as delivered.
- Real partial answers have ``status == "answered"`` with
  ``stop_reason == "partial_verification"``. Their published ``delivered_uids``
  remain status-gated as answered evidence, but
  ``INCOMPLETE_STOP_REASONS`` prevents ``all_aspects_satisfied`` and
  ``answered_complete`` from being true. A missing ``stop_reason`` is treated
  as absent/complete-eligible.
- ``emitted_uids`` is the status-gated copy of the published delivered UID
  list. ``answered_complete`` is the primary automatic point: status is
  ``answered``, ``stop_reason`` is not an incomplete stop reason, and every
  aspect is satisfied. ``status_correct`` separately compares the observed
  status with the case's expected status.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

ALLOWED_EXPECTED_STATUSES = frozenset({"answered", "clarification", "abstained"})
INCOMPLETE_STOP_REASONS = frozenset({"partial_verification"})

__all__ = [
    "ALLOWED_EXPECTED_STATUSES",
    "INCOMPLETE_STOP_REASONS",
    "Aspect",
    "EvalCase",
    "load_cases",
    "score_case",
]


@dataclass(frozen=True)
class Aspect:
    """One answer aspect satisfied by any whole exact UID bundle."""

    name: str
    any_of: tuple[tuple[str, ...], ...]
    criterion: str


@dataclass(frozen=True)
class EvalCase:
    """A diagnostic or v1 evaluation case."""

    case_id: str
    group: str
    question: str
    expected_status: str
    as_of: str | None
    aspects: tuple[Aspect, ...]
    source: str
    review_note: str


def _require_string(raw: dict[str, Any], key: str, *, context: str) -> str:
    value = raw.get(key)
    if not isinstance(value, str):
        raise ValueError(f"{context}: {key} must be a string")
    return value


def _validate_as_of(value: object, *, context: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context}: as_of must be an ISO date/time string or null")
    candidate = value.strip()
    try:
        datetime.fromisoformat(candidate.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{context}: invalid as_of ISO value {value!r}") from exc
    return candidate


def _parse_aspect(raw: object, *, context: str, index: int) -> Aspect:
    if not isinstance(raw, dict):
        raise ValueError(f"{context}: aspect {index} must be an object")
    name = _require_string(raw, "name", context=f"{context}: aspect {index}").strip()
    criterion = _require_string(
        raw, "criterion", context=f"{context}: aspect {index}"
    ).strip()
    if not name:
        raise ValueError(f"{context}: aspect {index} name must not be empty")
    if not criterion:
        raise ValueError(f"{context}: aspect {index} criterion must not be empty")
    raw_any_of = raw.get("any_of")
    if not isinstance(raw_any_of, list) or not raw_any_of:
        raise ValueError(f"{context}: aspect {index} has no any_of alternatives")
    bundles: list[tuple[str, ...]] = []
    for bundle_index, raw_bundle in enumerate(raw_any_of):
        if not isinstance(raw_bundle, list) or not raw_bundle:
            raise ValueError(
                f"{context}: aspect {index} alternative {bundle_index} is an empty bundle"
            )
        bundle: list[str] = []
        for raw_uid in raw_bundle:
            if not isinstance(raw_uid, str) or not raw_uid.strip():
                raise ValueError(
                    f"{context}: aspect {index} alternative {bundle_index} "
                    "must contain non-empty UID strings"
                )
            bundle.append(raw_uid.strip())
        bundles.append(tuple(bundle))
    return Aspect(name=name, any_of=tuple(bundles), criterion=criterion)


def _build_case(
    *,
    case_id: str,
    group: str,
    question: str,
    expected_status: str,
    as_of: str | None,
    aspects: tuple[Aspect, ...],
    source: str,
    review_note: str,
) -> EvalCase:
    if not case_id.strip():
        raise ValueError("case_id must not be empty")
    context = f"case {case_id}"
    if expected_status not in ALLOWED_EXPECTED_STATUSES:
        raise ValueError(f"{context}: unknown expected_status {expected_status!r}")
    if expected_status == "answered":
        if not aspects:
            raise ValueError(f"{context}: answered case has no aspects/sources")
        for aspect in aspects:
            if not aspect.any_of or any(not bundle for bundle in aspect.any_of):
                raise ValueError(f"{context}: answered case has an empty source bundle")
    elif aspects:
        raise ValueError(f"{context}: {expected_status} case must have aspects=[]")
    return EvalCase(
        case_id=case_id,
        group=group,
        question=question,
        expected_status=expected_status,
        as_of=as_of,
        aspects=aspects,
        source=source,
        review_note=review_note,
    )


def _parse_v1_row(item: dict[str, Any]) -> EvalCase:
    case_id = _require_string(item, "case_id", context="v1 row").strip()
    context = f"v1 case {case_id or '<empty>'}"
    raw_required = item.get("required_evidence")
    if not isinstance(raw_required, list):
        raise ValueError(f"{context}: required_evidence must be a list")
    aspects: list[Aspect] = []
    for index, raw_uid in enumerate(raw_required):
        if not isinstance(raw_uid, str) or not raw_uid.strip():
            raise ValueError(
                f"{context}: required_evidence[{index}] must be a non-empty UID string"
            )
        uid = raw_uid.strip()
        aspects.append(
            Aspect(
                name=f"required_evidence_{index + 1}",
                any_of=((uid,),),
                criterion=f"Published evidence includes exact UID {uid}.",
            )
        )
    return _build_case(
        case_id=case_id,
        group=_require_string(item, "group", context=context),
        question=_require_string(item, "question", context=context),
        expected_status=_require_string(item, "expected_status", context=context),
        as_of=None,
        aspects=tuple(aspects),
        source=_require_string(item, "source", context=context),
        review_note=_require_string(item, "review_note", context=context),
    )


def _parse_v2_row(item: dict[str, Any]) -> EvalCase:
    case_id = _require_string(item, "case_id", context="v2 row").strip()
    context = f"v2 case {case_id or '<empty>'}"
    raw_aspects = item.get("aspects")
    if not isinstance(raw_aspects, list):
        raise ValueError(f"{context}: aspects must be a list")
    aspects = tuple(
        _parse_aspect(raw_aspect, context=context, index=index)
        for index, raw_aspect in enumerate(raw_aspects)
    )
    if "as_of" in item:
        as_of = _validate_as_of(item.get("as_of"), context=context)
    else:
        as_of = None
    return _build_case(
        case_id=case_id,
        group=_require_string(item, "group", context=context),
        question=_require_string(item, "question", context=context),
        expected_status=_require_string(item, "expected_status", context=context),
        as_of=as_of,
        aspects=aspects,
        source=_require_string(item, "source", context=context),
        review_note=_require_string(item, "review_note", context=context),
    )


def load_cases(path: Path) -> tuple[list[EvalCase], str]:
    """Load v1 or v2 JSONL cases and return ``(cases, sha256_hex)``."""

    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    cases: list[EvalCase] = []
    seen_ids: set[str] = set()
    for line_number, line in enumerate(raw.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"line {line_number}: invalid JSON: {exc.msg}") from exc
        if not isinstance(item, dict):
            raise ValueError(f"line {line_number}: row must be a JSON object")
        has_aspects = "aspects" in item
        has_required = "required_evidence" in item
        if has_aspects and has_required:
            raise ValueError(
                f"line {line_number}: row mixes v1 and v2 evidence schemas"
            )
        if has_aspects:
            case = _parse_v2_row(item)
        elif has_required:
            case = _parse_v1_row(item)
        else:
            raise ValueError(
                f"line {line_number}: row requires 'aspects' (v2) or "
                "'required_evidence' (v1)"
            )
        if case.case_id in seen_ids:
            raise ValueError(f"duplicate case_id {case.case_id!r}")
        seen_ids.add(case.case_id)
        cases.append(case)
    return cases, digest


def _published_uids(status: str, record: dict[str, object]) -> list[str]:
    if status != "answered":
        return []
    raw = record.get("delivered_uids", [])
    if raw is None:
        return []
    if isinstance(raw, str):
        raw_items: list[object] = [raw]
    else:
        try:
            raw_items = list(raw)  # type: ignore[arg-type]
        except TypeError as exc:
            raise ValueError("delivered_uids must be a list of UID strings") from exc
    published: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        if item is None:
            continue
        uid = str(item).strip()
        if uid and uid not in seen:
            seen.add(uid)
            published.append(uid)
    return published


def score_case(case: EvalCase, record: dict[str, object]) -> dict[str, object]:
    """Score one record against one case using exact whole-bundle matching."""

    status = record["status"]
    if not isinstance(status, str):
        status = str(status)
    raw_stop_reason = record.get("stop_reason")
    if raw_stop_reason is None:
        stop_reason = ""
    elif isinstance(raw_stop_reason, str):
        stop_reason = raw_stop_reason
    else:
        stop_reason = str(raw_stop_reason)
    delivered_uids = _published_uids(status, record)
    delivered_set = set(delivered_uids)
    answered = status == "answered"
    complete_eligible = answered and stop_reason not in INCOMPLETE_STOP_REASONS

    aspect_results: list[dict[str, object]] = []
    satisfied_count = 0
    for aspect in case.aspects:
        matched_alternative: int | None = None
        matched_bundle: list[str] | None = None
        satisfied = False
        if answered:
            for index, bundle in enumerate(aspect.any_of):
                if all(uid in delivered_set for uid in bundle):
                    satisfied = True
                    matched_alternative = index
                    matched_bundle = list(bundle)
                    break
        if satisfied:
            satisfied_count += 1
        aspect_results.append(
            {
                "name": aspect.name,
                "criterion": aspect.criterion,
                "satisfied": satisfied,
                "matched_alternative": matched_alternative,
                "matched_bundle": matched_bundle,
            }
        )

    aspect_count = len(case.aspects)
    all_aspects_satisfied = bool(
        complete_eligible and aspect_count > 0 and satisfied_count == aspect_count
    )
    aspect_satisfaction_rate = (
        satisfied_count / aspect_count if answered and aspect_count else 0.0
    )
    answered_complete = bool(complete_eligible and all_aspects_satisfied)
    status_correct = status == case.expected_status

    return {
        "case_id": case.case_id,
        "expected_status": case.expected_status,
        "status": status,
        "status_correct": status_correct,
        "answered_complete": answered_complete,
        "aspect_count": aspect_count,
        "satisfied_aspect_count": satisfied_count,
        "all_aspects_satisfied": all_aspects_satisfied,
        "aspect_satisfaction_rate": aspect_satisfaction_rate,
        "delivered_uids": list(delivered_uids),
        "delivered_count": len(delivered_uids),
        "emitted_uids": list(delivered_uids),
        "emitted_count": len(delivered_uids),
        "aspects": aspect_results,
    }
