"""Read-only real-case acceptance checks over a published national snapshot.

Expectations are authored independently from QA output.  A case whose required
snapshot data, document candidates, or vector runtime is missing or stale is
reported as blocked and is never counted as passed.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from legal_scraper.national.answers import Answer, Question, answer
from legal_scraper.national.evidence import Citation, citation_for
from legal_scraper.national.graph import (
    SnapshotNotReadyError,
    load_national_config,
)
from legal_scraper.national.identity import normalize_document_number
from legal_scraper.national.search import (
    Neo4jSearchBackend,
    SearchBackendError,
    extract_document_numbers,
)
from legal_scraper.national.source import NationalError
from legal_scraper.national.store import NationalStore
from legal_scraper.national.vectors import (
    EmbeddingProvider,
    EmbeddingSpec,
    VectorIndexError,
    VectorIndexNotReadyError,
    create_local_embedding_provider,
    embedding_spec_from_index_record,
)


logger = logging.getLogger(__name__)

MODES = ("fulltext", "hybrid")
ALLOWED_CASE_MODES = frozenset({"lookup", "applicability"})
ALLOWED_EXPECTED_STATUSES = frozenset(
    {"quoted", "needs_clarification", "out_of_coverage", "insufficient_evidence", "answered"}
)
ALLOWED_VERIFICATION_STATUSES = frozenset({"verified", "unverifiable"})


class RealCaseFixtureError(NationalError):
    """The real-case acceptance fixture is malformed or inconsistent."""


class _ReadOnlyNationalStore(NationalStore):
    """NationalStore reader that opens SQLite in mode=ro and never migrates."""

    def __init__(self, data_dir: str | Path) -> None:
        self.data_dir = Path(data_dir).expanduser().resolve()
        self.objects_dir = self.data_dir / "objects"
        self.releases_dir = self.data_dir / "releases"
        self.runs_dir = self.data_dir / "runs"
        self.catalog_path = self.data_dir / "catalog.sqlite3"
        self.db_path = self.catalog_path

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        if not self.catalog_path.is_file():
            raise FileNotFoundError(f"national catalog is missing: {self.catalog_path}")
        uri = f"{self.catalog_path.as_uri()}?mode=ro"
        connection = sqlite3.connect(
            uri,
            uri=True,
            timeout=30.0,
            isolation_level=None,
        )
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("PRAGMA busy_timeout = 30000")
            yield connection
        finally:
            connection.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        raise PermissionError("acceptance-real store is read-only")
        yield  # pragma: no cover


def _is_hex64(value: Any) -> bool:
    text = str(value or "")
    return len(text) == 64 and all(char in "0123456789abcdef" for char in text)


def _non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _load_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RealCaseFixtureError(f"cannot load real-case fixture JSON: {path}") from exc
    if not isinstance(payload, dict):
        raise RealCaseFixtureError(f"real-case fixture root must be an object: {path}")
    return payload


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )


def _validate_iso_date(value: Any, label: str) -> str:
    if not _non_empty_string(value):
        raise RealCaseFixtureError(f"{label} must be an ISO date string")
    try:
        parsed = date.fromisoformat(str(value))
    except ValueError as exc:
        raise RealCaseFixtureError(f"{label} must be an ISO date: {value}") from exc
    return parsed.isoformat()


def _validate_availability(case_id: str, raw: Any) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise RealCaseFixtureError(f"case {case_id} availability must be an object")
    allowed = {
        "required_document_numbers",
        "min_candidates",
        "candidate_document_number",
        "source_id",
        "legal_content_hash",
        "expected_span_count",
    }
    unknown = set(raw) - allowed
    if unknown:
        raise RealCaseFixtureError(
            f"case {case_id} availability has unknown fields: {sorted(unknown)}"
        )
    availability = dict(raw)
    if "required_document_numbers" in availability:
        numbers = availability["required_document_numbers"]
        if not isinstance(numbers, list) or not numbers or not all(
            _non_empty_string(item) for item in numbers
        ):
            raise RealCaseFixtureError(
                f"case {case_id} required_document_numbers must be a non-empty string list"
            )
    if "min_candidates" in availability:
        value = availability["min_candidates"]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise RealCaseFixtureError(
                f"case {case_id} min_candidates must be an integer >= 1"
            )
    if "candidate_document_number" in availability and not _non_empty_string(
        availability["candidate_document_number"]
    ):
        raise RealCaseFixtureError(
            f"case {case_id} candidate_document_number must be non-empty"
        )
    if "source_id" in availability and not _non_empty_string(availability["source_id"]):
        raise RealCaseFixtureError(f"case {case_id} availability source_id must be non-empty")
    if "legal_content_hash" in availability and not _is_hex64(
        availability["legal_content_hash"]
    ):
        raise RealCaseFixtureError(
            f"case {case_id} availability legal_content_hash must be 64 lowercase hex"
        )
    if "expected_span_count" in availability:
        value = availability["expected_span_count"]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise RealCaseFixtureError(
                f"case {case_id} expected_span_count must be an integer >= 0"
            )
    return availability


def validate_real_cases(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Validate the independent real-case fixture and return its cases."""
    if not isinstance(payload, Mapping):
        raise RealCaseFixtureError("real-case fixture must be an object")
    if bool(payload.get("synthetic_fixture")):
        raise RealCaseFixtureError("real-case fixture must not be marked synthetic_fixture=true")
    for field in ("origin", "snapshot_notice"):
        if not _non_empty_string(payload.get(field)):
            raise RealCaseFixtureError(f"fixture metadata missing {field}")
    _validate_iso_date(payload.get("verified_at"), "verified_at")
    raw_cases = payload.get("cases")
    if not isinstance(raw_cases, list) or not raw_cases:
        raise RealCaseFixtureError("real-case fixture must contain a non-empty cases list")
    cases: list[dict[str, Any]] = []
    case_ids: set[str] = set()
    for raw_case in raw_cases:
        if not isinstance(raw_case, Mapping):
            raise RealCaseFixtureError("each real case must be an object")
        case = dict(raw_case)
        case_id = case.get("case_id")
        if not _non_empty_string(case_id):
            raise RealCaseFixtureError("real case requires non-empty case_id")
        case_id = str(case_id)
        if case_id in case_ids:
            raise RealCaseFixtureError(f"duplicate case_id: {case_id}")
        case_ids.add(case_id)
        if not _non_empty_string(case.get("query")):
            raise RealCaseFixtureError(f"case {case_id} missing query")
        if str(case.get("mode") or "") not in ALLOWED_CASE_MODES:
            raise RealCaseFixtureError(f"case {case_id} has invalid mode")
        required_fields = (
            "as_of",
            "jurisdiction",
            "expected_status",
            "expected_reason",
            "expected_facts",
            "expected_citations",
            "availability",
        )
        for field in required_fields:
            if field not in case:
                raise RealCaseFixtureError(f"case {case_id} missing {field}")
        if case["as_of"] is not None:
            case["as_of"] = _validate_iso_date(case["as_of"], f"case {case_id} as_of")
        if case["jurisdiction"] is not None and not _non_empty_string(
            case["jurisdiction"]
        ):
            raise RealCaseFixtureError(f"case {case_id} jurisdiction must be null or non-empty")
        if str(case["expected_status"]) not in ALLOWED_EXPECTED_STATUSES:
            raise RealCaseFixtureError(f"case {case_id} has invalid expected_status")
        if case["expected_reason"] is not None and not _non_empty_string(
            case["expected_reason"]
        ):
            raise RealCaseFixtureError(
                f"case {case_id} expected_reason must be null or non-empty"
            )
        facts = case["expected_facts"]
        if not isinstance(facts, list) or not all(_non_empty_string(item) for item in facts):
            raise RealCaseFixtureError(
                f"case {case_id} expected_facts must be a list of non-empty strings"
            )
        citations = case["expected_citations"]
        if not isinstance(citations, list):
            raise RealCaseFixtureError(f"case {case_id} expected_citations must be a list")
        for citation in citations:
            if not isinstance(citation, Mapping):
                raise RealCaseFixtureError(f"case {case_id} citation must be an object")
            for field in (
                "source_id",
                "document_number",
                "structural_path",
                "quote",
                "legal_content_hash",
            ):
                if not _non_empty_string(citation.get(field)):
                    raise RealCaseFixtureError(
                        f"case {case_id} expected citation missing {field}"
                    )
            if not _is_hex64(citation.get("legal_content_hash")):
                raise RealCaseFixtureError(
                    f"case {case_id} expected citation legal_content_hash must be 64 lowercase hex"
                )
            for optional in ("revision_id", "span_id"):
                if optional in citation and citation[optional] is not None and not _non_empty_string(
                    citation[optional]
                ):
                    raise RealCaseFixtureError(
                        f"case {case_id} expected citation {optional} must be non-empty"
                    )
        verification_status = str(case.get("verification_status") or "verified")
        if verification_status not in ALLOWED_VERIFICATION_STATUSES:
            raise RealCaseFixtureError(
                f"case {case_id} has invalid verification_status"
            )
        case["verification_status"] = verification_status
        if "expected_missing_fields" in case:
            fields = case["expected_missing_fields"]
            if not isinstance(fields, list) or not all(
                _non_empty_string(item) for item in fields
            ):
                raise RealCaseFixtureError(
                    f"case {case_id} expected_missing_fields must be a string list"
                )
        if "expected_candidate_source_ids" in case:
            source_ids = case["expected_candidate_source_ids"]
            if not isinstance(source_ids, list) or not all(
                _non_empty_string(item) for item in source_ids
            ):
                raise RealCaseFixtureError(
                    f"case {case_id} expected_candidate_source_ids must be a string list"
                )
        if "note" in case and not isinstance(case["note"], str):
            raise RealCaseFixtureError(f"case {case_id} note must be a string")
        case["availability"] = _validate_availability(case_id, case["availability"])
        cases.append(case)
    return cases


@dataclass(frozen=True)
class _SnapshotRevision:
    revision_id: str
    document_id: str | None
    source_id: str | None
    source: str | None
    document_number: str | None
    legal_content_hash: str | None
    spans: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class _SnapshotInventory:
    revisions: tuple[_SnapshotRevision, ...]
    problems: tuple[str, ...]


def _build_inventory(store: NationalStore, snapshot_id: str) -> _SnapshotInventory:
    entries: list[_SnapshotRevision] = []
    problems: list[str] = []
    try:
        revision_ids = store.list_snapshot_revisions(snapshot_id)
    except Exception as exc:  # recorded as blocked snapshot data
        return _SnapshotInventory((), (f"snapshot_revisions_unavailable:{type(exc).__name__}:{exc}",))
    for revision_id in revision_ids:
        try:
            parsed = store.get_parsed_revision(revision_id)
            if parsed is None:
                problems.append(f"parsed_revision_missing:{revision_id}")
                continue
            spans = store.list_spans(revision_id)
        except Exception as exc:
            problems.append(
                f"snapshot_revision_unavailable:{revision_id}:{type(exc).__name__}:{exc}"
            )
            continue
        legal_revision_id = str(parsed.get("legal_revision_id") or revision_id)
        try:
            legal = store.get_legal_revision(legal_revision_id)
        except Exception as exc:
            problems.append(
                f"legal_revision_unavailable:{legal_revision_id}:"
                f"{type(exc).__name__}:{exc}"
            )
            continue
        if legal is None:
            problems.append(f"legal_revision_missing:{legal_revision_id}")
            continue
        entries.append(
            _SnapshotRevision(
                revision_id=str(revision_id),
                document_id=(
                    str(parsed.get("document_id") or legal.get("document_id"))
                    if parsed.get("document_id") or (legal and legal.get("document_id"))
                    else None
                ),
                source_id=(
                    str(parsed.get("source_id") or legal.get("source_id"))
                    if parsed.get("source_id") or (legal and legal.get("source_id"))
                    else None
                ),
                source=(
                    str(parsed.get("source") or legal.get("source"))
                    if parsed.get("source") or (legal and legal.get("source"))
                    else None
                ),
                document_number=(
                    str(legal.get("document_number"))
                    if legal and legal.get("document_number") is not None
                    else None
                ),
                legal_content_hash=(
                    str(parsed.get("legal_content_hash") or legal.get("legal_content_hash"))
                    if parsed.get("legal_content_hash")
                    or (legal and legal.get("legal_content_hash"))
                    else None
                ),
                spans=tuple(dict(span) for span in spans),
            )
        )
    return _SnapshotInventory(tuple(entries), tuple(problems))


def _snapshot_block_reason(store: NationalStore, snapshot_id: str) -> str | None:
    try:
        snapshot = store.get_snapshot(snapshot_id)
    except Exception as exc:
        return f"snapshot_unavailable:{type(exc).__name__}:{exc}"
    if snapshot is None:
        return f"snapshot_missing:{snapshot_id}"
    status = str(snapshot.get("status") or "")
    if status != "ready":
        return f"snapshot_not_ready:{snapshot_id}:{status or 'unknown'}"
    return None


def _check_availability(
    case: Mapping[str, Any],
    *,
    inventory: _SnapshotInventory,
    backend: Any,
    snapshot_id: str,
) -> str | None:
    availability = case.get("availability") or {}
    required_numbers = list(availability.get("required_document_numbers") or [])
    for number in required_numbers:
        normalized = normalize_document_number(str(number))
        documents = backend.find_documents_by_number(
            snapshot_id,
            [normalized] if normalized else [],
        )
        if not documents:
            return f"missing_document:{number}"
    if "min_candidates" in availability:
        number = availability.get("candidate_document_number")
        if not number and required_numbers:
            number = required_numbers[0]
        if not number:
            extracted = extract_document_numbers(str(case.get("query") or ""))
            number = extracted[0] if extracted else None
        if not number:
            return "min_candidates_requires_document_number"
        normalized = normalize_document_number(str(number))
        documents = backend.find_documents_by_number(
            snapshot_id,
            [normalized] if normalized else [],
        )
        minimum = int(availability["min_candidates"])
        if len(documents) < minimum:
            return f"insufficient_candidates:{number}:{len(documents)}<{minimum}"
    source_id = availability.get("source_id")
    expected_hash = availability.get("legal_content_hash")
    expected_span_count = availability.get("expected_span_count")
    if source_id is not None or expected_hash is not None or expected_span_count is not None:
        entries = list(inventory.revisions)
        if source_id is not None:
            entries = [
                entry for entry in entries if str(entry.source_id or "") == str(source_id)
            ]
            if not entries:
                return f"missing_source:{source_id}"
        if expected_hash is not None:
            matching = [
                entry
                for entry in entries
                if str(entry.legal_content_hash or "") == str(expected_hash)
            ]
            if not matching:
                label = source_id if source_id is not None else str(expected_hash)[:12]
                return f"legal_content_hash_mismatch:{label}"
            entries = matching
        if expected_span_count is not None:
            if not entries:
                return f"missing_source:{source_id or expected_hash}"
            expected_count = int(expected_span_count)
            if not any(len(entry.spans) == expected_count for entry in entries):
                counts = [len(entry.spans) for entry in entries]
                label = source_id if source_id is not None else expected_hash
                return (
                    f"span_count_mismatch:{label}:actual={counts}:"
                    f"expected={expected_count}"
                )
    return None


def _check_expected_citations(
    case: Mapping[str, Any],
    *,
    inventory: _SnapshotInventory,
) -> str | None:
    for citation in case.get("expected_citations") or []:
        source_id = str(citation["source_id"])
        document_number = str(citation["document_number"])
        structural_path = str(citation["structural_path"])
        quote = str(citation["quote"])
        legal_hash = str(citation["legal_content_hash"])
        found = False
        for entry in inventory.revisions:
            if str(entry.source_id or "") != source_id:
                continue
            if str(entry.legal_content_hash or "") != legal_hash:
                continue
            if entry.document_number is not None and str(entry.document_number) != document_number:
                continue
            if any(
                str(span.get("structural_path") or "") == structural_path
                and str(span.get("text") or "") == quote
                for span in entry.spans
            ):
                found = True
                break
        if not found:
            return (
                f"stale_expected_citation:{source_id}:{document_number}:"
                f"{structural_path}"
            )
    return None


def _specs_match(left: EmbeddingSpec, right: EmbeddingSpec) -> bool:
    return (
        str(left.model_name) == str(right.model_name)
        and str(left.model_version) == str(right.model_version)
        and str(left.preprocessing) == str(right.preprocessing)
        and int(left.dimensions) == int(right.dimensions)
        and str(left.index_name) == str(right.index_name)
        and str(left.chunking_signature) == str(right.chunking_signature)
    )


def _preflight_fulltext(*, backend: Any, snapshot_id: str) -> str | None:
    try:
        backend.ensure_ready(snapshot_id)
    except Exception as exc:
        logger.warning(
            "national_acceptance_real_fulltext_unavailable",
            extra={"error_type": type(exc).__name__},
        )
        return f"search_backend_unavailable:{type(exc).__name__}:{exc}"
    return None


def _preflight_hybrid(
    *,
    store: NationalStore,
    backend: Any,
    snapshot_id: str,
    embedding_provider: Any,
    embedding_spec: EmbeddingSpec | None,
) -> tuple[tuple[Any, EmbeddingSpec] | None, str | None]:
    try:
        backend.ensure_ready(snapshot_id)
    except Exception as exc:
        logger.warning(
            "national_acceptance_real_hybrid_backend_unavailable",
            extra={"error_type": type(exc).__name__},
        )
        return None, f"search_backend_unavailable:{type(exc).__name__}:{exc}"
    record: dict[str, Any] | None = None
    try:
        pinned_getter = getattr(store, "get_pinned_snapshot_vector_index", None)
        if callable(pinned_getter):
            record = pinned_getter(snapshot_id)
        else:
            getter = getattr(store, "get_snapshot_vector_index", None)
            if callable(getter):
                record = getter(snapshot_id, mode="hybrid")
    except Exception as exc:
        logger.warning(
            "national_acceptance_real_vector_metadata_unavailable",
            extra={"error_type": type(exc).__name__},
        )
        return None, f"vector_index_metadata_unavailable:{type(exc).__name__}:{exc}"
    if record is None:
        return None, f"vector_index_missing:{snapshot_id}"
    provider_spec = getattr(embedding_provider, "spec", None) if embedding_provider is not None else None
    if embedding_spec is not None and provider_spec is not None and not _specs_match(
        embedding_spec, provider_spec
    ):
        return None, "embedding_spec_mismatch"
    spec = embedding_spec or provider_spec
    try:
        recorded = embedding_spec_from_index_record(record)
    except Exception as exc:
        return None, f"invalid_vector_index_metadata:{type(exc).__name__}:{exc}"
    if spec is None:
        spec = recorded
    elif not _specs_match(spec, recorded):
        return None, "embedding_spec_mismatch"
    assert_ready = getattr(backend, "assert_hybrid_ready", None)
    if callable(assert_ready):
        try:
            assert_ready(snapshot_id, spec=spec)
        except Exception as exc:
            logger.warning(
                "national_acceptance_real_hybrid_index_unavailable",
                extra={"error_type": type(exc).__name__},
            )
            return None, f"hybrid_index_not_ready:{type(exc).__name__}:{exc}"
    if not hasattr(backend, "vector_search"):
        return None, "hybrid_backend_unsupported"
    provider = embedding_provider
    if provider is None:
        try:
            provider = create_local_embedding_provider(spec)
        except Exception as exc:
            logger.warning(
                "national_acceptance_real_embedding_model_unavailable",
                extra={"error_type": type(exc).__name__},
            )
            return None, f"embedding_model_unavailable:{type(exc).__name__}:{exc}"
    provider_spec = getattr(provider, "spec", None)
    if provider_spec is not None and not _specs_match(provider_spec, spec):
        return None, "embedding_spec_mismatch"
    return (provider, spec), None


def _empty_case_detail(case: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "case_id": str(case["case_id"]),
        "query": str(case["query"]),
        "answer_mode": str(case["mode"]),
        "as_of": case.get("as_of"),
        "jurisdiction": case.get("jurisdiction"),
        "status": "blocked",
        "passed": False,
        "blocked_reason": None,
        "error": None,
        "expected_status": str(case["expected_status"]),
        "actual_status": None,
        "expected_reason": case.get("expected_reason"),
        "actual_reason": None,
        "answer_pass": False,
        "fact_pass": False,
        "citation_pass": False,
        "missing_fields_pass": False,
        "candidates_pass": False,
        "snapshot_pass": False,
        "expected_citation_count": len(case["expected_citations"]),
        "actual_citation_count": 0,
        "matched_expected_citations": 0,
        "correct_actual_citations": 0,
        "unexpected_actual_citations": 0,
        "missing_expected_citations": len(case["expected_citations"]),
        "duplicate_actual_citations": 0,
        "actual_answer": "",
        "actual_citation_keys": [],
        "citation_verification": [],
        "missing_fields": [],
        "candidate_source_ids": [],
    }


def _blocked_case_detail(case: Mapping[str, Any], reason: str) -> dict[str, Any]:
    detail = _empty_case_detail(case)
    detail["status"] = "blocked"
    detail["blocked_reason"] = reason
    return detail


def _blocked_mode_result(cases: Sequence[Mapping[str, Any]], reason: str) -> dict[str, Any]:
    details = [_blocked_case_detail(case, reason) for case in cases]
    return {
        "status": "blocked",
        "blocked_reason": reason,
        "cases": len(details),
        "passed": 0,
        "failed": 0,
        "blocked": len(details),
        "citation_precision": None,
        "citation_recall": None,
        "counts": {
            "expected_citations": sum(
                item["expected_citation_count"] for item in details if not item["blocked_reason"]
            ),
            "actual_citations": 0,
            "matched_expected_citations": 0,
            "correct_actual_citations": 0,
            "unexpected_actual_citations": 0,
        },
        "cases_detail": details,
    }


def _citation_key(citation: Any) -> str:
    return (
        f"{getattr(citation, 'source_id', '')}:"
        f"{getattr(citation, 'document_number', '')}:"
        f"{getattr(citation, 'structural_path', '')}"
    )


def _citation_fields_match(actual: Any, verified: Citation) -> bool:
    return (
        str(getattr(actual, "status", "")) == "valid"
        and str(verified.status) == "valid"
        and str(getattr(actual, "source_id", "") or "")
        == str(verified.source_id or "")
        and str(getattr(actual, "document_number", "") or "")
        == str(verified.document_number or "")
        and str(getattr(actual, "structural_path", "") or "")
        == str(verified.structural_path or "")
        and str(getattr(actual, "quote", "") or "") == str(verified.quote or "")
        and str(getattr(actual, "legal_content_hash", "") or "")
        == str(verified.legal_content_hash or "")
    )


def _matches_expected_citation(
    actual: Any,
    verified: Citation | None,
    expected: Mapping[str, Any],
) -> bool:
    if verified is None or not _citation_fields_match(actual, verified):
        return False
    return (
        str(getattr(actual, "source_id", "") or "") == str(expected["source_id"])
        and str(getattr(actual, "document_number", "") or "")
        == str(expected["document_number"])
        and str(getattr(actual, "structural_path", "") or "")
        == str(expected["structural_path"])
        and str(getattr(actual, "quote", "") or "") == str(expected["quote"])
        and str(getattr(actual, "legal_content_hash", "") or "")
        == str(expected["legal_content_hash"])
    )


def _fact_text(result: Answer) -> str:
    candidate_lines: list[str] = []
    for candidate in result.candidates:
        candidate_lines.append(
            " ".join(
                [
                    str(candidate.get("document_number") or ""),
                    str(candidate.get("canonical_number") or ""),
                    str(candidate.get("title") or ""),
                    str(candidate.get("jurisdiction") or ""),
                    " ".join(str(item) for item in candidate.get("regions") or []),
                    str(candidate.get("source_id") or ""),
                ]
            )
        )
    return "\n".join(
        [
            result.status,
            result.reason or "",
            result.answer or "",
            *[citation.quote or "" for citation in result.citations],
            *list(result.missing_fields),
            *candidate_lines,
        ]
    )


def _evaluate_case(
    case: Mapping[str, Any],
    result: Answer,
    *,
    store: NationalStore,
    snapshot_id: str,
) -> dict[str, Any]:
    expected_status = str(case["expected_status"])
    expected_reason = case.get("expected_reason")
    snapshot_pass = result.snapshot_id == snapshot_id
    answer_pass = result.status == expected_status and result.reason == expected_reason
    combined = _fact_text(result)
    fact_pass = all(str(fact) in combined for fact in case["expected_facts"])
    missing_fields_pass = True
    if "expected_missing_fields" in case:
        missing_fields_pass = set(result.missing_fields) == {
            str(item) for item in case["expected_missing_fields"]
        }
    candidates_pass = True
    actual_candidate_sources = sorted(
        str(item.get("source_id"))
        for item in result.candidates
        if item.get("source_id") is not None and str(item.get("source_id")).strip()
    )
    if "expected_candidate_source_ids" in case:
        candidates_pass = actual_candidate_sources == sorted(
            str(item) for item in case["expected_candidate_source_ids"]
        )

    actual_citations = list(result.citations)
    expected_citations = list(case["expected_citations"])
    verification_details: list[dict[str, Any]] = []
    verified_by_index: list[Citation | None] = []
    for citation in actual_citations:
        try:
            verified = citation_for(citation.span_id, snapshot_id, store=store)
            fields_match = _citation_fields_match(citation, verified)
            valid = verified.status == "valid" and fields_match
            verification_details.append(
                {
                    "span_id": getattr(citation, "span_id", None),
                    "status": verified.status,
                    "review_reason": verified.review_reason,
                    "fields_match": fields_match,
                    "valid": valid,
                }
            )
            verified_by_index.append(verified if valid else None)
        except Exception as exc:
            logger.warning(
                "national_acceptance_real_citation_verification_error",
                extra={"case_id": str(case["case_id"]), "error_type": type(exc).__name__},
            )
            verification_details.append(
                {
                    "span_id": getattr(citation, "span_id", None),
                    "status": "error",
                    "review_reason": f"{type(exc).__name__}:{exc}",
                    "fields_match": False,
                    "valid": False,
                }
            )
            verified_by_index.append(None)

    used_actual: set[int] = set()
    matched_expected = 0
    for expected in expected_citations:
        for index, citation in enumerate(actual_citations):
            if index in used_actual:
                continue
            if _matches_expected_citation(citation, verified_by_index[index], expected):
                used_actual.add(index)
                matched_expected += 1
                break
    correct_actual = len(used_actual)
    unexpected_actual = len(actual_citations) - correct_actual
    missing_expected = len(expected_citations) - matched_expected
    duplicate_keys = len(actual_citations) - len(
        {_citation_key(citation) for citation in actual_citations}
    )
    all_verified = all(item["valid"] for item in verification_details)
    citation_pass = (
        matched_expected == len(expected_citations)
        and len(actual_citations) == len(expected_citations)
        and correct_actual == len(actual_citations)
        and duplicate_keys == 0
        and all_verified
    )
    passed = all(
        [
            answer_pass,
            fact_pass,
            citation_pass,
            missing_fields_pass,
            candidates_pass,
            snapshot_pass,
        ]
    )
    return {
        "case_id": str(case["case_id"]),
        "query": str(case["query"]),
        "answer_mode": str(case["mode"]),
        "as_of": case.get("as_of"),
        "jurisdiction": case.get("jurisdiction"),
        "status": "passed" if passed else "failed",
        "passed": passed,
        "blocked_reason": None,
        "error": None,
        "expected_status": expected_status,
        "actual_status": result.status,
        "expected_reason": expected_reason,
        "actual_reason": result.reason,
        "answer_pass": answer_pass,
        "fact_pass": fact_pass,
        "citation_pass": citation_pass,
        "missing_fields_pass": missing_fields_pass,
        "candidates_pass": candidates_pass,
        "snapshot_pass": snapshot_pass,
        "expected_citation_count": len(expected_citations),
        "actual_citation_count": len(actual_citations),
        "matched_expected_citations": matched_expected,
        "correct_actual_citations": correct_actual,
        "unexpected_actual_citations": unexpected_actual,
        "missing_expected_citations": missing_expected,
        "duplicate_actual_citations": duplicate_keys,
        "actual_answer": (result.answer or "")[:1000],
        "actual_citation_keys": [_citation_key(citation) for citation in actual_citations],
        "citation_verification": verification_details,
        "missing_fields": list(result.missing_fields),
        "candidate_source_ids": actual_candidate_sources,
    }


def _run_case(
    case: Mapping[str, Any],
    *,
    mode: str,
    store: NationalStore,
    backend: Any,
    snapshot_id: str,
    inventory: _SnapshotInventory,
    embedding_provider: Any,
    embedding_spec: EmbeddingSpec | None,
) -> dict[str, Any]:
    try:
        blocked_reason = _check_availability(
            case,
            inventory=inventory,
            backend=backend,
            snapshot_id=snapshot_id,
        )
        if blocked_reason is None:
            blocked_reason = _check_expected_citations(case, inventory=inventory)
        if blocked_reason is None and case.get("verification_status") == "unverifiable":
            blocked_reason = "expectation_unverified"
    except Exception as exc:
        logger.warning(
            "national_acceptance_real_data_check_failed",
            extra={"case_id": str(case["case_id"]), "error_type": type(exc).__name__},
        )
        return _blocked_case_detail(
            case, f"data_check_failed:{type(exc).__name__}:{exc}"
        )
    if blocked_reason is not None:
        return _blocked_case_detail(case, blocked_reason)
    question = Question(
        query=str(case["query"]),
        mode=str(case["mode"]),
        as_of=date.fromisoformat(str(case["as_of"])) if case.get("as_of") else None,
        jurisdiction=case.get("jurisdiction"),
        retrieval_mode=mode,
    )
    try:
        result = answer(
            question,
            store=store,
            backend=backend,
            snapshot_id=snapshot_id,
            embedding_provider=embedding_provider if mode == "hybrid" else None,
            embedding_spec=embedding_spec if mode == "hybrid" else None,
        )
    except (VectorIndexError, SnapshotNotReadyError, SearchBackendError, OSError, TimeoutError) as exc:
        logger.warning(
            "national_acceptance_real_case_blocked",
            extra={
                "case_id": str(case["case_id"]),
                "mode": mode,
                "error_type": type(exc).__name__,
            },
        )
        return _blocked_case_detail(case, f"answer_blocked:{type(exc).__name__}:{exc}")
    except Exception as exc:
        logger.warning(
            "national_acceptance_real_case_error",
            extra={
                "case_id": str(case["case_id"]),
                "mode": mode,
                "error_type": type(exc).__name__,
            },
        )
        detail = _empty_case_detail(case)
        detail["status"] = "failed"
        detail["error"] = f"{type(exc).__name__}:{exc}"
        detail["expected_status"] = str(case["expected_status"])
        detail["actual_status"] = "error"
        detail["expected_reason"] = case.get("expected_reason")
        detail["actual_reason"] = type(exc).__name__
        return detail
    return _evaluate_case(case, result, store=store, snapshot_id=snapshot_id)


def _aggregate_mode(case_results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    total = len(case_results)
    passed = sum(1 for item in case_results if item["status"] == "passed")
    failed = sum(1 for item in case_results if item["status"] == "failed")
    blocked = sum(1 for item in case_results if item["status"] == "blocked")
    executed = [item for item in case_results if item["status"] != "blocked"]
    expected_total = sum(int(item["expected_citation_count"]) for item in executed)
    actual_total = sum(int(item["actual_citation_count"]) for item in executed)
    matched_total = sum(int(item["matched_expected_citations"]) for item in executed)
    correct_actual_total = sum(int(item["correct_actual_citations"]) for item in executed)
    unexpected_total = sum(int(item["unexpected_actual_citations"]) for item in executed)
    precision = (
        round(correct_actual_total / actual_total, 6) if actual_total else None
    )
    recall = round(matched_total / expected_total, 6) if expected_total else None
    status = (
        "passed"
        if failed == 0 and blocked == 0
        else ("failed" if failed > 0 else "blocked")
    )
    return {
        "status": status,
        "blocked_reason": None,
        "cases": total,
        "passed": passed,
        "failed": failed,
        "blocked": blocked,
        "citation_precision": precision,
        "citation_recall": recall,
        "counts": {
            "expected_citations": expected_total,
            "actual_citations": actual_total,
            "matched_expected_citations": matched_total,
            "correct_actual_citations": correct_actual_total,
            "unexpected_actual_citations": unexpected_total,
        },
        "cases_detail": list(case_results),
    }


def _run_mode(
    cases: Sequence[Mapping[str, Any]],
    *,
    mode: str,
    store: NationalStore,
    backend: Any,
    snapshot_id: str,
    inventory: _SnapshotInventory,
    embedding_provider: Any,
    embedding_spec: EmbeddingSpec | None,
) -> dict[str, Any]:
    case_results = [
        _run_case(
            case,
            mode=mode,
            store=store,
            backend=backend,
            snapshot_id=snapshot_id,
            inventory=inventory,
            embedding_provider=embedding_provider,
            embedding_spec=embedding_spec,
        )
        for case in cases
    ]
    return _aggregate_mode(case_results)


def _run_fingerprint(run: Mapping[str, Any]) -> str:
    payload: dict[str, Any] = {}
    for mode in MODES:
        mode_result = run.get(mode) or {}
        payload[mode] = {
            "status": mode_result.get("status"),
            "blocked_reason": mode_result.get("blocked_reason"),
            "cases_detail": mode_result.get("cases_detail") or [],
        }
    return _canonical_json(payload)


def summarize_acceptance_real(report: Mapping[str, Any]) -> dict[str, Any]:
    """Return a compact CLI-ready summary of a real-case report."""
    runs = list(report.get("runs") or [])
    mode_summaries: dict[str, Any] = {}
    for mode in MODES:
        mode_runs = [run.get(mode) or {} for run in runs]
        blocked_reasons = sorted(
            {
                str(item.get("blocked_reason"))
                for item in mode_runs
                if item.get("blocked_reason")
            }
        )
        case_blocked_reasons = sorted(
            {
                str(detail.get("blocked_reason"))
                for item in mode_runs
                for detail in (item.get("cases_detail") or [])
                if detail.get("blocked_reason")
            }
        )
        if any(item.get("status") == "failed" for item in mode_runs):
            status = "failed"
        elif any(item.get("status") == "blocked" for item in mode_runs):
            status = "blocked"
        else:
            status = "passed" if mode_runs else "blocked"
        mode_summaries[mode] = {
            "status": status,
            "blocked_reasons": sorted(set(blocked_reasons) | set(case_blocked_reasons)),
            "runs": [
                {
                    "run": run.get("run"),
                    "status": (run.get(mode) or {}).get("status"),
                    "passed": (run.get(mode) or {}).get("passed"),
                    "failed": (run.get(mode) or {}).get("failed"),
                    "blocked": (run.get(mode) or {}).get("blocked"),
                    "citation_precision": (run.get(mode) or {}).get("citation_precision"),
                    "citation_recall": (run.get(mode) or {}).get("citation_recall"),
                }
                for run in runs
            ],
        }
    return {
        "snapshot_id": report.get("snapshot_id"),
        "case_count": report.get("case_count"),
        "repeat": report.get("repeat"),
        "deterministic_repeat_equal": report.get("deterministic_repeat_equal"),
        "passed": report.get("passed"),
        "modes": mode_summaries,
        "blocked_reasons": sorted(
            {
                reason
                for mode in MODES
                for reason in mode_summaries[mode]["blocked_reasons"]
            }
        ),
    }


def _build_report(
    *,
    snapshot_id: str,
    cases_payload: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    cases_file: Path,
    repeat: int,
    snapshot_status: str | None,
    runs: list[dict[str, Any]],
) -> dict[str, Any]:
    first = runs[0] if runs else None
    deterministic = True
    if first is not None:
        baseline = _run_fingerprint(first)
        deterministic = all(_run_fingerprint(run) == baseline for run in runs[1:])
    runs_pass = bool(runs) and all(
        (run.get(mode) or {}).get("status") == "passed"
        and int((run.get(mode) or {}).get("failed") or 0) == 0
        and int((run.get(mode) or {}).get("blocked") or 0) == 0
        and int((run.get(mode) or {}).get("passed") or 0) == len(cases)
        for run in runs
        for mode in MODES
    )
    passed = bool(deterministic and runs_pass and len(runs) == repeat)
    report: dict[str, Any] = {
        "report_version": 1,
        "real_data": True,
        "disclaimer": (
            "Read-only acceptance checks over a published national snapshot using "
            "independent real-case expectations; blocked cases are never passed and "
            "this report is not a national completeness sample."
        ),
        "fixture": {
            "cases_path": str(cases_file),
            "cases_sha256": _sha256_file(cases_file),
            "origin": str(cases_payload.get("origin") or ""),
            "snapshot_notice": str(cases_payload.get("snapshot_notice") or ""),
            "verified_at": str(cases_payload.get("verified_at") or ""),
            "case_count": len(cases),
        },
        "snapshot_id": snapshot_id,
        "snapshot_status": snapshot_status,
        "repeat": repeat,
        "case_count": len(cases),
        "modes": list(MODES),
        "runs": runs,
        "deterministic_repeat_equal": deterministic,
        "passed": passed,
    }
    report["summary"] = summarize_acceptance_real(report)
    return report


def run_acceptance_real(
    *,
    data_dir: str | Path,
    snapshot_id: str,
    cases_path: str | Path,
    repeat: int = 2,
    store: NationalStore | None = None,
    backend: Any = None,
    embedding_provider: Any = None,
    embedding_spec: EmbeddingSpec | None = None,
) -> dict[str, Any]:
    """Run real-case acceptance checks against a ready snapshot without writes."""
    if repeat < 1:
        raise ValueError("repeat must be >= 1")
    cases_file = Path(cases_path).expanduser().resolve()
    cases_payload = _load_json(cases_file)
    cases = validate_real_cases(cases_payload)
    effective_store: NationalStore = (
        store if store is not None else _ReadOnlyNationalStore(data_dir)
    )
    snapshot_status: str | None = None
    try:
        snapshot_row = effective_store.get_snapshot(snapshot_id)
        if snapshot_row is not None:
            snapshot_status = str(snapshot_row.get("status") or "") or None
    except Exception:
        snapshot_status = None
    snapshot_block = _snapshot_block_reason(effective_store, snapshot_id)
    if snapshot_block is not None:
        runs = [
            {
                "run": run_number,
                "fulltext": _blocked_mode_result(cases, snapshot_block),
                "hybrid": _blocked_mode_result(cases, snapshot_block),
            }
            for run_number in range(1, repeat + 1)
        ]
        return _build_report(
            snapshot_id=snapshot_id,
            cases_payload=cases_payload,
            cases=cases,
            cases_file=cases_file,
            repeat=repeat,
            snapshot_status=snapshot_status,
            runs=runs,
        )
    inventory = _build_inventory(effective_store, snapshot_id)
    if inventory.problems:
        reason = f"snapshot_data_incomplete:{inventory.problems[0]}"
        runs = [
            {
                "run": run_number,
                "fulltext": _blocked_mode_result(cases, reason),
                "hybrid": _blocked_mode_result(cases, reason),
            }
            for run_number in range(1, repeat + 1)
        ]
        return _build_report(
            snapshot_id=snapshot_id,
            cases_payload=cases_payload,
            cases=cases,
            cases_file=cases_file,
            repeat=repeat,
            snapshot_status=snapshot_status,
            runs=runs,
        )
    owned_driver: Any = None
    backend_block: str | None = None
    effective_backend = backend
    if effective_backend is None:
        try:
            config = load_national_config()
            owned_driver = config.create_driver()
            effective_backend = Neo4jSearchBackend(owned_driver)
        except Exception as exc:
            logger.warning(
                "national_acceptance_real_backend_unavailable",
                extra={"error_type": type(exc).__name__},
            )
            backend_block = f"search_backend_unavailable:{type(exc).__name__}:{exc}"
    try:
        if backend_block is not None:
            runs = [
                {
                    "run": run_number,
                    "fulltext": _blocked_mode_result(cases, backend_block),
                    "hybrid": _blocked_mode_result(cases, backend_block),
                }
                for run_number in range(1, repeat + 1)
            ]
            return _build_report(
                snapshot_id=snapshot_id,
                cases_payload=cases_payload,
                cases=cases,
                cases_file=cases_file,
                repeat=repeat,
                snapshot_status=snapshot_status,
                runs=runs,
            )
        runs: list[dict[str, Any]] = []
        for run_number in range(1, repeat + 1):
            fulltext_block = _preflight_fulltext(
                backend=effective_backend,
                snapshot_id=snapshot_id,
            )
            if fulltext_block is not None:
                fulltext_result = _blocked_mode_result(cases, fulltext_block)
            else:
                fulltext_result = _run_mode(
                    cases,
                    mode="fulltext",
                    store=effective_store,
                    backend=effective_backend,
                    snapshot_id=snapshot_id,
                    inventory=inventory,
                    embedding_provider=None,
                    embedding_spec=None,
                )
            hybrid_runtime, hybrid_block = _preflight_hybrid(
                store=effective_store,
                backend=effective_backend,
                snapshot_id=snapshot_id,
                embedding_provider=embedding_provider,
                embedding_spec=embedding_spec,
            )
            if hybrid_block is not None:
                hybrid_result = _blocked_mode_result(cases, hybrid_block)
            else:
                assert hybrid_runtime is not None
                provider, spec = hybrid_runtime
                hybrid_result = _run_mode(
                    cases,
                    mode="hybrid",
                    store=effective_store,
                    backend=effective_backend,
                    snapshot_id=snapshot_id,
                    inventory=inventory,
                    embedding_provider=provider,
                    embedding_spec=spec,
                )
            runs.append(
                {
                    "run": run_number,
                    "fulltext": fulltext_result,
                    "hybrid": hybrid_result,
                }
            )
        return _build_report(
            snapshot_id=snapshot_id,
            cases_payload=cases_payload,
            cases=cases,
            cases_file=cases_file,
            repeat=repeat,
            snapshot_status=snapshot_status,
            runs=runs,
        )
    finally:
        if owned_driver is not None:
            owned_driver.close()


def write_acceptance_real_report(
    report: Mapping[str, Any],
    output_path: str | Path,
) -> Path:
    path = Path(output_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=False) + "\n"
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
        temp_path = None
    finally:
        if temp_path is not None:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                logger.warning(
                    "failed to remove temporary acceptance-real report file: %s",
                    temp_path,
                    exc_info=True,
                )
    return path
