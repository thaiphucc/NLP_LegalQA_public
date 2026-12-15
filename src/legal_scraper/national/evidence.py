"""Citation assembly with offset, snapshot, and object-integrity verification."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any

from legal_scraper.national.documents import (
    ObjectIntegrityError,
    load_legal_payload,
)
from legal_scraper.national.source import parse_issue_date
from legal_scraper.national.store import NationalStore


@dataclass(frozen=True)
class Citation:
    span_id: str
    snapshot_id: str
    status: str
    review_reason: str | None = None
    document_id: str | None = None
    revision_id: str | None = None
    source: str | None = None
    source_id: str | None = None
    document_number: str | None = None
    title: str | None = None
    issuers: tuple[str, ...] = ()
    section_id: str | None = None
    structural_path: str | None = None
    span_kind: str | None = None
    start: int | None = None
    end: int | None = None
    quote: str | None = None
    source_url: str | None = None
    readable_url: str | None = None
    legal_content_hash: str | None = None
    fetched_at: datetime | None = None
    table_title: str | None = None
    table_units: tuple[str, ...] = ()
    parser_version: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        if self.fetched_at is not None:
            payload["fetched_at"] = self.fetched_at.isoformat()
        return payload


def _review(
    span_id: str,
    snapshot_id: str,
    reason: str,
    *,
    span: dict[str, Any] | None = None,
) -> Citation:
    if span is None:
        return Citation(
            span_id=span_id,
            snapshot_id=snapshot_id,
            status="review_required",
            review_reason=reason,
        )
    return Citation(
        span_id=span_id,
        snapshot_id=snapshot_id,
        status="review_required",
        review_reason=reason,
        document_id=span.get("document_id"),
        revision_id=span.get("revision_id"),
        source=span.get("source"),
        source_id=span.get("source_id"),
        section_id=span.get("section_id"),
        structural_path=span.get("structural_path"),
        span_kind=span.get("kind"),
        start=span.get("start_offset"),
        end=span.get("end_offset"),
        quote=span.get("text"),
        table_title=span.get("table_title"),
        table_units=tuple(json.loads(span.get("table_units_json") or "[]")),
    )


def _parse_datetime(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    parsed = parse_issue_date(value)
    if parsed is not None:
        if isinstance(value, str) and "T" in value:
            try:
                return datetime.fromisoformat(value.replace("Z", "+00:00"))
            except ValueError:
                return None
        return None
    return None


def _load_json_file(path: Any) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def citation_for(
    span_id: str,
    snapshot_id: str,
    *,
    store: NationalStore | None = None,
) -> Citation:
    store = store or NationalStore()
    span = store.get_span(span_id)
    if span is None:
        return _review(span_id, snapshot_id, "unknown_span")
    if int(span.get("review_required") or 0):
        return _review(
            span_id,
            snapshot_id,
            str(span.get("review_reason") or "review_required"),
            span=span,
        )
    snapshot = store.get_snapshot(snapshot_id)
    if snapshot is None:
        return _review(span_id, snapshot_id, "snapshot_missing", span=span)
    revision_id = str(span["revision_id"])
    if not store.snapshot_has_revision(snapshot_id, revision_id):
        return _review(span_id, snapshot_id, "snapshot_mismatch", span=span)
    parsed_revision = store.get_parsed_revision(revision_id)
    if parsed_revision is None:
        return _review(span_id, snapshot_id, "parsed_revision_missing", span=span)
    parsed_path = store.data_dir / str(parsed_revision["object_path"])
    try:
        parsed_bytes = parsed_path.read_bytes()
        if hashlib.sha256(parsed_bytes).hexdigest() != parsed_revision["parsed_hash"]:
            return _review(span_id, snapshot_id, "parsed_object_mismatch", span=span)
        parsed_payload = json.loads(parsed_bytes.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return _review(span_id, snapshot_id, "parsed_object_mismatch", span=span)
    legal_revision_id = str(
        parsed_revision.get("legal_revision_id") or revision_id
    )
    try:
        legal_payload = load_legal_payload(store, legal_revision_id)
    except KeyError:
        return _review(span_id, snapshot_id, "legal_revision_missing", span=span)
    except (ObjectIntegrityError, OSError, UnicodeDecodeError, json.JSONDecodeError):
        return _review(span_id, snapshot_id, "object_integrity_error", span=span)

    content_text = legal_payload.get("content_text")
    if not isinstance(content_text, str):
        return _review(span_id, snapshot_id, "object_integrity_error", span=span)
    start = int(span["start_offset"])
    end = int(span["end_offset"])
    if start < 0 or end <= start or end > len(content_text):
        return _review(span_id, snapshot_id, "offset_out_of_range", span=span)
    quote = content_text[start:end]
    if quote != span["text"]:
        return _review(span_id, snapshot_id, "quote_mismatch", span=span)
    if not quote.strip():
        return _review(span_id, snapshot_id, "empty_span", span=span)
    section_id = span.get("section_id")
    structural_path = span.get("structural_path")
    if not section_id or not structural_path:
        return _review(span_id, snapshot_id, "missing_context", span=span)
    kind = str(span.get("kind") or "")
    table_title = span.get("table_title")
    table_units = tuple(json.loads(span.get("table_units_json") or "[]"))
    if kind == "table":
        if not table_title or not table_units:
            return _review(span_id, snapshot_id, "table_missing_context", span=span)
    if kind == "annex_note":
        parent_id = span.get("parent_span_id")
        if not parent_id:
            return _review(span_id, snapshot_id, "unbound_annex_note", span=span)
        parent = store.get_span(str(parent_id))
        if (
            parent is None
            or str(parent.get("revision_id") or "") != str(span.get("revision_id") or "")
            or str(parent.get("section_id") or "") != str(section_id)
            or str(parent.get("kind") or "") != "table"
        ):
            return _review(span_id, snapshot_id, "missing_context", span=span)
        parent_units = tuple(json.loads(parent.get("table_units_json") or "[]"))
        parent_review_reason: str | None = None
        if int(parent.get("review_required") or 0):
            parent_review_reason = str(
                parent.get("review_reason") or "table_missing_context"
            )
        if not parent.get("table_title") or not parent_units:
            parent_review_reason = parent_review_reason or "table_missing_context"
        if parent_review_reason is not None:
            return _review(span_id, snapshot_id, parent_review_reason, span=span)
    if kind in {"clause", "point", "quoted_amendment"} and not span.get("parent_span_id"):
        return _review(span_id, snapshot_id, "missing_context", span=span)

    issuers_raw = parsed_payload.get("issuers") or []
    issuers = tuple(str(item) for item in issuers_raw) if isinstance(issuers_raw, list) else ()
    fetched_at = _parse_datetime(parsed_payload.get("fetched_at"))
    legal_hash = str(parsed_revision["legal_content_hash"])
    return Citation(
        span_id=span_id,
        snapshot_id=snapshot_id,
        status="valid",
        review_reason=None,
        document_id=parsed_revision.get("document_id"),
        revision_id=revision_id,
        source=parsed_revision.get("source"),
        source_id=parsed_revision.get("source_id"),
        document_number=parsed_payload.get("document_number"),
        title=parsed_payload.get("title"),
        issuers=issuers,
        section_id=section_id,
        structural_path=structural_path,
        span_kind=kind,
        start=start,
        end=end,
        quote=quote,
        source_url=parsed_payload.get("source_url"),
        readable_url=parsed_payload.get("readable_url"),
        legal_content_hash=legal_hash,
        fetched_at=fetched_at,
        table_title=table_title,
        table_units=table_units,
        parser_version=parsed_revision.get("parser_version"),
    )
