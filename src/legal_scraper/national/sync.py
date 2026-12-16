"""Change-driven national corpus synchronization and scheduling."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from legal_scraper.national.catalog import (
    ingest_supplemental_ids,
    ingest_supplemental_records,
    inventory,
    year_partitions,
)
from legal_scraper.national.central_seeds import load_central_seeds
from legal_scraper.national.changes import extract_changes
from legal_scraper.national.coverage import write_coverage
from legal_scraper.national.documents import (
    SourceDocument,
    infer_document_scope,
    load_legal_payload,
    load_stored_source_document,
    persist_document_provenance,
    source_document_from_payload,
    store_document,
)
from legal_scraper.national.parse import (
    PARSER_VERSION,
    parse_document,
    parse_revision_id_for,
    store_parsed_document,
)
from legal_scraper.national.priority import (
    ingestion_priority,
    source_record_priority,
)
from legal_scraper.national.source import (
    NationalError,
    Portal,
    SourceBlockedError,
    SourceNotFoundError,
    SourceRecord,
    parse_issue_date,
)
from legal_scraper.national.store import NationalStore, SyncWriterBusyError


logger = logging.getLogger(__name__)

DEFAULT_SOURCE = "phapluat.gov.vn"
DEFAULT_RECENT_DAYS = 7
DEFAULT_OVERLAP_DAYS = 3
DEFAULT_RECHECK_WINDOW_DAYS = 180


@dataclass(frozen=True)
class DocumentChange:
    source: str
    source_id: str
    changed: bool
    reason: str
    document_id: str | None
    previous_revision_id: str | None
    legal_content_hash: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DocumentSyncResult:
    source: str
    source_id: str
    document_id: str
    revision_id: str
    previous_revision_id: str | None
    changed: bool
    reason: str
    parsed: bool
    legal_content_hash: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SyncBatchReport:
    checked: int
    changed: int
    unchanged: int
    parsed: int
    results: tuple[DocumentSyncResult, ...] = ()
    errors: tuple[dict[str, Any], ...] = ()
    requests_used: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "checked": self.checked,
            "changed": self.changed,
            "unchanged": self.unchanged,
            "parsed": self.parsed,
            "results": [item.to_dict() for item in self.results],
            "errors": list(self.errors),
            "requests_used": self.requests_used,
        }


@dataclass(frozen=True)
class SyncTask:
    task_id: str
    kind: str
    start: date
    end: date
    reason: str
    source_ids: tuple[str, ...] = ()
    priority: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "kind": self.kind,
            "start": self.start.isoformat(),
            "end": self.end.isoformat(),
            "reason": self.reason,
            "source_ids": list(self.source_ids),
            "priority": self.priority,
        }


@dataclass(frozen=True)
class SyncPlan:
    generated_at: str
    tasks: tuple[SyncTask, ...]
    recent_window: tuple[date, date]
    history_cursor: date
    rotation_index: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "generated_at": self.generated_at,
            "tasks": [task.to_dict() for task in self.tasks],
            "recent_window": [self.recent_window[0].isoformat(), self.recent_window[1].isoformat()],
            "history_cursor": self.history_cursor.isoformat(),
            "rotation_index": self.rotation_index,
        }


@dataclass(frozen=True)
class SyncRunReport:
    sync_id: str
    status: str
    tasks: tuple[dict[str, Any], ...]
    requests_used: int
    last_successful_sync: str | None
    errors: tuple[dict[str, Any], ...] = ()
    changed: int = 0
    parsed: int = 0
    snapshot_id: str | None = None
    publish: dict[str, Any] | None = None
    parse: dict[str, Any] | None = None
    reparse: dict[str, Any] | None = None
    warnings: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "sync_id": self.sync_id,
            "status": self.status,
            "tasks": list(self.tasks),
            "requests_used": self.requests_used,
            "last_successful_sync": self.last_successful_sync,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "changed": self.changed,
            "parsed": self.parsed,
            "snapshot_id": self.snapshot_id,
            "publish": self.publish,
            "parse": self.parse,
            "reparse": self.reparse,
        }


def _now_utc(now: datetime | None = None) -> datetime:
    value = now or datetime.now(timezone.utc)
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def recent_update_window(
    now: datetime | date | None = None,
    *,
    lookback_days: int = DEFAULT_RECENT_DAYS,
    overlap_days: int = DEFAULT_OVERLAP_DAYS,
) -> tuple[date, date]:
    """Return an inclusive recent window extended backwards to overlap prior scans."""
    if lookback_days < 1:
        raise ValueError("lookback_days must be >= 1")
    if overlap_days < 0:
        raise ValueError("overlap_days must be >= 0")
    if isinstance(now, datetime):
        today = _now_utc(now).date()
    elif isinstance(now, date):
        today = now
    elif now is None:
        today = _now_utc().date()
    else:
        raise TypeError("now must be a date or datetime")
    start = today - timedelta(days=lookback_days + overlap_days)
    return start, today


def _rotation_intervals(
    history_start: date,
    history_end: date,
    window_days: int,
) -> list[tuple[date, date]]:
    if window_days < 1:
        raise ValueError("recheck_window_days must be >= 1")
    intervals: list[tuple[date, date]] = []
    cursor = history_start
    while cursor <= history_end:
        part_end = min(history_end, cursor + timedelta(days=window_days - 1))
        intervals.append((cursor, part_end))
        cursor = part_end + timedelta(days=1)
    return intervals


def plan_sync_round(
    store: NationalStore,
    *,
    now: datetime | None,
    history_start: date,
    history_end: date,
    recent_days: int = DEFAULT_RECENT_DAYS,
    overlap_days: int = DEFAULT_OVERLAP_DAYS,
    recheck_window_days: int = DEFAULT_RECHECK_WINDOW_DAYS,
    source: str = DEFAULT_SOURCE,
) -> SyncPlan:
    """Plan interleaved history, recent-overlap, and rotated recheck batches."""
    if history_start > history_end:
        raise ValueError("history_start must be <= history_end")
    generated = _now_utc(now)
    cursor_state = store.get_sync_state("history_cursor")
    if cursor_state:
        cursor = date.fromisoformat(str(cursor_state))
    else:
        cursor = history_start
    cursor = max(cursor, history_start)
    rotation_state = store.get_sync_state("rotation_index")
    rotation_index = int(rotation_state) if rotation_state is not None else 0

    history_tasks: list[SyncTask] = []
    if cursor <= history_end:
        for start, end in year_partitions(cursor, history_end):
            history_tasks.append(
                SyncTask(
                    task_id=f"history:{start.isoformat()}:{end.isoformat()}",
                    kind="history",
                    start=start,
                    end=end,
                    reason="historical_backfill",
                    priority=10,
                )
            )

    recent_start, recent_end = recent_update_window(
        generated,
        lookback_days=recent_days,
        overlap_days=overlap_days,
    )
    update_tasks: list[SyncTask] = [
        SyncTask(
            task_id=f"recent:{recent_start.isoformat()}:{recent_end.isoformat()}",
            kind="recent",
            start=recent_start,
            end=recent_end,
            reason="recent_overlap_rescan",
            priority=5,
        )
    ]
    intervals = _rotation_intervals(history_start, history_end, recheck_window_days)
    if intervals:
        interval_start, interval_end = intervals[rotation_index % len(intervals)]
        source_ids = tuple(
            _ordered_source_ids(
                store,
                source,
                store.ingested_source_ids_between(
                    source,
                    interval_start,
                    interval_end,
                ),
            )
        )
        update_tasks.append(
            SyncTask(
                task_id=f"recheck:{interval_start.isoformat()}:{interval_end.isoformat()}",
                kind="recheck",
                start=interval_start,
                end=interval_end,
                reason="rotated_content_recheck",
                source_ids=source_ids,
                priority=20,
            )
        )

    tasks: list[SyncTask] = []
    history_index = 0
    update_index = 0
    while history_index < len(history_tasks) or update_index < len(update_tasks):
        if history_index < len(history_tasks):
            tasks.append(history_tasks[history_index])
            history_index += 1
        if update_index < len(update_tasks):
            tasks.append(update_tasks[update_index])
            update_index += 1
    return SyncPlan(
        generated_at=generated.isoformat(),
        tasks=tuple(tasks),
        recent_window=(recent_start, recent_end),
        history_cursor=cursor,
        rotation_index=rotation_index,
    )

def _document_response_hash(document: SourceDocument) -> str | None:
    if document.response_body is not None:
        return hashlib.sha256(document.response_body).hexdigest()
    if document.response_hash:
        return str(document.response_hash)
    return None


def _parsed_revision_is_valid(store: NationalStore, revision_id: str | None) -> bool:
    if not revision_id:
        return False
    parsed = store.get_parsed_revision(revision_id)
    if parsed is None:
        return False
    object_path = store.data_dir / str(parsed.get("object_path") or "")
    expected_hash = str(parsed.get("parsed_hash") or "")
    if not expected_hash or not object_path.is_file():
        return False
    try:
        actual_hash = hashlib.sha256(object_path.read_bytes()).hexdigest()
    except OSError:
        return False
    return actual_hash == expected_hash


def detect_document_change(
    store: NationalStore,
    document: SourceDocument,
) -> DocumentChange:
    legal_hash = document.legal_content_hash
    link = store.get_source_document(document.source, document.source_id)
    if link is None:
        return DocumentChange(
            source=document.source,
            source_id=document.source_id,
            changed=True,
            reason="created",
            document_id=None,
            previous_revision_id=None,
            legal_content_hash=legal_hash,
        )
    document_id = str(link["document_id"])
    document_row = store.get_document(document_id) or {}
    previous_revision_id = document_row.get("current_revision_id")
    previous_revision = (
        store.get_legal_revision(str(previous_revision_id))
        if previous_revision_id
        else None
    )
    if previous_revision is None or previous_revision.get("legal_content_hash") != legal_hash:
        return DocumentChange(
            source=document.source,
            source_id=document.source_id,
            changed=True,
            reason="content_changed",
            document_id=document_id,
            previous_revision_id=str(previous_revision_id) if previous_revision_id else None,
            legal_content_hash=legal_hash,
        )
    source_record = store.get_source_record(document.source, document.source_id)
    parse_failed = (
        source_record is not None
        and str(source_record.get("parse_status") or "") == "failed"
    )
    if parse_failed or not _parsed_revision_is_valid(
        store,
        str(previous_revision_id) if previous_revision_id else None,
    ):
        return DocumentChange(
            source=document.source,
            source_id=document.source_id,
            changed=True,
            reason="parse_pending",
            document_id=document_id,
            previous_revision_id=str(previous_revision_id) if previous_revision_id else None,
            legal_content_hash=legal_hash,
        )
    response_hash = _document_response_hash(document)
    if response_hash:
        known_hashes = {
            str(row["response_hash"])
            for row in store.get_source_responses(document.source, document.source_id)
        }
        if response_hash not in known_hashes:
            return DocumentChange(
                source=document.source,
                source_id=document.source_id,
                changed=True,
                reason="response_changed",
                document_id=document_id,
                previous_revision_id=str(previous_revision_id) if previous_revision_id else None,
                legal_content_hash=legal_hash,
            )
    return DocumentChange(
        source=document.source,
        source_id=document.source_id,
        changed=False,
        reason="unchanged",
        document_id=document_id,
        previous_revision_id=str(previous_revision_id) if previous_revision_id else None,
        legal_content_hash=legal_hash,
    )


def sync_document(
    store: NationalStore,
    document: SourceDocument,
    *,
    now: datetime | None = None,
) -> DocumentSyncResult:
    change = detect_document_change(store, document)
    if not change.changed:
        if change.document_id:
            store.touch_source_document(document.source, document.source_id, now=now)
            if change.previous_revision_id:
                persist_document_provenance(
                    store,
                    document,
                    legal_revision_id=change.previous_revision_id,
                    legal_hash=change.legal_content_hash,
                    now=now,
                )
        return DocumentSyncResult(
            source=document.source,
            source_id=document.source_id,
            document_id=change.document_id or "",
            revision_id=change.previous_revision_id or "",
            previous_revision_id=change.previous_revision_id,
            changed=False,
            reason=change.reason,
            parsed=False,
            legal_content_hash=change.legal_content_hash,
        )
    if change.reason == "parse_pending" and change.document_id and change.previous_revision_id:
        document_id = change.document_id
        revision_id = change.previous_revision_id
        legal_content_hash = change.legal_content_hash
        stored = None
    else:
        stored = store_document(store, document, now=now)
        document_id = stored.document_id
        revision_id = stored.revision_id
        legal_content_hash = stored.legal_content_hash
    parsed = False
    if change.reason in {"created", "content_changed", "parse_pending"}:
        try:
            parse_id = _select_parse_revision_id(store, revision_id)
            parsed_document = parse_document(
                document,
                document_id=document_id,
                revision_id=parse_id,
            )
            active_before = store.get_active_parsed_revision(revision_id)
            old_active_id = (
                str(active_before["revision_id"]) if active_before is not None else None
            )
            retire_revision_id = (
                old_active_id if old_active_id and old_active_id != parse_id else None
            )
            invalidate_dependencies = None
            if retire_revision_id:
                invalidate_dependencies = {
                    "document_id": document_id,
                    "revision_id": old_active_id,
                    "target_document_id": document_id,
                    "target_document_number": document.document_number,
                    "reason": "parser_version_changed",
                }
            store_parsed_document(
                store,
                parsed_document,
                legal_revision_id=revision_id,
                now=now,
                retire_revision_id=retire_revision_id,
                invalidate_dependencies=invalidate_dependencies,
                candidates=extract_changes(parsed_document),
            )
        except Exception:
            store.update_stage_status(
                document.source,
                document.source_id,
                stage="parse",
                status="failed",
                now=now,
            )
            raise
        store.update_stage_status(
            document.source,
            document.source_id,
            stage="parse",
            status="parsed" if parsed_document.spans else "empty",
            now=now,
        )
        parsed = True
    return DocumentSyncResult(
        source=document.source,
        source_id=document.source_id,
        document_id=document_id,
        revision_id=revision_id,
        previous_revision_id=change.previous_revision_id,
        changed=True,
        reason=change.reason,
        parsed=parsed,
        legal_content_hash=legal_content_hash,
    )


def sync_documents(
    store: NationalStore,
    documents: Iterable[SourceDocument],
    *,
    now: datetime | None = None,
) -> SyncBatchReport:
    results: list[DocumentSyncResult] = []
    errors: list[dict[str, Any]] = []
    for document in documents:
        try:
            results.append(sync_document(store, document, now=now))
        except Exception as exc:
            logger.warning(
                "national_sync_document_failed",
                extra={"error_type": type(exc).__name__},
            )
            errors.append(
                {
                    "source": document.source,
                    "source_id": document.source_id,
                    "error": type(exc).__name__,
                    "detail": str(exc),
                }
            )
    return SyncBatchReport(
        checked=len(results) + len(errors),
        changed=sum(1 for item in results if item.changed),
        unchanged=sum(1 for item in results if not item.changed),
        parsed=sum(1 for item in results if item.parsed),
        results=tuple(results),
        errors=tuple(errors),
    )


def recheck_documents(
    store: NationalStore,
    portal: Portal,
    source_ids: Sequence[str],
    *,
    source: str | None = None,
    now: datetime | None = None,
) -> SyncBatchReport:
    effective_source = source or portal.config.name
    documents: list[SourceDocument] = []
    errors: list[dict[str, Any]] = []
    for source_id in source_ids:
        try:
            documents.append(portal.detail(source_id))
        except SourceNotFoundError as exc:
            store.record_link_loss(
                source=effective_source,
                source_id=source_id,
                source_url=exc.source_url,
                readable_url=exc.readable_url,
                status_code=404,
                detected_at=now,
                reason="source_not_found",
                detail={"source_id": source_id},
            )
            logger.warning(
                "national_recheck_not_found",
                extra={"source_id": source_id},
            )
            errors.append(
                {
                    "source": effective_source,
                    "source_id": source_id,
                    "error": "source_not_found",
                    "status_code": 404,
                }
            )
        except SourceBlockedError:
            raise
        except NationalError as exc:
            logger.warning(
                "national_recheck_failed",
                extra={"error_type": type(exc).__name__},
            )
            errors.append(
                {
                    "source": effective_source,
                    "source_id": source_id,
                    "error": type(exc).__name__,
                    "detail": str(exc),
                }
            )
    report = sync_documents(store, documents, now=now)
    return SyncBatchReport(
        checked=report.checked + len(errors),
        changed=report.changed,
        unchanged=report.unchanged,
        parsed=report.parsed,
        results=report.results,
        errors=tuple(report.errors) + tuple(errors),
        requests_used=int(getattr(portal, "requests_made", 0) or 0),
    )


def _record_needs_fetch(record: Mapping[str, Any] | None) -> bool:
    if record is None:
        return True
    fetch_status = str(record.get("fetch_status") or "pending")
    parse_status = str(record.get("parse_status") or "pending")
    return fetch_status in {"pending", "failed"} or (
        fetch_status == "fetched" and parse_status in {"pending", "failed"}
    )


def _source_priority(
    store: NationalStore,
    source: str,
    source_id: str,
) -> tuple[int, int, str]:
    record = store.get_source_record(source, source_id)
    priority = source_record_priority(record)
    issue_date_value: date | None = None
    if record is not None and record.get("issue_date"):
        try:
            issue_date_value = date.fromisoformat(str(record["issue_date"])[:10])
        except ValueError:
            issue_date_value = None
    link = store.get_source_document(source, source_id)
    if link is not None:
        document = store.get_document(str(link["document_id"]))
        if document is not None:
            priority = min(
                priority,
                ingestion_priority(
                    document_number=document.get("canonical_number"),
                    doc_type=document.get("doc_type"),
                    level=document.get("level"),
                    organs=store.get_document_organs(str(document["document_id"])),
                ),
            )
            if issue_date_value is None and document.get("issue_date"):
                try:
                    issue_date_value = date.fromisoformat(
                        str(document["issue_date"])[:10]
                    )
                except ValueError:
                    issue_date_value = None
    recency_key = -issue_date_value.toordinal() if issue_date_value is not None else 0
    return priority, recency_key, source_id


def _ordered_source_ids(
    store: NationalStore,
    source: str,
    source_ids: Sequence[str],
) -> list[str]:
    unique_ids = {str(item).strip() for item in source_ids if str(item).strip()}
    return sorted(
        unique_ids,
        key=lambda source_id: _source_priority(store, source, source_id),
    )


def _pending_ids_from(
    store: NationalStore,
    source: str,
    source_ids: Sequence[str],
) -> list[str]:
    pending: list[str] = []
    for raw_id in source_ids:
        source_id = str(raw_id).strip()
        if source_id and _record_needs_fetch(
            store.get_source_record(source, source_id)
        ):
            pending.append(source_id)
    return _ordered_source_ids(store, source, pending)


def _read_pending_fetch_queue(store: NationalStore) -> list[str]:
    raw_value = store.get_sync_state("pending_fetch")
    if not isinstance(raw_value, list):
        return []
    return [str(item) for item in raw_value if str(item).strip()]


def _merge_pending_fetch_queue(
    store: NationalStore,
    source: str,
    source_ids: Sequence[str],
    *,
    now: datetime | None,
) -> list[str]:
    queued = set(_read_pending_fetch_queue(store))
    queued.update(_pending_ids_from(store, source, source_ids))
    ordered = _ordered_source_ids(store, source, sorted(queued))
    store.set_sync_state("pending_fetch", ordered, now=now)
    return ordered


def fetch_documents(
    store: NationalStore,
    portal: Portal,
    source_ids: Sequence[str],
    *,
    now: datetime | None = None,
    only_pending: bool = False,
    limit: int | None = None,
) -> SyncBatchReport:
    """Fetch detail documents, parse/store them, and keep failures explicit."""
    source_name = portal.config.name
    if limit is not None and int(limit) < 0:
        raise ValueError("limit must be >= 0")
    candidates: list[str] = []
    for raw_id in source_ids:
        source_id = str(raw_id).strip()
        if not source_id:
            continue
        if only_pending and not _record_needs_fetch(
            store.get_source_record(source_name, source_id)
        ):
            continue
        candidates.append(source_id)
    candidates = _ordered_source_ids(store, source_name, candidates)
    if limit is not None:
        candidates = candidates[: int(limit)]
    requests_before = int(getattr(portal, "requests_made", 0) or 0)
    results: list[DocumentSyncResult] = []
    errors: list[dict[str, Any]] = []
    for source_id in candidates:
        try:
            document = portal.detail(source_id)
        except SourceNotFoundError as exc:
            store.record_link_loss(
                source=source_name,
                source_id=source_id,
                source_url=exc.source_url,
                readable_url=exc.readable_url,
                status_code=404,
                detected_at=now,
                reason="http_404",
                detail={"source_id": source_id},
            )
            errors.append(
                {
                    "source": source_name,
                    "source_id": source_id,
                    "error": "source_not_found",
                    "status_code": 404,
                }
            )
            continue
        except SourceBlockedError:
            raise
        except NationalError as exc:
            logger.warning(
                "national_fetch_detail_failed",
                extra={"error_type": type(exc).__name__},
            )
            errors.append(
                {
                    "source": source_name,
                    "source_id": source_id,
                    "error": type(exc).__name__,
                    "detail": str(exc),
                }
            )
            continue
        try:
            results.append(sync_document(store, document, now=now))
        except SourceBlockedError:
            raise
        except Exception as exc:
            logger.warning(
                "national_fetch_store_failed",
                extra={"error_type": type(exc).__name__},
            )
            errors.append(
                {
                    "source": document.source,
                    "source_id": document.source_id,
                    "error": type(exc).__name__,
                    "detail": str(exc),
                }
            )
    requests_after = int(getattr(portal, "requests_made", 0) or 0)
    return SyncBatchReport(
        checked=len(candidates),
        changed=sum(1 for item in results if item.changed),
        unchanged=sum(1 for item in results if not item.changed),
        parsed=sum(1 for item in results if item.parsed),
        results=tuple(results),
        errors=tuple(errors),
        requests_used=max(0, requests_after - requests_before),
    )


def _source_document_from_payload(
    *,
    source: str,
    source_id: str,
    payload: Mapping[str, Any],
    **provenance: Any,
) -> SourceDocument:
    return source_document_from_payload(
        source=source,
        source_id=source_id,
        payload=payload,
        **provenance,
    )


def _select_parse_revision_id(
    store: NationalStore,
    legal_revision_id: str,
    *,
    force_new: bool = False,
    parser_version: str = PARSER_VERSION,
) -> str:
    active = store.get_active_parsed_revision(legal_revision_id)
    any_parsed = active is not None or store.get_parsed_revision(legal_revision_id) is not None
    if not any_parsed and not force_new:
        return legal_revision_id
    candidate = parse_revision_id_for(legal_revision_id, parser_version)
    if force_new or store.get_parsed_revision(candidate) is not None:
        return f"revp_{uuid.uuid4().hex[:24]}"
    return candidate


def _apply_scope_metadata(
    store: NationalStore,
    document_id: str,
    legal_rev: Mapping[str, Any],
    *,
    now: datetime | None = None,
) -> None:
    organs = json.loads(str(legal_rev.get("organs_json") or "[]"))
    existing_regions = json.loads(str(legal_rev.get("regions_json") or "[]"))
    jurisdiction, level, derived_regions = infer_document_scope(organs)
    if not derived_regions and existing_regions:
        jurisdiction, level, derived_regions = infer_document_scope(
            (),
            existing_regions,
        )
    if jurisdiction is None and level is None and not derived_regions:
        return
    document = store.get_document(document_id) or {}
    document_region_codes = {
        str(row["region_code"]) for row in store.get_document_regions(document_id)
    }
    needs_update = (
        (jurisdiction is not None and document.get("jurisdiction") != jurisdiction)
        or (level is not None and document.get("level") != level)
        or (jurisdiction is not None and legal_rev.get("jurisdiction") != jurisdiction)
        or (level is not None and legal_rev.get("level") != level)
        or any(code not in document_region_codes for code in derived_regions)
    )
    if needs_update:
        store.update_document_scope(
            document_id,
            jurisdiction=jurisdiction,
            level=level,
            region_codes=derived_regions,
            now=now,
        )


def _loaded_source_document(
    store: NationalStore,
    legal_rev: Mapping[str, Any],
) -> SourceDocument:
    return load_stored_source_document(
        store,
        str(legal_rev["source"]),
        str(legal_rev["source_id"]),
        legal_revision_id=str(legal_rev["revision_id"]),
    )


def reparse_stored_documents(
    store: NationalStore,
    *,
    source: str | None = None,
    force: bool = False,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Reparse active legal revisions when the parser version changes or on demand."""
    checked = 0
    reparsed = 0
    skipped = 0
    errors: list[dict[str, Any]] = []
    for document in store.list_documents():
        legal_revision_id = str(document.get("current_revision_id") or "")
        document_id = str(document.get("document_id") or "")
        if not legal_revision_id or not document_id:
            skipped += 1
            continue
        legal_rev = store.get_legal_revision(legal_revision_id)
        if legal_rev is None:
            skipped += 1
            continue
        if source is not None and str(legal_rev.get("source")) != source:
            skipped += 1
            continue
        _apply_scope_metadata(store, document_id, legal_rev, now=now)
        active = store.get_active_parsed_revision(legal_revision_id)
        if (
            active is not None
            and str(active.get("parser_version") or "") == PARSER_VERSION
            and not force
        ):
            skipped += 1
            continue
        checked += 1
        old_active_id = str(active["revision_id"]) if active is not None else None
        try:
            parsed_document = parse_document(
                _loaded_source_document(store, legal_rev),
                document_id=document_id,
                revision_id=_select_parse_revision_id(
                    store,
                    legal_revision_id,
                    force_new=force,
                ),
            )
            retire_revision_id = (
                old_active_id
                if old_active_id and old_active_id != parsed_document.revision_id
                else None
            )
            invalidate_dependencies = None
            if retire_revision_id:
                invalidate_dependencies = {
                    "document_id": document_id,
                    "revision_id": old_active_id,
                    "target_document_id": document_id,
                    "target_document_number": legal_rev.get("document_number"),
                    "reason": "parser_version_changed",
                }
            store_parsed_document(
                store,
                parsed_document,
                legal_revision_id=legal_revision_id,
                now=now,
                retire_revision_id=retire_revision_id,
                invalidate_dependencies=invalidate_dependencies,
                candidates=extract_changes(parsed_document),
            )
            store.update_stage_status(
                str(legal_rev["source"]),
                str(legal_rev["source_id"]),
                stage="parse",
                status="parsed" if parsed_document.spans else "empty",
                now=now,
            )
            reparsed += 1
        except Exception as exc:
            logger.warning(
                "national_reparse_failed",
                extra={"error_type": type(exc).__name__},
            )
            errors.append(
                {
                    "document_id": document_id,
                    "legal_revision_id": legal_revision_id,
                    "error": type(exc).__name__,
                    "detail": str(exc),
                }
            )
    return {
        "checked": checked,
        "reparsed": reparsed,
        "skipped": skipped,
        "errors": errors,
    }


def parse_pending_documents(
    store: NationalStore,
    *,
    source: str | None = None,
    run_id: str | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Parse fetched documents lacking a valid parsed revision, without network access."""
    allowed_ids = set(store.run_source_ids(run_id)) if run_id else None
    checked = 0
    parsed_count = 0
    skipped = 0
    errors: list[dict[str, Any]] = []
    for record in store.list_source_records(source):
        source_name = str(record["source"])
        source_id = str(record["source_id"])
        if allowed_ids is not None and source_id not in allowed_ids:
            continue
        if str(record.get("fetch_status") or "") not in {
            "fetched",
            "metadata_only",
            "ocr_review",
            "no_content",
        }:
            skipped += 1
            continue
        link = store.get_source_document(source_name, source_id)
        if link is None:
            skipped += 1
            continue
        document = store.get_document(str(link["document_id"]))
        revision_id = str((document or {}).get("current_revision_id") or "")
        if not revision_id:
            skipped += 1
            continue
        legal_rev = store.get_legal_revision(revision_id) or {}
        _apply_scope_metadata(
            store,
            str(link["document_id"]),
            legal_rev,
            now=now,
        )
        active = store.get_active_parsed_revision(revision_id)
        if (
            active is not None
            and str(active.get("parser_version") or "") == PARSER_VERSION
            and str(record.get("parse_status") or "") in {"parsed", "empty"}
        ):
            skipped += 1
            continue
        checked += 1
        try:
            if (
                active is not None
                and str(active.get("parser_version") or "") == PARSER_VERSION
            ):
                parsed_id = str(active["revision_id"])
                status = "parsed" if store.list_spans(parsed_id) else "empty"
            else:
                parsed_document = parse_document(
                    _loaded_source_document(
                        store,
                        legal_rev,
                    ),
                    document_id=str(link["document_id"]),
                    revision_id=_select_parse_revision_id(store, revision_id),
                )
                parsed_id = parsed_document.revision_id
                old_active_id = str(active["revision_id"]) if active is not None else None
                retire_revision_id = (
                    old_active_id
                    if old_active_id and old_active_id != parsed_id
                    else None
                )
                invalidate_dependencies = None
                if retire_revision_id:
                    invalidate_dependencies = {
                        "document_id": str(link["document_id"]),
                        "revision_id": old_active_id,
                        "target_document_id": str(link["document_id"]),
                        "target_document_number": legal_rev.get("document_number"),
                        "reason": "parser_version_changed",
                    }
                store_parsed_document(
                    store,
                    parsed_document,
                    legal_revision_id=revision_id,
                    now=now,
                    retire_revision_id=retire_revision_id,
                    invalidate_dependencies=invalidate_dependencies,
                    candidates=extract_changes(parsed_document),
                )
                status = "parsed" if parsed_document.spans else "empty"
                parsed_count += 1
            store.update_stage_status(
                source_name,
                source_id,
                stage="parse",
                status=status,
                now=now,
            )
        except Exception as exc:
            logger.warning(
                "national_parse_pending_failed",
                extra={"error_type": type(exc).__name__},
            )
            store.update_stage_status(
                source_name,
                source_id,
                stage="parse",
                status="failed",
                now=now,
            )
            errors.append(
                {
                    "source": source_name,
                    "source_id": source_id,
                    "error": type(exc).__name__,
                    "detail": str(exc),
                }
            )
    return {
        "checked": checked,
        "parsed": parsed_count,
        "skipped": skipped,
        "errors": errors,
    }


def current_parsed_revision_ids(store: NationalStore) -> list[str]:
    return sorted(
        {
            str(row["revision_id"])
            for row in store.list_current_parsed_revisions()
            if row.get("revision_id")
        }
    )


def create_snapshot_from_store(
    store: NationalStore,
    *,
    snapshot_id: str | None = None,
    coverage_path: str | None = None,
    now: datetime | None = None,
) -> tuple[str, list[str]]:
    revision_ids = current_parsed_revision_ids(store)
    if not revision_ids:
        raise ValueError("no parsed revisions available for snapshot")
    timestamp = _now_utc(now)
    effective_id = snapshot_id or (
        f"snap-{timestamp.strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
    )
    store.create_snapshot(
        effective_id,
        revision_ids,
        status="pending",
        coverage_path=coverage_path,
        now=now,
    )
    return effective_id, revision_ids


def _comparable_coverage(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    for key in (
        "generated_at",
        "run_id",
        "sync_rounds",
        "last_successful_sync",
    ):
        payload.pop(key, None)
    stages = payload.get("stages")
    if isinstance(stages, dict):
        stages.pop("publish", None)
    partitions = payload.get("partitions")
    if isinstance(partitions, list):
        for partition in partitions:
            if isinstance(partition, dict):
                partition.pop("run_id", None)
                partition.pop("updated_at", None)
    return payload


def _snapshot_coverage_matches(
    store: NationalStore,
    snapshot: Mapping[str, Any],
    coverage_path: str | None,
) -> bool:
    current_path: Path | None = None
    if coverage_path:
        current_path = Path(str(coverage_path))
        if not current_path.is_absolute():
            current_path = store.data_dir / current_path
        if not current_path.is_file():
            return False
    snapshot_coverage = snapshot.get("coverage_path")
    snapshot_path: Path | None = None
    if snapshot_coverage:
        snapshot_path = Path(str(snapshot_coverage))
        if not snapshot_path.is_absolute():
            snapshot_path = store.data_dir / snapshot_path
        if not snapshot_path.is_file():
            return False
    if current_path is None or snapshot_path is None:
        return current_path is None and snapshot_path is None
    current_payload = _comparable_coverage(current_path)
    snapshot_payload = _comparable_coverage(snapshot_path)
    return (
        current_payload is not None
        and snapshot_payload is not None
        and current_payload == snapshot_payload
    )


def _snapshot_reusable(
    store: NationalStore,
    candidate: Mapping[str, Any],
    *,
    current_revision_ids: Sequence[str],
    current_metadata_hash: str,
    coverage_path: str | None,
    profile: str,
    require_ready_profile: bool,
) -> bool:
    candidate_id = str(candidate.get("snapshot_id") or "")
    if not candidate_id:
        return False
    if set(store.list_snapshot_revisions(candidate_id)) != set(current_revision_ids):
        return False
    if str(candidate.get("metadata_hash") or "") != current_metadata_hash:
        return False
    candidate_profile = candidate.get("profile")
    if require_ready_profile:
        if str(candidate_profile or "") != profile:
            return False
    elif candidate_profile not in (None, profile):
        return False
    if not _snapshot_coverage_matches(store, candidate, coverage_path):
        return False
    if profile == "hybrid":
        pinned = {
            "vector_index_name": str(candidate.get("vector_index_name") or ""),
            "vector_model_name": str(candidate.get("vector_model_name") or ""),
            "vector_model_version": str(candidate.get("vector_model_version") or ""),
            "vector_preprocessing": str(candidate.get("vector_preprocessing") or ""),
            "vector_dimensions": candidate.get("vector_dimensions"),
            "vector_chunking_version": str(
                candidate.get("vector_chunking_version") or ""
            ),
        }
        has_any = any(value not in (None, "") for value in pinned.values())
        has_complete_pin = (
            has_any
            and pinned["vector_index_name"] != ""
            and pinned["vector_model_name"] != ""
            and pinned["vector_model_version"] != ""
            and pinned["vector_preprocessing"] != ""
            and pinned["vector_chunking_version"] != ""
            and pinned["vector_dimensions"] is not None
            and int(pinned["vector_dimensions"] or 0) > 0
        )
        if require_ready_profile:
            if not has_complete_pin:
                return False
        elif not has_any:
            return True
        elif not has_complete_pin:
            return False
        from legal_scraper.national.vectors import resolve_local_embedding_spec

        expected = resolve_local_embedding_spec()
        if (
            pinned["vector_index_name"] != expected.index_name
            or pinned["vector_model_name"] != expected.model_name
            or pinned["vector_model_version"] != expected.model_version
            or pinned["vector_preprocessing"] != expected.preprocessing
            or int(pinned["vector_dimensions"] or 0) != int(expected.dimensions)
            or pinned["vector_chunking_version"] != expected.chunking_signature
        ):
            return False
    return True


def _activate_if_published(
    store: NationalStore,
    snapshot_id: str,
    *,
    now: datetime | None,
) -> dict[str, Any] | None:
    manifest_file = store.releases_dir / snapshot_id / "manifest.json"
    if not manifest_file.is_file():
        return None
    if store.get_active_snapshot_id() == snapshot_id:
        from legal_scraper.national.release import load_manifest

        active = store.get_active_snapshot() or {}
        artifact = load_manifest(store, snapshot_id)
        if str(active.get("active_manifest_hash") or "") == artifact.manifest_hash:
            return None
    from legal_scraper.national.release import activate_snapshot as release_activate

    return release_activate(store, snapshot_id, now=now)


def _publish_summary(report: Any) -> dict[str, Any]:
    keys = (
        "snapshot_id",
        "publish_run_id",
        "status",
        "profile",
        "manifest_path",
        "manifest_hash",
        "counts_expected",
        "counts_actual",
        "indexes",
    )
    if isinstance(report, Mapping):
        return {key: report[key] for key in keys if key in report}
    summary: dict[str, Any] = {}
    for key in keys:
        if hasattr(report, key):
            summary[key] = getattr(report, key)
    return summary


def _fetch_summary(batch: SyncBatchReport) -> dict[str, Any]:
    return {
        "checked": batch.checked,
        "changed": batch.changed,
        "unchanged": batch.unchanged,
        "parsed": batch.parsed,
        "errors": len(batch.errors),
        "requests_used": batch.requests_used,
    }


def _coverage_summary(coverage: Any) -> dict[str, Any]:
    if isinstance(coverage, Mapping):
        inventory_info = coverage.get("inventory") or {}
        return {
            "status": coverage.get("status"),
            "run_id": coverage.get("run_id"),
            "unique_source_ids": inventory_info.get("unique_source_ids", 0)
            if isinstance(inventory_info, Mapping)
            else 0,
        }
    inventory_info = getattr(coverage, "inventory", None)
    return {
        "status": getattr(coverage, "status", None),
        "run_id": getattr(coverage, "run_id", None),
        "unique_source_ids": int(getattr(inventory_info, "unique_source_ids", 0) or 0),
    }


def scan_sitemap_supplements(
    store: NationalStore,
    portal: Portal,
    *,
    run_id: str | None = None,
    now: datetime | None = None,
) -> int:
    """Record sitemap IDs separately so late-posted or old documents are not date-filtered out."""
    source = portal.config.name
    raw_ids = list(portal.sitemap_ids())
    unique_ids: list[str] = []
    seen: set[str] = set()
    scan_duplicates = 0
    for raw_id in raw_ids:
        cleaned = str(raw_id).strip()
        if not cleaned:
            continue
        if cleaned in seen:
            scan_duplicates += 1
            continue
        seen.add(cleaned)
        unique_ids.append(cleaned)
    existing_sitemap_ids = store.discovery_source_ids(
        source=source,
        discovery_kind="sitemap",
    )
    new_ids = [item for item in unique_ids if item not in existing_sitemap_ids]
    existing_ids = [item for item in unique_ids if item in existing_sitemap_ids]
    ingested = ingest_supplemental_ids(
        store,
        source=source,
        ids=unique_ids,
        discovery_kind="sitemap",
        run_id=run_id,
        now=now,
    )
    crawl_report = getattr(portal, "last_sitemap_report", None)
    report: dict[str, Any] = (
        dict(crawl_report) if isinstance(crawl_report, Mapping) else {}
    )
    crawl_duplicates = int(report.get("duplicate_id_count", 0) or 0)
    report.update(
        {
            "run_id": run_id,
            "source": source,
            "unique_ids": len(unique_ids),
            "new_ids": len(new_ids),
            "existing_ids": len(existing_ids),
            "duplicate_ids": scan_duplicates + crawl_duplicates,
            "ingested": ingested,
            "files_fetched": int(report.get("files_fetched", 0) or 0),
            "total_bytes": int(report.get("total_bytes", 0) or 0),
            "truncated": bool(report.get("truncated", False)),
            "partial": bool(report.get("partial", False)),
            "stop_reason": report.get("stop_reason"),
            "skipped_counts": dict(report.get("skipped_counts", {}) or {}),
            "skipped": list(report.get("skipped", []) or []),
        }
    )
    portal.last_sitemap_report = report
    return ingested


def run_sync_plan(
    store: NationalStore,
    plan: SyncPlan,
    *,
    portal: Portal,
    writer_id: str = "sync",
    now: datetime | None = None,
    lease_seconds: int = 3600,
    inventory_runner: Callable[..., Any] = inventory,
    recheck_runner: Callable[..., SyncBatchReport] | None = None,
    sitemap_scanner: Callable[..., int] | None = None,
    fetch_runner: Callable[..., SyncBatchReport] | None = None,
    central_seeds: Sequence[Mapping[str, Any] | str] | None = None,
    reparse_runner: Callable[..., Mapping[str, Any]] | None = None,
    parse_runner: Callable[..., Mapping[str, Any]] | None = None,
    publish_enabled: bool = False,
    profile: str = "fulltext",
    publish_runner: Callable[..., Any] | None = None,
    index_runner: Callable[..., Any] | None = None,
    max_fetch: int | None = None,
) -> SyncRunReport:
    if max_fetch is not None and int(max_fetch) < 0:
        raise ValueError("max_fetch must be >= 0")
    if publish_enabled and profile not in {"fulltext", "hybrid"}:
        raise ValueError("profile must be fulltext or hybrid")
    sync_id = "sync_" + uuid.uuid4().hex[:24]
    started = _now_utc(now)
    store.acquire_sync_writer(writer_id, now=started, lease_seconds=lease_seconds)
    store.record_sync_run(
        sync_id=sync_id,
        writer_id=writer_id,
        status="running",
        started_at=started,
        plan=plan.to_dict(),
        now=started,
    )
    task_reports: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    failed_seed_ids: set[str] = set()
    blocked = False
    changed_total = 0
    parsed_total = 0
    fetched_total = 0
    parse_summary: dict[str, Any] | None = None
    reparse_summary: dict[str, Any] | None = None
    publish_summary: dict[str, Any] | None = None
    resolved_snapshot_id: str | None = None
    inventory_run_ids: list[str] = []
    sitemap_targets: list[tuple[str, dict[str, Any]]] = []
    stop_heartbeat = threading.Event()
    lease_errors: list[BaseException] = []
    heartbeat_thread: threading.Thread | None = None
    if now is None:
        interval = max(1.0, min(float(lease_seconds) / 3.0, 60.0))

        def _heartbeat() -> None:
            while not stop_heartbeat.wait(interval):
                try:
                    store.renew_sync_writer(
                        writer_id,
                        lease_seconds=lease_seconds,
                    )
                except BaseException as exc:
                    lease_errors.append(exc)
                    logger.warning(
                        "national_sync_lease_lost",
                        extra={"error_type": type(exc).__name__},
                    )
                    return

        heartbeat_thread = threading.Thread(
            target=_heartbeat,
            name="national-sync-lease",
            daemon=True,
        )
        heartbeat_thread.start()
    try:
        if central_seeds is None and getattr(portal, "live", False):
            central_seeds = load_central_seeds(portal.config.name)
        if fetch_runner is not None and central_seeds and not blocked:
            seed_records: list[SourceRecord] = []
            seed_ids: list[str] = []
            for raw_seed in central_seeds:
                if isinstance(raw_seed, Mapping):
                    seed = {str(key): str(value) for key, value in raw_seed.items() if value}
                else:
                    seed = {"source_id": str(raw_seed)}
                source_id = seed.get("source_id", "").strip()
                if not source_id:
                    continue
                seed_ids.append(source_id)
                seed_records.append(
                    SourceRecord(
                        source=portal.config.name,
                        source_id=source_id,
                        document_number=seed.get("document_number") or None,
                        issue_date=parse_issue_date(seed.get("issue_date")),
                        title=seed.get("title") or "",
                        doc_type=seed.get("doc_type") or None,
                    )
                )
            if seed_records:
                ingest_supplemental_records(
                    store,
                    seed_records,
                    discovery_kind="central_seed",
                    now=now,
                )
            if seed_ids:
                seed_ids = _ordered_source_ids(store, portal.config.name, seed_ids)
                remaining = None if max_fetch is None else max(0, max_fetch - fetched_total)
                if remaining != 0:
                    batch = fetch_runner(
                        store,
                        portal,
                        seed_ids,
                        now=now,
                        only_pending=True,
                        limit=remaining,
                    )
                    fetched_total += batch.checked
                    changed_total += batch.changed
                    parsed_total += batch.parsed
                    if batch.errors:
                        # Seed failures are non-fatal: keep later discovery/ingestion running.
                        warnings.append(
                            {
                                "kind": "central_seed",
                                "errors": list(batch.errors),
                            }
                        )
                    seed_task_report: dict[str, Any] = {
                        "task_id": "central_seed",
                        "kind": "central_seed",
                        "status": (
                            "completed"
                            if not batch.errors
                            else "completed_with_errors"
                        ),
                        "fetch": _fetch_summary(batch),
                    }
                    if batch.errors:
                        seed_task_report["errors"] = list(batch.errors)
                    task_reports.append(seed_task_report)
                    for error in batch.errors:
                        if isinstance(error, Mapping) and error.get("source_id"):
                            failed_seed_ids.add(str(error["source_id"]))
                    seed_ids = [
                        source_id
                        for source_id in seed_ids
                        if source_id not in failed_seed_ids
                    ]
                _merge_pending_fetch_queue(
                    store,
                    portal.config.name,
                    seed_ids,
                    now=now,
                )
        ordered_tasks = sorted(
            enumerate(plan.tasks),
            key=lambda pair: (0 if pair[1].kind == "recent" else 1, pair[0]),
        )
        deferred_rechecks: list[SyncTask] = []
        for _, task in ordered_tasks:
            if lease_errors:
                raise SyncWriterBusyError("sync writer lease was lost") from lease_errors[0]
            store.renew_sync_writer(
                writer_id,
                now=_now_utc(now),
                lease_seconds=lease_seconds,
            )
            if task.kind in {"history", "recent"}:
                coverage = inventory_runner(
                    task.start,
                    task.end,
                    resume=False,
                    portal=portal,
                    store=store,
                    now=now,
                )
                summary = _coverage_summary(coverage)
                task_report: dict[str, Any] = {
                    "task_id": task.task_id,
                    "kind": task.kind,
                    "status": summary["status"],
                    "run_id": summary["run_id"],
                    "unique_source_ids": summary["unique_source_ids"],
                    "sitemap_ids": 0,
                }
                if summary["status"] == "completed" and task.kind == "recent":
                    if summary.get("run_id"):
                        sitemap_targets.append((str(summary["run_id"]), task_report))
                if (
                    fetch_runner is not None
                    and summary["status"] == "completed"
                    and summary.get("run_id")
                ):
                    discovered_ids = store.run_source_ids(str(summary["run_id"]))
                    if discovered_ids:
                        # Queue all discoveries by central-first priority; the
                        # shared pending queue is fetched after every inventory
                        # task so central documents in history cannot be starved
                        # by local documents in the recent window.
                        _merge_pending_fetch_queue(
                            store,
                            portal.config.name,
                            discovered_ids,
                            now=now,
                        )
                task_reports.append(task_report)
                if summary["status"] == "completed":
                    run_id_value = summary.get("run_id")
                    if run_id_value and store.get_run(str(run_id_value)) is not None:
                        inventory_run_ids.append(str(run_id_value))
                    if task.kind == "history":
                        store.set_sync_state(
                            "history_cursor",
                            (task.end + timedelta(days=1)).isoformat(),
                            now=now,
                        )
                    else:
                        store.set_sync_state(
                            "recent_window",
                            [task.start.isoformat(), task.end.isoformat()],
                            now=now,
                        )
                elif summary["status"] == "blocked":
                    blocked = True
                    errors.append(
                        {
                            "task_id": task.task_id,
                            "status": "blocked",
                        }
                    )
                    break
                elif summary["status"] != "completed":
                    errors.append(
                        {
                            "task_id": task.task_id,
                            "status": summary["status"],
                        }
                    )
            elif task.kind == "recheck":
                deferred_rechecks.append(task)
            else:
                raise ValueError(f"unsupported sync task kind: {task.kind}")
        if lease_errors:
            raise SyncWriterBusyError("sync writer lease was lost") from lease_errors[0]
        if fetch_runner is not None and not blocked:
            queued_ids = [
                source_id
                for source_id in _read_pending_fetch_queue(store)
                if source_id not in failed_seed_ids
            ]
            pending_ids = [
                source_id
                for source_id in _pending_ids_from(store, portal.config.name, queued_ids)
                if source_id not in failed_seed_ids
            ]
            store.set_sync_state("pending_fetch", pending_ids, now=now)
            if pending_ids:
                remaining = None if max_fetch is None else max(0, max_fetch - fetched_total)
                if remaining != 0:
                    batch = fetch_runner(
                        store,
                        portal,
                        pending_ids,
                        now=now,
                        only_pending=True,
                        limit=remaining,
                    )
                    fetched_total += batch.checked
                    changed_total += batch.changed
                    parsed_total += batch.parsed
                    errors.extend(batch.errors)
                    remaining_queue = _pending_ids_from(
                        store,
                        portal.config.name,
                        pending_ids,
                    )
                    store.set_sync_state("pending_fetch", remaining_queue, now=now)
                    task_reports.append(
                        {
                            "task_id": "pending_fetch",
                            "kind": "pending_fetch",
                            "status": "completed" if not batch.errors else "failed",
                            "fetch": _fetch_summary(batch),
                        }
                    )
        if not blocked:
            for task in deferred_rechecks:
                if lease_errors:
                    raise SyncWriterBusyError("sync writer lease was lost") from lease_errors[0]
                store.renew_sync_writer(
                    writer_id,
                    now=_now_utc(now),
                    lease_seconds=lease_seconds,
                )
                runner = recheck_runner or recheck_documents
                batch = runner(store, portal, task.source_ids, now=now)
                task_reports.append(
                    {
                        "task_id": task.task_id,
                        "kind": task.kind,
                        "status": "completed",
                        "checked": batch.checked,
                        "changed": batch.changed,
                        "parsed": batch.parsed,
                        "errors": len(batch.errors),
                    }
                )
                changed_total += batch.changed
                parsed_total += batch.parsed
                errors.extend(batch.errors)
                rotation = int(store.get_sync_state("rotation_index") or 0)
                store.set_sync_state("rotation_index", rotation + 1, now=now)
        if not blocked and sitemap_targets:
            for run_id_value, task_report in sitemap_targets:
                if sitemap_scanner is None and not callable(
                    getattr(portal, "sitemap_ids", None)
                ):
                    continue
                if lease_errors:
                    raise SyncWriterBusyError("sync writer lease was lost") from lease_errors[0]
                store.renew_sync_writer(
                    writer_id,
                    now=_now_utc(now),
                    lease_seconds=lease_seconds,
                )
                sitemap_count = 0
                try:
                    if sitemap_scanner is not None:
                        sitemap_count = int(
                            sitemap_scanner(
                                store,
                                portal,
                                run_id=run_id_value,
                                now=now,
                            )
                        )
                    else:
                        sitemap_count = scan_sitemap_supplements(
                            store,
                            portal,
                            run_id=run_id_value,
                            now=now,
                        )
                except SourceBlockedError as exc:
                    blocked = True
                    sitemap_report = getattr(portal, "last_sitemap_report", None)
                    task_report["sitemap_ids"] = 0
                    task_report["sitemap_status"] = "blocked"
                    task_report["sitemap_report"] = (
                        dict(sitemap_report)
                        if isinstance(sitemap_report, Mapping)
                        else None
                    )
                    errors.append(
                        {
                            "task_id": "sitemap",
                            "run_id": run_id_value,
                            "status": "blocked",
                            "reason": exc.reason,
                        }
                    )
                    task_reports.append(
                        {
                            "task_id": "sitemap",
                            "kind": "sitemap",
                            "run_id": run_id_value,
                            "status": "blocked",
                            "reason": exc.reason,
                        }
                    )
                    break
                task_report["sitemap_ids"] = sitemap_count
                sitemap_report = getattr(portal, "last_sitemap_report", None)
                if isinstance(sitemap_report, Mapping):
                    report_copy = dict(sitemap_report)
                    task_report["sitemap_report"] = report_copy
                    if report_copy.get("partial"):
                        warnings.append(
                            {
                                "kind": "sitemap_partial",
                                "run_id": run_id_value,
                                "stop_reason": report_copy.get("stop_reason"),
                                "skipped_counts": report_copy.get("skipped_counts", {}),
                            }
                        )
                    if report_copy.get("truncated"):
                        warnings.append(
                            {
                                "kind": "sitemap_truncated",
                                "run_id": run_id_value,
                                "stop_reason": report_copy.get("stop_reason"),
                            }
                        )
        latest_coverage_path: str | None = None
        for run_id_value in inventory_run_ids:
            coverage_path = write_coverage(run_id_value, store=store)
            latest_coverage_path = str(coverage_path.relative_to(store.data_dir))
        if reparse_runner is not None and not blocked:
            reparse_result = dict(
                reparse_runner(store, source=portal.config.name, now=now)
            )
            reparse_summary = {
                "checked": int(reparse_result.get("checked", 0) or 0),
                "reparsed": int(reparse_result.get("reparsed", 0) or 0),
                "skipped": int(reparse_result.get("skipped", 0) or 0),
                "errors": list(reparse_result.get("errors", [])),
            }
            reparsed_count = int(reparse_summary["reparsed"])
            parsed_total += reparsed_count
            changed_total += reparsed_count
            errors.extend(reparse_summary["errors"])
            if reparse_summary["checked"] or reparse_summary["errors"]:
                task_reports.append(
                    {
                        "task_id": "reparse",
                        "kind": "reparse",
                        "status": "completed"
                        if not reparse_summary["errors"]
                        else "failed",
                        "checked": reparse_summary["checked"],
                        "reparsed": reparse_summary["reparsed"],
                        "errors": len(reparse_summary["errors"]),
                    }
                )
        if parse_runner is not None and not blocked:
            parse_result = dict(
                parse_runner(store, source=portal.config.name, now=now)
            )
            parse_summary = {
                "checked": int(parse_result.get("checked", 0) or 0),
                "parsed": int(parse_result.get("parsed", 0) or 0),
                "skipped": int(parse_result.get("skipped", 0) or 0),
                "errors": list(parse_result.get("errors", [])),
            }
            parsed_now = int(parse_summary["parsed"])
            parsed_total += parsed_now
            changed_total += parsed_now
            errors.extend(parse_summary["errors"])
            task_reports.append(
                {
                    "task_id": "parse",
                    "kind": "parse",
                    "status": "completed"
                    if not parse_summary["errors"]
                    else "failed",
                    "checked": parse_summary["checked"],
                    "parsed": parse_summary["parsed"],
                    "errors": len(parse_summary["errors"]),
                }
            )
        if publish_enabled:
            if blocked:
                publish_summary = {
                    "status": "skipped",
                    "reason": "source_blocked",
                }
            elif errors:
                publish_summary = {
                    "status": "skipped",
                    "reason": "task_errors",
                }
            else:
                current_ids = current_parsed_revision_ids(store)
                if not current_ids:
                    publish_summary = {
                        "status": "failed",
                        "reason": "no_parsed_revisions",
                    }
                    errors.append(
                        {"task_id": "publish", "error": "no_parsed_revisions"}
                    )
                else:
                    current_metadata_hash = (
                        store.current_snapshot_metadata_hash(current_ids)
                    )
                    ready_snapshots = store.list_snapshots("ready")
                    latest_ready = (
                        ready_snapshots[-1] if ready_snapshots else None
                    )
                    if (
                        latest_ready is not None
                        and _snapshot_reusable(
                            store,
                            latest_ready,
                            current_revision_ids=current_ids,
                            current_metadata_hash=current_metadata_hash,
                            coverage_path=latest_coverage_path,
                            profile=profile,
                            require_ready_profile=True,
                        )
                    ):
                        resolved_snapshot_id = str(latest_ready["snapshot_id"])
                        publish_summary = {
                            "snapshot_id": resolved_snapshot_id,
                            "status": "skipped",
                            "reason": "snapshot_up_to_date",
                            "profile": profile,
                        }
                        activation = _activate_if_published(
                            store,
                            resolved_snapshot_id,
                            now=now,
                        )
                        if activation is not None:
                            publish_summary["activation"] = activation
                    else:
                        reusable: list[dict[str, Any]] = []
                        for candidate in store.list_snapshots():
                            if candidate.get("status") not in {
                                "pending",
                                "publishing",
                            }:
                                continue
                            if _snapshot_reusable(
                                store,
                                candidate,
                                current_revision_ids=current_ids,
                                current_metadata_hash=current_metadata_hash,
                                coverage_path=latest_coverage_path,
                                profile=profile,
                                require_ready_profile=False,
                            ):
                                reusable.append(candidate)
                        if reusable:
                            resolved_snapshot_id = str(
                                reusable[-1]["snapshot_id"]
                            )
                        else:
                            resolved_snapshot_id, _ = create_snapshot_from_store(
                                store,
                                coverage_path=latest_coverage_path,
                                now=now,
                            )
                        vector_summary: dict[str, Any] | None = None
                        if profile == "hybrid":
                            if index_runner is None:
                                raise ValueError(
                                    "hybrid profile requires an index_runner"
                                )
                            vector_report = index_runner(
                                store,
                                resolved_snapshot_id,
                                mode="hybrid",
                            )
                            vector_summary = (
                                dict(vector_report)
                                if isinstance(vector_report, Mapping)
                                else _publish_summary(vector_report)
                            )
                        runner = publish_runner
                        if runner is None:
                            from legal_scraper.national.release import (
                                publish as release_publish,
                            )
                            runner = release_publish
                        publish_report = runner(
                            resolved_snapshot_id,
                            store=store,
                            profile=profile,
                            now=now,
                        )
                        publish_summary = _publish_summary(publish_report)
                        if publish_summary.get("status") != "ready":
                            raise RuntimeError(
                                f"publish did not reach ready status: {publish_summary}"
                            )
                        if vector_summary is not None:
                            publish_summary["vector_index"] = vector_summary
                        store.update_snapshot_status(
                            resolved_snapshot_id,
                            "ready",
                            now=now,
                        )
                        if profile == "fulltext":
                            store.pin_snapshot_vector_config(
                                resolved_snapshot_id,
                                profile="fulltext",
                                index_name=None,
                                model_name=None,
                                model_version=None,
                                preprocessing=None,
                                dimensions=None,
                                chunking_version=None,
                            )
                        store.mark_published_for_snapshot(
                            resolved_snapshot_id,
                            now=now,
                        )
                        activation = _activate_if_published(
                            store,
                            resolved_snapshot_id,
                            now=now,
                        )
                        if activation is not None:
                            publish_summary["activation"] = activation
        if blocked:
            status = "blocked"
            run_error: str | None = "source_blocked"
        elif errors:
            status = "failed"
            run_error = f"{len(errors)} sync task error(s)"
        else:
            status = "completed"
            run_error = None
        summary = {
            "tasks": task_reports,
            "requests_used": int(getattr(portal, "requests_made", 0) or 0),
            "error_count": len(errors),
            "warning_count": len(warnings),
            "changed": changed_total,
            "parsed": parsed_total,
            "fetch_checked": fetched_total,
            "snapshot_id": resolved_snapshot_id,
            "publish": publish_summary,
            "parse": parse_summary,
            "reparse": reparse_summary,
        }
        finished_at = _now_utc(now)
        store.finish_sync_run(
            sync_id,
            status=status,
            summary=summary,
            error=run_error,
            finished_at=finished_at,
            now=finished_at,
        )
        return SyncRunReport(
            sync_id=sync_id,
            status=status,
            tasks=tuple(task_reports),
            requests_used=int(getattr(portal, "requests_made", 0) or 0),
            last_successful_sync=store.latest_successful_sync(),
            errors=tuple(errors),
            changed=changed_total,
            parsed=parsed_total,
            snapshot_id=resolved_snapshot_id,
            publish=publish_summary,
            parse=parse_summary,
            reparse=reparse_summary,
            warnings=tuple(warnings),
        )
    except Exception as exc:
        logger.warning(
            "national_sync_run_failed",
            extra={"error_type": type(exc).__name__},
        )
        finished_at = _now_utc(now)
        store.finish_sync_run(
            sync_id,
            status="failed",
            summary={"tasks": task_reports, "error_count": len(errors) + 1},
            error=f"{type(exc).__name__}: {exc}",
            finished_at=finished_at,
            now=finished_at,
        )
        raise
    finally:
        stop_heartbeat.set()
        if heartbeat_thread is not None:
            heartbeat_thread.join(timeout=2.0)
        try:
            store.release_sync_writer(writer_id, now=_now_utc(now))
        except SyncWriterBusyError:
            logger.warning("national_sync_release_lease_lost")

def _default_sync_index_runner(
    store: NationalStore,
    snapshot_id: str,
    *,
    mode: str,
) -> Any:
    from legal_scraper.national.vectors import build_vector_index

    return build_vector_index(store, snapshot_id, mode=mode)


def run_sync_pipeline(
    store: NationalStore,
    plan: SyncPlan,
    *,
    portal: Portal,
    profile: str = "fulltext",
    publish_enabled: bool = True,
    max_fetch: int | None = None,
    publish_runner: Callable[..., Any] | None = None,
    index_runner: Callable[..., Any] | None = None,
    reparse_runner: Callable[..., Mapping[str, Any]] | None = reparse_stored_documents,
    parse_runner: Callable[..., Mapping[str, Any]] | None = parse_pending_documents,
    inventory_runner: Callable[..., Any] = inventory,
    recheck_runner: Callable[..., SyncBatchReport] | None = None,
    sitemap_scanner: Callable[..., int] | None = None,
    central_seeds: Sequence[Mapping[str, Any] | str] | None = None,
    writer_id: str = "sync",
    now: datetime | None = None,
    lease_seconds: int = 3600,
) -> SyncRunReport:
    """One automatic round: discover -> fetch/parse -> snapshot -> publish."""
    return run_sync_plan(
        store,
        plan,
        portal=portal,
        writer_id=writer_id,
        now=now,
        lease_seconds=lease_seconds,
        inventory_runner=inventory_runner,
        recheck_runner=recheck_runner,
        sitemap_scanner=sitemap_scanner,
        fetch_runner=fetch_documents,
        central_seeds=central_seeds,
        reparse_runner=reparse_runner,
        parse_runner=parse_runner,
        publish_enabled=publish_enabled,
        profile=profile,
        publish_runner=publish_runner,
        index_runner=index_runner or _default_sync_index_runner,
        max_fetch=max_fetch,
    )


def run_sync_daemon(
    store: NationalStore,
    *,
    portal: Portal,
    interval_seconds: float,
    history_start: date,
    history_end: date,
    recent_days: int = DEFAULT_RECENT_DAYS,
    overlap_days: int = DEFAULT_OVERLAP_DAYS,
    recheck_window_days: int = DEFAULT_RECHECK_WINDOW_DAYS,
    max_runs: int | None = None,
    profile: str = "fulltext",
    publish_enabled: bool = True,
    max_fetch: int | None = None,
    writer_id: str = "sync",
    stop_event: threading.Event | None = None,
    on_report: Callable[[SyncRunReport], None] | None = None,
    portal_factory: Callable[[], Portal] | None = None,
    central_seeds: Sequence[Mapping[str, Any] | str] | None = None,
    now_fn: Callable[[], datetime] | None = None,
    publish_runner: Callable[..., Any] | None = None,
    index_runner: Callable[..., Any] | None = None,
    inventory_runner: Callable[..., Any] = inventory,
    recheck_runner: Callable[..., SyncBatchReport] | None = None,
    sitemap_scanner: Callable[..., int] | None = None,
) -> list[SyncRunReport]:
    """Repeat full sync rounds on an interval until stopped or blocked."""
    if interval_seconds < 0:
        raise ValueError("interval_seconds must be >= 0")
    if max_runs is not None and max_runs < 1:
        raise ValueError("max_runs must be >= 1 when provided")
    reports: list[SyncRunReport] = []
    while max_runs is None or len(reports) < max_runs:
        if stop_event is not None and stop_event.is_set():
            break
        current = now_fn() if now_fn is not None else datetime.now(timezone.utc)
        active_portal = portal_factory() if portal_factory is not None else portal
        plan = plan_sync_round(
            store,
            now=current,
            history_start=history_start,
            history_end=history_end,
            recent_days=recent_days,
            overlap_days=overlap_days,
            recheck_window_days=recheck_window_days,
            source=active_portal.config.name,
        )
        report = run_sync_pipeline(
            store,
            plan,
            portal=active_portal,
            profile=profile,
            publish_enabled=publish_enabled,
            max_fetch=max_fetch,
            central_seeds=central_seeds,
            writer_id=writer_id,
            now=current if now_fn is not None else None,
            publish_runner=publish_runner,
            index_runner=index_runner,
            inventory_runner=inventory_runner,
            recheck_runner=recheck_runner,
            sitemap_scanner=sitemap_scanner,
        )
        reports.append(report)
        if on_report is not None:
            on_report(report)
        if report.status == "blocked":
            break
        if max_runs is not None and len(reports) >= max_runs:
            break
        if stop_event is not None:
            if stop_event.wait(interval_seconds):
                break
        elif interval_seconds > 0:
            time.sleep(interval_seconds)
    return reports
