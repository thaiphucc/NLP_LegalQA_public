"""Change-driven national corpus synchronization and scheduling."""

from __future__ import annotations

import hashlib
import logging
import threading
import uuid
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Iterable, Mapping, Sequence

from legal_scraper.national.catalog import (
    ingest_supplemental_ids,
    inventory,
    year_partitions,
)
from legal_scraper.national.documents import SourceDocument, store_document
from legal_scraper.national.parse import parse_document, store_parsed_document
from legal_scraper.national.source import (
    NationalError,
    Portal,
    SourceBlockedError,
    SourceNotFoundError,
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

    def to_dict(self) -> dict[str, Any]:
        return {
            "sync_id": self.sync_id,
            "status": self.status,
            "tasks": list(self.tasks),
            "requests_used": self.requests_used,
            "last_successful_sync": self.last_successful_sync,
            "errors": list(self.errors),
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
        source_ids = tuple(store.source_ids_between(source, interval_start, interval_end))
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
            parsed_document = parse_document(
                document,
                document_id=document_id,
                revision_id=revision_id,
            )
            store_parsed_document(store, parsed_document, now=now)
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
            status="parsed",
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
    ids = portal.sitemap_ids()
    return ingest_supplemental_ids(
        store,
        source=portal.config.name,
        ids=ids,
        discovery_kind="sitemap",
        run_id=run_id,
        now=now,
    )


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
) -> SyncRunReport:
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
    blocked = False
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
        for task in plan.tasks:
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
                sitemap_count = 0
                if summary["status"] == "completed" and task.kind == "recent":
                    if sitemap_scanner is not None:
                        sitemap_count = int(
                            sitemap_scanner(
                                store,
                                portal,
                                run_id=summary["run_id"],
                                now=now,
                            )
                        )
                    elif callable(getattr(portal, "sitemap_ids", None)):
                        sitemap_count = scan_sitemap_supplements(
                            store,
                            portal,
                            run_id=summary["run_id"],
                            now=now,
                        )
                task_reports.append(
                    {
                        "task_id": task.task_id,
                        "kind": task.kind,
                        "status": summary["status"],
                        "run_id": summary["run_id"],
                        "unique_source_ids": summary["unique_source_ids"],
                        "sitemap_ids": sitemap_count,
                    }
                )
                if summary["status"] == "completed":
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
                errors.extend(batch.errors)
                rotation = int(store.get_sync_state("rotation_index") or 0)
                store.set_sync_state("rotation_index", rotation + 1, now=now)
            else:
                raise ValueError(f"unsupported sync task kind: {task.kind}")
        if lease_errors:
            raise SyncWriterBusyError("sync writer lease was lost") from lease_errors[0]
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
