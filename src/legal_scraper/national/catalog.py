"""Resumable national inventory: date splitting, pagination checks, and supplements."""

from __future__ import annotations

from collections import deque
from datetime import date, datetime, timedelta
from typing import Any, Iterable, Mapping

from legal_scraper.national.coverage import Coverage, build_coverage
from legal_scraper.national.source import (
    OfflineModeError,
    Portal,
    SearchPage,
    SourceBlockedError,
    SourceRecord,
)
from legal_scraper.national.store import NationalStore


def year_partitions(start: date, end: date) -> list[tuple[date, date]]:
    if start > end:
        raise ValueError("start date must be <= end date")
    parts: list[tuple[date, date]] = []
    for year in range(start.year, end.year + 1):
        part_start = max(start, date(year, 1, 1))
        part_end = min(end, date(year, 12, 31))
        if part_start <= part_end:
            parts.append((part_start, part_end))
    return parts


def partition_id_for(start: date, end: date) -> str:
    return f"{start.isoformat()}:{end.isoformat()}"


def partition_midpoint(start: date, end: date) -> date:
    if start >= end:
        raise ValueError("cannot split a single-day partition")
    return start + timedelta(days=(end - start).days // 2)


def _expected_page_count(total: int, size: int) -> int:
    if total <= 0:
        return 1
    return (total + size - 1) // size


def _expected_rows_on_page(total: int, size: int, page_index: int, pages_expected: int) -> int:
    if total <= 0:
        return 0
    if page_index < pages_expected - 1:
        return size
    return total - (pages_expected - 1) * size


def _page_validation_reason(
    page: SearchPage,
    *,
    page_index: int,
    initial_total: int,
    pages_expected: int,
    seen_fingerprints: set[str],
    prev_ids: list[str] | None,
    range_start: date,
    range_end: date,
) -> str | None:
    if page.reported_total != initial_total:
        return "reported_total_changed"
    expected_rows = _expected_rows_on_page(initial_total, page.size, page_index, pages_expected)
    if len(page.records) != expected_rows:
        if len(page.records) == 0 and expected_rows > 0:
            return "early_empty_page"
        if len(page.records) < expected_rows:
            return "short_page"
        return "page_size_mismatch"
    if page.fingerprint in seen_fingerprints:
        return "repeated_page"
    current_ids = [record.source_id for record in page.records]
    if prev_ids and current_ids and set(current_ids) == set(prev_ids):
        return "repeated_page"
    for record in page.records:
        if record.issue_date is None:
            continue
        if record.issue_date < range_start or record.issue_date > range_end:
            return "out_of_range_date"
    return None


def _fetch_validated_page(
    portal: Portal,
    *,
    start: date,
    end: date,
    page_index: int,
    size: int,
    initial_total: int,
    pages_expected: int,
    seen_fingerprints: set[str],
    prev_ids: list[str] | None,
    max_rechecks: int,
) -> tuple[SearchPage | None, str | None]:
    last_reason: str | None = None
    for _ in range(1 + max_rechecks):
        page = portal.search(start, end, page_index, size)
        reason = _page_validation_reason(
            page,
            page_index=page_index,
            initial_total=initial_total,
            pages_expected=pages_expected,
            seen_fingerprints=seen_fingerprints,
            prev_ids=prev_ids,
            range_start=start,
            range_end=end,
        )
        if reason is None:
            return page, None
        last_reason = reason
    return None, last_reason


def _page_source_ids(
    store: NationalStore,
    run_id: str,
    partition_id: str,
    page_index: int,
) -> list[str]:
    return store.page_source_ids(run_id, partition_id, page_index)


def _handle_threshold(
    store: NationalStore,
    run_id: str,
    partition_id: str,
    *,
    start: date,
    end: date,
    size: int,
    page: SearchPage,
    now: datetime | None,
) -> str:
    if start == end:
        store.mark_partition_unresolved(
            run_id,
            partition_id,
            reported_total=page.reported_total,
            probe_fingerprint=page.fingerprint,
            reason="single_day_at_threshold",
            now=now,
        )
        return "unresolved"
    middle = partition_midpoint(start, end)
    left = (start, middle)
    right = (middle + timedelta(days=1), end)
    store.mark_partition_split(
        run_id,
        partition_id,
        reported_total=page.reported_total,
        probe_fingerprint=page.fingerprint,
        page_size=size,
        now=now,
    )
    for child_start, child_end in (left, right):
        store.ensure_partition(
            run_id,
            partition_id_for(child_start, child_end),
            child_start,
            child_end,
            page_size=size,
            parent_partition_id=partition_id,
            now=now,
        )
    return "split"


def _process_partition(
    *,
    run_id: str,
    partition: Mapping[str, Any],
    portal: Portal,
    store: NationalStore,
    now: datetime | None,
) -> str:
    partition_id = str(partition["partition_id"])
    start = date.fromisoformat(str(partition["start_date"]))
    end = date.fromisoformat(str(partition["end_date"]))
    size = int(partition["page_size"])
    config = portal.config
    threshold = config.truncation_threshold
    stored_pages = store.get_pages(run_id, partition_id)

    if stored_pages:
        for stored in stored_pages:
            page_index = int(stored["page_index"])
            live_page = portal.search(start, end, page_index, size)
            if (
                live_page.fingerprint != stored["fingerprint"]
                or live_page.reported_total != int(stored["reported_total"])
            ):
                store.mark_partition_incomplete(
                    run_id,
                    partition_id,
                    "resume_mismatch",
                    now=now,
                )
                return "incomplete"
        initial_total = int(stored_pages[0]["reported_total"])
        if initial_total >= threshold:
            store.mark_partition_incomplete(
                run_id,
                partition_id,
                "resume_threshold_mismatch",
                now=now,
            )
            return "incomplete"
        pages_expected = _expected_page_count(initial_total, size)
        stored_indices = [int(page["page_index"]) for page in stored_pages]
        if stored_indices != list(range(len(stored_pages))) or len(stored_pages) > pages_expected:
            store.mark_partition_incomplete(
                run_id,
                partition_id,
                "resume_mismatch",
                now=now,
            )
            return "incomplete"
        if len(stored_pages) == pages_expected:
            store.complete_partition(run_id, partition_id, now=now)
            return "complete"
        seen_fingerprints = {str(page["fingerprint"]) for page in stored_pages}
        prev_ids = _page_source_ids(
            store,
            run_id,
            partition_id,
            int(stored_pages[-1]["page_index"]),
        )
        start_page = len(stored_pages)
    else:
        first_page: SearchPage | None = None
        first_reason: str | None = None
        initial_total = 0
        pages_expected = 1
        for _ in range(1 + config.max_page_rechecks):
            candidate = portal.search(start, end, 0, size)
            if candidate.reported_total >= threshold:
                return _handle_threshold(
                    store,
                    run_id,
                    partition_id,
                    start=start,
                    end=end,
                    size=size,
                    page=candidate,
                    now=now,
                )
            candidate_total = candidate.reported_total
            candidate_expected = _expected_page_count(candidate_total, size)
            reason = _page_validation_reason(
                candidate,
                page_index=0,
                initial_total=candidate_total,
                pages_expected=candidate_expected,
                seen_fingerprints=set(),
                prev_ids=None,
                range_start=start,
                range_end=end,
            )
            if reason is None:
                first_page = candidate
                initial_total = candidate_total
                pages_expected = candidate_expected
                break
            first_reason = reason
        if first_page is None:
            store.mark_partition_incomplete(
                run_id,
                partition_id,
                first_reason or "page_validation_failed",
                now=now,
            )
            return "incomplete"
        store.save_page(
            run_id,
            partition_id,
            first_page,
            expected_total=initial_total,
            pages_expected=pages_expected,
            range_start=start,
            range_end=end,
            now=now,
        )
        if pages_expected == 1:
            store.complete_partition(run_id, partition_id, now=now)
            return "complete"
        seen_fingerprints = {first_page.fingerprint}
        prev_ids = [record.source_id for record in first_page.records]
        start_page = 1

    for page_index in range(start_page, pages_expected):
        page, reason = _fetch_validated_page(
            portal,
            start=start,
            end=end,
            page_index=page_index,
            size=size,
            initial_total=initial_total,
            pages_expected=pages_expected,
            seen_fingerprints=seen_fingerprints,
            prev_ids=prev_ids,
            max_rechecks=config.max_page_rechecks,
        )
        if page is None:
            store.mark_partition_incomplete(
                run_id,
                partition_id,
                reason or "page_validation_failed",
                now=now,
            )
            return "incomplete"
        store.save_page(
            run_id,
            partition_id,
            page,
            expected_total=initial_total,
            pages_expected=pages_expected,
            range_start=start,
            range_end=end,
            now=now,
        )
        seen_fingerprints.add(page.fingerprint)
        prev_ids = [record.source_id for record in page.records]

    store.complete_partition(run_id, partition_id, now=now)
    return "complete"


def _verify_split_probe(
    *,
    partition: Mapping[str, Any],
    portal: Portal,
    store: NationalStore,
    run_id: str,
    now: datetime | None,
) -> list[dict[str, Any]] | None:
    partition_id = str(partition["partition_id"])
    children = store.child_partitions(run_id, partition_id)
    if not children:
        store.mark_partition_incomplete(run_id, partition_id, "split_children_missing", now=now)
        return None
    incomplete_children = [child for child in children if child["status"] != "complete"]
    if not incomplete_children:
        return []
    start = date.fromisoformat(str(partition["start_date"]))
    end = date.fromisoformat(str(partition["end_date"]))
    size = int(partition["page_size"])
    probe = portal.search(start, end, 0, size)
    if (
        probe.fingerprint != partition.get("probe_fingerprint")
        or probe.reported_total != int(partition.get("reported_total") or -1)
    ):
        store.mark_partition_incomplete(run_id, partition_id, "resume_mismatch", now=now)
        return None
    return children


def _final_run_status(partitions: list[dict[str, Any]]) -> tuple[str, str | None]:
    statuses = [str(part["status"]) for part in partitions]
    reasons = [str(part["reason"]) for part in partitions if part.get("reason")]
    reason = "; ".join(dict.fromkeys(reasons)) if reasons else None
    if "blocked" in statuses:
        return "blocked", reason
    if any(status in {"incomplete", "pending", "in_progress"} for status in statuses):
        return "incomplete", reason
    if "unresolved_partition" in statuses:
        return "unresolved_partition", reason
    if all(status in {"complete", "split"} for status in statuses):
        return "completed", None
    return "incomplete", reason


def ingest_supplemental_ids(
    store: NationalStore,
    *,
    source: str,
    ids: Iterable[str],
    discovery_kind: str,
    run_id: str | None = None,
    partition_id: str | None = None,
    range_start: date | None = None,
    range_end: date | None = None,
    detail: Mapping[str, Any] | None = None,
    now: datetime | None = None,
) -> int:
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw_id in ids:
        text = str(raw_id).strip()
        if text and text not in seen:
            seen.add(text)
            cleaned.append(text)
    records = [
        SourceRecord(
            source=source,
            source_id=source_id,
            document_number=None,
            issue_date=None,
            title="",
            raw={},
        )
        for source_id in cleaned
    ]
    return ingest_supplemental_records(
        store,
        records,
        discovery_kind=discovery_kind,
        run_id=run_id,
        partition_id=partition_id,
        range_start=range_start,
        range_end=range_end,
        detail=detail,
        now=now,
    )


def ingest_supplemental_records(
    store: NationalStore,
    records: Iterable[SourceRecord],
    *,
    discovery_kind: str,
    run_id: str | None = None,
    partition_id: str | None = None,
    range_start: date | None = None,
    range_end: date | None = None,
    detail: Mapping[str, Any] | None = None,
    now: datetime | None = None,
) -> int:
    return store.add_supplemental_records(
        records,
        discovery_kind=discovery_kind,
        run_id=run_id,
        partition_id=partition_id,
        range_start=range_start,
        range_end=range_end,
        detail=detail,
        now=now,
    )


def inventory(
    start: date,
    end: date,
    *,
    resume: bool,
    portal: Portal | None = None,
    store: NationalStore | None = None,
    now: datetime | None = None,
) -> Coverage:
    if start > end:
        raise ValueError("start date must be <= end date")
    if portal is None:
        raise OfflineModeError(
            "inventory requires an explicit offline transport or authorized live Portal"
        )
    store = store or NationalStore()
    config = portal.config
    filters = config.search_filters()
    run = store.find_resumable_run(config.name, start, end, filters) if resume else None
    if run is not None:
        run_id = str(run["run_id"])
        store.update_run_status(run_id, "running", finished=False, now=now)
    else:
        run_id = store.create_run(config.name, start, end, filters, now=now)

    for part_start, part_end in year_partitions(start, end):
        store.ensure_partition(
            run_id,
            partition_id_for(part_start, part_end),
            part_start,
            part_end,
            page_size=config.page_size,
            now=now,
        )

    queue: deque[str] = deque(
        part["partition_id"]
        for part in store.list_partitions(run_id)
        if part["parent_partition_id"] is None
    )
    current_partition_id: str | None = None
    try:
        while queue:
            partition_id = queue.popleft()
            current_partition_id = partition_id
            partition = store.get_partition(run_id, partition_id)
            if partition is None:
                continue
            status = partition["status"]
            if status in {"complete", "unresolved_partition"}:
                continue
            if status == "split":
                children = _verify_split_probe(
                    partition=partition,
                    portal=portal,
                    store=store,
                    run_id=run_id,
                    now=now,
                )
                if children is None:
                    continue
                for child in children:
                    if child["status"] not in {"complete", "unresolved_partition"}:
                        queue.append(str(child["partition_id"]))
                continue
            result = _process_partition(
                run_id=run_id,
                partition=partition,
                portal=portal,
                store=store,
                now=now,
            )
            if result == "split":
                for child in store.child_partitions(run_id, partition_id):
                    queue.append(str(child["partition_id"]))
        current_partition_id = None
    except SourceBlockedError as exc:
        if current_partition_id is not None:
            store.mark_partition_blocked(run_id, current_partition_id, exc.reason, now=now)
        store.update_run_status(
            run_id,
            "blocked",
            reason=exc.reason,
            finished=True,
            now=now,
        )
        return build_coverage(run_id, store)
    except Exception as exc:
        store.update_run_status(
            run_id,
            "interrupted",
            reason=f"{type(exc).__name__}: {exc}",
            finished=False,
            now=now,
        )
        raise

    partitions = store.list_partitions(run_id)
    final_status, reason = _final_run_status(partitions)
    store.update_run_status(
        run_id,
        final_status,
        reason=reason,
        finished=True,
        now=now,
    )
    return build_coverage(run_id, store)
