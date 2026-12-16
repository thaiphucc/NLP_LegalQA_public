"""Acceptance tests for change-driven sync, planning, and coverage extension."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Sequence

import pytest

import legal_scraper.national.sync as sync_module
from legal_scraper.national.applicability import approve_rule, register_rule
from legal_scraper.national.catalog import ingest_supplemental_records
from legal_scraper.national.coverage import build_coverage
from legal_scraper.national.documents import SourceDocument
from legal_scraper.national.source import (
    SourceBlockedError,
    SourceNotFoundError,
    SourceRecord,
)
from legal_scraper.national.store import NationalStore, SyncWriterBusyError
from legal_scraper.national.sync import (
    SyncBatchReport,
    SyncPlan,
    SyncTask,
    plan_sync_round,
    recent_update_window,
    recheck_documents,
    run_sync_plan,
    scan_sitemap_supplements,
    sync_documents,
)
from legal_scraper.national.vectors import EmbeddingSpec, build_vector_index


SPEC = EmbeddingSpec(
    model_name="local/test-embedding",
    model_version="sync-model-v1",
    preprocessing="test-preprocess-v1",
    dimensions=4,
    index_name="national_passage_embedding",
    max_chunk_chars=120,
    chunking_version="test-chunk-v1",
)


class FakeProvider:
    def __init__(self, spec: EmbeddingSpec = SPEC) -> None:
        self.spec = spec
        self.calls: list[list[str]] = []

    def _vector(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return [digest[index] / 255.0 for index in range(self.spec.dimensions)]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


def _document(
    content: str,
    *,
    source_id: str,
    issue_date: date = date(2020, 1, 1),
    fields: tuple[str, ...] = ("Giao thông",),
    regions: tuple[str, ...] = (),
    organs: tuple[str, ...] = ("Quốc hội",),
    title: str = "Luật thử nghiệm",
) -> SourceDocument:
    return SourceDocument(
        source="phapluat.gov.vn",
        source_id=source_id,
        document_number=f"TEST/{source_id}",
        title=title,
        issue_date=issue_date,
        effect_date=issue_date + timedelta(days=30),
        doc_group="Văn bản pháp quy",
        doc_type="Luật" if not regions else "Quyết định",
        effect_status="Còn hiệu lực",
        organs=organs,
        fields=fields,
        regions=regions,
        content_html=content,
        raw_metadata={"docGUId": source_id},
        source_url=f"https://phapluat.gov.vn/api/legal-documents/detail?docGUId={source_id}&tabName=noidung",
        readable_url=f"https://phapluat.gov.vn/legal-documents/{source_id}",
        fetched_at=datetime(2026, 12, 15, tzinfo=timezone.utc),
    )


def test_plan_interleaves_history_with_overlapping_recent_and_rotated_rechecks(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    now = datetime(2026, 12, 15, tzinfo=timezone.utc)
    old = _document(
        "<p>Điều 1. Phạm vi</p><p>Nội dung cũ.</p>",
        source_id="old-2024",
        issue_date=date(2024, 6, 1),
    )
    newer = _document(
        "<p>Điều 1. Phạm vi</p><p>Nội dung mới.</p>",
        source_id="new-2025",
        issue_date=date(2025, 6, 1),
    )
    sync_documents(store, [old, newer], now=now)

    plan = plan_sync_round(
        store,
        now=now,
        history_start=date(2024, 1, 1),
        history_end=date(2025, 12, 31),
        recent_days=7,
        overlap_days=3,
        recheck_window_days=180,
    )
    kinds = [task.kind for task in plan.tasks]
    assert {"history", "recent", "recheck"} <= set(kinds)
    assert all(
        plan.tasks[index].kind != "history" or plan.tasks[index + 1].kind != "history"
        for index in range(len(plan.tasks) - 1)
        if "recent" in kinds or "recheck" in kinds
    )
    recent = next(task for task in plan.tasks if task.kind == "recent")
    assert (recent.end - recent.start).days == 10
    shorter_start, shorter_end = recent_update_window(now, lookback_days=7, overlap_days=0)
    overlap_start = max(recent.start, shorter_start)
    overlap_end = min(recent.end, shorter_end)
    assert (overlap_end - overlap_start).days >= 3
    recheck = next(task for task in plan.tasks if task.kind == "recheck")
    assert recheck.source_ids
    assert "old-2024" in recheck.source_ids

    store.set_sync_state("rotation_index", 1, now=now)
    rotated = plan_sync_round(
        store,
        now=now,
        history_start=date(2024, 1, 1),
        history_end=date(2025, 12, 31),
        recent_days=7,
        overlap_days=3,
        recheck_window_days=180,
    )
    rotated_recheck = next(task for task in rotated.tasks if task.kind == "recheck")
    assert rotated_recheck.start != recheck.start

    store.set_sync_state("history_cursor", date(2026, 1, 1).isoformat(), now=now)
    done = plan_sync_round(
        store,
        now=now,
        history_start=date(2024, 1, 1),
        history_end=date(2025, 12, 31),
    )
    assert all(task.kind != "history" for task in done.tasks)


def test_recheck_task_includes_only_ingested_documents_not_pending_ids(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    now = datetime(2026, 12, 15, tzinfo=timezone.utc)
    ingest_supplemental_records(
        store,
        records=[
            SourceRecord(
                source="phapluat.gov.vn",
                source_id="pending-old",
                issue_date=date(2024, 6, 1),
                title="Chưa fetch",
            )
        ],
        discovery_kind="search",
        now=now,
    )
    pending_plan = plan_sync_round(
        store,
        now=now,
        history_start=date(2024, 6, 1),
        history_end=date(2024, 6, 1),
        recheck_window_days=180,
    )
    pending_recheck = next(task for task in pending_plan.tasks if task.kind == "recheck")
    assert pending_recheck.source_ids == ()

    ingested = _document(
        "<p>Điều 1. Phạm vi</p><p>Nội dung đã nạp.</p>",
        source_id="pending-old",
        issue_date=date(2024, 6, 1),
    )
    sync_documents(store, [ingested], now=now)
    ingested_plan = plan_sync_round(
        store,
        now=now,
        history_start=date(2024, 6, 1),
        history_end=date(2024, 6, 1),
        recheck_window_days=180,
    )
    ingested_recheck = next(task for task in ingested_plan.tasks if task.kind == "recheck")
    assert ingested_recheck.source_ids == ("pending-old",)


def test_single_writer_lease_blocks_concurrent_sync(tmp_path: Path) -> None:
    store = NationalStore(tmp_path)
    now = datetime(2026, 12, 15, tzinfo=timezone.utc)
    store.acquire_sync_writer("writer-a", now=now, lease_seconds=60)
    with pytest.raises(SyncWriterBusyError):
        store.acquire_sync_writer(
            "writer-b",
            now=now + timedelta(seconds=30),
            lease_seconds=60,
        )
    store.renew_sync_writer(
        "writer-a",
        now=now + timedelta(seconds=30),
        lease_seconds=60,
    )
    # The original expiry was t0+60; renewal must still block a second writer at t0+70.
    with pytest.raises(SyncWriterBusyError):
        store.acquire_sync_writer(
            "writer-b",
            now=now + timedelta(seconds=70),
            lease_seconds=60,
        )
    store.release_sync_writer("writer-a")
    store.acquire_sync_writer(
        "writer-b",
        now=now + timedelta(seconds=70),
        lease_seconds=60,
    )
    store.release_sync_writer("writer-b")


def test_failed_parse_is_retried_on_next_sync(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = NationalStore(tmp_path)
    now = datetime(2026, 12, 15, tzinfo=timezone.utc)
    document = _document(
        "<p>Điều 1. Phạm vi</p><p>Nội dung cần phân tích lại.</p>",
        source_id="parse-retry",
    )
    original_parse = sync_module.parse_document

    def fail_parse(*args, **kwargs):
        raise RuntimeError("simulated parse failure")

    monkeypatch.setattr(sync_module, "parse_document", fail_parse)
    first = sync_documents(store, [document], now=now)
    assert first.checked == 1
    assert first.changed == 0
    assert first.parsed == 0
    assert len(first.errors) == 1
    record = store.get_source_record("phapluat.gov.vn", "parse-retry")
    assert record is not None and record["parse_status"] == "failed"
    assert store.count_legal_revisions() == 1

    monkeypatch.setattr(sync_module, "parse_document", original_parse)
    second = sync_documents(store, [document], now=now + timedelta(minutes=1))
    assert second.errors == ()
    assert second.changed == 1
    assert second.parsed == 1
    assert second.results[0].reason == "parse_pending"
    assert store.get_parsed_revision(second.results[0].revision_id) is not None

    third = sync_documents(store, [document], now=now + timedelta(minutes=2))
    assert third.changed == 0
    assert third.parsed == 0
    assert third.unchanged == 1


def test_late_update_on_old_document_is_detected_and_unchanged_passage_keeps_vector(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    now = datetime(2026, 12, 15, tzinfo=timezone.utc)
    original = _document(
        """
        <p>Điều 1. Phạm vi</p>
        <p>1. Nội dung cũ giữ nguyên.</p>
        <p>2. Nội dung sẽ được cập nhật.</p>
        """,
        source_id="late-old",
        issue_date=date(2020, 1, 1),
    )
    first_batch = sync_documents(store, [original], now=now)
    assert first_batch.changed == 1
    assert first_batch.parsed == 1
    first = first_batch.results[0]
    store.create_snapshot("snap-1", [first.revision_id])
    first_provider = FakeProvider()
    build_vector_index(
        store,
        "snap-1",
        mode="hybrid",
        spec=SPEC,
        provider=first_provider,
    )
    first_chunks = store.list_vector_chunks_for_snapshot(
        "snap-1",
        model_version=SPEC.model_version,
        preprocessing=SPEC.preprocessing,
        dimensions=SPEC.dimensions,
        chunking_version=SPEC.chunking_signature,
    )
    first_vectors_by_text = {chunk["text"]: chunk["vector"] for chunk in first_chunks}

    corrected = replace(
        original,
        content_html=(
            "<p>Điều 1. Phạm vi</p>"
            "<p>1. Nội dung cũ giữ nguyên.</p>"
            "<p>2. Nội dung đã được cập nhật.</p>"
        ),
        content_text=None,
    )
    second_batch = sync_documents(store, [corrected], now=now + timedelta(hours=1))
    assert second_batch.changed == 1
    assert second_batch.parsed == 1
    second = second_batch.results[0]
    assert second.previous_revision_id == first.revision_id
    assert second.revision_id != first.revision_id
    assert store.get_legal_revision(first.revision_id) is not None
    assert store.get_legal_revision(second.revision_id) is not None
    assert store.corpus_coverage_counts()["total_spans"] == len(
        store.list_spans(second.revision_id)
    )

    repeat_batch = sync_documents(store, [corrected], now=now + timedelta(hours=2))
    assert repeat_batch.changed == 0
    assert repeat_batch.parsed == 0
    assert repeat_batch.unchanged == 1
    assert repeat_batch.results[0].revision_id == second.revision_id
    assert store.count_legal_revisions() == 2

    store.create_snapshot("snap-2", [second.revision_id])
    second_provider = FakeProvider()
    vector_report = build_vector_index(
        store,
        "snap-2",
        mode="hybrid",
        spec=SPEC,
        provider=second_provider,
    )
    assert 0 < vector_report.computed_vectors < vector_report.chunks_total
    assert vector_report.reused_vectors >= 1
    second_chunks = store.list_vector_chunks_for_snapshot(
        "snap-2",
        model_version=SPEC.model_version,
        preprocessing=SPEC.preprocessing,
        dimensions=SPEC.dimensions,
        chunking_version=SPEC.chunking_signature,
    )
    unchanged_chunks = [
        chunk for chunk in second_chunks if "Nội dung cũ giữ nguyên" in chunk["text"]
    ]
    assert unchanged_chunks
    for chunk in unchanged_chunks:
        assert chunk["vector"] == first_vectors_by_text[chunk["text"]]


class FakePortal:
    def __init__(
        self,
        documents: dict[str, SourceDocument],
        *,
        missing: tuple[str, ...] = (),
    ) -> None:
        self.documents = documents
        self.missing = set(missing)
        self.config = SimpleNamespace(name="phapluat.gov.vn")
        self.requests_made = 0

    def detail(self, source_id: str) -> SourceDocument:
        self.requests_made += 1
        if source_id in self.missing:
            raise SourceNotFoundError(source_id, None, None)
        return self.documents[source_id]


def test_recheck_documents_detects_late_correction_and_reports_missing_links(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    now = datetime(2026, 12, 15, tzinfo=timezone.utc)
    original = _document(
        "<p>Điều 1. Phạm vi</p><p>Nội dung ban đầu.</p>",
        source_id="recheck-old",
    )
    sync_documents(store, [original], now=now)
    corrected = replace(
        original,
        content_html="<p>Điều 1. Phạm vi</p><p>Nội dung đính chính.</p>",
        content_text=None,
    )
    portal = FakePortal({"recheck-old": corrected, "missing-id": corrected}, missing=("missing-id",))

    batch = recheck_documents(
        store,
        portal,
        ["recheck-old", "missing-id"],
        now=now + timedelta(hours=1),
    )

    assert batch.checked == 2
    assert batch.changed == 1
    assert batch.parsed == 1
    assert batch.requests_used == 2
    assert any(error["error"] == "source_not_found" for error in batch.errors)
    assert store.get_link_losses("phapluat.gov.vn", "missing-id")
    unchanged = recheck_documents(
        store,
        FakePortal({"recheck-old": corrected}),
        ["recheck-old"],
        now=now + timedelta(hours=2),
    )
    assert unchanged.changed == 0
    assert unchanged.parsed == 0


def test_run_sync_plan_shares_one_portal_and_records_state(tmp_path: Path) -> None:
    store = NationalStore(tmp_path)
    now = datetime(2026, 12, 15, tzinfo=timezone.utc)
    seed = _document(
        "<p>Điều 1. Phạm vi</p><p>Nội dung cũ.</p>",
        source_id="plan-doc",
        issue_date=date(2024, 6, 1),
    )
    sync_documents(store, [seed], now=now)
    plan = plan_sync_round(
        store,
        now=now,
        history_start=date(2024, 1, 1),
        history_end=date(2025, 12, 31),
        recheck_window_days=180,
    )
    portal = FakePortal({})
    inventory_portals: list[int] = []
    recheck_portals: list[int] = []

    def fake_inventory(start, end, *, resume, portal, store, now=None):
        inventory_portals.append(id(portal))
        portal.requests_made += 1
        return {
            "status": "completed",
            "run_id": f"run-{start.isoformat()}",
            "inventory": {"unique_source_ids": 1},
        }

    def fake_recheck(store_arg, portal_arg, source_ids, *, now=None):
        recheck_portals.append(id(portal_arg))
        portal_arg.requests_made += len(source_ids)
        return SyncBatchReport(
            checked=len(source_ids),
            changed=0,
            unchanged=len(source_ids),
            parsed=0,
            requests_used=len(source_ids),
        )

    report = run_sync_plan(
        store,
        plan,
        portal=portal,
        writer_id="sync-test",
        now=now,
        inventory_runner=fake_inventory,
        recheck_runner=fake_recheck,
    )

    assert report.status == "completed"
    assert len(report.tasks) == len(plan.tasks)
    assert inventory_portals and all(item == id(portal) for item in inventory_portals)
    assert recheck_portals and all(item == id(portal) for item in recheck_portals)
    assert report.requests_used == portal.requests_made
    assert report.last_successful_sync is not None
    stored_run = store.get_sync_run(report.sync_id)
    assert stored_run is not None and stored_run["status"] == "completed"
    assert store.get_sync_state("history_cursor") is not None
    assert int(store.get_sync_state("rotation_index") or 0) == 1
    store.acquire_sync_writer("after-run", now=now, lease_seconds=60)
    store.release_sync_writer("after-run")


def test_run_sync_plan_with_recheck_errors_does_not_update_success_timestamp(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    now = datetime(2026, 12, 15, tzinfo=timezone.utc)
    seed = _document(
        "<p>Điều 1. Phạm vi</p><p>Nội dung cũ.</p>",
        source_id="error-doc",
        issue_date=date(2024, 6, 1),
    )
    sync_documents(store, [seed], now=now)
    plan = plan_sync_round(
        store,
        now=now,
        history_start=date(2024, 1, 1),
        history_end=date(2025, 12, 31),
        recheck_window_days=180,
    )
    portal = FakePortal({})

    def fake_inventory(start, end, *, resume, portal, store, now=None):
        portal.requests_made += 1
        return {
            "status": "completed",
            "run_id": f"run-{start.isoformat()}",
            "inventory": {"unique_source_ids": 1},
        }

    def failing_recheck(store_arg, portal_arg, source_ids, *, now=None):
        return SyncBatchReport(
            checked=len(source_ids),
            changed=0,
            unchanged=0,
            parsed=0,
            errors=({"source_id": "error-doc", "error": "source_not_found"},),
        )

    report = run_sync_plan(
        store,
        plan,
        portal=portal,
        writer_id="error-run",
        now=now,
        inventory_runner=fake_inventory,
        recheck_runner=failing_recheck,
    )

    assert report.status == "failed"
    assert report.errors
    assert report.last_successful_sync is None
    stored = store.get_sync_run(report.sync_id)
    assert stored is not None
    assert stored["status"] == "failed"
    assert stored["error"]
    assert store.latest_successful_sync() is None


def test_run_sync_plan_uses_completion_timestamp_when_now_not_injected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = NationalStore(tmp_path)
    start = datetime(2026, 12, 15, 1, 0, tzinfo=timezone.utc)
    finish = datetime(2026, 12, 15, 2, 0, tzinfo=timezone.utc)
    timestamps = iter([start, start, finish, finish])
    monkeypatch.setattr(sync_module, "_now_utc", lambda now=None: next(timestamps))
    plan = SyncPlan(
        generated_at=start.isoformat(),
        tasks=(
            SyncTask(
                task_id="recent:2026-12-08:2026-12-15",
                kind="recent",
                start=date(2026, 12, 8),
                end=date(2026, 12, 15),
                reason="recent_overlap_rescan",
            ),
        ),
        recent_window=(date(2026, 12, 8), date(2026, 12, 15)),
        history_cursor=date(2026, 12, 16),
        rotation_index=0,
    )
    portal = FakePortal({})

    def fake_inventory(start_date, end_date, *, resume, portal, store, now=None):
        portal.requests_made += 1
        return {
            "status": "completed",
            "run_id": "run-recent",
            "inventory": {"unique_source_ids": 0},
        }

    report = run_sync_plan(
        store,
        plan,
        portal=portal,
        writer_id="clock-test",
        now=None,
        inventory_runner=fake_inventory,
    )

    stored = store.get_sync_run(report.sync_id)
    assert stored is not None
    assert stored["started_at"] == start.isoformat()
    assert stored["finished_at"] == finish.isoformat()
    assert stored["last_successful_sync"] == finish.isoformat()
    assert report.last_successful_sync == finish.isoformat()


def test_coverage_counts_multifield_documents_once_and_reports_reviewed_and_sync(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    now = datetime(2026, 12, 15, 12, 0, tzinfo=timezone.utc)
    run_id = store.create_run(
        "phapluat.gov.vn",
        date(2024, 1, 1),
        date(2024, 12, 31),
        {},
        now=now,
    )
    central_doc = _document(
        """
        <p>Điều 1. Phạm vi</p>
        <p>1. Nội dung liên quan giao thông và lao động.</p>
        """,
        source_id="cov-central",
        issue_date=date(2024, 6, 1),
        fields=("Giao thông", "Lao động"),
        organs=("Quốc hội",),
    )
    local_doc = _document(
        """
        <p>Điều 1. Phạm vi</p>
        <p>1. Nội dung liên quan lao động tại địa phương.</p>
        """,
        source_id="cov-local",
        issue_date=date(2024, 7, 1),
        fields=("Lao động",),
        regions=("Vĩnh Long",),
        organs=("UBND tỉnh Vĩnh Long",),
    )
    batch = sync_documents(store, [central_doc, local_doc], now=now)
    assert batch.changed == 2
    assert batch.parsed == 2
    store.create_snapshot("snap-1", [item.revision_id for item in batch.results])
    build_vector_index(
        store,
        "snap-1",
        mode="hybrid",
        spec=SPEC,
        provider=FakeProvider(),
    )
    central = batch.results[0]
    spans = store.list_spans(central.revision_id)
    article = next(span for span in spans if span["kind"] == "article")
    rule_id = register_rule(
        store,
        document_id=central.document_id,
        revision_id=central.revision_id,
        span_id=article["span_id"],
        rule_kind="base",
        target_scope="document",
        valid_from=date(2024, 1, 1),
        verified_until=date(2027, 12, 31),
        now=now,
    )
    approve_rule(store, rule_id, now=now)
    sync_id = store.record_sync_run(
        writer_id="coverage-test",
        status="completed",
        started_at=now - timedelta(minutes=5),
        finished_at=now,
        summary={"tasks": []},
        now=now,
    )

    coverage = build_coverage(run_id, store)

    assert coverage.national_completeness == "unknown"
    assert coverage.last_successful_sync == now.isoformat()
    assert any(item["sync_id"] == sync_id for item in coverage.sync_rounds)
    assert coverage.corpus is not None
    assert coverage.corpus.source_ids == 2
    assert coverage.corpus.resolved_documents == 2
    assert coverage.corpus.documents_with_fulltext == 2
    assert coverage.corpus.documents_with_searchable_passages == 2
    assert coverage.corpus.documents_with_reviewed_applicability == 1
    assert coverage.corpus.approved_rules == 1
    assert coverage.corpus.total_rules == 1
    assert coverage.corpus.documents_with_vectors == 2
    assert coverage.corpus.embedding_vectors >= 1
    assert coverage.corpus.vector_bytes == coverage.corpus.embedding_vectors * SPEC.dimensions * 4
    field_counts = coverage.breakdowns["corpus"]["by_field"]["counts"]
    assert field_counts["Lao động"] == 2
    assert field_counts["Giao thông"] == 1
    assert sum(field_counts.values()) == 3
    assert coverage.breakdowns["corpus"]["by_field"]["unique_resolved_documents"] == 2
    assert coverage.breakdowns["corpus"]["by_level"]["central"] == 1
    assert coverage.breakdowns["corpus"]["by_level"]["local"] == 1
    assert coverage.breakdowns["corpus"]["by_source"]["phapluat.gov.vn"] == 2
    assert coverage.breakdowns["corpus"]["by_year"]["2024"] == 2
    ratio = coverage.ratios["fulltext_over_resolved"]
    assert ratio["status"] == "available"
    assert ratio["numerator"] == 2
    assert ratio["denominator"] == 2
    assert ratio["scope"] == "whole_store"
    assert ratio["method"] == "documents_with_fulltext / resolved_documents"
    assert ratio["value"] == 1.0


class BlockedPortal(FakePortal):
    def detail(self, source_id: str) -> SourceDocument:
        self.requests_made += 1
        raise SourceBlockedError("http_403", status_code=403)


def test_recheck_stops_without_extra_requests_when_source_is_blocked(tmp_path: Path) -> None:
    store = NationalStore(tmp_path)
    portal = BlockedPortal({})
    with pytest.raises(SourceBlockedError):
        recheck_documents(
            store,
            portal,
            ["first-id", "second-id"],
            now=datetime(2026, 12, 15, tzinfo=timezone.utc),
        )
    assert portal.requests_made == 1


def test_sitemap_supplements_record_late_posted_ids_separately(tmp_path: Path) -> None:
    store = NationalStore(tmp_path)
    now = datetime(2026, 12, 15, tzinfo=timezone.utc)
    run_id = store.create_run(
        "phapluat.gov.vn",
        date(2026, 12, 10),
        date(2026, 12, 15),
        {},
        now=now,
    )
    portal = FakePortal({})
    portal.sitemap_ids = lambda: ["late-posted-old-date", "late-posted-old-date"]
    count = scan_sitemap_supplements(store, portal, run_id=run_id, now=now)
    assert count == 1
    record = store.get_source_record("phapluat.gov.vn", "late-posted-old-date")
    assert record is not None
    assert record["date_bucket"] == "undated"
    assert record["field_bucket"] == "unclassified"
    assert store.run_discovery_counts(run_id)["sitemap"] == 1
    assert store.run_source_ids(run_id) == []
    report = portal.last_sitemap_report
    assert report["unique_ids"] == 1
    assert report["duplicate_ids"] == 1
    assert report["new_ids"] == 1


def test_scan_sitemap_supplements_reports_files_new_existing_and_truncation(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    now = datetime(2026, 12, 15, tzinfo=timezone.utc)
    run_id = store.create_run(
        "phapluat.gov.vn",
        date(2026, 12, 10),
        date(2026, 12, 15),
        {},
        now=now,
    )
    ingest_supplemental_records(
        store,
        [
            SourceRecord(
                source="phapluat.gov.vn",
                source_id="existing-doc",
                document_number=None,
                issue_date=None,
                title="",
                raw={},
            )
        ],
        discovery_kind="sitemap",
        now=now,
    )
    portal = FakePortal({})
    portal.sitemap_ids = lambda: ["new-doc", "existing-doc", "new-doc"]
    portal.last_sitemap_report = {
        "files_fetched": 2,
        "duplicate_id_count": 1,
        "truncated": True,
        "partial": True,
        "stop_reason": "id_limit",
        "skipped_counts": {"depth_limit": 1},
    }
    count = scan_sitemap_supplements(store, portal, run_id=run_id, now=now)
    assert count == 2
    report = portal.last_sitemap_report
    assert report["files_fetched"] == 2
    assert report["new_ids"] == 1
    assert report["existing_ids"] == 1
    assert report["duplicate_ids"] == 2
    assert report["truncated"] is True
    assert report["partial"] is True
    assert report["stop_reason"] == "id_limit"
    assert report["skipped_counts"] == {"depth_limit": 1}
    assert report["run_id"] == run_id
    assert store.run_discovery_counts(run_id)["sitemap"] == 2
    assert store.get_sync_state("pending_fetch") in (None, [])


def test_run_sync_plan_runs_sitemap_after_seed_inventory_and_pending_fetch(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    now = datetime(2026, 12, 15, tzinfo=timezone.utc)
    run_id = store.create_run(
        "phapluat.gov.vn",
        date(2026, 12, 8),
        date(2026, 12, 15),
        {},
        now=now,
    )
    ingest_supplemental_records(
        store,
        [
            SourceRecord(
                source="phapluat.gov.vn",
                source_id="pending-doc",
                document_number=None,
                issue_date=None,
                title="",
                raw={},
            )
        ],
        discovery_kind="search",
        run_id=run_id,
        now=now,
    )
    store.set_sync_state("pending_fetch", ["pending-doc"], now=now)
    portal = FakePortal({})
    events: list[str] = []

    def fake_inventory(start, end, *, resume, portal, store, now=None):
        events.append("inventory")
        return {
            "status": "completed",
            "run_id": run_id,
            "inventory": {"unique_source_ids": 1},
        }

    def fake_fetch(store_arg, portal_arg, source_ids, *, now=None, only_pending=False, limit=None):
        ids = [str(item) for item in source_ids]
        events.append(f"fetch:{','.join(ids)}")
        return SyncBatchReport(checked=len(ids), changed=0, unchanged=len(ids), parsed=0)

    def sitemap_scan() -> list[str]:
        events.append("sitemap")
        return ["sitemap-late-doc"]

    portal.sitemap_ids = sitemap_scan
    plan = SyncPlan(
        generated_at=now.isoformat(),
        tasks=(
            SyncTask(
                task_id="recent:2026-12-08:2026-12-15",
                kind="recent",
                start=date(2026, 12, 8),
                end=date(2026, 12, 15),
                reason="recent_overlap_rescan",
            ),
        ),
        recent_window=(date(2026, 12, 8), date(2026, 12, 15)),
        history_cursor=date(2026, 12, 16),
        rotation_index=0,
    )
    report = run_sync_plan(
        store,
        plan,
        portal=portal,
        now=now,
        inventory_runner=fake_inventory,
        fetch_runner=fake_fetch,
        central_seeds=[
            {
                "source_id": "seed-doc",
                "document_number": "37/2024/QH15",
                "doc_type": "Luật",
            }
        ],
    )
    assert report.status == "completed"
    assert events[0] == "fetch:seed-doc"
    assert events.index("inventory") < events.index("sitemap")
    pending_events = [
        index
        for index, item in enumerate(events)
        if index > events.index("inventory")
        and item.startswith("fetch:")
        and "pending-doc" in item
    ]
    assert pending_events and pending_events[0] < events.index("sitemap")
    recent_task = next(task for task in report.tasks if task["kind"] == "recent")
    assert recent_task["sitemap_ids"] == 1
    assert recent_task["sitemap_report"]["run_id"] == run_id
    coverage_path = store.runs_dir / run_id / "coverage.json"
    coverage = json.loads(coverage_path.read_text(encoding="utf-8"))
    assert coverage["discoveries"]["sitemap"] == 1


@pytest.mark.parametrize("error_runner", ["parse", "reparse"])
def test_run_sync_plan_skips_publish_on_task_errors(
    tmp_path: Path,
    error_runner: str,
) -> None:
    store = NationalStore(tmp_path)
    now = datetime(2026, 12, 15, tzinfo=timezone.utc)
    seed = _document(
        "<p>Điều 1. Phạm vi</p><p>Nội dung ban đầu.</p>",
        source_id="active-doc",
        issue_date=date(2024, 6, 1),
    )
    sync_documents(store, [seed], now=now)
    active_snapshot_id, _ = sync_module.create_snapshot_from_store(store, now=now)
    store.update_snapshot_status(active_snapshot_id, "ready", now=now)
    store.set_active_snapshot(active_snapshot_id, now=now)
    active_before = store.get_active_snapshot()
    assert active_before is not None
    assert active_before["snapshot_id"] == active_snapshot_id

    # A newer parsed revision makes the active snapshot stale so the publish
    # path would otherwise create and publish a new snapshot.
    newer = _document(
        "<p>Điều 1. Phạm vi</p><p>Nội dung bổ sung.</p>",
        source_id="newer-doc",
        issue_date=date(2024, 7, 1),
    )
    sync_documents(store, [newer], now=now)

    plan = SyncPlan(
        generated_at=now.isoformat(),
        tasks=(),
        recent_window=(date(2026, 12, 8), date(2026, 12, 15)),
        history_cursor=date(2026, 12, 16),
        rotation_index=0,
    )
    portal = FakePortal({})
    publish_calls: list[str] = []

    def failing_runner(*args, **kwargs):
        return {
            "checked": 1,
            "parsed": 0,
            "reparsed": 0,
            "skipped": 0,
            "errors": [{"source_id": "broken-doc", "error": "parse_failed"}],
        }

    def forbidden_publish(*args, **kwargs):
        publish_calls.append("publish")
        raise AssertionError("publish must not run when sync tasks failed")

    runner_kwargs = (
        {"parse_runner": failing_runner}
        if error_runner == "parse"
        else {"reparse_runner": failing_runner}
    )
    report = run_sync_plan(
        store,
        plan,
        portal=portal,
        now=now,
        publish_enabled=True,
        publish_runner=forbidden_publish,
        **runner_kwargs,
    )

    assert report.status == "failed"
    assert report.errors
    assert publish_calls == []
    assert report.publish == {"status": "skipped", "reason": "task_errors"}
    assert report.snapshot_id is None
    assert store.get_active_snapshot_id() == active_snapshot_id
    active_after = store.get_active_snapshot()
    assert active_after is not None
    assert active_after["snapshot_id"] == active_snapshot_id
    assert active_after["activated_at"] == active_before["activated_at"]
    assert [snapshot["snapshot_id"] for snapshot in store.list_snapshots()] == [
        active_snapshot_id
    ]
    assert report.last_successful_sync is None


def test_run_sync_plan_blocks_when_sitemap_scan_is_blocked(tmp_path: Path) -> None:
    store = NationalStore(tmp_path)
    now = datetime(2026, 12, 15, tzinfo=timezone.utc)
    run_id = store.create_run(
        "phapluat.gov.vn",
        date(2026, 12, 8),
        date(2026, 12, 15),
        {},
        now=now,
    )
    portal = FakePortal({})

    def blocked_sitemap() -> list[str]:
        raise SourceBlockedError("captcha")

    portal.sitemap_ids = blocked_sitemap

    def fake_inventory(start, end, *, resume, portal, store, now=None):
        return {
            "status": "completed",
            "run_id": run_id,
            "inventory": {"unique_source_ids": 1},
        }

    plan = SyncPlan(
        generated_at=now.isoformat(),
        tasks=(
            SyncTask(
                task_id="recent:2026-12-08:2026-12-15",
                kind="recent",
                start=date(2026, 12, 8),
                end=date(2026, 12, 15),
                reason="recent_overlap_rescan",
            ),
        ),
        recent_window=(date(2026, 12, 8), date(2026, 12, 15)),
        history_cursor=date(2026, 12, 16),
        rotation_index=0,
    )
    report = run_sync_plan(
        store,
        plan,
        portal=portal,
        now=now,
        inventory_runner=fake_inventory,
        publish_enabled=True,
    )
    assert report.status == "blocked"
    assert any(error.get("task_id") == "sitemap" for error in report.errors)
    assert report.publish is not None and report.publish["status"] == "skipped"
    assert report.last_successful_sync is None


def test_coverage_without_documents_marks_ratios_unavailable(tmp_path: Path) -> None:
    store = NationalStore(tmp_path)
    run_id = store.create_run(
        "phapluat.gov.vn",
        date(2024, 1, 1),
        date(2024, 12, 31),
        {},
    )
    coverage = build_coverage(run_id, store)
    assert coverage.national_completeness == "unknown"
    assert coverage.corpus is not None
    assert coverage.corpus.resolved_documents == 0
    ratio = coverage.ratios["fulltext_over_resolved"]
    assert ratio["status"] == "unavailable"
    assert ratio["denominator"] == 0
    assert "value" not in ratio


def test_hybrid_snapshot_reuse_resolves_cached_hf_main_without_loading(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import legal_scraper.national.vectors as vectors_module

    store = NationalStore(tmp_path / "store")
    now = datetime(2026, 12, 15, tzinfo=timezone.utc)
    document = _document(
        "<p>Điều 1. Phạm vi</p><p>Nội dung cho phép tái sử dụng hybrid.</p>",
        source_id="hfcache-reuse",
    )
    report = sync_documents(store, [document], now=now)
    assert report.errors == ()
    revision_ids = sync_module.current_parsed_revision_ids(store)
    assert revision_ids

    snapshot_id, _ = sync_module.create_snapshot_from_store(store, now=now)
    commit = "a" * 40
    spec = EmbeddingSpec(
        model_name="local/hfcache-embedding",
        model_version=commit,
        preprocessing="hfcache-preprocess-v1",
        dimensions=4,
        index_name="national_passage_embedding",
        max_chunk_chars=120,
        chunking_version="structural-line-sentence-v1",
    )
    store.pin_snapshot_vector_config(
        snapshot_id,
        profile="hybrid",
        index_name=spec.index_name,
        model_name=spec.model_name,
        model_version=spec.model_version,
        preprocessing=spec.preprocessing,
        dimensions=spec.dimensions,
        chunking_version=spec.chunking_signature,
    )
    snapshot = store.get_snapshot(snapshot_id)
    assert snapshot is not None

    hub = tmp_path / "hf-cache"
    model_dir = hub / "models--local--hfcache-embedding"
    snapshot_dir = model_dir / "snapshots" / commit
    snapshot_dir.mkdir(parents=True)
    (snapshot_dir / "config.json").write_text("{}", encoding="utf-8")
    refs = model_dir / "refs"
    refs.mkdir()
    (refs / "main").write_text(commit, encoding="utf-8")

    monkeypatch.delenv("NATIONAL_VECTOR_MODEL_PATH", raising=False)
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(hub))
    monkeypatch.setenv("NATIONAL_VECTOR_MODEL", spec.model_name)
    monkeypatch.setenv("NATIONAL_VECTOR_MODEL_VERSION", "main")
    monkeypatch.setenv("NATIONAL_VECTOR_PREPROCESSING", spec.preprocessing)
    monkeypatch.setenv("NATIONAL_VECTOR_DIMENSIONS", str(spec.dimensions))
    monkeypatch.setenv("NATIONAL_VECTOR_INDEX_NAME", spec.index_name)
    monkeypatch.setenv("NATIONAL_VECTOR_MAX_CHUNK_CHARS", str(spec.max_chunk_chars))
    monkeypatch.setattr(
        vectors_module.LocalVietnameseEmbeddingProvider,
        "_load",
        lambda self: (_ for _ in ()).throw(AssertionError("model must not load")),
    )

    resolved = vectors_module.resolve_local_embedding_spec()
    assert resolved.model_version == commit
    assert resolved.model_name == spec.model_name
    assert resolved.chunking_signature == spec.chunking_signature
    assert sync_module._snapshot_reusable(
        store,
        snapshot,
        current_revision_ids=revision_ids,
        current_metadata_hash=store.current_snapshot_metadata_hash(revision_ids),
        coverage_path=None,
        profile="hybrid",
        require_ready_profile=True,
    ) is True

    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(tmp_path / "missing-hf-cache"))
    with pytest.raises(vectors_module.VectorIndexNotReadyError):
        sync_module._snapshot_reusable(
            store,
            snapshot,
            current_revision_ids=revision_ids,
            current_metadata_hash=store.current_snapshot_metadata_hash(revision_ids),
            coverage_path=None,
            profile="hybrid",
            require_ready_profile=True,
        )

def test_ready_hybrid_snapshot_without_vector_pin_is_not_reusable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = NationalStore(tmp_path / "store")
    now = datetime(2026, 12, 15, tzinfo=timezone.utc)
    document = _document(
        "<p>Điều 1. Phạm vi</p><p>Nội dung không có pin vector hybrid.</p>",
        source_id="missing-hybrid-pin",
    )
    report = sync_documents(store, [document], now=now)
    assert report.errors == ()
    revision_ids = sync_module.current_parsed_revision_ids(store)
    assert revision_ids

    snapshot_id, _ = sync_module.create_snapshot_from_store(store, now=now)
    store.pin_snapshot_vector_config(snapshot_id, profile="hybrid")
    store.update_snapshot_status(snapshot_id, "ready")
    snapshot = store.get_snapshot(snapshot_id)
    assert snapshot is not None
    assert snapshot["profile"] == "hybrid"
    assert snapshot["vector_index_name"] is None

    monkeypatch.delenv("NATIONAL_VECTOR_MODEL_PATH", raising=False)
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(tmp_path / "missing-hf-cache"))
    assert (
        sync_module._snapshot_reusable(
            store,
            snapshot,
            current_revision_ids=revision_ids,
            current_metadata_hash=store.current_snapshot_metadata_hash(revision_ids),
            coverage_path=None,
            profile="hybrid",
            require_ready_profile=True,
        )
        is False
    )
