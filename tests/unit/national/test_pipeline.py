"""End-to-end national sync pipeline tests."""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from legal_scraper.national.catalog import (
    ingest_supplemental_ids,
    ingest_supplemental_records,
)
from legal_scraper.national.documents import SourceDocument
from legal_scraper.national.priority import ingestion_priority
from legal_scraper.national.source import (
    Portal,
    RawResponse,
    SourceConfig,
    SourceNotFoundError,
    SourceRecord,
)
from legal_scraper.national.store import NationalStore
from legal_scraper.national.sync import (
    SyncBatchReport,
    SyncPlan,
    SyncTask,
    fetch_documents,
    parse_pending_documents,
    run_sync_daemon,
    run_sync_pipeline,
    run_sync_plan,
    scan_sitemap_supplements,
    sync_documents,
)


def _raw(payload: dict[str, Any], *, status: int = 200, url: str = "") -> RawResponse:
    return RawResponse(
        status_code=status,
        headers={"content-type": "application/json; charset=utf-8"},
        body=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        url=url,
    )


def _search_payload(
    ids: list[str],
    *,
    issue_date: str = "2024-06-27T00:00:00",
    doc_numbers: dict[str, str] | None = None,
) -> dict[str, Any]:
    docs = [
        {
            "docGUId": source_id,
            "docIdentity": (doc_numbers or {}).get(
                source_id,
                f"{index}/2024/QH15",
            ),
            "issueDate": issue_date,
            "docName": f"Luật thử nghiệm {index}",
            "docGroup": {"docGroupName": "Văn bản pháp quy"},
            "docType": {"docTypeName": "Luật"},
            "fields": [{"fieldName": "Giao thông"}],
        }
        for index, source_id in enumerate(ids, start=1)
    ]
    return {"success": True, "data": {"rowCount": len(docs), "docs": docs}}


def _detail_payload(source_id: str, *, content: str | None = None) -> dict[str, Any]:
    return {
        "success": True,
        "data": {
            "docGUId": source_id,
            "docIdentity": f"TEST/{source_id}",
            "docName": f"Luật thử nghiệm {source_id}",
            "issueDate": "2024-06-27T00:00:00",
            "effectDate": "2025-01-01T00:00:00",
            "docGroup": {"docGroupName": "Văn bản pháp quy"},
            "docType": {"docTypeName": "Luật"},
            "effectStatus": {"effectStatusName": "Còn hiệu lực"},
            "organs": [{"organName": "Quốc hội"}],
            "fields": [{"fieldName": "Giao thông"}],
            "docContent": content
            or "<p>Điều 1. Phạm vi</p><p>1. Nội dung thật cần ingest.</p>",
        },
    }


class SearchAndDetailTransport:
    def __init__(self, ids: list[str], *, details: dict[str, str] | None = None) -> None:
        self.ids = ids
        self.details = details or {}
        self.calls: list[dict[str, Any]] = []

    def request(
        self,
        method: str,
        url: str,
        *,
        json: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        headers: dict[str, Any] | None = None,
        timeout: float = 0.0,
        verify: bool = True,
        allow_redirects: bool = False,
        max_bytes: int = 0,
    ) -> RawResponse:
        self.calls.append({"method": method, "url": url, "json": json, "params": params})
        if url.endswith("/api/legal-documents"):
            return _raw(_search_payload(self.ids), url=url)
        if url.endswith("/api/legal-documents/detail"):
            source_id = str((params or {}).get("docGUId") or "")
            return _raw(
                _detail_payload(source_id, content=self.details.get(source_id)),
                url=url,
            )
        if url.endswith("/sitemap.xml"):
            locs = "".join(
                f"<url><loc>https://phapluat.gov.vn/legal-documents/{item}</loc></url>"
                for item in self.ids
            )
            return RawResponse(
                status_code=200,
                headers={"content-type": "application/xml"},
                body=(
                    '<?xml version="1.0" encoding="UTF-8"?>'
                    '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
                    f"{locs}</urlset>"
                ).encode("utf-8"),
                url=url,
            )
        raise AssertionError(f"unexpected request: {method} {url}")


class DetailPortal:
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


def _source_document(source_id: str) -> SourceDocument:
    return SourceDocument(
        source="phapluat.gov.vn",
        source_id=source_id,
        document_number=f"TEST/{source_id}",
        title=f"Luật thử nghiệm {source_id}",
        issue_date=date(2024, 6, 27),
        effect_date=date(2025, 1, 1),
        doc_group="Văn bản pháp quy",
        doc_type="Luật",
        effect_status="Còn hiệu lực",
        organs=("Quốc hội",),
        fields=("Giao thông",),
        content_html="<p>Điều 1. Phạm vi</p><p>1. Nội dung thật cần ingest.</p>",
        raw_metadata={"docGUId": source_id},
        source_url=f"https://phapluat.gov.vn/api/legal-documents/detail?docGUId={source_id}&tabName=noidung",
        readable_url=f"https://phapluat.gov.vn/legal-documents/{source_id}",
        fetched_at=datetime(2026, 12, 15, tzinfo=timezone.utc),
    )


def _recent_plan(now: datetime) -> SyncPlan:
    task = SyncTask(
        task_id="recent:2024-06-27:2024-06-27",
        kind="recent",
        start=date(2024, 6, 27),
        end=date(2024, 6, 27),
        reason="test_recent",
    )
    return SyncPlan(
        generated_at=now.isoformat(),
        tasks=(task,),
        recent_window=(task.start, task.end),
        history_cursor=date(2024, 6, 28),
        rotation_index=0,
    )


def test_central_first_priority_prefers_national_documents() -> None:
    assert ingestion_priority(document_number="36/2024/QH15", doc_type="Luật") == 0
    assert ingestion_priority(document_number="71/2024/NĐ-CP") == 0
    assert ingestion_priority(document_number="04/2024/TT-BNV") == 0
    assert ingestion_priority(document_number="134/2026/QĐ-UBND") == 2
    assert ingestion_priority(document_number="16/2024/NQ-HĐND") == 2
    assert ingestion_priority(organs=("Quốc hội",)) == 0
    assert ingestion_priority(organs=("UBND Quận 6",)) == 2
    assert ingestion_priority(
        document_number="12/2024/QĐ",
        doc_type="Quyết định",
    ) == 1
    assert ingestion_priority(
        document_number="12/2024/QĐ",
        doc_type="Quyết định",
        organs=("UBND Quận 6",),
    ) == 2


def test_fetch_documents_fetches_central_before_local_with_limit(tmp_path: Path) -> None:
    store = NationalStore(tmp_path)
    now = datetime(2026, 12, 15, tzinfo=timezone.utc)
    ingest_supplemental_records(
        store,
        records=[
            SourceRecord(
                source="phapluat.gov.vn",
                source_id="local-134",
                document_number="134/2026/QĐ-UBND",
                doc_type="Quyết định",
                issue_date=date(2026, 12, 14),
            ),
            SourceRecord(
                source="phapluat.gov.vn",
                source_id="central-37",
                document_number="37/2024/QH15",
                doc_type="Luật",
                issue_date=date(2024, 6, 27),
            ),
        ],
        discovery_kind="search",
        now=now,
    )
    portal = DetailPortal(
        {
            "local-134": _source_document("local-134"),
            "central-37": _source_document("central-37"),
        }
    )
    batch = fetch_documents(
        store,
        portal,
        ["local-134", "central-37"],
        only_pending=True,
        limit=1,
        now=now,
    )
    assert batch.checked == 1
    assert batch.changed == 1
    assert store.get_source_document("phapluat.gov.vn", "central-37") is not None
    assert store.get_source_document("phapluat.gov.vn", "local-134") is None


def test_fetch_documents_stores_parses_and_records_missing_links(tmp_path: Path) -> None:
    store = NationalStore(tmp_path)
    portal = DetailPortal(
        {"doc-1": _source_document("doc-1")},
        missing=("missing-1",),
    )
    now = datetime(2026, 12, 15, tzinfo=timezone.utc)
    ingest_supplemental_ids(
        store,
        source="phapluat.gov.vn",
        ids=["doc-1", "missing-1"],
        discovery_kind="search",
        now=now,
    )
    batch = fetch_documents(
        store,
        portal,
        ["doc-1", "missing-1"],
        only_pending=True,
        now=now,
    )
    assert batch.checked == 2
    assert batch.changed == 1
    assert batch.parsed == 1
    assert any(error["error"] == "source_not_found" for error in batch.errors)
    assert store.get_source_record("phapluat.gov.vn", "doc-1")["parse_status"] == "parsed"
    assert store.get_link_losses("phapluat.gov.vn", "missing-1")
    second = fetch_documents(
        store,
        portal,
        ["doc-1"],
        only_pending=True,
        now=now,
    )
    assert second.checked == 0
    assert second.changed == 0


def test_end_to_end_pipeline_fetches_publishes_and_skips_unchanged_republish(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    transport = SearchAndDetailTransport(["doc-1", "doc-2"])
    portal = Portal(SourceConfig(page_size=10), transport=transport)
    now = datetime(2026, 12, 15, tzinfo=timezone.utc)
    published: list[str] = []

    def fake_publish(snapshot_id: str, *, store, profile, now=None):
        published.append(snapshot_id)
        return {
            "snapshot_id": snapshot_id,
            "publish_run_id": "pub-1",
            "status": "ready",
            "profile": profile,
            "counts_actual": {"documents": 2, "revisions": 2},
            "counts_expected": {"documents": 2, "revisions": 2},
            "indexes": {},
        }

    plan = _recent_plan(now)
    report = run_sync_pipeline(
        store,
        plan,
        portal=portal,
        publish_runner=fake_publish,
        max_fetch=10,
        now=now,
    )
    assert report.status == "completed"
    assert report.changed == 2
    assert report.parsed == 2
    assert report.snapshot_id is not None
    assert report.publish is not None and report.publish["status"] == "ready"
    assert published == [report.snapshot_id]
    assert len(store.run_source_ids(report.tasks[0]["run_id"])) == 2
    assert store.get_source_record("phapluat.gov.vn", "doc-1")["publish_status"] == "published"
    snapshot_row = store.get_snapshot(report.snapshot_id)
    assert snapshot_row["status"] == "ready"
    assert snapshot_row["coverage_path"]
    assert (store.data_dir / snapshot_row["coverage_path"]).is_file()
    assert store.get_sync_state("pending_fetch") == []

    second = run_sync_pipeline(
        store,
        plan,
        portal=portal,
        publish_runner=fake_publish,
        now=now,
    )
    assert second.status == "completed"
    assert second.snapshot_id == report.snapshot_id
    assert second.publish is not None
    assert second.publish["status"] == "skipped"
    assert second.publish["reason"] == "snapshot_up_to_date"
    assert published == [report.snapshot_id]


def test_publish_failure_leaves_snapshot_pending_and_next_round_retries(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    portal = DetailPortal({"doc-1": _source_document("doc-1")})
    now = datetime(2026, 12, 15, tzinfo=timezone.utc)
    ingest_supplemental_ids(
        store,
        source="phapluat.gov.vn",
        ids=["doc-1"],
        discovery_kind="search",
        now=now,
    )
    fetch_documents(store, portal, ["doc-1"], now=now)
    # Seed a pending snapshot via the pipeline's publish path.
    calls: list[str] = []

    def failing_publish(snapshot_id: str, *, store, profile, now=None):
        calls.append(snapshot_id)
        raise RuntimeError("neo4j unavailable")

    plan = SyncPlan(
        generated_at=now.isoformat(),
        tasks=(),
        recent_window=(date(2024, 6, 27), date(2024, 6, 27)),
        history_cursor=date(2024, 6, 28),
        rotation_index=0,
    )
    with pytest.raises(RuntimeError, match="neo4j unavailable"):
        run_sync_pipeline(
            store,
            plan,
            portal=portal,
            publish_runner=failing_publish,
            now=now,
        )
    snapshots = store.list_snapshots()
    assert snapshots and snapshots[-1]["status"] == "pending"

    def working_publish(snapshot_id: str, *, store, profile, now=None):
        calls.append(snapshot_id)
        return {
            "snapshot_id": snapshot_id,
            "publish_run_id": "pub-2",
            "status": "ready",
            "profile": profile,
        }

    retried = run_sync_pipeline(
        store,
        plan,
        portal=portal,
        publish_runner=working_publish,
        now=now,
    )
    assert retried.status == "completed"
    assert retried.publish is not None and retried.publish["status"] == "ready"
    assert len(calls) == 2
    assert calls[0] == calls[1]
    assert store.get_snapshot(retried.snapshot_id)["status"] == "ready"


def test_sitemap_supplemental_ids_do_not_trigger_auto_fetch_queue(tmp_path: Path) -> None:
    store = NationalStore(tmp_path)
    portal = DetailPortal({})
    portal.sitemap_ids = lambda: ["sitemap-1", "sitemap-2"]  # type: ignore[attr-defined]
    now = datetime(2026, 12, 15, tzinfo=timezone.utc)
    run_id = store.create_run(
        "phapluat.gov.vn",
        date(2024, 6, 27),
        date(2024, 6, 27),
        {},
        now=now,
    )
    assert scan_sitemap_supplements(store, portal, run_id=run_id, now=now) == 2

    def fake_inventory(start, end, *, resume, portal, store, now=None):
        return {
            "status": "completed",
            "run_id": run_id,
            "inventory": {"unique_source_ids": 0},
        }

    report = run_sync_pipeline(
        store,
        _recent_plan(now),
        portal=portal,
        inventory_runner=fake_inventory,
        publish_enabled=False,
        now=now,
    )
    assert report.status == "completed"
    assert portal.requests_made == 0
    assert store.get_sync_state("pending_fetch") in (None, [])


def test_sitemap_runs_after_seed_inventory_and_pending_fetch_with_real_portal(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    transport = SearchAndDetailTransport(["recent-1"])
    portal = Portal(SourceConfig(page_size=10), transport=transport)
    now = datetime(2026, 12, 15, tzinfo=timezone.utc)
    report = run_sync_pipeline(
        store,
        _recent_plan(now),
        portal=portal,
        central_seeds=[
            {
                "source_id": "seed-central",
                "document_number": "37/2024/QH15",
                "doc_type": "Luật",
            }
        ],
        publish_enabled=False,
        now=now,
    )
    assert report.status == "completed"
    urls = [call["url"] for call in transport.calls]
    sitemap_indexes = [index for index, url in enumerate(urls) if url.endswith("/sitemap.xml")]
    assert len(sitemap_indexes) == 1
    sitemap_index = sitemap_indexes[0]
    assert sitemap_index > max(
        index for index, url in enumerate(urls) if "/api/legal-documents" in url
    )
    assert any(
        call["url"].endswith("/api/legal-documents/detail")
        and call["params"]["docGUId"] == "recent-1"
        for call in transport.calls[:sitemap_index]
    )
    recent_task = next(task for task in report.tasks if task["kind"] == "recent")
    assert recent_task["sitemap_ids"] == 1
    assert recent_task["sitemap_report"]["files_fetched"] == 1
    assert recent_task["sitemap_report"]["new_ids"] == 1
    run_id = recent_task["run_id"]
    coverage = json.loads(
        (store.runs_dir / str(run_id) / "coverage.json").read_text(encoding="utf-8")
    )
    assert coverage["discoveries"]["sitemap"] == 1
    assert store.run_discovery_counts(str(run_id))["sitemap"] == 1
    assert store.run_source_ids(str(run_id)) == ["recent-1"]


class RangeSearchTransport(SearchAndDetailTransport):
    def __init__(
        self,
        ranges: dict[tuple[str, str], list[str]],
        *,
        doc_numbers: dict[str, str] | None = None,
        missing_details: set[str] | None = None,
    ) -> None:
        SearchAndDetailTransport.__init__(self, [])
        self.ranges = ranges
        self.doc_numbers = doc_numbers or {}
        self.missing_details = missing_details or set()

    def request(
        self,
        method: str,
        url: str,
        *,
        json: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        headers: dict[str, Any] | None = None,
        timeout: float = 0.0,
        verify: bool = True,
        allow_redirects: bool = False,
        max_bytes: int = 0,
    ) -> RawResponse:
        self.calls.append({"method": method, "url": url, "json": json, "params": params})
        if url.endswith("/api/legal-documents"):
            payload = json or {}
            key = (
                str(payload.get("issueDateFrom") or ""),
                str(payload.get("issueDateTo") or ""),
            )
            ids = self.ranges.get(key, [])
            day, month, year = key[0].split("/")
            issue_date = f"{year}-{month}-{day}T00:00:00"
            return _raw(
                _search_payload(
                    ids,
                    issue_date=issue_date,
                    doc_numbers=self.doc_numbers,
                ),
                url=url,
            )
        if url.endswith("/api/legal-documents/detail"):
            source_id = str((params or {}).get("docGUId") or "")
            if source_id in self.missing_details:
                return RawResponse(
                    status_code=404,
                    headers={"content-type": "application/json"},
                    body=b"{}",
                    url=url,
                )
            return _raw(_detail_payload(source_id), url=url)
        if url.endswith("/sitemap.xml"):
            return RawResponse(
                status_code=200,
                headers={"content-type": "application/xml"},
                body=b'<?xml version="1.0"?><urlset></urlset>',
                url=url,
            )
        raise AssertionError(f"unexpected request: {method} {url}")


def test_max_fetch_prioritizes_recent_document_over_queued_history_backlog(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    transport = RangeSearchTransport(
        {
            ("27/06/2024", "27/06/2024"): ["old-1"],
            ("14/12/2026", "15/12/2026"): ["recent-1"],
        }
    )
    portal = Portal(SourceConfig(page_size=10), transport=transport)
    history_task = SyncTask(
        task_id="history:2024-06-27:2024-06-27",
        kind="history",
        start=date(2024, 6, 27),
        end=date(2024, 6, 27),
        reason="historical_backfill",
    )
    recent_task = SyncTask(
        task_id="recent:2026-12-14:2026-12-15",
        kind="recent",
        start=date(2026, 12, 14),
        end=date(2026, 12, 15),
        reason="recent_overlap_rescan",
    )
    now = datetime(2026, 12, 15, tzinfo=timezone.utc)
    plan = SyncPlan(
        generated_at=now.isoformat(),
        tasks=(history_task, recent_task),
        recent_window=(recent_task.start, recent_task.end),
        history_cursor=date(2024, 6, 28),
        rotation_index=0,
    )
    report = run_sync_pipeline(
        store,
        plan,
        portal=portal,
        publish_enabled=False,
        max_fetch=1,
        now=now,
    )
    assert report.status == "completed"
    assert report.tasks[0]["kind"] == "recent"
    recent_record = store.get_source_record("phapluat.gov.vn", "recent-1")
    old_record = store.get_source_record("phapluat.gov.vn", "old-1")
    assert recent_record is not None and recent_record["parse_status"] == "parsed"
    assert old_record is not None and old_record["fetch_status"] == "pending"
    assert store.get_sync_state("pending_fetch") == ["old-1"]
    assert report.parsed == 1


def test_history_central_document_beats_recent_local_document_with_limit(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    transport = RangeSearchTransport(
        {
            ("27/06/2024", "27/06/2024"): ["central-old"],
            ("14/12/2026", "15/12/2026"): ["local-recent"],
        },
        doc_numbers={
            "central-old": "37/2024/QH15",
            "local-recent": "134/2026/QĐ-UBND",
        },
    )
    portal = Portal(SourceConfig(page_size=10), transport=transport)
    history_task = SyncTask(
        task_id="history:2024-06-27:2024-06-27",
        kind="history",
        start=date(2024, 6, 27),
        end=date(2024, 6, 27),
        reason="historical_backfill",
    )
    recent_task = SyncTask(
        task_id="recent:2026-12-14:2026-12-15",
        kind="recent",
        start=date(2026, 12, 14),
        end=date(2026, 12, 15),
        reason="recent_overlap_rescan",
    )
    now = datetime(2026, 12, 15, tzinfo=timezone.utc)
    plan = SyncPlan(
        generated_at=now.isoformat(),
        tasks=(history_task, recent_task),
        recent_window=(recent_task.start, recent_task.end),
        history_cursor=date(2024, 6, 28),
        rotation_index=0,
    )
    report = run_sync_pipeline(
        store,
        plan,
        portal=portal,
        publish_enabled=False,
        max_fetch=1,
        now=now,
    )
    assert report.status == "completed"
    assert store.get_source_document("phapluat.gov.vn", "central-old") is not None
    assert store.get_source_document("phapluat.gov.vn", "local-recent") is None
    assert store.get_sync_state("pending_fetch") == ["local-recent"]
    assert report.parsed == 1


def test_central_seed_is_fetched_before_inventory_search_and_local_budget(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    transport = RangeSearchTransport(
        {("27/06/2024", "27/06/2024"): ["local-recent"]},
        doc_numbers={"local-recent": "134/2026/QĐ-UBND"},
    )
    portal = Portal(SourceConfig(page_size=10), transport=transport)
    now = datetime(2026, 12, 15, tzinfo=timezone.utc)
    report = run_sync_pipeline(
        store,
        _recent_plan(now),
        portal=portal,
        central_seeds=[
            {
                "source_id": "seed-central",
                "document_number": "37/2024/QH15",
                "doc_type": "Luật",
                "issue_date": "2024-06-27",
            }
        ],
        publish_enabled=False,
        max_fetch=1,
        now=now,
    )
    assert report.status == "completed"
    assert transport.calls
    assert transport.calls[0]["url"].endswith("/api/legal-documents/detail")
    assert transport.calls[0]["params"]["docGUId"] == "seed-central"
    assert store.get_source_document("phapluat.gov.vn", "seed-central") is not None
    assert store.get_source_document("phapluat.gov.vn", "local-recent") is None
    assert store.get_sync_state("pending_fetch") == ["local-recent"]
    assert report.tasks[0]["kind"] == "central_seed"


def test_two_central_seeds_keep_surviving_seed_before_local_in_pending_queue(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    transport = RangeSearchTransport(
        {("27/06/2024", "27/06/2024"): ["local-recent"]},
        doc_numbers={"local-recent": "134/2026/QĐ-UBND"},
    )
    portal = Portal(SourceConfig(page_size=10), transport=transport)
    now = datetime(2026, 12, 15, tzinfo=timezone.utc)
    report = run_sync_pipeline(
        store,
        _recent_plan(now),
        portal=portal,
        central_seeds=[
            {
                "source_id": "seed-a",
                "document_number": "37/2024/QH15",
                "doc_type": "Luật",
                "issue_date": "2024-06-28",
            },
            {
                "source_id": "seed-b",
                "document_number": "36/2024/QH15",
                "doc_type": "Luật",
                "issue_date": "2024-06-27",
            },
        ],
        publish_enabled=False,
        max_fetch=1,
        now=now,
    )
    assert report.status == "completed"
    assert store.get_source_document("phapluat.gov.vn", "seed-a") is not None
    assert store.get_source_document("phapluat.gov.vn", "seed-b") is None
    assert store.get_source_document("phapluat.gov.vn", "local-recent") is None
    assert store.get_sync_state("pending_fetch") == ["seed-b", "local-recent"]


def test_stale_central_seed_is_isolated_from_main_run_status(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    transport = RangeSearchTransport(
        {("27/06/2024", "27/06/2024"): ["local-recent"]},
        doc_numbers={"local-recent": "134/2026/QĐ-UBND"},
        missing_details={"stale-seed"},
    )
    portal = Portal(SourceConfig(page_size=10), transport=transport)
    now = datetime(2026, 12, 15, tzinfo=timezone.utc)
    report = run_sync_pipeline(
        store,
        _recent_plan(now),
        portal=portal,
        central_seeds=[
            {
                "source_id": "stale-seed",
                "document_number": "37/2024/QH15",
                "doc_type": "Luật",
            },
            {
                "source_id": "good-seed",
                "document_number": "38/2024/QH15",
                "doc_type": "Luật",
            },
        ],
        publish_enabled=False,
        now=now,
    )
    assert report.status == "completed"
    assert report.errors == ()
    assert report.warnings
    seed_task = next(task for task in report.tasks if task["kind"] == "central_seed")
    assert seed_task["status"] == "completed_with_errors"
    assert seed_task["fetch"]["errors"] == 1
    assert seed_task["errors"][0]["source_id"] == "stale-seed"
    assert store.get_source_document("phapluat.gov.vn", "good-seed") is not None
    assert store.get_source_document("phapluat.gov.vn", "local-recent") is not None


def test_failed_seed_already_in_pending_queue_is_not_retried_by_pending_fetch(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    transport = RangeSearchTransport(
        {("27/06/2024", "27/06/2024"): []},
        missing_details={"stale-seed"},
    )
    portal = Portal(SourceConfig(page_size=10), transport=transport)
    now = datetime(2026, 12, 15, tzinfo=timezone.utc)
    store.set_sync_state("pending_fetch", ["stale-seed"], now=now)
    report = run_sync_pipeline(
        store,
        _recent_plan(now),
        portal=portal,
        central_seeds=[
            {
                "source_id": "stale-seed",
                "document_number": "37/2024/QH15",
                "doc_type": "Luật",
            }
        ],
        publish_enabled=False,
        now=now,
    )
    assert report.status == "completed"
    assert report.errors == ()
    assert report.warnings
    assert store.get_sync_state("pending_fetch") == []
    stale_detail_calls = [
        call
        for call in transport.calls
        if call["url"].endswith("/api/legal-documents/detail")
        and call["params"].get("docGUId") == "stale-seed"
    ]
    assert len(stale_detail_calls) == 1


def test_failed_seed_rediscovered_by_inventory_is_not_retried_by_pending_fetch(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    transport = RangeSearchTransport(
        {("27/06/2024", "27/06/2024"): ["stale-seed", "local-recent"]},
        doc_numbers={
            "stale-seed": "37/2024/QH15",
            "local-recent": "134/2026/QĐ-UBND",
        },
        missing_details={"stale-seed"},
    )
    portal = Portal(SourceConfig(page_size=10), transport=transport)
    now = datetime(2026, 12, 15, tzinfo=timezone.utc)
    report = run_sync_pipeline(
        store,
        _recent_plan(now),
        portal=portal,
        central_seeds=[
            {
                "source_id": "stale-seed",
                "document_number": "37/2024/QH15",
                "doc_type": "Luật",
            }
        ],
        publish_enabled=False,
        now=now,
    )
    assert report.status == "completed"
    assert report.errors == ()
    assert report.warnings
    assert store.get_source_document("phapluat.gov.vn", "local-recent") is not None
    assert store.get_sync_state("pending_fetch") == []
    stale_detail_calls = [
        call
        for call in transport.calls
        if call["url"].endswith("/api/legal-documents/detail")
        and call["params"].get("docGUId") == "stale-seed"
    ]
    assert len(stale_detail_calls) == 1


def test_live_portal_uses_default_central_seeds_before_tasks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = NationalStore(tmp_path)
    calls: list[list[str]] = []

    def fake_fetch(
        store: NationalStore,
        portal: Portal,
        source_ids: Any,
        *,
        now: datetime | None = None,
        only_pending: bool = True,
        limit: int | None = None,
    ) -> SyncBatchReport:
        calls.append([str(item) for item in source_ids])
        return SyncBatchReport(checked=0, changed=0, unchanged=0, parsed=0)

    monkeypatch.setattr(
        "legal_scraper.national.sync.load_central_seeds",
        lambda source: [
            {
                "source_id": "default-seed",
                "document_number": "37/2024/QH15",
                "doc_type": "Luật",
            }
        ],
    )
    portal = SimpleNamespace(config=SourceConfig(), live=True, requests_made=0)
    now = datetime(2026, 12, 15, tzinfo=timezone.utc)
    plan = SyncPlan(
        generated_at=now.isoformat(),
        tasks=(),
        recent_window=(date(2026, 12, 14), date(2026, 12, 15)),
        history_cursor=date(2024, 6, 28),
        rotation_index=0,
    )
    report = run_sync_plan(
        store,
        plan,
        portal=portal,  # type: ignore[arg-type]
        fetch_runner=fake_fetch,
        publish_enabled=False,
        now=now,
    )
    assert report.status == "completed"
    assert calls and calls[0] == ["default-seed"]


def test_run_sync_daemon_executes_bounded_rounds_and_stops_when_blocked(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    portal = DetailPortal({})
    now = datetime(2026, 12, 15, tzinfo=timezone.utc)
    calls: list[str] = []

    def fake_inventory(start, end, *, resume, portal, store, now=None):
        return {
            "status": "completed",
            "run_id": "run-daemon",
            "inventory": {"unique_source_ids": 0},
        }

    def fake_publish(snapshot_id: str, *, store, profile, now=None):
        calls.append(snapshot_id)
        return {"snapshot_id": snapshot_id, "status": "ready", "profile": profile}

    reports = run_sync_daemon(
        store,
        portal=portal,
        interval_seconds=0,
        history_start=date(2024, 6, 27),
        history_end=date(2024, 6, 27),
        recent_days=1,
        overlap_days=0,
        max_runs=2,
        inventory_runner=fake_inventory,
        publish_runner=fake_publish,
        publish_enabled=False,
        now_fn=lambda: now,
    )
    assert len(reports) == 2
    assert all(report.status == "completed" for report in reports)


def test_run_sync_daemon_with_publish_enabled_publishes_ready_snapshot(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    portal = DetailPortal({"doc-1": _source_document("doc-1")})
    now = datetime(2026, 12, 15, tzinfo=timezone.utc)
    ingest_supplemental_ids(
        store,
        source="phapluat.gov.vn",
        ids=["doc-1"],
        discovery_kind="search",
        now=now,
    )
    fetch_documents(store, portal, ["doc-1"], now=now)
    published: list[str] = []

    def fake_inventory(start, end, *, resume, portal, store, now=None):
        run_id = store.create_run(
            portal.config.name,
            start,
            end,
            {},
            now=now,
        )
        return {
            "status": "completed",
            "run_id": run_id,
            "inventory": {"unique_source_ids": 0},
        }

    def fake_publish(snapshot_id: str, *, store, profile, now=None):
        published.append(snapshot_id)
        return {"snapshot_id": snapshot_id, "status": "ready", "profile": profile}

    reports = run_sync_daemon(
        store,
        portal=portal,
        interval_seconds=0,
        history_start=date(2024, 6, 27),
        history_end=date(2024, 6, 27),
        recent_days=1,
        overlap_days=0,
        max_runs=1,
        inventory_runner=fake_inventory,
        publish_runner=fake_publish,
        publish_enabled=True,
        now_fn=lambda: now,
    )
    assert len(reports) == 1
    assert reports[0].status == "completed"
    assert reports[0].publish is not None
    assert reports[0].publish["status"] == "ready"
    assert published == [reports[0].snapshot_id]


def test_empty_document_parse_status_stays_empty_on_retry(tmp_path: Path) -> None:
    store = NationalStore(tmp_path)
    now = datetime(2026, 12, 15, tzinfo=timezone.utc)
    document = SourceDocument(
        source="phapluat.gov.vn",
        source_id="metadata-only-1",
        document_number="285/2024/NQ-HĐND",
        title="Nghị quyết chỉ metadata",
        issue_date=date(2024, 6, 27),
        doc_type="Nghị quyết",
        doc_group="Văn bản pháp quy",
        organs=("Hội đồng nhân dân",),
        fields=("Giao thông",),
        content_html=None,
        content_text=None,
        source_url="https://phapluat.gov.vn/api/legal-documents/detail?docGUId=metadata-only-1&tabName=noidung",
        readable_url="https://phapluat.gov.vn/legal-documents/metadata-only-1",
        fetched_at=now,
    )
    first = sync_documents(store, [document], now=now)
    assert first.errors == ()
    record = store.get_source_record("phapluat.gov.vn", "metadata-only-1")
    assert record is not None and record["parse_status"] == "empty"
    store.update_stage_status(
        "phapluat.gov.vn",
        "metadata-only-1",
        stage="parse",
        status="failed",
        now=now,
    )
    retry = parse_pending_documents(store, source="phapluat.gov.vn", now=now)
    assert retry["errors"] == []
    record = store.get_source_record("phapluat.gov.vn", "metadata-only-1")
    assert record is not None and record["parse_status"] == "empty"
