"""Tests for independent reference-inventory validation and reconciliation."""

from __future__ import annotations

import hashlib
import json
import json as json_codec
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from legal_scraper.national.__main__ import main as national_main
from legal_scraper.national.catalog import ingest_supplemental_records
from legal_scraper.national.coverage import build_coverage, write_coverage
from legal_scraper.national.documents import SourceDocument
from legal_scraper.national.reconciliation import (
    ReconciliationError,
    build_reconciliation_report,
    load_reference_inventory,
)
from legal_scraper.national.source import (
    LiveAuthorization,
    Portal,
    RawResponse,
    SourceBlockedError,
    SourceConfig,
    SourceRecord,
)
from legal_scraper.national.store import NationalStore
from legal_scraper.national.sync import fetch_documents, sync_documents


NOW = datetime(2026, 12, 15, tzinfo=timezone.utc)
SHA = "a" * 64


def _document(
    source_id: str,
    *,
    number: str = "35/2024/QH15",
    issue_date: date = date(2024, 6, 27),
    title: str = "Luật thử nghiệm",
    doc_type: str = "Luật",
    organs: tuple[str, ...] = ("Quốc hội",),
    regions: tuple[str, ...] = (),
    content: bool = True,
) -> SourceDocument:
    return SourceDocument(
        source="phapluat.gov.vn",
        source_id=source_id,
        document_number=number,
        title=title,
        issue_date=issue_date,
        effect_date=date(2025, 1, 1),
        doc_group="Văn bản pháp quy",
        doc_type=doc_type,
        effect_status="Còn hiệu lực",
        organs=organs,
        fields=("Giao thông",),
        regions=regions,
        content_html=(
            "<p>Điều 1. Phạm vi</p><p>1. Nội dung thử nghiệm.</p>"
            if content
            else None
        ),
        source_url=(
            "https://phapluat.gov.vn/api/legal-documents/detail"
            f"?docGUId={source_id}&tabName=noidung"
        ),
        readable_url=f"https://phapluat.gov.vn/legal-documents/{source_id}",
        fetched_at=NOW,
    )


def _ref(
    *,
    source_id: str | None = None,
    source: str | None = "phapluat.gov.vn",
    document_number: str | None = None,
    issue_date: str = "2024-06-27",
    organs: list[str] | None = None,
    regions: list[str] | None = None,
    doc_type: str | None = None,
    level: str | None = None,
    title: str = "",
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "issue_date": issue_date,
        "title": title,
    }
    if source_id is not None:
        entry["source"] = source
        entry["source_id"] = source_id
    if document_number is not None:
        entry["document_number"] = document_number
    if organs is not None:
        entry["organs"] = organs
    if regions is not None:
        entry["regions"] = regions
    if doc_type is not None:
        entry["doc_type"] = doc_type
    if level is not None:
        entry["level"] = level
    return entry


def _payload(
    identifiers: list[dict[str, Any]],
    *,
    scope: dict[str, Any] | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "inventory_id": "ref-test",
        "publisher": "Bộ Tư pháp",
        "source_url": "https://vbpl.vn/reference-inventory",
        "cutoff_date": "2026-12-15",
        "scope": scope
        or {
            "date_from": None,
            "date_to": None,
            "level": "national",
            "doc_types": [],
            "regions": [],
        },
        "coverage_criteria": ["official list verified by source manager"],
        "original_document": {
            "url": "https://vbpl.vn/original-catalog.pdf",
            "sha256": SHA,
        },
        "verification": {
            "verified_by": "source manager",
            "verified_at": "2026-12-15",
            "independent": True,
            "authority": "official publisher",
            "scope_basis": "promulgation catalog scope",
        },
        "identifiers": identifiers,
    }
    payload.update(overrides)
    return payload


def _new_run(store: NationalStore, *, run_id: str | None = None) -> str:
    del run_id
    return store.create_run(
        "phapluat.gov.vn",
        date(2024, 1, 1),
        date(2024, 12, 31),
        {},
        now=NOW,
    )


def test_reference_inventory_rejects_missing_verification_and_shortcut_flags(
    tmp_path: Path,
) -> None:
    valid = _payload(
        [
            _ref(
                source_id="doc-1",
                document_number="35/2024/QH15",
                issue_date="2024-06-27",
            )
        ]
    )
    inventory = load_reference_inventory(valid)
    assert inventory.publisher == "Bộ Tư pháp"
    assert inventory.summary()["identifier_count"] == 1
    assert inventory.summary()["scope"]["is_national_scope"] is True

    bad_payloads = [
        {key: value for key, value in valid.items() if key != "publisher"},
        {**valid, "complete": True},
        {**valid, "source_url": "https://phapluat.gov.vn/sitemap.xml"},
        {
            **valid,
            "original_document": {
                "url": "https://vbpl.vn/original.pdf",
                "sha256": "not-a-sha",
            },
        },
        {
            **valid,
            "verification": {
                **valid["verification"],
                "independent": False,
            },
        },
        {
            **valid,
            "verification": {
                **valid["verification"],
                "authority": "",
            },
        },
    ]
    for payload in bad_payloads:
        with pytest.raises(ReconciliationError):
            load_reference_inventory(payload)

    original_path = tmp_path / "original.pdf"
    original_path.write_bytes(b"official catalog bytes")
    digest = hashlib.sha256(original_path.read_bytes()).hexdigest()
    with_path = _payload(
        [
            _ref(
                source_id="doc-1",
                document_number="35/2024/QH15",
                issue_date="2024-06-27",
            )
        ],
        original_document={
            "url": "https://vbpl.vn/original.pdf",
            "sha256": digest,
            "path": original_path.name,
        },
    )
    ref_path = tmp_path / "reference.json"
    ref_path.write_text(json.dumps(with_path), encoding="utf-8")
    loaded = load_reference_inventory(ref_path)
    assert loaded.original_document["file_hash_verified"] is True
    original_path.write_bytes(b"tampered")
    with pytest.raises(ReconciliationError):
        load_reference_inventory(ref_path)


def test_invalid_reference_does_not_overwrite_good_coverage_report(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path / "data")
    sync_documents(store, [_document("doc-1")], now=NOW)
    run_id = _new_run(store)
    good_payload = _payload(
        [
            _ref(
                source_id="doc-1",
                document_number="35/2024/QH15",
                issue_date="2024-06-27",
            )
        ]
    )
    output_path = tmp_path / "coverage.json"
    write_coverage(
        run_id,
        store=store,
        output_path=output_path,
        reference_inventory=good_payload,
    )
    before = output_path.read_text(encoding="utf-8")
    assert json.loads(before)["reference_inventory"]["inventory"]["publisher"] == "Bộ Tư pháp"

    bad_path = tmp_path / "bad-reference.json"
    bad_path.write_text(
        json.dumps({**good_payload, "complete": True}),
        encoding="utf-8",
    )
    with pytest.raises(ReconciliationError):
        write_coverage(
            run_id,
            store=store,
            output_path=output_path,
            reference_inventory=bad_path,
        )
    assert output_path.read_text(encoding="utf-8") == before

    rc = national_main(
        [
            "coverage",
            "--run-id",
            run_id,
            "--data-dir",
            str(store.data_dir),
            "--output",
            str(output_path),
            "--reference-inventory",
            str(bad_path),
        ]
    )
    assert rc == 2
    assert output_path.read_text(encoding="utf-8") == before


def test_reconciliation_matches_same_number_in_different_provinces_by_region(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    lam_dong = _document(
        "doc-lam-dong",
        number="134/2026/QĐ-UBND",
        issue_date=date(2026, 12, 14),
        title="Quyết định Lâm Đồng",
        doc_type="Quyết định",
        organs=("UBND Tỉnh Lâm Đồng",),
        regions=("Lâm Đồng",),
    )
    binh_phuoc = _document(
        "doc-binh-phuoc",
        number="134/2026/QĐ-UBND",
        issue_date=date(2026, 12, 14),
        title="Quyết định Bình Phước",
        doc_type="Quyết định",
        organs=("UBND tỉnh Bình Phước",),
        regions=("Bình Phước",),
    )
    sync_documents(store, [lam_dong, binh_phuoc], now=NOW)
    inventory = _payload(
        [
            _ref(
                source="official-catalog",
                source_id="ext-ld",
                document_number="134/2026/QĐ-UBND",
                issue_date="2026-12-14",
                organs=["UBND tỉnh Lâm Đồng"],
                regions=["Tỉnh Lâm Đồng"],
                doc_type="Quyết định",
            ),
            _ref(
                source="official-catalog",
                source_id="ext-bp",
                document_number="134/2026/QĐ-UBND",
                issue_date="2026-12-14",
                organs=["UBND Tỉnh Bình Phước"],
                regions=["Bình Phước"],
                doc_type="Quyết định",
            ),
            _ref(
                source="official-catalog",
                source_id="ext-wrong-region",
                document_number="134/2026/QĐ-UBND",
                issue_date="2026-12-14",
                organs=["UBND tỉnh Lâm Đồng"],
                regions=["Đồng Nai"],
                doc_type="Quyết định",
            ),
            _ref(
                source="official-catalog",
                source_id="ext-ambiguous",
                document_number="134/2026/QĐ-UBND",
                issue_date="2026-12-14",
                doc_type="Quyết định",
            ),
        ]
    )
    report = build_reconciliation_report(store, inventory)
    scope = report["scopes"]["store"]
    assert scope["denominator"] == 4
    assert scope["matched"] == 2
    assert len(scope["missing"]) == 1
    assert scope["missing"][0]["reference"]["source_id"] == "ext-wrong-region"
    assert len(scope["ambiguous"]) == 1
    assert len(scope["ambiguous"][0]["candidates"]) == 2
    assert scope["outside_inventory_count"] == 0
    assert scope["by_level"]["local"]["discovered"] == 2
    assert scope["by_level"]["local"]["missing"] == 1
    assert scope["by_level"]["local"]["ambiguous"] == 1


def test_reconciliation_compares_id_sets_not_just_totals(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    run_id = _new_run(store)
    ingest_supplemental_records(
        store,
        [
            SourceRecord(
                source="phapluat.gov.vn",
                source_id="doc-a",
                document_number="35/2024/QH15",
                issue_date=date(2024, 6, 27),
                title="A",
                raw={},
            ),
            SourceRecord(
                source="phapluat.gov.vn",
                source_id="doc-b",
                document_number="36/2024/QH15",
                issue_date=date(2024, 6, 28),
                title="B",
                raw={},
            ),
        ],
        discovery_kind="search",
        run_id=run_id,
        now=NOW,
    )
    inventory = _payload(
        [
            _ref(
                source_id="doc-a",
                document_number="35/2024/QH15",
                issue_date="2024-06-27",
                level="central",
            ),
            _ref(
                source_id="doc-c",
                document_number="37/2024/QH15",
                issue_date="2024-06-29",
                level="central",
            ),
        ]
    )
    coverage = build_coverage(
        run_id,
        store,
        reference_inventory=inventory,
    )
    assert coverage.national_completeness == "incomplete"
    assert coverage.reference_inventory is not None
    scope = coverage.reference_inventory["scopes"]["store"]
    assert scope["denominator"] == 2
    assert scope["matched"] == 1
    assert len(scope["missing"]) == 1
    assert scope["missing"][0]["reference"]["source_id"] == "doc-c"
    assert scope["outside_inventory_count"] == 1
    assert scope["outside_inventory"][0]["source_links"] == [
        {"source": "phapluat.gov.vn", "source_id": "doc-b"}
    ]
    run_scope = coverage.reference_inventory["scopes"]["run"]
    assert run_scope is not None
    assert run_scope["run_id"] == run_id
    assert run_scope["matched"] == 1
    assert run_scope["missing"][0]["reference"]["source_id"] == "doc-c"
    assert run_scope["outside_inventory_count"] == 1
    assert coverage.reference_inventory["national_ratios"]["discovered"]["value"] == 0.5
    assert coverage.reference_inventory["national_ratios"]["with_content"]["value"] == 0.0


def test_narrow_reference_scope_keeps_national_ratios_null(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    in_scope = _document(
        "doc-local-in-scope",
        number="134/2026/QĐ-UBND",
        issue_date=date(2026, 12, 14),
        title="Quyết định Lâm Đồng",
        doc_type="Quyết định",
        organs=("UBND Tỉnh Lâm Đồng",),
        regions=("Lâm Đồng",),
    )
    extra_in_scope = _document(
        "doc-local-extra",
        number="135/2026/QĐ-UBND",
        issue_date=date(2026, 12, 14),
        title="Quyết định Lâm Đồng 2",
        doc_type="Quyết định",
        organs=("UBND Tỉnh Lâm Đồng",),
        regions=("Lâm Đồng",),
    )
    outside_scope = _document(
        "doc-local-old",
        number="10/2023/QĐ-UBND",
        issue_date=date(2023, 6, 1),
        title="Quyết định cũ",
        doc_type="Quyết định",
        organs=("UBND Tỉnh Lâm Đồng",),
        regions=("Lâm Đồng",),
    )
    sync_documents(store, [in_scope, extra_in_scope, outside_scope], now=NOW)
    run_id = _new_run(store)
    narrow_scope = {
        "date_from": "2026-01-01",
        "date_to": "2026-12-31",
        "level": "local",
        "doc_types": ["Quyết định"],
        "regions": ["Lâm Đồng"],
    }
    inventory = _payload(
        [
            _ref(
                source="official-catalog",
                source_id="ext-in-scope",
                document_number="134/2026/QĐ-UBND",
                issue_date="2026-12-14",
                organs=["UBND tỉnh Lâm Đồng"],
                regions=["Lâm Đồng"],
                doc_type="Quyết định",
            ),
            _ref(
                source="official-catalog",
                source_id="ext-central-outside",
                document_number="35/2024/QH15",
                issue_date="2026-07-01",
                organs=["Quốc hội"],
                doc_type="Luật",
                level="central",
            ),
        ],
        scope=narrow_scope,
    )
    coverage = build_coverage(
        run_id,
        store,
        reference_inventory=inventory,
    )
    report = coverage.reference_inventory
    assert report is not None
    assert report["national_scope"] is False
    assert report["national_completeness"] == "unknown"
    assert coverage.national_completeness == "unknown"
    assert report["national_ratios"] is None
    assert report["scope_ratios"]["discovered"]["status"] == "available"
    assert report["reference"]["unique_in_scope"] == 1
    assert report["reference"]["outside_scope"][0]["reason"] == "outside_scope_level"
    store_scope = report["scopes"]["store"]
    assert store_scope["denominator"] == 1
    assert store_scope["matched"] == 1
    assert store_scope["outside_inventory_count"] == 1
    assert store_scope["outside_inventory"][0]["document_id"] is not None
    assert all(
        item["source_links"][0]["source_id"] != "doc-local-old"
        for item in store_scope["outside_inventory"]
    )


def test_date_bounded_national_scope_keeps_national_completeness_unknown(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    sync_documents(
        store,
        [
            _document("doc-bounded-2024"),
            _document(
                "doc-bounded-outside",
                number="36/2024/QH15",
                issue_date=date(2023, 6, 27),
            ),
        ],
        now=NOW,
    )
    run_id = _new_run(store)
    inventory = _payload(
        [
            _ref(
                source_id="doc-bounded-2024",
                document_number="35/2024/QH15",
                issue_date="2024-06-27",
                level="central",
            )
        ],
        scope={
            "date_from": "2024-01-01",
            "date_to": "2024-12-31",
            "level": "national",
            "doc_types": [],
            "regions": [],
        },
    )
    coverage = build_coverage(
        run_id,
        store,
        reference_inventory=inventory,
    )
    report = coverage.reference_inventory
    assert report is not None
    assert report["inventory"]["scope"]["is_national_scope"] is False
    assert report["national_scope"] is False
    assert report["national_completeness"] == "unknown"
    assert coverage.national_completeness == "unknown"
    assert report["national_ratios"] is None
    assert coverage.national_ratios is None
    assert report["scope_ratios"]["discovered"]["status"] == "available"
    assert report["scope_ratios"]["discovered"]["value"] == 1.0
    store_scope = report["scopes"]["store"]
    assert store_scope["denominator"] == 1
    assert store_scope["matched"] == 1
    assert store_scope["missing"] == []
    assert store_scope["ambiguous"] == []
    assert store_scope["outside_inventory_count"] == 0


def test_snapshot_reconciliation_uses_frozen_metadata_not_live_document(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    sync_documents(
        store,
        [
            _document(
                "doc-snapshot-match",
                number="134/2026/QĐ-UBND",
                issue_date=date(2026, 12, 14),
                title="Quyết định Lâm Đồng",
                doc_type="Quyết định",
                organs=("UBND Tỉnh Lâm Đồng",),
                regions=("Lâm Đồng",),
            ),
            _document(
                "doc-snapshot-extra",
                number="135/2026/QĐ-UBND",
                issue_date=date(2026, 12, 14),
                title="Quyết định Lâm Đồng 2",
                doc_type="Quyết định",
                organs=("UBND Tỉnh Lâm Đồng",),
                regions=("Lâm Đồng",),
            ),
        ],
        now=NOW,
    )
    current_rows = store.list_current_parsed_revisions()
    parsed_by_source = {
        str(row["source_id"]): row for row in current_rows
    }
    match_doc_id = str(parsed_by_source["doc-snapshot-match"]["document_id"])
    extra_doc_id = str(parsed_by_source["doc-snapshot-extra"]["document_id"])
    revision_ids = sorted(str(row["revision_id"]) for row in current_rows)
    assert len(revision_ids) == 2
    store.create_snapshot("snap-frozen-metadata", revision_ids, now=NOW)
    inventory = _payload(
        [
            _ref(
                source="official-catalog",
                source_id="ext-local",
                document_number="134/2026/QĐ-UBND",
                issue_date="2026-12-14",
                organs=["UBND tỉnh Lâm Đồng"],
                regions=["Lâm Đồng"],
                doc_type="Quyết định",
            )
        ],
        scope={
            "date_from": None,
            "date_to": None,
            "level": "local",
            "doc_types": ["Quyết định"],
            "regions": ["Lâm Đồng"],
        },
    )
    before = build_reconciliation_report(
        store,
        inventory,
        snapshot_id="snap-frozen-metadata",
    )["scopes"]["snapshot"]
    assert before is not None
    assert before["matched"] == 1
    assert before["missing"] == []
    assert before["outside_inventory_count"] == 1
    assert before["outside_inventory"][0]["title"] == "Quyết định Lâm Đồng 2"
    assert before["by_level"]["local"]["discovered"] == 1
    assert before["ratios"]["discovered"]["value"] == 1.0

    store.update_document_metadata(
        match_doc_id,
        record=_document(
            "doc-snapshot-match",
            number="99/2026/QĐ-UBND",
            issue_date=date(2026, 12, 14),
            title="Quyết định đã sửa",
            doc_type="Nghị quyết",
            organs=("UBND Tỉnh Bình Phước",),
            regions=("Bình Phước",),
        ),
        normalized_number="99/2026/qd-ubnd",
        now=NOW,
    )
    store.update_document_scope(
        match_doc_id,
        jurisdiction="Tỉnh Bình Phước",
        level="unknown",
        region_codes=("Bình Phước",),
        now=NOW,
    )
    store.update_document_metadata(
        extra_doc_id,
        record=_document(
            "doc-snapshot-extra",
            number="136/2026/QĐ-UBND",
            issue_date=date(2026, 12, 14),
            title="Quyết định đã sửa 2",
            doc_type="Nghị quyết",
            organs=("UBND Tỉnh Hà Giang",),
            regions=("Hà Giang",),
        ),
        normalized_number="136/2026/qd-ubnd",
        now=NOW,
    )
    store.update_document_scope(
        extra_doc_id,
        jurisdiction="Tỉnh Hà Giang",
        level="unknown",
        region_codes=("Hà Giang",),
        now=NOW,
    )
    with store.transaction() as connection:
        connection.execute(
            """
            UPDATE legal_revisions
            SET document_number = ?, title = ?, doc_type = ?, organs_json = ?
            WHERE document_id = ?
            """,
            (
                "99/2026/QĐ-UBND",
                "Quyết định đã sửa",
                "Nghị quyết",
                json.dumps(["UBND Tỉnh Bình Phước"], ensure_ascii=False),
                match_doc_id,
            ),
        )
        connection.execute(
            """
            UPDATE legal_revisions
            SET document_number = ?, title = ?, doc_type = ?, organs_json = ?
            WHERE document_id = ?
            """,
            (
                "136/2026/QĐ-UBND",
                "Quyết định đã sửa 2",
                "Nghị quyết",
                json.dumps(["UBND Tỉnh Hà Giang"], ensure_ascii=False),
                extra_doc_id,
            ),
        )
    live_match = store.get_document(match_doc_id)
    assert live_match is not None
    assert live_match["title"] == "Quyết định đã sửa"
    assert live_match["canonical_number"] == "99/2026/QĐ-UBND"
    assert live_match["level"] == "unknown"
    assert store.get_document_organs(match_doc_id) == ["UBND Tỉnh Bình Phước"]
    assert [
        row["region_code"] for row in store.get_document_regions(match_doc_id)
    ] == ["Bình Phước"]

    after = build_reconciliation_report(
        store,
        inventory,
        snapshot_id="snap-frozen-metadata",
    )["scopes"]["snapshot"]
    assert after == before


def test_complete_national_ids_do_not_claim_fulltext_or_applicability(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    sync_documents(
        store,
        [_document("doc-full", number="35/2024/QH15")],
        now=NOW,
    )
    ingest_supplemental_records(
        store,
        [
            SourceRecord(
                source="phapluat.gov.vn",
                source_id="doc-no-content",
                document_number="36/2024/QH15",
                issue_date=date(2024, 6, 28),
                title="Chưa có nội dung",
                raw={},
            )
        ],
        discovery_kind="search",
        now=NOW,
    )
    run_id = _new_run(store)
    inventory = _payload(
        [
            _ref(
                source_id="doc-full",
                document_number="35/2024/QH15",
                issue_date="2024-06-27",
                level="central",
            ),
            _ref(
                source_id="doc-no-content",
                document_number="36/2024/QH15",
                issue_date="2024-06-28",
                level="central",
            ),
        ]
    )
    coverage = build_coverage(
        run_id,
        store,
        reference_inventory=inventory,
        snapshot_id=None,
        snapshot_revision_ids=[
            row["revision_id"]
            for row in store.list_current_parsed_revisions()
        ],
    )
    assert coverage.national_completeness == "complete"
    report = coverage.reference_inventory
    assert report is not None
    store_scope = report["scopes"]["store"]
    assert store_scope["matched"] == 2
    assert store_scope["missing"] == []
    assert store_scope["outside_inventory_count"] == 0
    assert store_scope["tiers"]["with_content"] == 1
    assert store_scope["tiers"]["searchable"] == 1
    assert store_scope["tiers"]["reviewed_applicability"] == 0
    assert store_scope["ratios"]["with_content"]["value"] == 0.5
    assert store_scope["ratios"]["reviewed_applicability"]["value"] == 0.0
    snapshot_scope = report["scopes"]["snapshot"]
    assert snapshot_scope is not None
    assert snapshot_scope["revision_count"] == 1
    assert snapshot_scope["matched"] == 1
    assert len(snapshot_scope["missing"]) == 1


def test_coverage_without_reference_inventory_keeps_national_ratios_null(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    sync_documents(store, [_document("doc-1")], now=NOW)
    run_id = _new_run(store)
    coverage = build_coverage(run_id, store)
    assert coverage.national_completeness == "unknown"
    assert coverage.national_ratios is None
    assert coverage.reference_inventory is None


def test_coverage_cli_accepts_reference_inventory(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    store = NationalStore(tmp_path / "data")
    sync_documents(store, [_document("doc-1")], now=NOW)
    run_id = _new_run(store)
    reference_path = tmp_path / "reference.json"
    reference_path.write_text(
        json.dumps(
            _payload(
                [
                    _ref(
                        source_id="doc-1",
                        document_number="35/2024/QH15",
                        issue_date="2024-06-27",
                        level="central",
                    )
                ]
            )
        ),
        encoding="utf-8",
    )
    output_path = tmp_path / "coverage.json"
    rc = national_main(
        [
            "coverage",
            "--run-id",
            run_id,
            "--data-dir",
            str(store.data_dir),
            "--output",
            str(output_path),
            "--reference-inventory",
            str(reference_path),
        ]
    )
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    report = json.loads(output_path.read_text(encoding="utf-8"))
    assert rc == 0
    assert payload["national_completeness"] == "complete"
    assert report["national_completeness"] == "complete"
    assert report["reference_inventory"]["scopes"]["store"]["matched"] == 1


def test_snapshot_cli_writes_coverage_with_reference_inventory(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    store = NationalStore(tmp_path / "data")
    sync_documents(store, [_document("doc-1")], now=NOW)
    run_id = _new_run(store)
    reference_path = tmp_path / "reference.json"
    reference_path.write_text(
        json.dumps(
            _payload(
                [
                    _ref(
                        source_id="doc-1",
                        document_number="35/2024/QH15",
                        issue_date="2024-06-27",
                        level="central",
                    )
                ]
            )
        ),
        encoding="utf-8",
    )
    rc = national_main(
        [
            "snapshot",
            "--data-dir",
            str(store.data_dir),
            "--coverage-run-id",
            run_id,
            "--reference-inventory",
            str(reference_path),
        ]
    )
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert rc == 0
    assert payload["snapshot_id"]
    assert payload["national_completeness"] == "complete"
    snapshot = store.get_snapshot(payload["snapshot_id"])
    assert snapshot is not None and snapshot["coverage_path"]
    coverage_file = store.data_dir / snapshot["coverage_path"]
    assert coverage_file.is_file()
    coverage_payload = json.loads(coverage_file.read_text(encoding="utf-8"))
    assert coverage_payload["national_completeness"] == "complete"
    snapshot_scope = coverage_payload["reference_inventory"]["scopes"]["snapshot"]
    assert snapshot_scope["snapshot_id"] == payload["snapshot_id"]
    assert snapshot_scope["revision_count"] == 1
    assert snapshot_scope["matched"] == 1


def test_quota_single_request_prioritizes_central_seed(
    tmp_path: Path,
) -> None:
    class DetailTransport:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        def request(
            self,
            method: str,
            url: str,
            *,
            json: dict[str, Any] | None = None,
            params: dict[str, Any] | None = None,
            **_: Any,
        ) -> RawResponse:
            self.calls.append(
                {"method": method, "url": url, "params": params, "json": json}
            )
            source_id = str((params or {}).get("docGUId") or "")
            body = {
                "success": True,
                "data": {
                    "docGUId": source_id,
                    "docIdentity": "37/2024/QH15"
                    if source_id == "seed-central"
                    else "134/2026/QĐ-UBND",
                    "docName": "Văn bản thử nghiệm",
                    "issueDate": "2024-06-27T00:00:00",
                    "effectDate": "2025-01-01T00:00:00",
                    "docGroup": {"docGroupName": "Văn bản pháp quy"},
                    "docType": {"docTypeName": "Luật"},
                    "effectStatus": {"effectStatusName": "Còn hiệu lực"},
                    "organs": [{"organName": "Quốc hội"}],
                    "fields": [{"fieldName": "Giao thông"}],
                    "docContent": "<p>Điều 1. Phạm vi</p><p>1. Nội dung.</p>",
                },
            }
            return RawResponse(
                status_code=200,
                headers={"content-type": "application/json; charset=utf-8"},
                body=json_codec.dumps(body, ensure_ascii=False).encode("utf-8"),
                url=url,
            )

    store = NationalStore(tmp_path)
    ingest_supplemental_records(
        store,
        [
            SourceRecord(
                source="phapluat.gov.vn",
                source_id="local-doc",
                document_number="134/2026/QĐ-UBND",
                issue_date=date(2026, 12, 14),
                title="Local",
                raw={},
            ),
            SourceRecord(
                source="phapluat.gov.vn",
                source_id="seed-central",
                document_number="37/2024/QH15",
                issue_date=date(2024, 6, 27),
                title="Central",
                raw={},
            ),
        ],
        discovery_kind="search",
        now=NOW,
    )
    transport = DetailTransport()
    authorization = LiveAuthorization(
        authorization_id="quota-test",
        source="phapluat.gov.vn",
        scope="single request test",
        approved_by="tester",
        approved_at=date(2026, 12, 15),
        allowed_hosts=frozenset({"phapluat.gov.vn"}),
        allowed_paths=frozenset({"/api/legal-documents/detail"}),
        max_requests=1,
    )
    portal = Portal(
        SourceConfig(),
        live=True,
        authorization=authorization,
        transport=transport,
        monotonic=lambda: 0.0,
        sleeper=lambda _: None,
        wall_clock=lambda: NOW.timestamp(),
    )
    with pytest.raises(SourceBlockedError, match="request_budget_exhausted"):
        fetch_documents(
            store,
            portal,
            ["local-doc", "seed-central"],
            only_pending=True,
            now=NOW,
        )
    assert len(transport.calls) == 1
    assert transport.calls[0]["params"]["docGUId"] == "seed-central"
    assert store.get_source_document("phapluat.gov.vn", "seed-central") is not None
    assert store.get_source_document("phapluat.gov.vn", "local-doc") is None
