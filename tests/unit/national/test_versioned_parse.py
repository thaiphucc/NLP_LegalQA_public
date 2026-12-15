"""Versioned parsed revisions, reparse immutability, and change extraction wiring."""

from __future__ import annotations

import hashlib
import json
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

import legal_scraper.national.parse as parse_module
from legal_scraper.national.changes import extract_changes, persist_changes
from legal_scraper.national.documents import SourceDocument, store_document
from legal_scraper.national.parse import parse_document as parse_document_fn
from legal_scraper.national.parse import (
    PARSER_VERSION,
    parse_document,
    parse_revision_id_for,
    store_parsed_document,
)
from legal_scraper.national.evidence import citation_for
from legal_scraper.national.release import build_manifest, verify_manifest
from legal_scraper.national.store import NationalStore
from legal_scraper.national.sync import (
    current_parsed_revision_ids,
    parse_pending_documents,
    reparse_stored_documents,
    sync_documents,
)


def _document(content_html: str, *, source_id: str) -> SourceDocument:
    return SourceDocument(
        source="phapluat.gov.vn",
        source_id=source_id,
        document_number="37/2024/QH15",
        title="Luật sửa đổi thử nghiệm",
        issue_date=date(2024, 6, 27),
        effect_date=date(2025, 1, 1),
        doc_group="Văn bản quy phạm pháp luật",
        doc_type="Luật",
        effect_status="Còn hiệu lực",
        organs=("UBND Tỉnh Thái Nguyên",),
        fields=("Đấu giá tài sản",),
        content_html=content_html,
        raw_metadata={"docGUId": source_id},
        source_url=f"https://phapluat.gov.vn/api/legal-documents/detail?docGUId={source_id}&tabName=noidung",
        readable_url=f"https://phapluat.gov.vn/legal-documents/{source_id}",
        fetched_at=datetime(2026, 12, 15, tzinfo=timezone.utc),
    )


def test_reparse_preserves_old_snapshot_manifest_spans_and_object(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = NationalStore(tmp_path)
    document = _document(
        """
        <p>Điều 1. Phạm vi điều chỉnh</p>
        <p>1. Nội dung ban đầu.</p>
        """,
        source_id="versioned-1",
    )
    now = datetime(2026, 12, 15, tzinfo=timezone.utc)
    stored = store_document(store, document, now=now)
    monkeypatch.setattr(parse_module, "PARSER_VERSION", "vi-legal-parser-v1")
    parsed_v1 = parse_document(
        document,
        document_id=stored.document_id,
        revision_id=stored.revision_id,
    )
    store_parsed_document(
        store,
        parsed_v1,
        legal_revision_id=stored.revision_id,
        now=now,
    )
    old_hash = store.get_parsed_revision(stored.revision_id)["parsed_hash"]
    old_spans = store.list_spans(stored.revision_id)
    old_object_path = store.data_dir / store.get_parsed_revision(stored.revision_id)["object_path"]
    old_object_bytes = old_object_path.read_bytes()
    store.create_snapshot("old-snap", [stored.revision_id], now=now)
    old_manifest = build_manifest(store, "old-snap")
    verify_manifest(store, old_manifest)

    monkeypatch.setattr(parse_module, "PARSER_VERSION", PARSER_VERSION)
    summary = reparse_stored_documents(store, now=now)

    assert summary["reparsed"] == 1
    assert summary["errors"] == []
    preserved = store.get_parsed_revision(stored.revision_id)
    assert preserved is not None
    assert preserved["parsed_hash"] == old_hash
    assert store.list_spans(stored.revision_id) == old_spans
    assert old_object_path.read_bytes() == old_object_bytes
    assert store.list_snapshot_revisions("old-snap") == [stored.revision_id]
    # The old snapshot manifest must still verify against intact old spans/objects.
    verify_manifest(store, old_manifest)

    active = store.get_active_parsed_revision(stored.revision_id)
    assert active is not None
    assert active["parser_version"] == PARSER_VERSION
    assert active["revision_id"] != stored.revision_id
    assert active["legal_revision_id"] == stored.revision_id
    assert current_parsed_revision_ids(store) == [active["revision_id"]]

    store.create_snapshot(
        "new-snap",
        current_parsed_revision_ids(store),
        now=now,
    )
    new_manifest = build_manifest(store, "new-snap")
    verify_manifest(store, new_manifest)
    assert new_manifest["revisions"][0]["revision_id"] == active["revision_id"]
    assert new_manifest["revisions"][0]["legal_revision_id"] == stored.revision_id

    new_span = next(
        span
        for span in store.list_spans(active["revision_id"])
        if span["kind"] == "article" and not span["review_required"]
    )
    old_span = next(
        span for span in old_spans if span["kind"] == "article" and not span["review_required"]
    )
    assert citation_for(new_span["span_id"], "new-snap", store=store).status == "valid"
    assert citation_for(old_span["span_id"], "old-snap", store=store).status == "valid"

    scoped_document = store.get_document(stored.document_id)
    assert scoped_document is not None
    assert scoped_document["jurisdiction"] == "Thái Nguyên"
    assert scoped_document["level"] == "local"
    assert [row["region_code"] for row in store.get_document_regions(stored.document_id)] == [
        "Thái Nguyên"
    ]
    legal_rev = store.get_legal_revision(stored.revision_id)
    assert legal_rev is not None
    assert legal_rev["legal_content_hash"] == document.legal_content_hash
    assert active["legal_content_hash"] == legal_rev["legal_content_hash"]


def test_parse_pending_with_existing_snapshot_preserves_old_spans_and_hash(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = NationalStore(tmp_path)
    document = _document(
        "<p>Điều 1. Phạm vi điều chỉnh</p><p>1. Nội dung ban đầu.</p>",
        source_id="pending-versioned-1",
    )
    now = datetime(2026, 12, 15, tzinfo=timezone.utc)
    stored = store_document(store, document, now=now)
    monkeypatch.setattr(parse_module, "PARSER_VERSION", "vi-legal-parser-v1")
    parsed_v1 = parse_document_fn(
        document,
        document_id=stored.document_id,
        revision_id=stored.revision_id,
    )
    store_parsed_document(
        store,
        parsed_v1,
        legal_revision_id=stored.revision_id,
        now=now,
    )
    old_hash = store.get_parsed_revision(stored.revision_id)["parsed_hash"]
    old_spans = store.list_spans(stored.revision_id)
    store.create_snapshot("old-pending-snap", [stored.revision_id], now=now)
    store.update_stage_status(
        document.source,
        document.source_id,
        stage="parse",
        status="failed",
        now=now,
    )

    monkeypatch.setattr(parse_module, "PARSER_VERSION", PARSER_VERSION)
    result = parse_pending_documents(store, source=document.source, now=now)

    assert result["errors"] == []
    assert result["parsed"] == 1
    assert store.get_parsed_revision(stored.revision_id)["parsed_hash"] == old_hash
    assert store.list_spans(stored.revision_id) == old_spans
    active = store.get_active_parsed_revision(stored.revision_id)
    assert active is not None
    assert active["revision_id"] != stored.revision_id
    assert current_parsed_revision_ids(store) == [active["revision_id"]]


def test_update_scope_local_to_central_clears_regions_and_manifest(tmp_path: Path) -> None:
    store = NationalStore(tmp_path)
    document = _document(
        "<p>Điều 1. Phạm vi điều chỉnh</p><p>Nội dung.</p>",
        source_id="scope-clear-1",
    )
    now = datetime(2026, 12, 15, tzinfo=timezone.utc)
    stored = store_document(store, document, now=now)
    parsed = parse_document(
        document,
        document_id=stored.document_id,
        revision_id=stored.revision_id,
    )
    store_parsed_document(
        store,
        parsed,
        legal_revision_id=stored.revision_id,
        now=now,
    )

    store.update_document_scope(
        stored.document_id,
        jurisdiction="Thành phố Hồ Chí Minh",
        level="local",
        region_codes=("Quận 7",),
        now=now,
    )
    store.create_snapshot("scope-snap-a", [stored.revision_id], now=now)
    manifest_a = build_manifest(store, "scope-snap-a")

    store.update_document_scope(
        stored.document_id,
        jurisdiction="Thành phố Hồ Chí Minh",
        level="local",
        region_codes=("Quận 6",),
        now=now,
    )
    store.create_snapshot("scope-snap-b", [stored.revision_id], now=now)
    manifest_b = build_manifest(store, "scope-snap-b")

    store.update_document_scope(
        stored.document_id,
        jurisdiction=None,
        level="central",
        region_codes=(),
        now=now,
    )
    assert store.get_document(stored.document_id)["level"] == "central"
    assert store.get_document(stored.document_id)["jurisdiction"] is None
    assert store.get_legal_revision(stored.revision_id)["jurisdiction"] is None
    assert store.get_document_regions(stored.document_id) == []
    assert store.get_legal_revision(stored.revision_id)["regions_json"] == "[]"
    store.create_snapshot("scope-snap-c", [stored.revision_id], now=now)
    manifest_c = build_manifest(store, "scope-snap-c")

    expectations = {
        "scope-snap-a": (manifest_a, ["Quận 7"]),
        "scope-snap-b": (manifest_b, ["Quận 6"]),
        "scope-snap-c": (manifest_c, []),
    }
    assert len({item[0]["metadata_hash"] for item in expectations.values()}) == 3
    for snapshot_id, (manifest, expected_regions) in expectations.items():
        verify_manifest(store, manifest)
        graph = manifest["graph"]
        assert [row["region_code"] for row in graph["regions"]] == expected_regions
        snapshot_documents = graph["snapshot_documents"]
        assert len(snapshot_documents) == 1
        snapshot_document = snapshot_documents[0]
        assert snapshot_document["snapshot_id"] == snapshot_id
        assert snapshot_document["revision_id"] == stored.revision_id
        assert snapshot_document["document_id"] == stored.document_id
        assert snapshot_document["display_label"] == document.title
        assert json.loads(snapshot_document["regions_json"]) == expected_regions

        document_region_edges = graph["edges"]["document_region"]
        revision_region_edges = graph["edges"]["revision_region"]
        assert len(document_region_edges) == len(expected_regions)
        assert len(revision_region_edges) == len(expected_regions)
        expected_region_keys = {row["region_key"] for row in graph["regions"]}
        assert {
            edge["region_key"] for edge in document_region_edges
        } == expected_region_keys
        assert {
            edge["region_key"] for edge in revision_region_edges
        } == expected_region_keys
        assert len(graph["edges"]["snapshot_document"]) == 1
        assert len(graph["edges"]["snapshot_document_revision"]) == 1
        assert len(graph["edges"]["snapshot_document_document"]) == 1
        assert manifest["expected_counts"]["snapshot_documents"] == 1
        assert manifest["expected_counts"]["relationships"]["snapshot_document"] == 1
        assert (
            manifest["expected_counts"]["relationships"]["snapshot_document_revision"]
            == 1
        )
        assert (
            manifest["expected_counts"]["relationships"]["snapshot_document_document"]
            == 1
        )
        assert (
            manifest["expected_counts"]["relationships"]["document_region"]
            == len(expected_regions)
        )
        assert (
            manifest["expected_counts"]["relationships"]["revision_region"]
            == len(expected_regions)
        )

        frozen_rows = store.list_snapshot_revision_metadata(snapshot_id)
        assert len(frozen_rows) == 1
        frozen = frozen_rows[0]["metadata"]
        assert frozen["revision"]["regions"] == expected_regions
        assert [
            row["region_code"] for row in frozen["collections"]["regions"]
        ] == expected_regions

    assert manifest_a["revisions"][0]["level"] == "local"
    assert manifest_b["revisions"][0]["level"] == "local"
    assert manifest_c["revisions"][0]["level"] == "central"
    assert manifest_c["revisions"][0]["regions_json"] == "[]"
    assert manifest_a["graph"]["edges"]["document_region"] == [
        {
            "document_id": stored.document_id,
            "region_key": (
                f"{stored.document_id}:Quận 7:"
                f"{manifest_a['graph']['regions'][0]['valid_from']}"
            ),
        }
    ]
    assert manifest_b["graph"]["edges"]["document_region"] == [
        {
            "document_id": stored.document_id,
            "region_key": (
                f"{stored.document_id}:Quận 6:"
                f"{manifest_b['graph']['regions'][0]['valid_from']}"
            ),
        }
    ]

    assert build_manifest(store, "scope-snap-a") == manifest_a
    assert build_manifest(store, "scope-snap-b") == manifest_b
    assert build_manifest(store, "scope-snap-c") == manifest_c


def _annex_fixture_document() -> SourceDocument:
    fixture_path = (
        Path(__file__).resolve().parents[2] / "fixtures" / "national" / "tt_bnv_04_2024.json"
    )
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    return SourceDocument(
        source=fixture["source"],
        source_id=fixture["source_id"],
        document_number=fixture["document_number"],
        title=fixture["title"],
        issue_date=date.fromisoformat(fixture["issue_date"]),
        effect_date=date.fromisoformat(fixture["effect_date"]),
        expire_date=fixture["expire_date"],
        doc_group=fixture["doc_group"],
        doc_type=fixture["doc_type"],
        effect_status=fixture["effect_status"],
        organs=tuple(fixture["organs"]),
        fields=tuple(fixture["fields"]),
        regions=tuple(fixture["regions"]),
        content_text=fixture["content_text"],
        raw_metadata={"docGUId": fixture["source_id"]},
        source_url="https://phapluat.gov.vn/api/legal-documents/detail?docGUId=168255&tabName=noidung",
        readable_url="https://phapluat.gov.vn/legal-documents/168255",
        fetched_at=datetime(2026, 12, 15, 8, 0, tzinfo=timezone.utc),
    )


def test_reparse_annex_fixture_preserves_legal_hash_and_old_objects_without_extra_candidates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = NationalStore(tmp_path)
    document = _annex_fixture_document()
    now = datetime(2026, 12, 15, tzinfo=timezone.utc)
    stored = store_document(store, document, now=now)
    legal_hash = store.get_legal_revision(stored.revision_id)["legal_content_hash"]

    monkeypatch.setattr(parse_module, "PARSER_VERSION", "vi-legal-parser-v1")
    parsed_v1 = parse_document_fn(
        document,
        document_id=stored.document_id,
        revision_id=stored.revision_id,
    )
    store_parsed_document(
        store,
        parsed_v1,
        legal_revision_id=stored.revision_id,
        now=now,
    )
    old_v1_id = stored.revision_id

    monkeypatch.setattr(parse_module, "PARSER_VERSION", "vi-legal-parser-v2")
    old_v2_id = parse_revision_id_for(stored.revision_id, "vi-legal-parser-v2")
    parsed_v2 = parse_document_fn(
        document,
        document_id=stored.document_id,
        revision_id=old_v2_id,
    )
    store_parsed_document(
        store,
        parsed_v2,
        legal_revision_id=stored.revision_id,
        now=now,
    )
    persist_changes(store, extract_changes(parsed_v2), now=now)
    old_paths = {}
    for old_id in (old_v1_id, old_v2_id):
        row = store.get_parsed_revision(old_id)
        assert row is not None
        path = store.data_dir / row["object_path"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row["parsed_hash"]
        old_paths[old_id] = (path, row["parsed_hash"])

    monkeypatch.setattr(parse_module, "PARSER_VERSION", PARSER_VERSION)
    first = reparse_stored_documents(store, now=now)
    assert first["errors"] == []
    assert first["reparsed"] == 1
    active = store.get_active_parsed_revision(stored.revision_id)
    assert active is not None
    assert active["parser_version"] == PARSER_VERSION
    assert active["revision_id"] not in {old_v1_id, old_v2_id}
    assert store.get_legal_revision(stored.revision_id)["legal_content_hash"] == legal_hash
    for old_id, (path, parsed_hash) in old_paths.items():
        assert path.exists()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == parsed_hash
        assert store.get_parsed_revision(old_id)["parsed_hash"] == parsed_hash
    active_spans = store.list_spans(active["revision_id"])
    assert not [span for span in active_spans if span["review_reason"] == "orphan_clause"]
    assert len([span for span in active_spans if span["kind"] == "annex_note"]) == 11
    assert len([span for span in active_spans if span["kind"] == "table"]) == 3

    candidates_after_first = store.list_change_candidates()
    current_after_first = store.list_current_parsed_revisions()
    second = reparse_stored_documents(store, now=now)
    assert second["errors"] == []
    assert second["reparsed"] == 0
    assert store.list_change_candidates() == candidates_after_first
    assert store.list_current_parsed_revisions() == current_after_first
    assert store.get_active_parsed_revision(stored.revision_id)["revision_id"] == active["revision_id"]


def test_sync_persists_change_candidates_into_review_queue(tmp_path: Path) -> None:
    store = NationalStore(tmp_path)
    document = _document(
        """
        <p>Điều 1. Sửa đổi, bổ sung khoản 2 Điều 3 của Luật số 01/2016/QH14 như sau:</p>
        <p>"2. Nội dung sửa đổi.".</p>
        <p>Điều 2. Hiệu lực thi hành</p>
        <p>Luật này có hiệu lực từ ngày 01/01/2025.</p>
        """,
        source_id="changes-1",
    )
    now = datetime(2026, 12, 15, tzinfo=timezone.utc)
    batch = sync_documents(store, [document], now=now)

    assert batch.errors == ()
    candidates = store.list_change_candidates()
    assert candidates
    candidate = next(
        item for item in candidates if item["change_type"] in {"amends", "supplements"}
    )
    assert candidate["source_revision_id"] == batch.results[0].revision_id
    assert candidate["target_article"] == "3"
    assert candidate["evidence_text"]


def test_reparse_rolls_back_parsed_activation_and_candidates_on_persist_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = NationalStore(tmp_path)
    document = _document(
        """
        <p>Điều 1. Sửa đổi Điều 3 của Luật số 01/2024/QH15</p>
        <p>1. Sửa đổi Điều 3 như sau:</p>
        <p>"Nội dung sửa đổi."</p>
        <p>Điều 2. Hiệu lực thi hành</p>
        <p>Luật này có hiệu lực từ ngày 01/01/2025.</p>
        """,
        source_id="atomic-reparse-1",
    )
    now = datetime(2026, 12, 15, tzinfo=timezone.utc)
    stored = store_document(store, document, now=now)
    monkeypatch.setattr(parse_module, "PARSER_VERSION", "vi-legal-parser-v2")
    old_parsed = parse_document_fn(
        document,
        document_id=stored.document_id,
        revision_id=stored.revision_id,
    )
    store_parsed_document(
        store,
        old_parsed,
        legal_revision_id=stored.revision_id,
        now=now,
    )
    old_active = store.get_active_parsed_revision(stored.revision_id)
    assert old_active is not None
    old_active_id = old_active["revision_id"]
    old_spans = store.list_spans(old_active_id)
    old_candidates = store.list_change_candidates()

    monkeypatch.setattr(parse_module, "PARSER_VERSION", PARSER_VERSION)
    original_save_candidates = NationalStore._save_change_candidates_in_tx

    def fail_save_candidates(self, connection, items, timestamp):
        raise RuntimeError("simulated candidate persistence failure")

    monkeypatch.setattr(
        NationalStore,
        "_save_change_candidates_in_tx",
        fail_save_candidates,
    )
    failed = reparse_stored_documents(store, now=now)
    assert len(failed["errors"]) == 1
    assert failed["reparsed"] == 0
    active_after_failure = store.get_active_parsed_revision(stored.revision_id)
    assert active_after_failure is not None
    assert active_after_failure["revision_id"] == old_active_id
    assert active_after_failure["parser_version"] == "vi-legal-parser-v2"
    assert store.list_spans(old_active_id) == old_spans
    assert store.list_change_candidates() == old_candidates

    monkeypatch.setattr(
        NationalStore,
        "_save_change_candidates_in_tx",
        original_save_candidates,
    )
    succeeded = reparse_stored_documents(store, now=now)
    assert succeeded["errors"] == []
    assert succeeded["reparsed"] == 1
    active_after_success = store.get_active_parsed_revision(stored.revision_id)
    assert active_after_success is not None
    assert active_after_success["parser_version"] == PARSER_VERSION
    assert active_after_success["revision_id"] != old_active_id
    assert store.list_change_candidates()
    again = reparse_stored_documents(store, now=now)
    assert again["reparsed"] == 0
    assert again["errors"] == []
