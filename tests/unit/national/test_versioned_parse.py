"""Versioned parsed revisions, reparse immutability, and change extraction wiring."""

from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path

import pytest

import legal_scraper.national.parse as parse_module
from legal_scraper.national.documents import SourceDocument, store_document
from legal_scraper.national.parse import parse_document as parse_document_fn
from legal_scraper.national.parse import (
    PARSER_VERSION,
    parse_document,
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
        jurisdiction="Thái Nguyên",
        level="local",
        region_codes=("Thái Nguyên",),
        now=now,
    )
    store.create_snapshot("scope-snap", [stored.revision_id], now=now)
    before = build_manifest(store, "scope-snap")
    assert before["graph"]["regions"]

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
    after = build_manifest(store, "scope-snap")
    assert after["graph"]["regions"] == []
    assert not [
        edge
        for edge in after["graph"]["edges"]["document_region"]
        if edge["document_id"] == stored.document_id
    ]
    assert not [
        edge
        for edge in after["graph"]["edges"]["revision_region"]
        if edge["revision_id"] == stored.revision_id
    ]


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
