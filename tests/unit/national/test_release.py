"""Unit tests for release manifests, backup/restore, config, and batch limits."""

from __future__ import annotations

import dataclasses
import json
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from legal_scraper.national.documents import SourceDocument, store_document
from legal_scraper.national.evidence import citation_for
from legal_scraper.national.graph import (
    GraphConfigError,
    iter_batches,
    load_national_config,
)
from legal_scraper.national.parse import parse_document, store_parsed_document
from legal_scraper.national.release import (
    BackupIntegrityError,
    ReleaseManifestError,
    build_manifest,
    create_backup,
    load_manifest,
    restore_backup,
    verify_backup,
    verify_manifest,
    write_manifest,
)
from legal_scraper.national.store import NationalStore


def _document(content: str, *, source_id: str = "release-doc-1") -> SourceDocument:
    return SourceDocument(
        source="phapluat.gov.vn",
        source_id=source_id,
        document_number="35/2024/QH15",
        title="Luật Đường bộ",
        issue_date=date(2024, 11, 29),
        effect_date=date(2025, 1, 1),
        doc_group="Văn bản pháp quy",
        doc_type="Luật",
        effect_status="Còn hiệu lực",
        organs=("Quốc hội",),
        fields=("Giao thông",),
        content_html=content,
        raw_metadata={"docGUId": source_id},
        source_url="https://phapluat.gov.vn/api/legal-documents/detail?docGUId=1&tabName=noidung",
        readable_url="https://phapluat.gov.vn/legal-documents/1",
        fetched_at=datetime(2026, 12, 15, tzinfo=timezone.utc),
    )


def _store_with_snapshot(
    tmp_path: Path,
    *,
    missing_parent: bool = False,
) -> tuple[NationalStore, SourceDocument, str, str]:
    store = NationalStore(tmp_path)
    document = _document("<p>Điều 1. Phạm vi</p><p>Nội dung gốc.</p>")
    stored = store_document(store, document)
    parsed = parse_document(
        document,
        document_id=stored.document_id,
        revision_id=stored.revision_id,
    )
    if missing_parent:
        article = next(span for span in parsed.spans if span.kind == "article")
        extra = dataclasses.replace(
            article,
            span_id="span_missing_parent_unit",
            kind="point",
            label="z",
            structural_path="main/article:1/point:z",
            parent_span_id="missing-parent-unit",
            occurrence=1,
        )
        parsed = dataclasses.replace(parsed, spans=parsed.spans + (extra,))
    store_parsed_document(store, parsed)
    snapshot_id = "snapshot-unit-1"
    store.create_snapshot(snapshot_id, [stored.revision_id])
    return store, document, stored.revision_id, snapshot_id


def test_manifest_is_immutable_and_verifies_objects_and_counts(tmp_path: Path) -> None:
    store, _, revision_id, snapshot_id = _store_with_snapshot(tmp_path)

    manifest = build_manifest(store, snapshot_id, profile="fulltext")
    verify_manifest(store, manifest)
    first = write_manifest(store, manifest)
    second = write_manifest(store, manifest)

    assert first.manifest_hash == second.manifest_hash
    assert first.path.exists()
    assert first.path.parent == store.releases_dir / snapshot_id
    assert manifest["revisions"][0]["revision_id"] == revision_id
    assert manifest["expected_counts"]["revisions"] == 1
    assert manifest["expected_counts"]["provisions"] == len(manifest["graph"]["provisions"])
    loaded = load_manifest(store, snapshot_id)
    assert loaded.manifest_hash == first.manifest_hash
    assert loaded.payload == manifest

    original = first.path.read_text(encoding="utf-8")
    first.path.write_text(original + " ", encoding="utf-8")
    with pytest.raises(ReleaseManifestError):
        load_manifest(store, snapshot_id)


def test_manifest_records_missing_parent_as_unresolved_not_edge(tmp_path: Path) -> None:
    store, _, revision_id, snapshot_id = _store_with_snapshot(tmp_path, missing_parent=True)

    manifest = build_manifest(store, snapshot_id)

    edges = manifest["graph"]["edges"]["provision_parent"]
    assert all(edge["parent_provision_id"] != "missing-parent-unit" for edge in edges)
    unresolved = manifest["graph"]["unresolved_references"]
    assert len(unresolved) == 1
    assert unresolved[0]["source_revision_id"] == revision_id
    assert unresolved[0]["target_id"] == "missing-parent-unit"
    assert unresolved[0]["reason"] == "missing_parent_provision"
    assert manifest["expected_counts"]["unresolved_references"] == 1


def test_backup_restore_preserves_objects_manifests_and_citations(tmp_path: Path) -> None:
    store, _, revision_id, snapshot_id = _store_with_snapshot(tmp_path / "source")
    manifest = build_manifest(store, snapshot_id)
    artifact = write_manifest(store, manifest)
    backup_dir = tmp_path / "backup"

    report = create_backup(store, backup_dir)
    summary = verify_backup(backup_dir)
    restored = restore_backup(backup_dir, tmp_path / "restored")

    assert report.file_count == summary["file_count"]
    assert report.total_bytes == summary["total_bytes"]
    restored_artifact = load_manifest(restored, snapshot_id)
    assert restored_artifact.manifest_hash == artifact.manifest_hash
    span = restored.list_spans(revision_id)[0]
    original_citation = citation_for(span["span_id"], snapshot_id, store=store)
    restored_citation = citation_for(span["span_id"], snapshot_id, store=restored)
    assert original_citation.status == "valid"
    assert restored_citation.status == "valid"
    assert restored_citation.quote == original_citation.quote
    assert restored_citation.legal_content_hash == original_citation.legal_content_hash

    tamper_target = next((backup_dir / "objects" / "legal").iterdir())
    tamper_target.write_text("tampered", encoding="utf-8")
    with pytest.raises(BackupIntegrityError):
        verify_backup(backup_dir)


def test_batch_splitter_respects_row_and_byte_limits() -> None:
    rows = [{"index": index, "text": "x" * 100} for index in range(25)]
    batches = list(iter_batches(rows, max_rows=10, max_bytes=600))

    assert sum(len(batch) for batch in batches) == 25
    assert all(len(batch) <= 10 for batch in batches)
    assert all(
        sum(len(json.dumps(row, sort_keys=True, separators=(",", ":")).encode("utf-8")) for row in batch)
        <= 600
        for batch in batches
    )
    assert [row for batch in batches for row in batch] == rows


def test_national_config_requires_national_env_and_hides_password(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("NEO4J_URI", "bolt://localhost:7687")
    monkeypatch.setenv("NEO4J_PASSWORD", "old-secret")
    for name in ("NATIONAL_NEO4J_URI", "NATIONAL_NEO4J_AUTH_FILE", "NATIONAL_STORE_ID"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(GraphConfigError):
        load_national_config()

    auth_file = tmp_path / "neo4j_auth.txt"
    auth_file.write_text("neo4j/unit-test-secret\n", encoding="utf-8")
    monkeypatch.setenv("NATIONAL_NEO4J_URI", "bolt://127.0.0.1:7689")
    monkeypatch.setenv("NATIONAL_NEO4J_AUTH_FILE", str(auth_file))
    monkeypatch.setenv("NATIONAL_STORE_ID", "legalqa-national-test")
    config = load_national_config()

    assert config.uri == "bolt://127.0.0.1:7689"
    assert config.user == "neo4j"
    assert config.store_id == "legalqa-national-test"
    assert "unit-test-secret" not in repr(config)
    assert "unit-test-secret" not in str(config)
