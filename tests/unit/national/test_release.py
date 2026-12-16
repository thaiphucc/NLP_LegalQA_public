"""Unit tests for release manifests, backup/restore, config, and batch limits."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import sqlite3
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
    migrate_snapshots,
    migrate_snapshots_check,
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
    coverage_path: str | Path | None = None,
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
    store.create_snapshot(
        snapshot_id,
        [stored.revision_id],
        coverage_path=None if coverage_path is None else str(coverage_path),
    )
    return store, document, stored.revision_id, snapshot_id


def _canonical_sha256(payload: object) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _legacy_v1_snapshot(
    tmp_path: Path,
    *,
    drop_metadata_table: bool = False,
) -> tuple[NationalStore, str, bytes, bytes]:
    store, _, _, snapshot_id = _store_with_snapshot(tmp_path)
    current = build_manifest(store, snapshot_id, profile="fulltext")
    payload = {
        "manifest_version": 1,
        "snapshot_id": snapshot_id,
        "created_at": current["created_at"],
        "revisions": current["revisions"],
        "graph": current["graph"],
        "expected_counts": current["expected_counts"],
    }
    manifest_bytes = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    sha_bytes = (hashlib.sha256(manifest_bytes).hexdigest() + "\n").encode("utf-8")
    release_dir = store.releases_dir / snapshot_id
    release_dir.mkdir(parents=True, exist_ok=True)
    (release_dir / "manifest.json").write_bytes(manifest_bytes)
    (release_dir / "manifest.sha256").write_bytes(sha_bytes)
    with store.transaction() as connection:
        connection.execute(
            "DELETE FROM snapshot_revision_metadata WHERE snapshot_id = ?",
            (snapshot_id,),
        )
        connection.execute(
            "UPDATE snapshots SET metadata_hash = NULL WHERE snapshot_id = ?",
            (snapshot_id,),
        )
        if drop_metadata_table:
            connection.execute("DROP TABLE snapshot_revision_metadata")
    return store, snapshot_id, manifest_bytes, sha_bytes


def test_snapshot_creation_freezes_document_metadata(tmp_path: Path) -> None:
    store, document, revision_id, snapshot_id = _store_with_snapshot(tmp_path)

    rows = store.list_snapshot_revision_metadata(snapshot_id)
    assert len(rows) == 1
    row = rows[0]
    assert row["snapshot_id"] == snapshot_id
    assert row["revision_id"] == revision_id
    assert row["metadata_hash"] == _canonical_sha256(row["metadata"])
    assert row["metadata"]["document"]["title"] == "Luật Đường bộ"
    assert row["metadata"]["revision"]["revision_id"] == revision_id
    snapshot = store.get_snapshot(snapshot_id)
    assert snapshot is not None
    expected_snapshot_hash = _canonical_sha256(
        [
            {
                "revision_id": item["revision_id"],
                "metadata_hash": item["metadata_hash"],
            }
            for item in sorted(rows, key=lambda item: item["revision_id"])
        ]
    )
    assert snapshot["metadata_hash"] == expected_snapshot_hash

    second_snapshot_id = "snapshot-unit-2"
    store.create_snapshot(second_snapshot_id, [revision_id])
    second_rows = store.list_snapshot_revision_metadata(second_snapshot_id)
    assert second_rows[0]["metadata"] == row["metadata"]
    assert second_rows[0]["metadata_hash"] == row["metadata_hash"]
    assert store.get_snapshot(second_snapshot_id)["metadata_hash"] == snapshot["metadata_hash"]

    manifest = build_manifest(store, snapshot_id, profile="fulltext")
    assert manifest["manifest_version"] == 2
    assert manifest["metadata_hash"] == snapshot["metadata_hash"]
    assert manifest["graph"]["documents"][0]["title"] == "Luật Đường bộ"
    assert (
        manifest["graph"]["snapshot_documents"][0]["metadata_hash"]
        == row["metadata_hash"]
    )
    verify_manifest(store, manifest)

    document_id = row["document_id"]
    store.update_document_metadata(
        document_id,
        record=dataclasses.replace(
            document,
            title="Luật Đường bộ (đã sửa)",
            doc_group="Văn bản khác",
        ),
        normalized_number="35/2024/qh15",
    )
    updated_document = store.get_document(document_id)
    assert updated_document is not None
    assert updated_document["title"] == "Luật Đường bộ (đã sửa)"
    assert updated_document["doc_group"] == "Văn bản khác"

    assert store.list_snapshot_revision_metadata(snapshot_id) == rows
    manifest_after = build_manifest(store, snapshot_id, profile="fulltext")
    assert manifest_after == manifest
    verify_manifest(store, manifest_after)


def test_snapshot_coverage_copy_hash_and_tamper_detection(tmp_path: Path) -> None:
    original_coverage = tmp_path / "runs" / "run-1" / "coverage.json"
    original_coverage.parent.mkdir(parents=True, exist_ok=True)
    original_bytes = json.dumps(
        {"run_id": "run-1", "revisions": 1},
        ensure_ascii=False,
        sort_keys=True,
    ).encode("utf-8")
    original_coverage.write_bytes(original_bytes)

    store, _, _, snapshot_id = _store_with_snapshot(
        tmp_path,
        coverage_path="runs/run-1/coverage.json",
    )
    copied_path = store.releases_dir / snapshot_id / "coverage.json"
    assert copied_path.read_bytes() == original_bytes
    assert original_coverage.read_bytes() == original_bytes
    expected_sha = hashlib.sha256(original_bytes).hexdigest()

    snapshot = store.get_snapshot(snapshot_id)
    assert snapshot is not None
    assert snapshot["coverage_path"] == f"releases/{snapshot_id}/coverage.json"
    assert snapshot["coverage_sha256"] == expected_sha
    assert snapshot["metadata_hash"]

    manifest = build_manifest(store, snapshot_id, profile="fulltext")
    assert manifest["manifest_version"] == 2
    assert manifest["metadata_hash"] == snapshot["metadata_hash"]
    assert manifest["coverage_path"] == snapshot["coverage_path"]
    assert manifest["coverage_sha256"] == expected_sha
    verify_manifest(store, manifest)

    copied_path.write_bytes(original_bytes + b"\n")
    assert original_coverage.read_bytes() == original_bytes
    with pytest.raises(ReleaseManifestError, match="coverage"):
        verify_manifest(store, manifest)


def test_migrate_snapshots_readonly_check_backfill_and_artifacts(
    tmp_path: Path,
) -> None:
    check_store, check_snapshot_id, check_manifest_bytes, _ = _legacy_v1_snapshot(
        tmp_path / "check",
        drop_metadata_table=True,
    )
    with sqlite3.connect(check_store.catalog_path) as connection:
        tables_before = sorted(
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        )
        snapshot_before = connection.execute(
            "SELECT * FROM snapshots WHERE snapshot_id = ?",
            (check_snapshot_id,),
        ).fetchone()
        migrations_before = connection.execute(
            "SELECT version, applied_at FROM schema_migrations ORDER BY version"
        ).fetchall()
    assert "snapshot_revision_metadata" not in tables_before

    check = migrate_snapshots_check(check_store.data_dir)
    assert check["mode"] == "check"
    assert check["read_only"] is True
    assert check["snapshot_count"] == 1
    assert check["would_migrate"] == 1
    assert check["already_migrated"] == 0
    assert check["errors"] == []
    check_entry = check["snapshots"][0]
    assert check_entry["snapshot_id"] == check_snapshot_id
    assert check_entry["status"] == "would_migrate"
    assert check_entry["manifest_hash"] == hashlib.sha256(
        check_manifest_bytes
    ).hexdigest()
    assert check_entry["metadata_rows"] == 1
    assert len(check_entry["metadata_hash"]) == 64

    with sqlite3.connect(check_store.catalog_path) as connection:
        tables_after = sorted(
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        )
        snapshot_after = connection.execute(
            "SELECT * FROM snapshots WHERE snapshot_id = ?",
            (check_snapshot_id,),
        ).fetchone()
        migrations_after = connection.execute(
            "SELECT version, applied_at FROM schema_migrations ORDER BY version"
        ).fetchall()
    assert tables_after == tables_before
    assert "snapshot_revision_metadata" not in tables_after
    assert snapshot_after == snapshot_before
    assert migrations_after == migrations_before

    store, snapshot_id, manifest_bytes, sha_bytes = _legacy_v1_snapshot(
        tmp_path / "migrate"
    )
    pre_check = migrate_snapshots_check(store.data_dir)
    assert pre_check["would_migrate"] == 1
    result = migrate_snapshots(store)
    assert result["migrated"] == 1
    assert result["already_migrated"] == 0
    entry = result["snapshots"][0]
    assert entry["snapshot_id"] == snapshot_id
    assert entry["status"] == "migrated"
    assert entry["manifest_hash"] == hashlib.sha256(manifest_bytes).hexdigest()
    assert entry["metadata_rows"] == 1

    rows = store.list_snapshot_revision_metadata(snapshot_id)
    assert len(rows) == 1
    row = rows[0]
    assert row["metadata_hash"] == _canonical_sha256(row["metadata"])
    snapshot = store.get_snapshot(snapshot_id)
    assert snapshot is not None
    assert snapshot["metadata_hash"] == entry["metadata_hash"]
    assert snapshot["metadata_hash"] == _canonical_sha256(
        [
            {
                "revision_id": item["revision_id"],
                "metadata_hash": item["metadata_hash"],
            }
            for item in sorted(rows, key=lambda item: item["revision_id"])
        ]
    )
    assert snapshot["profile"] == "fulltext"
    release_dir = store.releases_dir / snapshot_id
    assert (release_dir / "manifest.json").read_bytes() == manifest_bytes
    assert (release_dir / "manifest.sha256").read_bytes() == sha_bytes

    migrated_manifest = build_manifest(store, snapshot_id, profile="fulltext")
    assert migrated_manifest["manifest_version"] == 2
    assert migrated_manifest["metadata_hash"] == snapshot["metadata_hash"]
    verify_manifest(store, migrated_manifest)

    rerun = migrate_snapshots(store)
    assert rerun["migrated"] == 0
    assert rerun["already_migrated"] == 1
    assert rerun["snapshots"][0]["status"] == "already_migrated"
    assert (release_dir / "manifest.json").read_bytes() == manifest_bytes
    assert (release_dir / "manifest.sha256").read_bytes() == sha_bytes
    post_check = migrate_snapshots_check(store.data_dir)
    assert post_check["would_migrate"] == 0
    assert post_check["already_migrated"] == 1
    assert post_check["errors"] == []

    tamper_store, tamper_snapshot_id, tampered_bytes, _ = _legacy_v1_snapshot(
        tmp_path / "tamper"
    )
    tamper_release_dir = tamper_store.releases_dir / tamper_snapshot_id
    (tamper_release_dir / "manifest.json").write_bytes(tampered_bytes + b" ")
    tampered_check = migrate_snapshots_check(tamper_store.data_dir)
    assert tampered_check["would_migrate"] == 0
    assert tampered_check["already_migrated"] == 0
    assert len(tampered_check["errors"]) == 1
    assert "manifest hash mismatch" in tampered_check["errors"][0]["error"]
    with pytest.raises(ReleaseManifestError, match="manifest hash mismatch"):
        migrate_snapshots(tamper_store)
    assert tamper_store.list_snapshot_revision_metadata(tamper_snapshot_id) == []
    tampered_snapshot = tamper_store.get_snapshot(tamper_snapshot_id)
    assert tampered_snapshot is not None
    assert tampered_snapshot["metadata_hash"] is None

    (tamper_release_dir / "manifest.json").write_bytes(tampered_bytes)
    (tamper_release_dir / "manifest.sha256").unlink()
    missing_check = migrate_snapshots_check(tamper_store.data_dir)
    assert missing_check["would_migrate"] == 0
    assert len(missing_check["errors"]) == 1
    assert "manifest files missing" in missing_check["errors"][0]["error"]
    with pytest.raises(ReleaseManifestError, match="manifest files missing"):
        migrate_snapshots(tamper_store)


def test_migrate_snapshots_replays_verified_manifest_to_graph(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import legal_scraper.national.release as release

    store, snapshot_id, manifest_bytes, _ = _legacy_v1_snapshot(
        tmp_path / "graph-migrate"
    )
    published: list[tuple[str, str, str, int]] = []

    class StubPublisher:
        def __init__(self, driver: object, store_id: str) -> None:
            assert store_id == "store-test"
            self.driver = driver

        def verify_store_identity(self) -> None:
            return None

        def publish_manifest(
            self,
            manifest: dict[str, object],
            manifest_hash: str,
            *,
            profile: str = "fulltext",
            interrupt_after: str | None = None,
            now: object = None,
        ) -> dict[str, object]:
            published.append(
                (
                    str(manifest["snapshot_id"]),
                    manifest_hash,
                    profile,
                    int(manifest["manifest_version"]),
                )
            )
            return {
                "status": "ready",
                "profile": profile,
                "manifest_hash": manifest_hash,
                "snapshot_id": manifest["snapshot_id"],
            }

    monkeypatch.setattr(release, "GraphPublisher", StubPublisher)
    expected_hash = hashlib.sha256(manifest_bytes).hexdigest()
    result = migrate_snapshots(
        store,
        driver=object(),
        store_id="store-test",
    )

    assert result["migrated"] == 1
    assert result["graph_migrated"] == 1
    entry = result["snapshots"][0]
    assert entry["snapshot_id"] == snapshot_id
    assert entry["graph"]["status"] == "ready"
    assert published == [(snapshot_id, expected_hash, "fulltext", 1)]

    rerun = migrate_snapshots(
        store,
        driver=object(),
        store_id="store-test",
    )
    assert rerun["migrated"] == 0
    assert rerun["already_migrated"] == 1
    assert rerun["graph_migrated"] == 1
    assert published[-1] == (snapshot_id, expected_hash, "fulltext", 1)
    assert (store.releases_dir / snapshot_id / "manifest.json").read_bytes() == manifest_bytes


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


def test_publish_ready_snapshot_with_missing_artifact_fails_without_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import legal_scraper.national.release as release

    publish_calls: list[tuple[object, object]] = []
    build_calls: list[object] = []
    write_calls: list[object] = []

    class StubPublisher:
        def __init__(self, driver: object, store_id: str) -> None:
            self.driver = driver
            self.store_id = store_id

        def verify_store_identity(self) -> None:
            return None

        def publish_manifest(self, *args: object, **kwargs: object) -> object:
            publish_calls.append((args, kwargs))
            return None

    def fail_build(*args: object, **kwargs: object) -> object:
        build_calls.append((args, kwargs))
        raise AssertionError("build_manifest must not be called")

    def fail_write(*args: object, **kwargs: object) -> object:
        write_calls.append((args, kwargs))
        raise AssertionError("write_manifest must not be called")

    monkeypatch.setattr(release, "GraphPublisher", StubPublisher)
    monkeypatch.setattr(release, "build_manifest", fail_build)
    monkeypatch.setattr(release, "write_manifest", fail_write)

    for case_name, make_json, make_sha in (
        ("missing_both", False, False),
        ("only_json", True, False),
        ("only_sha", False, True),
    ):
        store, _, _, snapshot_id = _store_with_snapshot(tmp_path / case_name)
        release_dir = store.releases_dir / snapshot_id
        release_dir.mkdir(parents=True, exist_ok=True)
        if make_json:
            (release_dir / "manifest.json").write_bytes(b"{}\n")
        if make_sha:
            (release_dir / "manifest.sha256").write_text(
                "0" * 64 + "\n",
                encoding="utf-8",
            )

        with pytest.raises(ReleaseManifestError, match="manifest files missing"):
            release.publish(
                snapshot_id,
                store=store,
                driver=object(),
                store_id="stub-store",
            )

        assert publish_calls == []
        assert build_calls == []
        assert write_calls == []
        snapshot = store.get_snapshot(snapshot_id)
        assert snapshot is not None
        assert snapshot["status"] == "ready"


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
