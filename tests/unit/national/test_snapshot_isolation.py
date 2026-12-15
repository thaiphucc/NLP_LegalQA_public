"""Snapshot metadata isolation, active pointer, activation guards, and vector pinning."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import pytest
from fastapi.testclient import TestClient

from _search_helpers import LocalSearchBackend, make_source_document, persist_document
from legal_scraper.national.answers import latest_ready_snapshot
from legal_scraper.national.api import create_app
from legal_scraper.national.release import (
    ReleaseManifestError,
    activate_snapshot,
    build_manifest,
    verify_manifest,
    write_manifest,
)
from legal_scraper.national.search import search
from legal_scraper.national.store import NationalStore
from legal_scraper.national.vectors import (
    EmbeddingSpec,
    build_vector_index,
    snapshot_embedding_spec,
)


def _assert_snapshot_metadata(
    backend: LocalSearchBackend,
    snapshot_id: str,
    document_id: str,
    *,
    regions: tuple[str, ...],
    jurisdiction: str | None,
    document_number: str = "14/2024/QĐ-UBND",
) -> None:
    records = backend.passages_for_documents(snapshot_id, [document_id], limit=100)
    assert records
    for record in records:
        assert record.snapshot_id == snapshot_id
        assert record.document_number == document_number
        assert record.regions == regions
        assert record.jurisdiction == jurisdiction

    results = search(
        "trật tự đô thị",
        snapshot_id=snapshot_id,
        backend=backend,
        store=backend.store,
    )
    assert results
    for evidence in results:
        assert evidence.snapshot_id == snapshot_id
        assert evidence.document_number == document_number
        assert evidence.regions == regions
        assert evidence.jurisdiction == jurisdiction


def test_frozen_metadata_isolates_scope_across_snapshots_for_same_revision(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    now = datetime(2026, 12, 15, tzinfo=timezone.utc)
    document = make_source_document(
        """
        <p>Điều 1. Phạm vi điều chỉnh</p>
        <p>Quy định về trật tự đô thị tại địa phương.</p>
        """,
        source_id="snapshot-scope-1",
        document_number="14/2024/QĐ-UBND",
        title="Quy định về trật tự đô thị",
    )
    document_id, revision_id, _ = persist_document(store, document)

    store.update_document_scope(
        document_id,
        jurisdiction="Thành phố Hồ Chí Minh",
        level="local",
        region_codes=("Quận 7",),
        now=now,
    )
    store.create_snapshot("snap-a", [revision_id], now=now)

    store.update_document_scope(
        document_id,
        jurisdiction="Thành phố Hồ Chí Minh",
        level="local",
        region_codes=("Quận 6",),
        now=now,
    )
    store.create_snapshot("snap-b", [revision_id], now=now)

    store.update_document_scope(
        document_id,
        jurisdiction=None,
        level="central",
        region_codes=(),
        now=now,
    )
    store.create_snapshot("snap-c", [revision_id], now=now)

    expected = {
        "snap-a": (("Quận 7",), "Thành phố Hồ Chí Minh"),
        "snap-b": (("Quận 6",), "Thành phố Hồ Chí Minh"),
        "snap-c": ((), None),
    }
    assert len(
        {
            store.get_snapshot(snapshot_id)["metadata_hash"]
            for snapshot_id in expected
        }
    ) == 3

    # Mutating the live catalog afterwards must not leak into older snapshots.
    store.update_document_scope(
        document_id,
        jurisdiction="Tỉnh Bình Dương",
        level="local",
        region_codes=("Thành phố Thủ Dầu Một",),
        now=now,
    )
    backend = LocalSearchBackend(store)
    for snapshot_id, (regions, jurisdiction) in expected.items():
        _assert_snapshot_metadata(
            backend,
            snapshot_id,
            document_id,
            regions=regions,
            jurisdiction=jurisdiction,
        )

    store.create_snapshot("snap-d", [revision_id], now=now)
    newer_backend = LocalSearchBackend(store)
    for snapshot_id, (regions, jurisdiction) in expected.items():
        _assert_snapshot_metadata(
            newer_backend,
            snapshot_id,
            document_id,
            regions=regions,
            jurisdiction=jurisdiction,
        )
    _assert_snapshot_metadata(
        newer_backend,
        "snap-d",
        document_id,
        regions=("Thành phố Thủ Dầu Một",),
        jurisdiction="Tỉnh Bình Dương",
    )


def test_active_snapshot_pointer_controls_latest_ready_and_api(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    now = datetime(2026, 12, 15, tzinfo=timezone.utc)
    assert store.get_active_snapshot_id() is None
    assert store.get_active_snapshot() is None
    assert latest_ready_snapshot(store) is None

    document = make_source_document(
        "<p>Điều 1. Phạm vi</p><p>Nội dung cho con trỏ snapshot.</p>",
        source_id="pointer-doc-1",
        document_number="02/2024/QH15",
    )
    _, revision_id, _ = persist_document(store, document)
    store.create_snapshot("snap-pending", [revision_id], status="pending", now=now)

    backend = LocalSearchBackend(store)
    app = create_app(store=store, backend=backend)
    with TestClient(app) as client:
        assert latest_ready_snapshot(store) is None
        assert client.get("/national/ready").status_code == 503

        store.create_snapshot("snap-a", [revision_id], status="ready", now=now)
        assert store.get_active_snapshot() is None
        assert store.get_active_snapshot_id() is None
        assert latest_ready_snapshot(store) is None
        assert client.get("/national/ready").status_code == 503

        store.set_active_snapshot(
            "snap-a",
            manifest_hash="manifest-a",
            now=now,
        )
        active_a = store.get_active_snapshot()
        assert active_a is not None
        assert active_a["snapshot_id"] == "snap-a"
        assert store.get_active_snapshot_id() == "snap-a"
        assert latest_ready_snapshot(store) == "snap-a"
        response = client.get("/national/ready")
        assert response.status_code == 200
        assert response.json() == {"status": "ready", "snapshot_id": "snap-a"}

        store.create_snapshot("snap-b", [revision_id], status="ready", now=now)
        assert store.get_active_snapshot_id() == "snap-a"
        assert latest_ready_snapshot(store) == "snap-a"
        response = client.get("/national/ready")
        assert response.status_code == 200
        assert response.json()["snapshot_id"] == "snap-a"

        # Publishing a candidate snapshot must not disturb the serving pointer.
        store.update_snapshot_status("snap-b", "publishing", now=now)
        assert store.get_active_snapshot_id() == "snap-a"
        assert latest_ready_snapshot(store) == "snap-a"
        response = client.get("/national/ready")
        assert response.status_code == 200
        assert response.json()["snapshot_id"] == "snap-a"
        store.update_snapshot_status("snap-b", "ready", now=now)

        switched = store.set_active_snapshot(
            "snap-b",
            manifest_hash="manifest-b",
            now=now,
        )
        assert switched["snapshot_id"] == "snap-b"
        assert switched["previous_snapshot_id"] == "snap-a"
        assert store.get_active_snapshot_id() == "snap-b"
        assert store.get_active_snapshot()["active_manifest_hash"] == "manifest-b"
        assert latest_ready_snapshot(store) == "snap-b"
        response = client.get("/national/ready")
        assert response.status_code == 200
        assert response.json()["snapshot_id"] == "snap-b"

        back = store.set_active_snapshot(
            "snap-a",
            manifest_hash="manifest-a",
            now=now,
        )
        assert back["snapshot_id"] == "snap-a"
        assert back["previous_snapshot_id"] == "snap-b"
        assert store.get_active_snapshot_id() == "snap-a"
        assert latest_ready_snapshot(store) == "snap-a"
        response = client.get("/national/ready")
        assert response.status_code == 200
        assert response.json()["snapshot_id"] == "snap-a"


def test_activation_rejects_incomplete_snapshot_without_moving_pointer(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    now = datetime(2026, 12, 15, tzinfo=timezone.utc)
    document = make_source_document(
        "<p>Điều 1. Phạm vi</p><p>Nội dung cho kiểm tra kích hoạt.</p>",
        source_id="activate-doc-1",
        document_number="03/2024/QH15",
    )
    _, revision_id, _ = persist_document(store, document)
    store.create_snapshot("snap-active", [revision_id], status="ready", now=now)
    store.set_active_snapshot(
        "snap-active",
        manifest_hash="baseline-manifest",
        now=now,
    )
    active_before = store.get_active_snapshot()
    assert active_before is not None
    assert active_before["snapshot_id"] == "snap-active"

    def assert_pointer_unchanged() -> None:
        assert store.get_active_snapshot() == active_before
        assert store.get_active_snapshot_id() == "snap-active"
        assert latest_ready_snapshot(store) == "snap-active"

    store.create_snapshot("snap-pending", [revision_id], status="pending", now=now)
    with pytest.raises(ReleaseManifestError, match="not ready"):
        activate_snapshot(store, "snap-pending", now=now)
    assert_pointer_unchanged()

    store.create_snapshot("snap-no-manifest", [revision_id], status="ready", now=now)
    with pytest.raises(ReleaseManifestError, match="manifest files missing"):
        activate_snapshot(store, "snap-no-manifest", now=now)
    assert_pointer_unchanged()

    store.create_snapshot("snap-no-coverage", [revision_id], status="ready", now=now)
    manifest = build_manifest(store, "snap-no-coverage", profile="fulltext")
    verify_manifest(store, manifest)
    write_manifest(store, manifest)
    with pytest.raises(ReleaseManifestError, match="coverage is missing"):
        activate_snapshot(store, "snap-no-coverage", now=now)
    assert_pointer_unchanged()


def _vector_spec(model_version: str = "test-model-v1") -> EmbeddingSpec:
    return EmbeddingSpec(
        model_name="local/test-embedding",
        model_version=model_version,
        preprocessing="test-preprocess-v1",
        dimensions=4,
        index_name="national_passage_embedding",
        max_chunk_chars=70,
        chunking_version="test-chunk-v1",
    )


class _FakeEmbeddingProvider:
    def __init__(self, spec: EmbeddingSpec) -> None:
        self.spec = spec
        self.document_calls: list[list[str]] = []
        self.query_calls: list[str] = []

    def _vector(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return [
            (digest[index % len(digest)] / 255.0) * 2.0 - 1.0
            for index in range(self.spec.dimensions)
        ]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.document_calls.append(list(texts))
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        self.query_calls.append(text)
        return self._vector(text)


def test_building_hybrid_index_pins_vector_config_against_later_rows(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    now = datetime(2026, 12, 15, tzinfo=timezone.utc)
    document = make_source_document(
        """
        <p>Điều 1. Quy định chung</p>
        <p>1. Alpha alpha nội dung thứ nhất về người lao động.</p>
        <p>2. Beta beta nội dung thứ hai về người lao động.</p>
        """,
        source_id="vector-pin-doc-1",
        document_number="04/2024/QH15",
    )
    _, revision_id, _ = persist_document(store, document)
    store.create_snapshot("snap-vector", [revision_id], now=now)
    spec = _vector_spec()
    provider = _FakeEmbeddingProvider(spec)

    build_vector_index(
        store,
        "snap-vector",
        mode="hybrid",
        spec=spec,
        provider=provider,
        now=now,
    )

    snapshot = store.get_snapshot("snap-vector")
    assert snapshot is not None
    assert snapshot["profile"] == "hybrid"
    assert snapshot["vector_index_name"] == spec.index_name
    assert snapshot["vector_model_name"] == spec.model_name
    assert snapshot["vector_model_version"] == spec.model_version
    assert snapshot["vector_preprocessing"] == spec.preprocessing
    assert snapshot["vector_dimensions"] == spec.dimensions
    assert snapshot["vector_chunking_version"] == spec.chunking_signature

    pinned = store.get_pinned_snapshot_vector_index("snap-vector")
    assert pinned is not None
    assert pinned["model_version"] == spec.model_version
    assert pinned["index_name"] == spec.index_name
    assert pinned["chunking_version"] == spec.chunking_signature
    assert snapshot_embedding_spec(store, "snap-vector") == spec

    later = datetime(2026, 12, 16, tzinfo=timezone.utc)
    store.save_snapshot_vector_index(
        "snap-vector",
        mode="hybrid",
        model_name="local/other-embedding",
        model_version="test-model-v2",
        preprocessing="test-preprocess-v2",
        dimensions=8,
        chunking_version="test-chunk-v2:max=80",
        index_name="other_passage_embedding",
        chunk_count=99,
        passage_count=99,
        now=later,
    )

    unpinned = store.get_snapshot_vector_index("snap-vector", mode="hybrid")
    assert unpinned is not None
    assert unpinned["model_version"] == "test-model-v2"

    store.save_snapshot_vector_index(
        "snap-vector",
        mode="hybrid",
        model_name="local/another-embedding",
        model_version=spec.model_version,
        preprocessing=spec.preprocessing,
        dimensions=spec.dimensions,
        chunking_version=spec.chunking_signature,
        index_name="national_passage_embedding_alt",
        chunk_count=77,
        passage_count=77,
        now=later,
    )
    pinned_after = store.get_pinned_snapshot_vector_index("snap-vector")
    assert pinned_after is not None
    assert pinned_after["model_version"] == spec.model_version
    assert pinned_after["index_name"] == spec.index_name
    assert pinned_after["chunk_count"] != 99
    assert snapshot_embedding_spec(store, "snap-vector") == spec


def test_sync_activation_fast_path_checks_active_manifest_hash(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from legal_scraper.national import release, sync

    store = NationalStore(tmp_path)
    now = datetime(2026, 12, 15, tzinfo=timezone.utc)
    document = make_source_document(
        "<p>Điều 1. Phạm vi</p><p>Nội dung kiểm tra activation.</p>",
        source_id="sync-activation-doc",
        document_number="05/2024/QH15",
    )
    _, revision_id, _ = persist_document(store, document)
    store.create_snapshot("snap-sync", [revision_id], status="ready", now=now)
    manifest = build_manifest(store, "snap-sync", profile="fulltext")
    verify_manifest(store, manifest)
    artifact = write_manifest(store, manifest)
    store.set_active_snapshot("snap-sync", manifest_hash="stale-hash", now=now)
    calls: list[str] = []

    def fake_activate(store, snapshot_id, *, now=None, **kwargs):
        calls.append(snapshot_id)
        return {"snapshot_id": snapshot_id}

    monkeypatch.setattr(release, "activate_snapshot", fake_activate)
    assert sync._activate_if_published(store, "snap-sync", now=now) == {
        "snapshot_id": "snap-sync"
    }
    assert calls == ["snap-sync"]

    store.set_active_snapshot(
        "snap-sync",
        manifest_hash=artifact.manifest_hash,
        now=now,
    )
    calls.clear()
    assert sync._activate_if_published(store, "snap-sync", now=now) is None
    assert calls == []
