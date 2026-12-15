"""Real Neo4j integration tests for isolated national graph publication.

These tests require a dedicated test instance configured through
NATIONAL_NEO4J_URI, NATIONAL_NEO4J_AUTH_FILE, and NATIONAL_STORE_ID.
They fail loudly when that environment is absent or points at the legacy
repository instance.
"""

from __future__ import annotations

import dataclasses
import hashlib
import os
import uuid
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from neo4j import GraphDatabase

from legal_scraper.national.documents import SourceDocument, store_document
from legal_scraper.national.graph import (
    GraphPublisher,
    PublishInterrupted,
    SnapshotNotReadyError,
    StoreIdentityError,
    assert_snapshot_ready,
    count_unresolved_for_snapshot,
    get_document_current_revision,
    get_revision,
    initialize_store,
    list_snapshot_passages,
    load_national_config,
    read_with_guard,
    snapshot_state,
)
from legal_scraper.national.parse import parse_document, store_parsed_document
from legal_scraper.national.release import publish
from legal_scraper.national.search import Neo4jSearchBackend, search
from legal_scraper.national.store import NationalStore
from legal_scraper.national.vectors import EmbeddingSpec, build_vector_index


pytestmark = pytest.mark.integration

TEST_STORE_ID = "legalqa-national-test"


@pytest.fixture(scope="module")
def graph_connection() -> object:
    uri = os.environ.get("NATIONAL_NEO4J_URI")
    auth_file = os.environ.get("NATIONAL_NEO4J_AUTH_FILE")
    store_id = os.environ.get("NATIONAL_STORE_ID")
    if not uri or not auth_file or not store_id:
        pytest.fail(
            "real Neo4j integration requires NATIONAL_NEO4J_URI, "
            "NATIONAL_NEO4J_AUTH_FILE, and NATIONAL_STORE_ID"
        )
    parsed_uri = urlsplit(uri)
    if store_id != TEST_STORE_ID:
        pytest.fail("integration tests require the dedicated test store identity")
    if parsed_uri.hostname not in {"127.0.0.1", "localhost"}:
        pytest.fail("integration tests may only write to a local test instance")
    if parsed_uri.port in {None, 7687, 7688}:
        pytest.fail("integration tests refuse the default repository or production Bolt port")
    config = load_national_config()
    driver = GraphDatabase.driver(config.uri, auth=(config.user, config.password))
    try:
        driver.verify_connectivity()
        initialize_store(driver, TEST_STORE_ID)
        yield driver, config
    finally:
        driver.close()


def _document(
    content: str,
    *,
    source_id: str,
    title: str = "Luật thử nghiệm",
) -> SourceDocument:
    return SourceDocument(
        source="phapluat.gov.vn",
        source_id=source_id,
        document_number=f"TEST/{source_id[-6:]}",
        title=title,
        issue_date=date(2026, 1, 1),
        effect_date=date(2026, 2, 1),
        doc_group="Văn bản pháp quy",
        doc_type="Luật",
        effect_status="Còn hiệu lực",
        organs=("Quốc hội",),
        fields=("Giao thông",),
        content_html=content,
        raw_metadata={"docGUId": source_id},
        source_url=f"https://phapluat.gov.vn/api/legal-documents/detail?docGUId={source_id}&tabName=noidung",
        readable_url=f"https://phapluat.gov.vn/legal-documents/{source_id}",
        fetched_at=datetime(2026, 12, 15, tzinfo=timezone.utc),
    )


def _prepare_document(
    store: NationalStore,
    *,
    content: str,
    source_id: str | None = None,
) -> tuple[SourceDocument, str, str]:
    source_id = source_id or f"it-{uuid.uuid4().hex}"
    document = _document(content, source_id=source_id)
    stored = store_document(store, document)
    parsed = parse_document(
        document,
        document_id=stored.document_id,
        revision_id=stored.revision_id,
    )
    store_parsed_document(store, parsed)
    return document, stored.document_id, stored.revision_id


def test_publish_is_idempotent_replaces_passage_handles_missing_target_and_recovers(
    tmp_path: Path,
    graph_connection: object,
) -> None:
    driver, config = graph_connection
    store = NationalStore(tmp_path / "store")

    wrong_publisher = GraphPublisher(driver, TEST_STORE_ID + "-wrong")
    with pytest.raises(StoreIdentityError):
        wrong_publisher.verify_store_identity()
    with pytest.raises(StoreIdentityError):
        initialize_store(driver, TEST_STORE_ID + "-wrong")

    source_id = f"it-{uuid.uuid4().hex}"
    _, document_id, revision_one = _prepare_document(
        store,
        source_id=source_id,
        content="<p>Điều 1. Phạm vi</p><p>Nội dung phiên bản một.</p>",
    )
    snapshot_one = f"snap-{uuid.uuid4().hex}"
    store.create_snapshot(snapshot_one, [revision_one])
    report_one = publish(
        snapshot_one,
        store=store,
        driver=driver,
        store_id=TEST_STORE_ID,
    )

    assert report_one.status == "ready"
    assert report_one.updated_revisions == 1
    assert report_one.unchanged_revisions == 0
    assert report_one.counts_actual["passages"] == report_one.counts_expected["passages"]
    assert report_one.indexes["national_passage_fulltext"] == "ONLINE"
    assert assert_snapshot_ready(driver, snapshot_one)["status"] == "ready"
    passages_one = list_snapshot_passages(driver, snapshot_one)
    assert any("phiên bản một" in passage["text"] for passage in passages_one)

    report_again = publish(
        snapshot_one,
        store=store,
        driver=driver,
        store_id=TEST_STORE_ID,
    )
    assert report_again.status == "ready"
    assert report_again.updated_revisions == 0
    assert report_again.publish_run_id == report_one.publish_run_id
    assert len(list_snapshot_passages(driver, snapshot_one)) == len(passages_one)

    document_two = _document(
        "<p>Điều 1. Phạm vi</p><p>Nội dung phiên bản hai.</p>",
        source_id=source_id,
    )
    stored_two = store_document(store, document_two)
    revision_two = stored_two.revision_id
    assert stored_two.document_id == document_id
    assert revision_two != revision_one
    parsed_two = parse_document(
        document_two,
        document_id=document_id,
        revision_id=revision_two,
    )
    store_parsed_document(store, parsed_two)
    snapshot_two = f"snap-{uuid.uuid4().hex}"
    store.create_snapshot(snapshot_two, [revision_two])
    report_two = publish(
        snapshot_two,
        store=store,
        driver=driver,
        store_id=TEST_STORE_ID,
    )

    assert report_two.status == "ready"
    passages_two = list_snapshot_passages(driver, snapshot_two)
    assert any("phiên bản hai" in passage["text"] for passage in passages_two)
    assert all("phiên bản một" not in passage["text"] for passage in passages_two)
    assert get_revision(driver, revision_one) is not None
    assert any("phiên bản một" in passage["text"] for passage in list_snapshot_passages(driver, snapshot_one))
    assert get_document_current_revision(driver, document_id) == revision_two

    temp_document = _document(
        "<p>Điều 1. Phạm vi</p><p>Nội dung thiếu đích.</p>",
        source_id=f"it-missing-{uuid.uuid4().hex}",
    )
    stored_missing = store_document(store, temp_document)
    parsed_missing = parse_document(
        temp_document,
        document_id=stored_missing.document_id,
        revision_id=stored_missing.revision_id,
    )
    article = next(span for span in parsed_missing.spans if span.kind == "article")
    extra_span = dataclasses.replace(
        article,
        span_id=f"span_missing_{uuid.uuid4().hex[:10]}",
        kind="point",
        label="z",
        structural_path=f"{article.structural_path}/point:z",
        parent_span_id=f"missing-parent-{uuid.uuid4().hex}",
        occurrence=1,
    )
    parsed_missing = dataclasses.replace(
        parsed_missing,
        spans=parsed_missing.spans + (extra_span,),
    )
    store_parsed_document(store, parsed_missing)
    snapshot_missing = f"snap-{uuid.uuid4().hex}"
    store.create_snapshot(snapshot_missing, [stored_missing.revision_id])
    report_missing = publish(
        snapshot_missing,
        store=store,
        driver=driver,
        store_id=TEST_STORE_ID,
    )

    assert report_missing.status == "ready"
    assert report_missing.unresolved_references >= 1
    assert count_unresolved_for_snapshot(driver, snapshot_missing) >= 1

    _, _, recovery_revision = _prepare_document(
        store,
        content="<p>Điều 1. Phạm vi</p><p>Nội dung cần phục hồi.</p>",
    )
    snapshot_recovery = f"snap-{uuid.uuid4().hex}"
    store.create_snapshot(snapshot_recovery, [recovery_revision])
    with pytest.raises(PublishInterrupted) as excinfo:
        publish(
            snapshot_recovery,
            store=store,
            driver=driver,
            store_id=TEST_STORE_ID,
            interrupt_after="provisions",
        )

    assert excinfo.value.publish_run_id
    assert snapshot_state(driver, snapshot_recovery)["status"] == "publishing"
    with pytest.raises(SnapshotNotReadyError):
        assert_snapshot_ready(driver, snapshot_recovery)
    with pytest.raises(SnapshotNotReadyError):
        read_with_guard(
            driver,
            snapshot_recovery,
            lambda tx: tx.run("RETURN 1 AS one").single()["one"],
        )

    resumed = publish(
        snapshot_recovery,
        store=store,
        driver=driver,
        store_id=TEST_STORE_ID,
    )
    assert resumed.status == "ready"
    assert resumed.resumed is True
    assert resumed.publish_run_id == excinfo.value.publish_run_id
    assert resumed.counts_actual["passages"] == resumed.counts_expected["passages"]
    assert read_with_guard(
        driver,
        snapshot_recovery,
        lambda tx: tx.run("RETURN 1 AS one").single()["one"],
    ) == 1

    repeated = publish(
        snapshot_recovery,
        store=store,
        driver=driver,
        store_id=TEST_STORE_ID,
    )
    assert repeated.status == "ready"
    assert repeated.updated_revisions == 0
    assert repeated.counts_actual["passages"] == resumed.counts_actual["passages"]


class _IntegrationEmbeddingProvider:
    def __init__(self, spec: EmbeddingSpec) -> None:
        self.spec = spec

    def _vector(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return [digest[index] / 255.0 for index in range(self.spec.dimensions)]

    def embed_documents(self, texts):
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


def test_hybrid_publish_creates_online_vector_index_and_scopes_search(
    tmp_path: Path,
    graph_connection: object,
) -> None:
    driver, _ = graph_connection
    store = NationalStore(tmp_path / "store")
    _, document_id, revision_id = _prepare_document(
        store,
        content=(
            "<p>Điều 1. Phạm vi</p>"
            "<p>1. Alpha alpha nội dung về người lao động.</p>"
            "<p>2. Beta beta nội dung về huấn luyện viên.</p>"
        ),
    )
    fulltext_snapshot = f"snap-{uuid.uuid4().hex}"
    store.create_snapshot(fulltext_snapshot, [revision_id])
    fulltext_report = publish(
        fulltext_snapshot,
        store=store,
        driver=driver,
        store_id=TEST_STORE_ID,
        profile="fulltext",
    )
    assert fulltext_report.status == "ready"
    assert fulltext_report.updated_revisions == 1

    snapshot_id = f"snap-{uuid.uuid4().hex}"
    store.create_snapshot(snapshot_id, [revision_id])
    spec = EmbeddingSpec(
        model_name="integration/test-embedding",
        model_version="integration-v1",
        preprocessing="integration-pre-v1",
        dimensions=4,
        index_name="national_passage_embedding",
        max_chunk_chars=120,
        chunking_version="integration-chunk-v1",
    )
    provider = _IntegrationEmbeddingProvider(spec)
    vector_report = build_vector_index(
        store,
        snapshot_id,
        mode="hybrid",
        spec=spec,
        provider=provider,
    )
    report = publish(
        snapshot_id,
        store=store,
        driver=driver,
        store_id=TEST_STORE_ID,
        profile="hybrid",
    )

    assert report.status == "ready"
    assert report.profile == "hybrid"
    assert report.updated_revisions == 0
    assert report.unchanged_revisions == 1
    assert report.indexes["national_passage_fulltext"] == "ONLINE"
    assert report.indexes["national_passage_embedding"] == "ONLINE"
    assert report.counts_actual["passages"] == report.counts_expected["passages"]
    assert report.counts_actual["passage_chunks"] == vector_report.chunks_total
    assert report.counts_expected["passage_chunks"] == vector_report.chunks_total
    assert report.relationships_actual["passage_chunk"] == vector_report.chunks_total
    assert get_document_current_revision(driver, document_id) == revision_id

    backend = Neo4jSearchBackend(driver)
    results = search(
        "Alpha alpha",
        snapshot_id=snapshot_id,
        backend=backend,
        store=store,
        search_mode="hybrid",
        embedding_provider=provider,
    )
    assert results
    assert all(item.snapshot_id == snapshot_id for item in results)
    assert any("Alpha alpha" in item.text for item in results)
    assert any(item.match_reason == "hybrid" for item in results)
    # A second publish must remain idempotent with the same vector metadata.
    repeated = publish(
        snapshot_id,
        store=store,
        driver=driver,
        store_id=TEST_STORE_ID,
        profile="hybrid",
    )
    assert repeated.status == "ready"
    assert repeated.indexes["national_passage_embedding"] == "ONLINE"
    assert repeated.counts_actual["passage_chunks"] == report.counts_actual["passage_chunks"]

    _, _, recovery_revision = _prepare_document(
        store,
        content=(
            "<p>Điều 1. Phạm vi</p>"
            "<p>1. Gamma gamma nội dung cần phục hồi vector.</p>"
        ),
    )
    recovery_snapshot = f"snap-{uuid.uuid4().hex}"
    store.create_snapshot(recovery_snapshot, [recovery_revision])
    build_vector_index(
        store,
        recovery_snapshot,
        mode="hybrid",
        spec=spec,
        provider=provider,
    )
    with pytest.raises(PublishInterrupted):
        publish(
            recovery_snapshot,
            store=store,
            driver=driver,
            store_id=TEST_STORE_ID,
            profile="hybrid",
            interrupt_after="provisions",
        )
    resumed = publish(
        recovery_snapshot,
        store=store,
        driver=driver,
        store_id=TEST_STORE_ID,
        profile="hybrid",
    )
    assert resumed.status == "ready"
    assert resumed.resumed is True
    assert resumed.counts_actual["passage_chunks"] == resumed.counts_expected["passage_chunks"]
    assert resumed.counts_actual["passage_chunks"] >= 1


def test_republish_reconciles_changed_document_regions_without_stale_edges(
    tmp_path: Path,
    graph_connection: object,
) -> None:
    driver, _ = graph_connection
    store = NationalStore(tmp_path / "store")
    now = datetime(2026, 12, 15, tzinfo=timezone.utc)
    _, document_id, revision_id = _prepare_document(
        store,
        content=(
            "<p>Điều 1. Phạm vi</p>"
            "<p>1. Nội dung cần kiểm tra vùng địa bàn.</p>"
        ),
    )
    store.update_document_scope(
        document_id,
        jurisdiction="Quận 7",
        level="local",
        region_codes=("Quận 7",),
        now=now,
    )
    first_snapshot = f"snap-{uuid.uuid4().hex}"
    store.create_snapshot(first_snapshot, [revision_id])
    first = publish(
        first_snapshot,
        store=store,
        driver=driver,
        store_id=TEST_STORE_ID,
        profile="fulltext",
    )
    assert first.status == "ready"
    assert first.counts_actual["regions"] == 1
    assert first.relationships_actual["document_region"] == 1
    assert first.relationships_actual["revision_region"] == 1

    store.update_document_scope(
        document_id,
        jurisdiction="Quận 6",
        level="local",
        region_codes=("Quận 6",),
        now=now,
    )
    second_snapshot = f"snap-{uuid.uuid4().hex}"
    store.create_snapshot(second_snapshot, [revision_id])
    second = publish(
        second_snapshot,
        store=store,
        driver=driver,
        store_id=TEST_STORE_ID,
        profile="fulltext",
    )
    assert second.status == "ready"
    assert second.counts_actual["regions"] == 1
    assert second.relationships_actual["document_region"] == 1
    assert second.relationships_actual["revision_region"] == 1

    store.update_document_scope(
        document_id,
        jurisdiction=None,
        level="central",
        region_codes=(),
        now=now,
    )
    third_snapshot = f"snap-{uuid.uuid4().hex}"
    store.create_snapshot(third_snapshot, [revision_id])
    third = publish(
        third_snapshot,
        store=store,
        driver=driver,
        store_id=TEST_STORE_ID,
        profile="fulltext",
    )
    assert third.status == "ready"
    assert third.counts_actual["regions"] == 0
    assert third.relationships_actual["document_region"] == 0
    assert third.relationships_actual["revision_region"] == 0
