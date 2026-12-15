"""Acceptance tests for vector indexing, hybrid RRF search, and synthesis guards."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import pytest

from _search_helpers import LocalSearchBackend
from legal_scraper.national.__main__ import main
from legal_scraper.national.answers import (
    Question,
    SynthesisProposal,
    SynthesisPoint,
    answer,
)
from legal_scraper.national.documents import SourceDocument, store_document
from legal_scraper.national.parse import parse_document, store_parsed_document
from legal_scraper.national.release import build_manifest, verify_manifest
from legal_scraper.national.retrieval_calibration import (
    DEFAULT_THRESHOLDS,
    discriminative_tokens,
    threshold_for,
)
from legal_scraper.national.search import PassageRecord, search
from legal_scraper.national.store import NationalStore
from legal_scraper.national.vectors import (
    EmbeddingSpec,
    VectorIndexNotReadyError,
    build_vector_index,
    create_local_embedding_provider,
    rrf_fuse_rankings,
)


class FakeEmbeddingProvider:
    def __init__(self, spec: EmbeddingSpec, *, seed: float = 0.0) -> None:
        self.spec = spec
        self.seed = seed
        self.document_calls: list[list[str]] = []
        self.query_calls: list[str] = []

    def _vector(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        values = []
        for index in range(self.spec.dimensions):
            base = (digest[index % len(digest)] / 255.0) * 2.0 - 1.0
            values.append(base + self.seed + index * 0.001)
        return values

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.document_calls.append(list(texts))
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        self.query_calls.append(text)
        return self._vector(text)


def _spec(model_version: str = "test-model-v1", **overrides: Any) -> EmbeddingSpec:
    values = {
        "model_name": "local/test-embedding",
        "model_version": model_version,
        "preprocessing": "test-preprocess-v1",
        "dimensions": 4,
        "index_name": "national_passage_embedding",
        "max_chunk_chars": 70,
        "chunking_version": "test-chunk-v1",
    }
    values.update(overrides)
    return EmbeddingSpec(**values)


def _document(
    content: str,
    *,
    source_id: str = "vec-doc-1",
    document_number: str = "01/2024/QH15",
    title: str = "Luật thử nghiệm",
    issue_date: date = date(2020, 1, 1),
    fields: tuple[str, ...] = ("Giao thông",),
    regions: tuple[str, ...] = (),
    organs: tuple[str, ...] = ("Quốc hội",),
) -> SourceDocument:
    return SourceDocument(
        source="phapluat.gov.vn",
        source_id=source_id,
        document_number=document_number,
        title=title,
        issue_date=issue_date,
        effect_date=date(2020, 2, 1),
        doc_group="Văn bản pháp quy",
        doc_type="Luật",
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


def _persist_document(store: NationalStore, document: SourceDocument):
    stored = store_document(store, document)
    parsed = parse_document(
        document,
        document_id=stored.document_id,
        revision_id=stored.revision_id,
    )
    store_parsed_document(store, parsed)
    return stored, parsed


def _snapshot(store: NationalStore, snapshot_id: str, revision_ids: Sequence[str]) -> str:
    store.create_snapshot(snapshot_id, list(revision_ids))
    return snapshot_id


def _doc_with_two_clauses(store: NationalStore) -> tuple[str, str, str]:
    document = _document(
        """
        <p>Điều 1. Quy định chung</p>
        <p>1. Alpha alpha nội dung thứ nhất kéo dài để tách đoạn. Câu thứ hai cũng dài thêm để vượt ngưỡng ký tự.</p>
        <p>2. Beta beta nội dung thứ hai.</p>
        """
    )
    stored, _ = _persist_document(store, document)
    snapshot_id = _snapshot(store, "snap-1", [stored.revision_id])
    return snapshot_id, stored.document_id, stored.revision_id


def test_structural_chunking_preserves_offsets_and_skips_parent_passages(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    snapshot_id, document_id, revision_id = _doc_with_two_clauses(store)
    spec = _spec()
    provider = FakeEmbeddingProvider(spec)

    report = build_vector_index(
        store,
        snapshot_id,
        mode="hybrid",
        spec=spec,
        provider=provider,
    )

    assert report.mode == "hybrid"
    assert report.revisions == 1
    assert report.skipped_parent_passages >= 1
    assert report.passages_embedded >= 2
    assert report.computed_vectors >= 1
    chunks = store.list_vector_chunks_for_snapshot(
        snapshot_id,
        model_version=spec.model_version,
        preprocessing=spec.preprocessing,
        dimensions=spec.dimensions,
        chunking_version=spec.chunking_signature,
    )
    assert len(chunks) == report.chunks_total
    long_clause = next(
        span
        for span in store.list_spans(revision_id)
        if span["kind"] == "clause" and span["label"] == "1"
    )
    long_chunks = sorted(
        (chunk for chunk in chunks if chunk["passage_id"] == long_clause["span_id"]),
        key=lambda item: item["chunk_index"],
    )
    assert len(long_chunks) > 1
    assert [chunk["chunk_index"] for chunk in long_chunks] == list(range(len(long_chunks)))
    for chunk in long_chunks:
        assert chunk["passage_id"] == long_clause["span_id"]
        assert chunk["structural_path"] == long_clause["structural_path"]
        assert chunk["text"] == long_clause["text"][chunk["start_offset"] : chunk["end_offset"]]
    assert all(chunk["document_id"] == document_id for chunk in chunks)


def test_vector_reuse_and_model_version_change_create_only_new_keys(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    snapshot_id, _, _ = _doc_with_two_clauses(store)
    spec = _spec("model-v1")
    provider = FakeEmbeddingProvider(spec)

    first = build_vector_index(
        store,
        snapshot_id,
        mode="hybrid",
        spec=spec,
        provider=provider,
    )
    assert first.computed_vectors == first.unique_vector_keys
    assert first.chunks_inserted == first.chunks_total
    assert provider.document_calls
    chunks_first = store.list_vector_chunks_for_snapshot(
        snapshot_id,
        model_version=spec.model_version,
        preprocessing=spec.preprocessing,
        dimensions=spec.dimensions,
        chunking_version=spec.chunking_signature,
    )
    vectors_first = {chunk["vector_key"]: chunk["vector"] for chunk in chunks_first}

    provider.document_calls.clear()
    second = build_vector_index(
        store,
        snapshot_id,
        mode="hybrid",
        spec=spec,
        provider=provider,
    )
    assert second.computed_vectors == 0
    assert second.reused_vectors == second.chunks_total
    assert second.chunks_inserted == 0
    assert provider.document_calls == []
    chunks_second = store.list_vector_chunks_for_snapshot(
        snapshot_id,
        model_version=spec.model_version,
        preprocessing=spec.preprocessing,
        dimensions=spec.dimensions,
        chunking_version=spec.chunking_signature,
    )
    assert {chunk["vector_key"] for chunk in chunks_second} == set(vectors_first)
    assert {chunk["vector_key"]: chunk["vector"] for chunk in chunks_second} == vectors_first

    spec_v2 = _spec("model-v2")
    provider_v2 = FakeEmbeddingProvider(spec_v2, seed=0.25)
    third = build_vector_index(
        store,
        snapshot_id,
        mode="hybrid",
        spec=spec_v2,
        provider=provider_v2,
    )
    assert third.computed_vectors == first.unique_vector_keys
    assert third.unique_vector_keys == first.unique_vector_keys
    chunks_v2 = store.list_vector_chunks_for_snapshot(
        snapshot_id,
        model_version=spec_v2.model_version,
        preprocessing=spec_v2.preprocessing,
        dimensions=spec_v2.dimensions,
        chunking_version=spec_v2.chunking_signature,
    )
    assert len(chunks_v2) == third.chunks_total
    assert {chunk["vector_key"] for chunk in chunks_v2}.isdisjoint(vectors_first)
    assert store.count_embedding_vectors() == first.unique_vector_keys * 2
    # Old vectors remain available for unchanged snapshot/model combinations.
    old_chunks = store.list_vector_chunks_for_snapshot(
        snapshot_id,
        model_version=spec.model_version,
        preprocessing=spec.preprocessing,
        dimensions=spec.dimensions,
        chunking_version=spec.chunking_signature,
    )
    assert len(old_chunks) == len(chunks_first)

    provider_v2.document_calls.clear()
    fourth = build_vector_index(
        store,
        snapshot_id,
        mode="hybrid",
        spec=spec_v2,
        provider=provider_v2,
    )
    assert fourth.computed_vectors == 0
    assert fourth.reused_vectors == fourth.chunks_total
    assert provider_v2.document_calls == []


def test_identical_leaf_passages_share_one_embedded_vector(tmp_path: Path) -> None:
    store = NationalStore(tmp_path)
    document = _document(
        """
        <p>Điều 1. Sửa đổi khoản 1 Điều 3 như sau:</p>
        <p>1. Sửa đổi khoản 1 Điều 3 như sau:</p>
        <p>"Nội dung thay thế giống hệt."</p>
        <p>Điều 2. Sửa đổi khoản 1 Điều 4 như sau:</p>
        <p>1. Sửa đổi khoản 1 Điều 4 như sau:</p>
        <p>"Nội dung thay thế giống hệt."</p>
        """,
        source_id="dup-doc",
    )
    stored, parsed = _persist_document(store, document)
    snapshot_id = _snapshot(store, "snap-dup", [stored.revision_id])
    spec = _spec()
    provider = FakeEmbeddingProvider(spec)

    report = build_vector_index(
        store,
        snapshot_id,
        mode="hybrid",
        spec=spec,
        provider=provider,
    )

    assert report.chunks_total >= 2
    assert report.computed_vectors == report.unique_vector_keys
    assert report.reused_vectors == report.chunks_total - report.unique_vector_keys
    chunks = store.list_vector_chunks_for_snapshot(
        snapshot_id,
        model_version=spec.model_version,
        preprocessing=spec.preprocessing,
        dimensions=spec.dimensions,
        chunking_version=spec.chunking_signature,
    )
    quote_chunks = [
        chunk
        for chunk in chunks
        if "Nội dung thay thế giống hệt." in chunk["text"]
    ]
    assert len(quote_chunks) == 2
    assert len({chunk["passage_id"] for chunk in quote_chunks}) == 2
    assert len({chunk["vector_key"] for chunk in quote_chunks}) == 1
    embedded_texts = [
        text for call in provider.document_calls for text in call
    ]
    assert embedded_texts.count('"Nội dung thay thế giống hệt."') == 1
    parent_context_texts = [
        chunk["text"]
        for chunk in chunks
        if chunk["passage_id"] not in {item["passage_id"] for item in quote_chunks}
    ]
    assert any("Điều 1. Sửa đổi khoản 1 Điều 3 như sau:" in text for text in parent_context_texts)
    assert any("1. Sửa đổi khoản 1 Điều 3 như sau:" in text for text in parent_context_texts)
    assert any("Điều 2. Sửa đổi khoản 1 Điều 4 như sau:" in text for text in parent_context_texts)
    assert any("1. Sửa đổi khoản 1 Điều 4 như sau:" in text for text in parent_context_texts)


def test_local_embedding_provider_requires_immutable_version_or_resolves_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_dir = tmp_path / "local-model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(VectorIndexNotReadyError, match="immutable model_version"):
        create_local_embedding_provider(_spec(model_version="main"), model_path=model_dir)
    explicit = create_local_embedding_provider(
        _spec(model_version="pinned-v1"),
        model_path=model_dir,
    )
    assert explicit.spec.model_version == "pinned-v1"

    commit = "a" * 40
    hub = tmp_path / "hub"
    model_cache = hub / "models--local--test-embedding"
    snapshot = model_cache / "snapshots" / commit
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}", encoding="utf-8")
    refs = model_cache / "refs"
    refs.mkdir()
    (refs / "main").write_text(commit, encoding="utf-8")
    monkeypatch.delenv("NATIONAL_VECTOR_MODEL_PATH", raising=False)
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(hub))
    resolved = create_local_embedding_provider(_spec(model_version="main"))
    assert resolved.spec.model_version == commit
    assert resolved.model_path == snapshot.resolve()


def test_fulltext_mode_needs_no_model_and_hybrid_missing_model_is_not_ready(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = NationalStore(tmp_path)
    snapshot_id, _, _ = _doc_with_two_clauses(store)
    spec = _spec()

    fulltext = build_vector_index(store, snapshot_id, mode="fulltext")
    assert fulltext.mode == "fulltext"
    assert fulltext.computed_vectors == 0
    assert store.get_snapshot_vector_index(snapshot_id) is None

    missing_path = tmp_path / "missing-model"
    monkeypatch.setenv("NATIONAL_VECTOR_MODEL_PATH", str(missing_path))
    with pytest.raises(VectorIndexNotReadyError):
        build_vector_index(store, snapshot_id, mode="hybrid", spec=spec)
    with pytest.raises(VectorIndexNotReadyError):
        build_manifest(store, snapshot_id, profile="hybrid")


def test_hybrid_manifest_contains_reverse_mapped_chunks_and_vector_metadata(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    snapshot_id, _, _ = _doc_with_two_clauses(store)
    spec = _spec()
    provider = FakeEmbeddingProvider(spec)
    build_vector_index(store, snapshot_id, mode="hybrid", spec=spec, provider=provider)

    manifest = build_manifest(store, snapshot_id, profile="hybrid")
    verify_manifest(store, manifest)

    assert manifest["profile"] == "hybrid"
    assert manifest["vector_index"]["dimensions"] == spec.dimensions
    assert manifest["vector_index"]["model_version"] == spec.model_version
    chunks = manifest["graph"]["passage_chunks"]
    assert chunks
    assert manifest["expected_counts"]["passage_chunks"] == len(chunks)
    assert manifest["expected_counts"]["relationships"]["passage_chunk"] == len(chunks)
    for chunk in chunks:
        assert len(chunk["embedding"]) == spec.dimensions
        assert chunk["passage_id"] in {
            passage["passage_id"] for passage in manifest["graph"]["passages"]
        }
    fulltext_manifest = build_manifest(store, snapshot_id, profile="fulltext")
    assert "passage_chunks" not in fulltext_manifest["graph"]
    assert "vector_index" not in fulltext_manifest


def test_cli_index_requires_explicit_mode_and_reports_fulltext(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    store = NationalStore(tmp_path)
    snapshot_id, _, _ = _doc_with_two_clauses(store)
    exit_code = main(
        [
            "index",
            "--snapshot-id",
            snapshot_id,
            "--mode",
            "fulltext",
            "--data-dir",
            str(tmp_path),
        ]
    )
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["snapshot_id"] == snapshot_id
    assert payload["mode"] == "fulltext"
    assert payload["computed_vectors"] == 0
    with pytest.raises(SystemExit):
        main(["index", "--snapshot-id", snapshot_id, "--data-dir", str(tmp_path)])


class HybridLocalBackend(LocalSearchBackend):
    def __init__(
        self,
        store: NationalStore,
        *,
        vector_plan: dict[str, list[str]] | None = None,
        extras: dict[str, list[PassageRecord]] | None = None,
        fetch_overrides: dict[str, PassageRecord] | None = None,
        hybrid_ready: bool = True,
    ) -> None:
        super().__init__(store)
        self.vector_plan = vector_plan or {}
        self.extras = extras or {}
        self.fetch_overrides = fetch_overrides or {}
        self.hybrid_ready = hybrid_ready
        self.assert_calls: list[tuple[str, EmbeddingSpec | None]] = []
        self.vector_calls: list[dict[str, Any]] = []

    def assert_hybrid_ready(self, snapshot_id: str, spec: EmbeddingSpec | None = None) -> None:
        self.ensure_ready(snapshot_id)
        self.assert_calls.append((snapshot_id, spec))
        if not self.hybrid_ready:
            raise VectorIndexNotReadyError("simulated missing vector index")

    def vector_search(
        self,
        snapshot_id: str,
        query_vector: Sequence[float],
        *,
        limit: int = 20,
        document_ids: Sequence[str] | None = None,
        index_name: str = "national_passage_embedding",
        model_version: str | None = None,
        preprocessing: str | None = None,
        dimensions: int | None = None,
    ) -> list[PassageRecord]:
        self.ensure_ready(snapshot_id)
        self.vector_calls.append(
            {
                "query_vector": list(query_vector),
                "document_ids": list(document_ids) if document_ids is not None else None,
                "index_name": index_name,
                "model_version": model_version,
                "preprocessing": preprocessing,
                "dimensions": dimensions,
            }
        )
        records = list(self._records.get(snapshot_id, []))
        if document_ids is not None:
            allowed = set(document_ids)
            records = [record for record in records if record.document_id in allowed]
        plan = self.vector_plan.get(snapshot_id)
        if plan:
            ranked: list[PassageRecord] = []
            used: set[str] = set()
            for marker in plan:
                for record in records:
                    if record.passage_id in used:
                        continue
                    if marker.casefold() in record.text.casefold():
                        used.add(record.passage_id)
                        ranked.append(record)
            ranked.extend(record for record in records if record.passage_id not in used)
        else:
            ranked = sorted(records, key=lambda record: record.passage_id, reverse=True)
        scored = [
            replace(record, score=float(len(ranked) - index))
            for index, record in enumerate(ranked)
        ]
        scored.extend(self.extras.get(snapshot_id, []))
        return scored[:limit]

    def fetch_passages(
        self,
        snapshot_id: str,
        passage_ids: Sequence[str],
    ) -> list[PassageRecord]:
        records = super().fetch_passages(snapshot_id, passage_ids)
        by_id = {record.passage_id: record for record in records}
        for passage_id in passage_ids:
            if passage_id in self.fetch_overrides and passage_id not in by_id:
                by_id[passage_id] = self.fetch_overrides[passage_id]
        return [by_id[item] for item in passage_ids if item in by_id]


class PlannedHybridBackend(HybridLocalBackend):
    """Hybrid backend with explicit pre-RRF scores for calibration tests."""

    def __init__(
        self,
        store: NationalStore,
        *,
        fulltext_results: Sequence[PassageRecord] = (),
        vector_results: Sequence[PassageRecord] = (),
    ) -> None:
        super().__init__(store)
        self.fulltext_results = list(fulltext_results)
        self.vector_results = list(vector_results)

    def fulltext_search(
        self,
        snapshot_id: str,
        escaped_query: str,
        *,
        limit: int = 20,
        document_ids: Sequence[str] | None = None,
    ) -> list[PassageRecord]:
        self.ensure_ready(snapshot_id)
        self.fulltext_queries.append(escaped_query)
        allowed = set(document_ids) if document_ids is not None else None
        return [
            record
            for record in self.fulltext_results
            if record.snapshot_id == snapshot_id
            and (allowed is None or record.document_id in allowed)
        ][:limit]

    def vector_search(
        self,
        snapshot_id: str,
        query_vector: Sequence[float],
        *,
        limit: int = 20,
        document_ids: Sequence[str] | None = None,
        index_name: str = "national_passage_embedding",
        model_version: str | None = None,
        preprocessing: str | None = None,
        dimensions: int | None = None,
    ) -> list[PassageRecord]:
        super().vector_search(
            snapshot_id,
            query_vector,
            limit=limit,
            document_ids=document_ids,
            index_name=index_name,
            model_version=model_version,
            preprocessing=preprocessing,
            dimensions=dimensions,
        )
        allowed = set(document_ids) if document_ids is not None else None
        return [
            record
            for record in self.vector_results
            if record.snapshot_id == snapshot_id
            and (allowed is None or record.document_id in allowed)
        ][:limit]


def _two_passage_store(tmp_path: Path) -> tuple[NationalStore, str, str]:
    store = NationalStore(tmp_path)
    document = _document(
        """
        <p>Điều 1. Quy định chung</p>
        <p>1. Alpha alpha nội dung thứ nhất về người lao động.</p>
        <p>2. Beta beta nội dung thứ hai về người lao động.</p>
        """,
        source_id="hybrid-doc",
    )
    stored, _ = _persist_document(store, document)
    snapshot_id = _snapshot(store, "snap-1", [stored.revision_id])
    return store, snapshot_id, stored.revision_id


def test_hybrid_search_uses_rrf_with_passage_uids_and_explicit_mode(
    tmp_path: Path,
) -> None:
    store, snapshot_id, _ = _two_passage_store(tmp_path)
    spec = _spec()
    provider = FakeEmbeddingProvider(spec)
    build_vector_index(store, snapshot_id, mode="hybrid", spec=spec, provider=provider)
    backend = HybridLocalBackend(
        store,
        vector_plan={snapshot_id: ["Beta beta", "Alpha alpha"]},
    )

    results = search(
        "Alpha alpha",
        snapshot_id=snapshot_id,
        backend=backend,
        store=store,
        search_mode="hybrid",
        embedding_provider=provider,
    )

    assert results
    assert results[0].text.startswith("1. Alpha alpha")
    assert any("Beta beta" in item.text for item in results)
    assert all(item.match_reason == "hybrid" for item in results[:2])
    assert provider.query_calls == ["Alpha alpha"]
    assert backend.vector_calls
    call = backend.vector_calls[0]
    assert call["model_version"] == spec.model_version
    assert call["preprocessing"] == spec.preprocessing
    assert call["dimensions"] == spec.dimensions
    assert call["index_name"] == spec.index_name
    assert backend.assert_calls[0][1] == spec

    from types import SimpleNamespace

    fused = rrf_fuse_rankings(
        [SimpleNamespace(passage_id=results[0].passage_id, kind="clause", score=2.0)],
        [
            SimpleNamespace(passage_id=results[1].passage_id, kind="clause", score=2.0),
            SimpleNamespace(passage_id=results[0].passage_id, kind="clause", score=1.0),
        ],
    )
    assert [item.uid for item in fused] == [results[0].passage_id, results[1].passage_id]


def test_hybrid_search_drops_foreign_stale_and_unknown_candidates(
    tmp_path: Path,
) -> None:
    store, snapshot_id, revision_id = _two_passage_store(tmp_path)
    spec = _spec()
    provider = FakeEmbeddingProvider(spec)
    build_vector_index(store, snapshot_id, mode="hybrid", spec=spec, provider=provider)
    records = [
        record
        for record in LocalSearchBackend(store)._records[snapshot_id]
        if record.kind == "clause"
    ]
    valid = records[0]
    stale = replace(
        valid,
        passage_id="stale-id",
        span_id="stale-id",
        revision_id="old-revision",
        legal_content_hash="old-hash",
        text="STALE TEXT",
        score=99.0,
    )
    foreign = replace(
        valid,
        passage_id="foreign-id",
        span_id="foreign-id",
        snapshot_id="other-snapshot",
        text="FOREIGN TEXT",
        score=98.0,
    )
    wrong_version = replace(
        valid,
        passage_id="wrong-version-id",
        span_id="wrong-version-id",
        revision_id="old-revision",
        legal_content_hash="old-hash",
        text="WRONG VERSION",
        score=97.0,
    )
    authoritative_wrong = replace(
        valid,
        passage_id="wrong-version-id",
        span_id="wrong-version-id",
        revision_id=revision_id,
        legal_content_hash=valid.legal_content_hash,
        text="AUTHORITATIVE WRONG",
        score=0.0,
    )
    missing = replace(
        valid,
        passage_id="missing-id",
        span_id="missing-id",
        text="MISSING TEXT",
        score=96.0,
    )
    backend = HybridLocalBackend(
        store,
        extras={snapshot_id: [stale, foreign, wrong_version, missing]},
        fetch_overrides={"wrong-version-id": authoritative_wrong},
    )

    results = search(
        "Alpha alpha",
        snapshot_id=snapshot_id,
        backend=backend,
        store=store,
        search_mode="hybrid",
        embedding_provider=provider,
    )

    texts = [item.text for item in results]
    assert valid.text in texts
    assert "STALE TEXT" not in texts
    assert "FOREIGN TEXT" not in texts
    assert "WRONG VERSION" not in texts
    assert "AUTHORITATIVE WRONG" not in texts
    assert "MISSING TEXT" not in texts
    assert all(item.snapshot_id == snapshot_id for item in results)


def test_answer_auto_uses_snapshot_hybrid_profile_for_lookup_and_applicability(
    tmp_path: Path,
) -> None:
    store, snapshot_id, _ = _two_passage_store(tmp_path)
    spec = _spec()
    provider = FakeEmbeddingProvider(spec)
    build_vector_index(store, snapshot_id, mode="hybrid", spec=spec, provider=provider)
    backend = HybridLocalBackend(
        store,
        vector_plan={snapshot_id: ["Beta beta", "Alpha alpha"]},
    )

    lookup = answer(
        Question(query="Alpha alpha quy định gì?", mode="lookup"),
        store=store,
        backend=backend,
        snapshot_id=snapshot_id,
        embedding_provider=provider,
    )
    assert lookup.status == "quoted"
    assert backend.vector_calls
    assert provider.query_calls

    backend.vector_calls.clear()
    provider.query_calls.clear()
    direct = search(
        "Alpha alpha",
        snapshot_id=snapshot_id,
        backend=backend,
        store=store,
        embedding_provider=provider,
    )
    assert direct
    assert backend.vector_calls

    backend.vector_calls.clear()
    provider.query_calls.clear()
    applicability = answer(
        Question(
            query="Alpha alpha còn áp dụng không?",
            mode="applicability",
            as_of=date(2026, 1, 1),
        ),
        store=store,
        backend=backend,
        snapshot_id=snapshot_id,
        embedding_provider=provider,
    )
    assert applicability.status == "insufficient_evidence"
    assert backend.vector_calls


def test_hybrid_search_is_not_ready_when_index_or_model_is_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, snapshot_id, _ = _two_passage_store(tmp_path)
    spec = _spec()
    provider = FakeEmbeddingProvider(spec)
    build_vector_index(store, snapshot_id, mode="hybrid", spec=spec, provider=provider)

    not_ready = HybridLocalBackend(store, hybrid_ready=False)
    with pytest.raises(VectorIndexNotReadyError):
        search(
            "Alpha alpha",
            snapshot_id=snapshot_id,
            backend=not_ready,
            store=store,
            search_mode="hybrid",
            embedding_provider=provider,
        )

    wrong_spec_provider = FakeEmbeddingProvider(_spec("different-model"))
    with pytest.raises(VectorIndexNotReadyError):
        search(
            "Alpha alpha",
            snapshot_id=snapshot_id,
            backend=HybridLocalBackend(store),
            store=store,
            search_mode="hybrid",
            embedding_provider=wrong_spec_provider,
        )

    monkeypatch.setenv("NATIONAL_VECTOR_MODEL_PATH", str(tmp_path / "missing-model"))
    with pytest.raises(VectorIndexNotReadyError):
        search(
            "Alpha alpha",
            snapshot_id=snapshot_id,
            backend=HybridLocalBackend(store),
            store=store,
            search_mode="hybrid",
        )


def _clause_pair(store: NationalStore, snapshot_id: str) -> tuple[PassageRecord, PassageRecord]:
    clauses = sorted(
        (
            record
            for record in LocalSearchBackend(store)._records[snapshot_id]
            if record.kind == "clause"
        ),
        key=lambda record: (record.label or "", record.passage_id),
    )
    assert len(clauses) >= 2
    return clauses[0], clauses[1]


def _build_test_hybrid_index(store: NationalStore, snapshot_id: str):
    spec = _spec()
    provider = FakeEmbeddingProvider(spec)
    build_vector_index(store, snapshot_id, mode="hybrid", spec=spec, provider=provider)
    return spec, provider


def _search_test_hybrid(
    store: NationalStore,
    snapshot_id: str,
    backend: HybridLocalBackend,
    provider: FakeEmbeddingProvider,
    query: str,
):
    return search(
        query,
        snapshot_id=snapshot_id,
        backend=backend,
        store=store,
        search_mode="hybrid",
        embedding_provider=provider,
    )


def test_calibration_thresholds_and_queries_are_separate_from_acceptance() -> None:
    fixture_dir = Path(__file__).resolve().parents[2] / "fixtures" / "national"
    calibration = json.loads(
        (fixture_dir / "hybrid_calibration_set.json").read_text(encoding="utf-8")
    )
    acceptance = json.loads(
        (fixture_dir / "acceptance_cases.json").read_text(encoding="utf-8")
    )

    calibration_queries = {
        " ".join(item["query"].casefold().split())
        for item in calibration["queries"]
    }
    acceptance_queries = {
        " ".join(item["query"].casefold().split())
        for item in acceptance["cases"]
    }
    assert calibration_queries
    assert {item["kind"] for item in calibration["queries"]} >= {
        "near_synonym",
        "fabricated_name",
    }
    assert calibration_queries.isdisjoint(acceptance_queries)

    acceptance_identity = {
        "model_name": "acceptance/lexical-hash",
        "model_version": "acceptance-lexical-v1",
        "preprocessing": "acceptance-lowerword-hash-v1",
    }
    assert threshold_for("vector", **acceptance_identity) == 0.45
    assert threshold_for("fulltext", **acceptance_identity) == 1.0
    bkai_identity = {
        "model_name": "bkai-foundation-models/vietnamese-bi-encoder",
        "model_version": "main",
        "preprocessing": "vi-pyvi-tokenize-v1",
    }
    assert threshold_for("vector", **bkai_identity) == 0.3
    assert threshold_for("vector", model_name="unknown", model_version="v1", preprocessing="raw") == DEFAULT_THRESHOLDS["vector"] == 0.2
    assert threshold_for("fulltext", model_name="unknown", model_version="v1", preprocessing="raw") == DEFAULT_THRESHOLDS["fulltext"] == 0.0
    assert discriminative_tokens("Nghị quyết quy định") == set()


@pytest.mark.parametrize("bad_score", [float("nan"), float("inf")])
def test_hybrid_drops_non_finite_fulltext_scores(
    tmp_path: Path,
    bad_score: float,
) -> None:
    store, snapshot_id, _ = _two_passage_store(tmp_path)
    _, provider = _build_test_hybrid_index(store, snapshot_id)
    first, second = _clause_pair(store, snapshot_id)
    backend = PlannedHybridBackend(
        store,
        fulltext_results=[
            replace(first, score=1.0),
            replace(second, score=bad_score),
        ],
    )

    results = _search_test_hybrid(store, snapshot_id, backend, provider, "người lao động")

    assert first.passage_id in {item.passage_id for item in results}
    assert second.passage_id not in {item.passage_id for item in results}


@pytest.mark.parametrize("bad_score", [float("nan"), float("inf")])
def test_hybrid_drops_non_finite_vector_scores(
    tmp_path: Path,
    bad_score: float,
) -> None:
    store, snapshot_id, _ = _two_passage_store(tmp_path)
    _, provider = _build_test_hybrid_index(store, snapshot_id)
    first, second = _clause_pair(store, snapshot_id)
    backend = PlannedHybridBackend(
        store,
        vector_results=[
            replace(first, score=bad_score),
            replace(second, score=0.8),
        ],
    )

    results = _search_test_hybrid(store, snapshot_id, backend, provider, "người lao động")

    assert second.passage_id in {item.passage_id for item in results}
    assert first.passage_id not in {item.passage_id for item in results}


def test_hybrid_drops_vector_score_below_generic_threshold(tmp_path: Path) -> None:
    store, snapshot_id, _ = _two_passage_store(tmp_path)
    _, provider = _build_test_hybrid_index(store, snapshot_id)
    first, second = _clause_pair(store, snapshot_id)
    backend = PlannedHybridBackend(
        store,
        vector_results=[replace(first, score=0.1), replace(second, score=0.8)],
    )

    results = _search_test_hybrid(store, snapshot_id, backend, provider, "người lao động")

    assert second.passage_id in {item.passage_id for item in results}
    assert first.passage_id not in {item.passage_id for item in results}


def _weak_common_word_backend(tmp_path: Path) -> tuple[NationalStore, str, FakeEmbeddingProvider, PlannedHybridBackend]:
    store = NationalStore(tmp_path)
    document = _document(
        "<p>Điều 1. Phạm vi</p><p>1. Nghị quyết quy định chung.</p>",
        source_id="weak-common-word",
        title="Nghị quyết thử nghiệm",
    )
    stored, _ = _persist_document(store, document)
    snapshot_id = _snapshot(store, "snap-1", [stored.revision_id])
    _, provider = _build_test_hybrid_index(store, snapshot_id)
    record = next(
        item
        for item in LocalSearchBackend(store)._records[snapshot_id]
        if item.kind == "clause"
    )
    backend = PlannedHybridBackend(
        store,
        fulltext_results=[replace(record, score=1.0)],
        vector_results=[replace(record, score=0.9)],
    )
    return store, snapshot_id, provider, backend


def test_hybrid_common_words_do_not_qualify_weak_evidence(tmp_path: Path) -> None:
    store, snapshot_id, provider, backend = _weak_common_word_backend(tmp_path)

    results = _search_test_hybrid(
        store,
        snapshot_id,
        backend,
        provider,
        "Nghị quyết Sao Hỏa Lam",
    )

    assert results == []


def test_hybrid_rejects_fabricated_name_from_calibration_set(tmp_path: Path) -> None:
    store, snapshot_id, provider, backend = _weak_common_word_backend(tmp_path)

    results = _search_test_hybrid(
        store,
        snapshot_id,
        backend,
        provider,
        "Nghị quyết Sao Mộc Xanh",
    )

    assert results == []


def test_hybrid_exact_number_and_coordinate_bypass_discriminative_tokens(
    tmp_path: Path,
) -> None:
    store, snapshot_id, _ = _two_passage_store(tmp_path)
    _, provider = _build_test_hybrid_index(store, snapshot_id)
    first, _ = _clause_pair(store, snapshot_id)
    backend = PlannedHybridBackend(store, vector_results=[replace(first, score=0.5)])

    by_number = _search_test_hybrid(
        store,
        snapshot_id,
        backend,
        provider,
        "01/2024/QH15",
    )
    by_coordinate = _search_test_hybrid(
        store,
        snapshot_id,
        backend,
        provider,
        "khoản 1 Điều 1",
    )

    assert by_number[0].passage_id == first.passage_id
    assert by_number[0].match_reason == "hybrid"
    assert by_coordinate[0].passage_id == first.passage_id
    assert by_coordinate[0].match_reason == "hybrid"


class FakeSynthesisModel:
    def __init__(self, *, alien_only: bool = False, fail: bool = False) -> None:
        self.alien_only = alien_only
        self.fail = fail
        self.calls: list[str] = []
        self.contexts: list[list[dict[str, Any]]] = []

    def propose(self, query: str, evidence: Sequence[dict[str, Any]]) -> Any:
        self.calls.append(query)
        self.contexts.append(list(evidence))
        if self.fail:
            raise RuntimeError("simulated model failure")
        if self.alien_only:
            return SynthesisProposal(
                points=(SynthesisPoint(evidence_ids=("alien-id-999",), label="FAKE LABEL"),)
            )
        ids = [item["passage_id"] for item in evidence[:2]]
        return {
            "points": [
                {"evidence_ids": [ids[0], "alien-id-999"], "label": "FAKE LABEL"},
                {"evidence_ids": ids[1:], "label": "FAKE GROUP"},
            ],
            "summary": "FAKE GENERATED SOURCE TEXT",
        }


def test_synthesis_accepts_only_fetched_ids_and_quotes_warehouse_text(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    document = _document(
        """
        <p>Điều 1. Giải thích từ ngữ</p>
        <p>1. Người lao động là người làm việc theo hợp đồng lao động.</p>
        <p>2. Người lao động thể thao gồm huấn luyện viên và vận động viên.</p>
        """,
        source_id="synth-doc",
    )
    stored, _ = _persist_document(store, document)
    snapshot_id = _snapshot(store, "snap-1", [stored.revision_id])
    backend = LocalSearchBackend(store)
    model = FakeSynthesisModel()

    result = answer(
        Question(
            query="Luật 01/2024/QH15 quy định gì về người lao động?",
            mode="lookup",
        ),
        store=store,
        backend=backend,
        snapshot_id=snapshot_id,
        synthesis_model=model,
    )

    assert result.status == "quoted"
    assert result.answer is not None
    assert model.calls == ["Luật 01/2024/QH15 quy định gì về người lao động?"]
    assert model.contexts and model.contexts[0]
    assert "FAKE GENERATED SOURCE TEXT" not in result.answer
    assert "FAKE LABEL" not in result.answer
    assert "alien-id-999" not in result.answer
    assert result.citations
    for citation in result.citations:
        assert citation.status == "valid"
        assert citation.quote
        assert citation.quote in result.answer

    alien_only = FakeSynthesisModel(alien_only=True)
    alien_result = answer(
        Question(
            query="Luật 01/2024/QH15 quy định gì về người lao động?",
            mode="lookup",
        ),
        store=store,
        backend=backend,
        snapshot_id=snapshot_id,
        synthesis_model=alien_only,
    )
    assert alien_result.status == "insufficient_evidence"
    assert alien_result.reason == "synthesis_no_valid_evidence_ids"
    assert alien_result.citations == ()
    assert alien_result.answer is None


def test_synthesis_model_cannot_decide_applicability(tmp_path: Path) -> None:
    store = NationalStore(tmp_path)
    document = _document(
        "<p>Điều 1. Phạm vi</p><p>Quy định này áp dụng cho tổ chức, cá nhân.</p>",
        source_id="app-doc",
    )
    stored, _ = _persist_document(store, document)
    snapshot_id = _snapshot(store, "snap-1", [stored.revision_id])
    model = FakeSynthesisModel()

    result = answer(
        Question(
            query="Luật 01/2024/QH15 còn áp dụng không?",
            mode="applicability",
            as_of=date(2026, 1, 1),
        ),
        store=store,
        backend=LocalSearchBackend(store),
        snapshot_id=snapshot_id,
        synthesis_model=model,
    )

    assert result.status == "insufficient_evidence"
    assert result.reason == "applicability_rules_not_reviewed"
    assert result.citations == ()
    assert model.calls == []


def test_hybrid_search_rejects_unrelated_topic_of_existing_document(
    tmp_path: Path,
) -> None:
    store, snapshot_id, _ = _two_passage_store(tmp_path)
    spec = _spec()
    provider = FakeEmbeddingProvider(spec)
    build_vector_index(store, snapshot_id, mode="hybrid", spec=spec, provider=provider)
    backend = HybridLocalBackend(
        store,
        vector_plan={snapshot_id: ["Alpha alpha", "Beta beta"]},
    )

    results = search(
        "Luật 01/2024/QH15 quy định gì về Sao Hỏa Lam?",
        snapshot_id=snapshot_id,
        backend=backend,
        store=store,
        search_mode="hybrid",
        embedding_provider=provider,
    )

    assert results == []


def test_models_differing_only_by_name_do_not_share_vectors_or_chunks(
    tmp_path: Path,
) -> None:
    store, snapshot_id, _ = _two_passage_store(tmp_path)
    first_spec = _spec()
    second_spec = _spec(model_name="local/other-embedding")
    first_provider = FakeEmbeddingProvider(first_spec)
    second_provider = FakeEmbeddingProvider(second_spec, seed=0.5)

    first = build_vector_index(
        store,
        snapshot_id,
        mode="hybrid",
        spec=first_spec,
        provider=first_provider,
    )
    first_chunks = store.list_vector_chunks_for_snapshot(
        snapshot_id,
        model_name=first_spec.model_name,
        model_version=first_spec.model_version,
        preprocessing=first_spec.preprocessing,
        dimensions=first_spec.dimensions,
        chunking_version=first_spec.chunking_signature,
    )
    second = build_vector_index(
        store,
        snapshot_id,
        mode="hybrid",
        spec=second_spec,
        provider=second_provider,
    )
    second_chunks = store.list_vector_chunks_for_snapshot(
        snapshot_id,
        model_name=second_spec.model_name,
        model_version=second_spec.model_version,
        preprocessing=second_spec.preprocessing,
        dimensions=second_spec.dimensions,
        chunking_version=second_spec.chunking_signature,
    )

    assert first_chunks and second_chunks
    assert {chunk["vector_key"] for chunk in first_chunks}.isdisjoint(
        {chunk["vector_key"] for chunk in second_chunks}
    )
    assert {chunk["chunk_id"] for chunk in first_chunks}.isdisjoint(
        {chunk["chunk_id"] for chunk in second_chunks}
    )
    assert second.computed_vectors == first.unique_vector_keys
    assert store.count_embedding_vectors() == first.unique_vector_keys * 2
