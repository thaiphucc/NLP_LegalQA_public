"""Acceptance tests for extractive answers, clarification, and API boundaries."""

from __future__ import annotations

import json
import logging
from datetime import date
from pathlib import Path

from fastapi.testclient import TestClient

from _search_helpers import LocalSearchBackend, make_source_document, persist_document
from legal_scraper.national.answers import Question, answer
from legal_scraper.national.api import create_app
from legal_scraper.national.store import NationalStore


def _tt03_store(tmp_path: Path) -> tuple[NationalStore, LocalSearchBackend]:
    store = NationalStore(tmp_path)
    document = make_source_document(
        """
        <p>Điều 3. Giải thích từ ngữ</p>
        <p>1. Người lao động là người làm việc theo hợp đồng.</p>
        <p>2. Người lao động trong lĩnh vực thể dục thể thao gồm huấn luyện viên, vận động viên và hướng dẫn viên thể thao.</p>
        """,
        source_id="tt03-2017",
        document_number="03/2017/TT-BVHTTDL",
        title="Thông tư 03/2017/TT-BVHTTDL",
        organs=("Bộ Văn hóa, Thể thao và Du lịch",),
        fields=("Lao động", "Thể dục thể thao"),
        doc_type="Thông tư",
    )
    _, revision_id, _ = persist_document(store, document)
    store.create_snapshot("snap-1", [revision_id])
    store.set_active_snapshot("snap-1", manifest_hash="fixture-manifest")
    return store, LocalSearchBackend(store)


def test_answer_lookup_returns_quoted_citation(tmp_path: Path) -> None:
    store, backend = _tt03_store(tmp_path)

    result = answer(
        Question(
            query="Thông tư 03/2017/TT-BVHTTDL định nghĩa người lao động trong lĩnh vực thể dục thể thao thế nào?",
            mode="lookup",
        ),
        store=store,
        backend=backend,
        snapshot_id="snap-1",
    )

    assert result.snapshot_id == "snap-1"
    assert result.status == "quoted"
    assert result.answer is not None
    assert "huấn luyện viên" in result.answer
    assert result.citations
    citation = result.citations[0]
    assert citation.status == "valid"
    assert "huấn luyện viên" in (citation.quote or "")
    assert citation.document_number == "03/2017/TT-BVHTTDL"
    assert citation.issuers == ("Bộ Văn hóa, Thể thao và Du lịch",)
    assert result.missing_fields == ()
    assert result.coverage["national_completeness"] == "unknown"


def test_answer_duplicate_document_number_asks_for_jurisdiction_and_respects_choice(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    dong_nai = make_source_document(
        "<p>Điều 1. Phạm vi điều chỉnh</p><p>Quy định đặc thù của Đồng Nai.</p>",
        source_id="dn-134",
        document_number="134/2026/QĐ-UBND",
        title="Quy định Đồng Nai",
        organs=("UBND tỉnh Đồng Nai",),
        fields=("Hành chính",),
        regions=("Đồng Nai",),
        doc_type="Quyết định",
    )
    vinh_long = make_source_document(
        "<p>Điều 1. Phạm vi điều chỉnh</p><p>Quy định đặc thù của Vĩnh Long.</p>",
        source_id="vl-134",
        document_number="134/2026/QĐ-UBND",
        title="Quy định Vĩnh Long",
        organs=("UBND tỉnh Vĩnh Long",),
        fields=("Hành chính",),
        regions=("Vĩnh Long",),
        doc_type="Quyết định",
    )
    dn_id, dn_rev, _ = persist_document(store, dong_nai)
    vl_id, vl_rev, _ = persist_document(store, vinh_long)
    store.create_snapshot("snap-dup", [dn_rev, vl_rev])
    backend = LocalSearchBackend(store)

    ambiguous = answer(
        Question(
            query="Quyết định 134/2026/QĐ-UBND quy định gì?",
            mode="lookup",
        ),
        store=store,
        backend=backend,
        snapshot_id="snap-dup",
    )

    assert ambiguous.status == "needs_clarification"
    assert ambiguous.reason == "duplicate_document_number"
    assert "jurisdiction" in ambiguous.missing_fields
    assert ambiguous.citations == ()
    assert len(ambiguous.candidates) == 2
    assert {item["document_id"] for item in ambiguous.candidates} == {dn_id, vl_id}

    chosen = answer(
        Question(
            query="Quyết định 134/2026/QĐ-UBND quy định gì?",
            mode="lookup",
            jurisdiction="Vĩnh Long",
        ),
        store=store,
        backend=backend,
        snapshot_id="snap-dup",
    )

    assert chosen.status == "quoted"
    assert chosen.answer is not None
    assert "Vĩnh Long" in chosen.answer
    assert "Đồng Nai" not in chosen.answer
    assert chosen.citations
    assert all(citation.source_id == "vl-134" for citation in chosen.citations)


def test_answer_does_not_answer_from_document_title_alone(tmp_path: Path) -> None:
    store = NationalStore(tmp_path)
    document = make_source_document(
        "<p>Điều 1. Phạm vi điều chỉnh</p><p>Nội dung khác hoàn toàn.</p>",
        source_id="title-only",
        document_number="99/2026/QH15",
        title="Luật Đặc Biệt XYZ",
    )
    _, revision_id, _ = persist_document(store, document)
    store.create_snapshot("snap-1", [revision_id])
    backend = LocalSearchBackend(store)

    result = answer(
        Question(query="Luật Đặc Biệt XYZ quy định gì?", mode="lookup"),
        store=store,
        backend=backend,
        snapshot_id="snap-1",
    )

    assert result.status == "out_of_coverage"
    assert result.citations == ()
    assert result.answer is None


def test_answer_applicability_without_reviewed_rules_is_insufficient(tmp_path: Path) -> None:
    store, backend = _tt03_store(tmp_path)

    missing_date = answer(
        Question(
            query="Thông tư 03/2017/TT-BVHTTDL còn áp dụng cho tôi không?",
            mode="applicability",
            jurisdiction="Hà Nội",
        ),
        store=store,
        backend=backend,
        snapshot_id="snap-1",
    )
    assert missing_date.status == "needs_clarification"
    assert "as_of" in missing_date.missing_fields
    assert missing_date.citations == ()

    result = answer(
        Question(
            query="Thông tư 03/2017/TT-BVHTTDL còn áp dụng cho tôi không?",
            mode="applicability",
            as_of=date(2026, 1, 1),
            jurisdiction="Hà Nội",
        ),
        store=store,
        backend=backend,
        snapshot_id="snap-1",
    )

    assert result.status == "insufficient_evidence"
    assert result.reason is not None
    assert "applicability" in result.reason
    assert result.citations == ()
    assert result.answer is None


def test_lookup_on_applicability_question_does_not_imply_conclusion(tmp_path: Path) -> None:
    store, backend = _tt03_store(tmp_path)

    result = answer(
        Question(
            query="Thông tư 03/2017/TT-BVHTTDL còn áp dụng cho tôi không?",
            mode="lookup",
            as_of=date(2026, 1, 1),
            jurisdiction="Hà Nội",
        ),
        store=store,
        backend=backend,
        snapshot_id="snap-1",
    )

    assert result.status == "needs_clarification"
    assert result.reason == "applicability_requires_applicability_mode"
    assert "mode" in result.missing_fields
    assert result.citations == ()


def test_unclear_intent_asks_clarification(tmp_path: Path) -> None:
    store, backend = _tt03_store(tmp_path)

    result = answer(
        Question(query="Thông tư 03/2017/TT-BVHTTDL", mode="lookup"),
        store=store,
        backend=backend,
        snapshot_id="snap-1",
    )

    assert result.status == "needs_clarification"
    assert result.reason == "intent_unclear"
    assert "intent" in result.missing_fields
    assert result.citations == ()


def test_answer_does_not_quote_review_required_evidence(tmp_path: Path) -> None:
    store = NationalStore(tmp_path)
    document = make_source_document(
        "<p>Đoạn văn không có cấu trúc điều khoản.</p>",
        source_id="ambiguous-doc",
        document_number="88/2026/QH15",
        title="Văn bản mơ hồ",
    )
    _, revision_id, _ = persist_document(store, document)
    store.create_snapshot("snap-1", [revision_id])
    backend = LocalSearchBackend(store)

    result = answer(
        Question(
            query="Đoạn văn không có cấu trúc điều khoản quy định gì?",
            mode="lookup",
        ),
        store=store,
        backend=backend,
        snapshot_id="snap-1",
    )

    assert result.status == "insufficient_evidence"
    assert result.reason == "evidence_requires_review"
    assert result.citations == ()
    assert result.answer is None


def test_api_ready_coverage_and_answers_endpoints(
    tmp_path: Path,
    caplog,
) -> None:
    store, backend = _tt03_store(tmp_path)
    coverage_dir = store.runs_dir / "run-1"
    coverage_dir.mkdir(parents=True, exist_ok=True)
    coverage_payload = {
        "run_id": "run-1",
        "status": "completed",
        "national_completeness": "unknown",
        "inventory": {"unique_source_ids": 1, "pages": 1},
        "buckets": {"in_range": 1, "undated": 0, "outside_range": 0},
        "errors": [],
    }
    (coverage_dir / "coverage.json").write_text(
        json.dumps(coverage_payload, ensure_ascii=False),
        encoding="utf-8",
    )
    store.update_snapshot_status(
        "snap-1",
        "ready",
        coverage_path="runs/run-1/coverage.json",
    )
    app = create_app(store=store, backend=backend)
    caplog.set_level(logging.INFO)

    with TestClient(app) as client:
        ready = client.get("/national/ready")
        coverage = client.get("/national/coverage")
        secret_query = "Thông tư 03/2017/TT-BVHTTDL định nghĩa người lao động thế nào?"
        response = client.post(
            "/national/answers",
            json={"query": secret_query, "mode": "lookup"},
        )
        bad_mode = client.post(
            "/national/answers",
            json={"query": "x", "mode": "unsupported"},
        )
        blank_query = client.post(
            "/national/answers",
            json={"query": "   ", "mode": "lookup"},
        )

    assert ready.status_code == 200
    assert ready.json() == {"status": "ready", "snapshot_id": "snap-1"}
    assert coverage.status_code == 200
    assert coverage.json()["run_id"] == "run-1"
    assert response.status_code == 200
    body = response.json()
    assert body["snapshot_id"] == "snap-1"
    assert body["status"] == "quoted"
    assert body["citations"]
    for key in ("snapshot_id", "status", "reason", "answer", "citations", "missing_fields", "coverage"):
        assert key in body
    assert bad_mode.status_code == 422
    assert blank_query.status_code == 422
    assert secret_query not in caplog.text


def test_api_without_ready_snapshot_returns_503(tmp_path: Path) -> None:
    store = NationalStore(tmp_path)
    backend = LocalSearchBackend(store)
    app = create_app(store=store, backend=backend)

    with TestClient(app) as client:
        ready = client.get("/national/ready")
        response = client.post(
            "/national/answers",
            json={"query": "Thông tư 03/2017/TT-BVHTTDL định nghĩa gì?", "mode": "lookup"},
        )

    assert ready.status_code == 503
    assert response.status_code == 503
    assert "không có quy định" not in response.text.casefold()


def test_api_backend_connection_loss_returns_503_not_no_regulation(tmp_path: Path) -> None:
    store, _ = _tt03_store(tmp_path)
    unavailable = LocalSearchBackend(store, unavailable=True)
    app = create_app(store=store, backend=unavailable)

    with TestClient(app) as client:
        ready = client.get("/national/ready")
        response = client.post(
            "/national/answers",
            json={
                "query": "Thông tư 03/2017/TT-BVHTTDL định nghĩa người lao động thế nào?",
                "mode": "lookup",
            },
        )

    assert ready.status_code == 503
    assert response.status_code == 503
    assert "không có quy định" not in response.text.casefold()
