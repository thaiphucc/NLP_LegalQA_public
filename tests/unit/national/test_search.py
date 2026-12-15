"""Acceptance tests for national corpus search and evidence selection."""

from __future__ import annotations

from pathlib import Path

from _search_helpers import LocalSearchBackend, make_source_document, persist_document
from legal_scraper.national.search import escape_lucene_query, search
from legal_scraper.national.store import NationalStore


def test_search_finds_exact_clause_by_number_despite_spacing(tmp_path: Path) -> None:
    store = NationalStore(tmp_path)
    document = make_source_document(
        """
        <p>Điều 3. Giải thích từ ngữ</p>
        <p>1. Người lao động là người làm việc theo hợp đồng.</p>
        <p>2. Người lao động trong lĩnh vực thể dục thể thao gồm huấn luyện viên, vận động viên và hướng dẫn viên thể thao.</p>
        """,
        source_id="tt03",
        document_number="03/2017/TT-BVHTTDL",
        title="Thông tư 03/2017/TT-BVHTTDL",
        organs=("Bộ Văn hóa, Thể thao và Du lịch",),
        fields=("Lao động", "Thể dục thể thao"),
        doc_type="Thông tư",
    )
    _, revision_id, _ = persist_document(store, document)
    store.create_snapshot("snap-1", [revision_id])
    backend = LocalSearchBackend(store)

    results = search(
        "Thông tư 03 / 2017 / TT - BVHTTDL khoản 2 Điều 3 định nghĩa người lao động thế nào?",
        snapshot_id="snap-1",
        jurisdiction=None,
        as_of=None,
        backend=backend,
        store=store,
    )

    assert results
    best = results[0]
    assert best.kind == "clause"
    assert best.label == "2"
    assert "article:3" in best.structural_path
    assert "clause:2" in best.structural_path
    assert best.document_number == "03/2017/TT-BVHTTDL"
    assert best.issuers == ("Bộ Văn hóa, Thể thao và Du lịch",)
    assert "huấn luyện viên" in best.text
    assert best.score == max(item.score for item in results)


def test_escape_lucene_query_removes_search_syntax() -> None:
    escaped = escape_lucene_query('vượt + đèn (đỏ) * ? : "ok"')

    assert escaped
    assert "+" not in escaped
    assert "*" not in escaped
    assert "?" not in escaped
    assert "(" not in escaped
    assert ")" not in escaped
    assert ":" not in escaped
    assert '"vượt"' in escaped
    assert '"ok"' in escaped


def test_search_returns_issuer_and_keeps_unclassified_document(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    classified = make_source_document(
        "<p>Điều 1. Phạm vi</p><p>Người lao động thể thao có quyền và nghĩa vụ.</p>",
        source_id="classified",
        document_number="01/2024/TT-A",
        title="Văn bản có lĩnh vực",
        organs=("Bộ A",),
        fields=("Thể dục thể thao",),
    )
    unclassified = make_source_document(
        "<p>Điều 1. Phạm vi</p><p>Người lao động thể thao có quyền và nghĩa vụ.</p>",
        source_id="unclassified",
        document_number="02/2024/TT-B",
        title="Văn bản chưa phân loại",
        organs=("Bộ B",),
        fields=("Chưa phân loại",),
    )
    doc_a, rev_a, _ = persist_document(store, classified)
    doc_b, rev_b, _ = persist_document(store, unclassified)
    store.create_snapshot("snap-1", [rev_a, rev_b])
    backend = LocalSearchBackend(store)

    results = search(
        "người lao động thể thao",
        snapshot_id="snap-1",
        jurisdiction=None,
        as_of=None,
        backend=backend,
        store=store,
    )

    by_document = {}
    for evidence in results:
        by_document.setdefault(evidence.document_id, evidence)
    assert doc_a in by_document
    assert doc_b in by_document
    assert by_document[doc_a].issuers == ("Bộ A",)
    assert by_document[doc_b].issuers == ("Bộ B",)
    assert by_document[doc_a].score >= by_document[doc_b].score


def test_search_does_not_mix_snapshots(tmp_path: Path) -> None:
    store = NationalStore(tmp_path)
    doc_one = make_source_document(
        "<p>Điều 1. Phạm vi</p><p>Từ khóa alpha thuộc snapshot một.</p>",
        source_id="snap-doc-1",
        document_number="01/2024/QH15",
    )
    doc_two = make_source_document(
        "<p>Điều 1. Phạm vi</p><p>Từ khóa alpha thuộc snapshot hai.</p>",
        source_id="snap-doc-2",
        document_number="02/2024/QH15",
    )
    doc_one_id, rev_one, _ = persist_document(store, doc_one)
    doc_two_id, rev_two, _ = persist_document(store, doc_two)
    store.create_snapshot("snap-a", [rev_one])
    store.create_snapshot("snap-b", [rev_two])
    backend = LocalSearchBackend(store)

    results_a = search(
        "alpha",
        snapshot_id="snap-a",
        jurisdiction=None,
        as_of=None,
        backend=backend,
        store=store,
    )
    results_b = search(
        "alpha",
        snapshot_id="snap-b",
        jurisdiction=None,
        as_of=None,
        backend=backend,
        store=store,
    )

    assert results_a and all(item.snapshot_id == "snap-a" for item in results_a)
    assert results_b and all(item.snapshot_id == "snap-b" for item in results_b)
    assert {item.document_id for item in results_a} == {doc_one_id}
    assert {item.document_id for item in results_b} == {doc_two_id}


def test_search_prioritizes_exact_coordinate_and_adds_parent(tmp_path: Path) -> None:
    store = NationalStore(tmp_path)
    document = make_source_document(
        """
        <p>Điều 3. Quy định chung</p>
        <p>1. Khoản một.</p>
        <p>2. Khoản hai có cụm từ ngoại lệ.</p>
        <p>Điều 4. Quy định khác</p>
        <p>1. Khoản một.</p>
        <p>2. Khoản hai cũng có cụm từ ngoại lệ.</p>
        """,
        source_id="coord-doc",
        document_number="10/2024/QH15",
        title="Luật thử nghiệm",
    )
    _, revision_id, _ = persist_document(store, document)
    store.create_snapshot("snap-1", [revision_id])
    backend = LocalSearchBackend(store)

    results = search(
        "Luật 10/2024/QH15 khoản 2 Điều 3 ngoại lệ",
        snapshot_id="snap-1",
        jurisdiction=None,
        as_of=None,
        backend=backend,
        store=store,
    )

    assert results[0].kind == "clause"
    assert results[0].label == "2"
    assert "article:3" in results[0].structural_path
    assert results[0].match_reason == "coordinate"
    assert any(item.match_reason == "parent" and "article:3" in item.structural_path for item in results)
    assert all("article:4" not in item.structural_path for item in results[:2])


def test_search_prefers_attached_quy_che_for_attached_document_query(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    document = make_source_document(
        """
        <p>Điều 1. Phạm vi điều chỉnh</p>
        <p>Nội dung của Quyết định.</p>
        <p>QUY CHẾ</p>
        <p>(Ban hành kèm theo Quyết định số 114/2026/QĐ-UBND)</p>
        <p>Điều 1. Phạm vi điều chỉnh của Quy chế</p>
        <p>Nội dung của Quy chế.</p>
        """,
        source_id="cantho-114",
        document_number="114/2026/QĐ-UBND",
        title="Quyết định 114/2026/QĐ-UBND",
        organs=("UBND thành phố Cần Thơ",),
        fields=("Hành chính",),
        regions=("Cần Thơ",),
        doc_type="Quyết định",
    )
    _, revision_id, _ = persist_document(store, document)
    store.create_snapshot("snap-1", [revision_id])
    backend = LocalSearchBackend(store)

    results = search(
        "Điều 1 của Quy chế kèm Quyết định 114/2026/QĐ-UBND của Cần Thơ",
        snapshot_id="snap-1",
        jurisdiction="Cần Thơ",
        as_of=None,
        backend=backend,
        store=store,
    )

    assert results
    assert results[0].section_id.startswith("attached:")
    assert "Quy chế" in results[0].text
    assert all("Quy chế" in item.text or item.match_reason != "coordinate" for item in results)


def test_natural_query_escapes_fulltext_and_adds_related_exception(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    document = make_source_document(
        """
        <p>Điều 2. Giải thích từ ngữ</p>
        <p>1. Người lao động thể thao được hiểu là huấn luyện viên hoặc vận động viên.</p>
        <p>Điều 5. Ngoại lệ</p>
        <p>1. Ngoại lệ đặc biệt: trường hợp này phải có chứng chỉ.</p>
        """,
        source_id="def-doc",
        document_number="20/2024/QH15",
        title="Luật thể thao",
        fields=("Thể dục thể thao",),
    )
    _, revision_id, _ = persist_document(store, document)
    store.create_snapshot("snap-1", [revision_id])
    backend = LocalSearchBackend(store)

    results = search(
        'người lao động thể thao + (định nghĩa) * ?',
        snapshot_id="snap-1",
        jurisdiction=None,
        as_of=None,
        backend=backend,
        store=store,
    )

    assert backend.fulltext_queries
    last_query = backend.fulltext_queries[-1]
    assert "+" not in last_query
    assert "*" not in last_query
    assert "?" not in last_query
    assert "(" not in last_query
    assert any(item.match_reason == "related" and "Ngoại lệ đặc biệt" in item.text for item in results)


def test_search_common_words_cannot_support_fabricated_name(tmp_path: Path) -> None:
    store = NationalStore(tmp_path)
    document = make_source_document(
        "<p>Điều 1. Phạm vi</p><p>1. Nghị quyết quy định chung.</p>",
        source_id="common-word-doc",
        document_number="98/2024/QH15",
        title="Nghị quyết thử nghiệm",
    )
    _, revision_id, _ = persist_document(store, document)
    store.create_snapshot("snap-1", [revision_id])

    results = search(
        "Nghị quyết Sao Hỏa Lam",
        snapshot_id="snap-1",
        jurisdiction=None,
        as_of=None,
        backend=LocalSearchBackend(store),
        store=store,
    )

    assert results == []


def test_search_missing_requested_article_returns_no_other_passage(tmp_path: Path) -> None:
    store = NationalStore(tmp_path)
    document = make_source_document(
        """
        <p>Điều 1. Quy định đặc thù</p>
        <p>1. Nội dung đặc thù về an toàn.</p>
        <p>Điều 2. Quy định khác</p>
        <p>1. Nội dung khác về trách nhiệm.</p>
        """,
        source_id="missing-coordinate-doc",
        document_number="50/2024/QH15",
        title="Luật quy định đặc thù",
    )
    _, revision_id, _ = persist_document(store, document)
    store.create_snapshot("snap-1", [revision_id])

    results = search(
        "Luật 50/2024/QH15 Điều 9 quy định đặc thù gì?",
        snapshot_id="snap-1",
        jurisdiction=None,
        as_of=None,
        backend=LocalSearchBackend(store),
        store=store,
    )

    assert results == []


def test_search_returns_no_evidence_for_existing_document_and_missing_topic(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    document = make_source_document(
        "<p>Điều 1. Phạm vi</p><p>Quy định về trật tự đô thị.</p>",
        source_id="missing-topic-doc",
        document_number="77/2024/QH15",
        title="Luật thử nghiệm",
    )
    _, revision_id, _ = persist_document(store, document)
    store.create_snapshot("snap-1", [revision_id])
    backend = LocalSearchBackend(store)

    results = search(
        "Luật 77/2024/QH15 quy định gì về Sao Hỏa Lam?",
        snapshot_id="snap-1",
        backend=backend,
        store=store,
        search_mode="fulltext",
    )

    assert results == []
