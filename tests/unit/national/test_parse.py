"""Acceptance tests for Vietnamese legal structure parsing and citation evidence."""

from __future__ import annotations

import json
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path

from legal_scraper.national.documents import SourceDocument, store_document
from legal_scraper.national.evidence import citation_for
from legal_scraper.national.parse import (
    ParsedDocument,
    parse_document,
    store_parsed_document,
)
from legal_scraper.national.store import NationalStore


def _source_document(
    content_html: str,
    *,
    source_id: str = "doc-1",
    document_number: str = "35/2024/QH15",
    title: str = "Luật Đường bộ",
    source: str = "phapluat.gov.vn",
) -> SourceDocument:
    return SourceDocument(
        source=source,
        source_id=source_id,
        document_number=document_number,
        title=title,
        issue_date=date(2024, 11, 29),
        effect_date=date(2025, 1, 1),
        doc_group="Văn bản pháp quy",
        doc_type="Luật",
        effect_status="Còn hiệu lực",
        organs=("Quốc hội",),
        fields=("Giao thông",),
        content_html=content_html,
        raw_metadata={"docGUId": source_id},
        source_url=f"https://phapluat.gov.vn/api/legal-documents/detail?docGUId={source_id}&tabName=noidung",
        readable_url=f"https://phapluat.gov.vn/legal-documents/{source_id}",
        fetched_at=datetime(2026, 12, 15, 8, 0, tzinfo=timezone.utc),
    )


def _annex_fixture() -> dict:
    path = Path(__file__).resolve().parents[2] / "fixtures" / "national" / "tt_bnv_04_2024.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _annex_fixture_document() -> SourceDocument:
    fixture = _annex_fixture()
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


def _persist(
    store: NationalStore,
    document: SourceDocument,
    *,
    snapshot_id: str = "snapshot-1",
) -> tuple[Path, ParsedDocument, str]:
    stored = store_document(store, document)
    parsed = parse_document(
        document,
        document_id=stored.document_id,
        revision_id=stored.revision_id,
    )
    store_parsed_document(store, parsed)
    store.create_snapshot(snapshot_id, [stored.revision_id])
    return Path(stored.revision_id), parsed, snapshot_id


def test_two_article_one_headings_in_main_and_attached_get_distinct_coordinates() -> None:
    document = _source_document(
        """
        <p>QUYẾT ĐỊNH</p>
        <p>Điều 1. Phạm vi điều chỉnh</p>
        <p>Quyết định này quy định việc ban hành Quy chế quản lý.</p>
        <p>QUY CHẾ</p>
        <p>(Ban hành kèm theo Quyết định số 114/2026/QĐ-UBND)</p>
        <p>Điều 1. Phạm vi điều chỉnh của Quy chế</p>
        <p>Quy chế này quy định trách nhiệm của các cơ quan, đơn vị.</p>
        """
    )

    parsed = parse_document(document, document_id="doc-1", revision_id="rev-1")

    articles = [span for span in parsed.spans if span.kind == "article" and span.label == "1"]
    assert len(articles) == 2
    assert {span.section_id for span in articles} == {"main", "attached:1"}
    assert len({span.start for span in articles}) == 2
    assert len({span.end for span in articles}) == 2
    assert len({span.structural_path for span in articles}) == 2
    for span in articles:
        assert parsed.content_text[span.start : span.end] == span.text
    main_article = next(span for span in articles if span.section_id == "main")
    attached_article = next(span for span in articles if span.section_id == "attached:1")
    assert "Quyết định này" in main_article.text
    assert "Quy chế này" in attached_article.text
    assert "Quy chế này" not in main_article.text
    assert [section.kind for section in parsed.sections] == ["main", "attached"]


def test_duplicate_article_headings_in_same_section_use_occurrence_paths() -> None:
    document = _source_document(
        """
        <p>Điều 1. Phạm vi thứ nhất</p>
        <p>Nội dung thứ nhất.</p>
        <p>Điều 1. Phạm vi thứ hai</p>
        <p>Nội dung thứ hai.</p>
        """
    )

    parsed = parse_document(document, document_id="doc-1", revision_id="rev-1")

    articles = [span for span in parsed.spans if span.kind == "article"]
    assert [span.occurrence for span in articles] == [1, 2]
    assert {span.structural_path for span in articles} == {
        "main/article:1",
        "main/article:1#2",
    }
    assert len({span.span_id for span in articles}) == 2
    assert len({span.start for span in articles}) == 2


def test_citation_matches_exact_punctuation_and_offsets(tmp_path: Path) -> None:
    document = _source_document(
        """
        <p>Điều 3. Nguyên tắc thực hiện</p>
        <p>1. Tổ chức, cá nhân phải tuân thủ: "Không được làm giả"; đồng thời bảo đảm tính công khai — minh bạch.</p>
        <p>2. Thông tin phải được công bố kịp thời.</p>
        """,
        source_id="172475",
        document_number="35/2024/QH15",
        title="Luật Đường bộ",
    )
    store = NationalStore(tmp_path)
    stored = store_document(store, document)
    parsed = parse_document(
        document,
        document_id=stored.document_id,
        revision_id=stored.revision_id,
    )
    store_parsed_document(store, parsed)
    store.create_snapshot("snap-1", [stored.revision_id])
    assert parse_document(document, document_id=stored.document_id).revision_id == stored.revision_id

    clause = next(span for span in parsed.spans if span.kind == "clause" and span.label == "1")
    citation = citation_for(clause.span_id, "snap-1", store=store)

    assert citation.status == "valid"
    assert citation.quote == (
        '1. Tổ chức, cá nhân phải tuân thủ: "Không được làm giả"; '
        "đồng thời bảo đảm tính công khai — minh bạch."
    )
    assert parsed.content_text[clause.start : clause.end] == citation.quote
    assert citation.start == clause.start
    assert citation.end == clause.end
    assert citation.document_number == "35/2024/QH15"
    assert citation.issuers == ("Quốc hội",)
    assert citation.section_id == "main"
    assert citation.structural_path == "main/article:3/clause:1"
    assert citation.source_url is not None
    assert citation.readable_url == "https://phapluat.gov.vn/legal-documents/172475"
    assert citation.legal_content_hash == document.legal_content_hash
    assert citation.fetched_at == datetime(2026, 12, 15, 8, 0, tzinfo=timezone.utc)


def test_table_span_keeps_title_headers_and_units_in_citation(tmp_path: Path) -> None:
    document = _source_document(
        """
        <p>Điều 4. Mức phạt</p>
        <p>Bảng 1. Mức phạt vi phạm hành chính (Đơn vị: đồng)</p>
        <table>
          <tr><th>Hành vi</th><th>Mức phạt</th></tr>
          <tr><td>Không đội mũ bảo hiểm</td><td>400.000</td></tr>
          <tr><td>Vượt đèn đỏ</td><td>800.000</td></tr>
        </table>
        """
    )
    store = NationalStore(tmp_path)
    stored = store_document(store, document)
    parsed = parse_document(
        document,
        document_id=stored.document_id,
        revision_id=stored.revision_id,
    )
    store_parsed_document(store, parsed)

    assert parsed.tables
    table = parsed.tables[0]
    assert table.title.startswith("Bảng 1.")
    assert table.headers == ("Hành vi", "Mức phạt")
    assert table.rows[0] == ("Không đội mũ bảo hiểm", "400.000")
    assert "đồng" in table.units
    table_span = next(span for span in parsed.spans if span.span_id == table.span_id)
    assert table_span.table_title == table.title
    assert "đồng" in table_span.table_units
    assert parsed.content_text[table_span.start : table_span.end] == table_span.text
    store.create_snapshot("snap-table", [stored.revision_id])
    citation = citation_for(table_span.span_id, "snap-table", store=store)

    assert citation.status == "valid"
    assert citation.table_title == table.title
    assert citation.table_units == ("đồng",)
    assert "Không đội mũ bảo hiểm | 400.000" in citation.quote


def test_amendment_quote_does_not_create_fake_clause() -> None:
    document = _source_document(
        """
        <p>Điều 1. Sửa đổi, bổ sung một số điều của Luật Đấu giá tài sản</p>
        <p>1. Sửa đổi, bổ sung khoản 2 Điều 3 như sau:</p>
        <p>"2. Tổ chức, cá nhân có quyền đấu giá tài sản theo quy định của pháp luật."</p>
        """
    )

    parsed = parse_document(document, document_id="doc-1", revision_id="rev-1")

    clauses = [span for span in parsed.spans if span.kind == "clause"]
    assert [(span.label, span.structural_path) for span in clauses] == [
        ("1", "main/article:1/clause:1")
    ]
    quote = next(span for span in parsed.spans if span.kind == "quoted_amendment")
    assert quote.label == "2" or quote.amendment_target is not None
    assert quote.amendment_target is not None
    assert "khoản 2 điều 3" in quote.amendment_target.casefold()
    assert quote.parent_span_id == clauses[0].span_id
    assert quote.text.startswith('"2. Tổ chức')
    assert parsed.content_text[quote.start : quote.end] == quote.text
    assert not quote.review_required


def test_multiline_amendment_quote_keeps_internal_target_articles_quoted() -> None:
    document = _source_document(
        """
        <p>Điều 1. Sửa đổi, bổ sung một số điều của Luật Đấu giá tài sản</p>
        <p>1. Sửa đổi khoản 2 Điều 3 như sau:</p>
        <p>a) Sửa đổi điểm a khoản 2 như sau:</p>
        <p>"a) Nội dung điểm được sửa đổi.".</p>
        <p>22. Sửa đổi, bổ sung Điều 36 và Điều 37 như sau:</p>
        <p>"Điều 36. Xem tài sản đấu giá</p>
        <p>Nội dung điều 36.</p>
        <p>Điều 37. Địa điểm tổ chức phiên đấu giá</p>
        <p>Nội dung điều 37.".</p>
        <p>23. Sửa đổi Điều 38 như sau:</p>
        <p>"Điều 38. Quy định khác</p>
        <p>Nội dung điều 38."</p>
        """
    )

    parsed = parse_document(document, document_id="doc-1", revision_id="rev-1")

    articles = [span for span in parsed.spans if span.kind == "article"]
    assert [(span.label, span.structural_path) for span in articles] == [
        ("1", "main/article:1")
    ]
    clauses = [span for span in parsed.spans if span.kind == "clause"]
    assert any(span.label == "1" for span in clauses)
    assert any(span.label == "22" for span in clauses)
    assert any(span.label == "23" for span in clauses)
    point_intro = next(
        span
        for span in parsed.spans
        if span.kind == "point"
        and span.label == "a"
        and span.text.startswith("a) Sửa đổi")
    )
    assert point_intro.structural_path == "main/article:1/clause:1/point:a"
    quotes = [span for span in parsed.spans if span.kind == "quoted_amendment"]
    assert len(quotes) >= 3
    combined = next(quote for quote in quotes if "Điều 37" in quote.text)
    assert "Điều 36" in combined.text
    assert "Điều 38" not in combined.text
    assert combined.parent_span_id is not None
    assert not combined.review_required
    assert all(
        span.kind != "article" or span.label == "1"
        for span in parsed.spans
    )


def test_layout_tables_are_not_emitted_as_real_table_spans() -> None:
    document = _source_document(
        """
        <table>
          <tr><td>ỦY BAN NHÂN DÂN THÀNH PHỐ CẦN THƠ</td>
              <td>CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM Độc lập - Tự do - Hạnh phúc</td></tr>
          <tr><td>Số: 114/2026/QĐ-UBND</td><td>Cần Thơ, ngày 14 tháng 12 năm 2026</td></tr>
        </table>
        <p>Điều 1. Phạm vi điều chỉnh</p>
        <p>Nội dung điều 1.</p>
        <p>Bảng 1. Mức phạt (Đơn vị: đồng)</p>
        <table>
          <tr><th>Hành vi</th><th>Mức phạt</th></tr>
          <tr><td>Không đội mũ</td><td>400.000</td></tr>
          <tr><td>Vượt đèn đỏ</td><td>800.000</td></tr>
        </table>
        <table>
          <tr><td>Nơi nhận:</td><td>- Văn phòng Chính phủ;</td></tr>
          <tr><td></td><td>- Bộ Tư pháp;</td></tr>
        </table>
        """
    )

    parsed = parse_document(document, document_id="doc-1", revision_id="rev-1")
    tables = [span for span in parsed.spans if span.kind == "table"]
    assert len(tables) == 1
    assert "Hành vi" in tables[0].text
    assert "400.000" in tables[0].text
    assert "Nơi nhận" not in tables[0].text
    assert "ỦY BAN NHÂN DÂN" not in tables[0].text
    assert any(block.reason == "signature_footer" for block in parsed.blocks)
    assert any(block.reason == "document_header" for block in parsed.blocks)


def test_parser_supports_alphanumeric_clause_and_points_directly_under_article() -> None:
    document = _source_document(
        """
        <p>Điều 2. Quy định chung</p>
        <p>a) Điểm trực tiếp thứ nhất.</p>
        <p>đ) Điểm trực tiếp thứ hai.</p>
        <p>2a. Khoản có hậu tố chữ.</p>
        """
    )

    parsed = parse_document(document, document_id="doc-1", revision_id="rev-1")

    article = next(span for span in parsed.spans if span.kind == "article")
    points = [span for span in parsed.spans if span.kind == "point"]
    clause = next(span for span in parsed.spans if span.kind == "clause")
    assert [span.label for span in points] == ["a", "đ"]
    assert all(span.parent_span_id == article.span_id for span in points)
    assert {span.structural_path for span in points} == {
        "main/article:2/point:a",
        "main/article:2/point:đ",
    }
    assert clause.label == "2a"
    assert clause.parent_span_id == article.span_id
    assert clause.structural_path == "main/article:2/clause:2a"


def test_every_block_has_location_and_signature_does_not_cut_attached_sections() -> None:
    document = _source_document(
        """
        <p>CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM</p>
        <p>Độc lập - Tự do - Hạnh phúc</p>
        <p>QUYẾT ĐỊNH</p>
        <p>Điều 1. Phạm vi điều chỉnh</p>
        <p>Nội dung chính của quyết định.</p>
        <p>Nơi nhận:</p>
        <p>- Như trên;</p>
        <p>TM. ỦY BAN NHÂN DÂN</p>
        <p>CHỦ TỊCH</p>
        <p>Nguyễn Văn A</p>
        <p>PHỤ LỤC</p>
        <p>Điều 1. Nội dung phụ lục</p>
        <p>Nội dung tiếp tục sau chữ ký.</p>
        """
    )

    parsed = parse_document(document, document_id="doc-1", revision_id="rev-1")

    assert parsed.blocks
    for block in parsed.blocks:
        assert 0 <= block.start < block.end <= len(parsed.content_text)
        assert parsed.content_text[block.start : block.end] == block.text
        assert block.reason is not None or block.span_id is not None
    assert any(block.reason == "document_header" for block in parsed.blocks)
    signature_blocks = [block for block in parsed.blocks if block.reason == "signature_footer"]
    assert signature_blocks
    signature_end = max(block.end for block in signature_blocks)
    assert any(span.start >= signature_end for span in parsed.spans)
    assert any(section.kind == "annex" for section in parsed.sections)
    annex_article = next(
        span for span in parsed.spans if span.section_id.startswith("annex:") and span.kind == "article"
    )
    assert "sau chữ ký" in annex_article.text


def test_ambiguous_unstructured_text_stays_document_level_and_requires_review(
    tmp_path: Path,
) -> None:
    document = _source_document(
        "<p>Một đoạn văn không có cấu trúc điều khoản.</p><p>Dòng thứ hai.</p>"
    )

    parsed = parse_document(document, document_id="doc-1", revision_id="rev-1")

    spans = list(parsed.spans)
    assert len(spans) == 1
    assert spans[0].kind == "text"
    assert spans[0].review_required is True
    assert spans[0].review_reason == "unstructured_document"
    assert spans[0].structural_path.startswith("main/")
    assert parsed.content_text[spans[0].start : spans[0].end] == spans[0].text

    store = NationalStore(tmp_path)
    stored = store_document(store, document)
    reparsed = parse_document(
        document,
        document_id=stored.document_id,
        revision_id=stored.revision_id,
    )
    store_parsed_document(store, reparsed)
    store.create_snapshot("snap-ambiguous", [stored.revision_id])
    citation = citation_for(reparsed.spans[0].span_id, "snap-ambiguous", store=store)
    assert citation.status == "review_required"
    assert citation.review_reason == "unstructured_document"


def test_citation_for_unknown_or_mismatched_snapshot_requires_review(tmp_path: Path) -> None:
    document = _source_document("<p>Điều 1. Phạm vi điều chỉnh</p><p>Nội dung.</p>")
    other_document = _source_document(
        "<p>Điều 1. Phạm vi khác</p><p>Nội dung khác.</p>",
        source_id="doc-2",
        document_number="36/2024/QH15",
        title="Luật khác",
    )
    store = NationalStore(tmp_path)
    stored = store_document(store, document)
    parsed = parse_document(
        document,
        document_id=stored.document_id,
        revision_id=stored.revision_id,
    )
    store_parsed_document(store, parsed)
    other_stored = store_document(store, other_document)
    other_parsed = parse_document(
        other_document,
        document_id=other_stored.document_id,
        revision_id=other_stored.revision_id,
    )
    store_parsed_document(store, other_parsed)
    store.create_snapshot("snap-other", [other_stored.revision_id])
    span = next(span for span in parsed.spans if span.kind == "article")

    missing = citation_for(span.span_id, "snap-missing", store=store)
    mismatched = citation_for(span.span_id, "snap-other", store=store)

    assert missing.status == "review_required"
    assert missing.review_reason == "snapshot_missing"
    assert mismatched.status == "review_required"
    assert mismatched.review_reason == "snapshot_mismatch"


def test_citation_for_object_hash_failure_requires_review(tmp_path: Path) -> None:
    document = _source_document("<p>Điều 1. Phạm vi điều chỉnh</p><p>Nội dung gốc.</p>")
    store = NationalStore(tmp_path)
    stored = store_document(store, document)
    parsed = parse_document(
        document,
        document_id=stored.document_id,
        revision_id=stored.revision_id,
    )
    store_parsed_document(store, parsed)
    store.create_snapshot("snap-1", [stored.revision_id])
    span = next(span for span in parsed.spans if span.kind == "article")
    revision = store.get_legal_revision(stored.revision_id)
    assert revision is not None
    object_path = store.data_dir / revision["object_path"]
    payload = json.loads(object_path.read_text(encoding="utf-8"))
    payload["content_text"] = payload["content_text"].replace("Nội dung gốc.", "Nội dung khác.")
    object_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    citation = citation_for(span.span_id, "snap-1", store=store)

    assert citation.status == "review_required"
    assert citation.review_reason == "object_integrity_error"


def test_annex_fixture_matches_source_payload_sha256() -> None:
    fixture = _annex_fixture()

    assert fixture["source_id"] == "168255"
    assert fixture["document_number"] == "04/2024/TT-BNV"
    assert fixture["source_object_path"] == (
        "objects/legal/3e6237f11dafe207694bacf161287885fe3a036a84d71cefe3e96cbfe4812b35.json"
    )
    assert fixture["source_payload_sha256"] == (
        "3e6237f11dafe207694bacf161287885fe3a036a84d71cefe3e96cbfe4812b35"
    )
    assert len(fixture["content_text"].split("\n")) == 148


def test_fixture_annex_tables_and_notes_parse_without_orphan_clauses() -> None:
    document = _annex_fixture_document()
    parsed = parse_document(document, document_id="doc-168255", revision_id="rev-168255")

    for span in parsed.spans:
        assert parsed.content_text[span.start : span.end] == span.text
    for block in parsed.blocks:
        assert parsed.content_text[block.start : block.end] == block.text

    assert [section.kind for section in parsed.sections] == ["main", "annex", "annex", "annex"]
    annexes = [section for section in parsed.sections if section.kind == "annex"]
    assert annexes[0].title.startswith("PHỤ LỤC SỐ 01")
    assert annexes[1].title.startswith("PHỤ LỤC SỐ 02")
    assert annexes[2].title.startswith("PHỤ LỤC SỐ 03")

    articles = [span for span in parsed.spans if span.kind == "article"]
    assert [span.label for span in articles] == ["1", "2", "3"]
    assert not [span for span in parsed.spans if span.review_reason == "orphan_clause"]
    assert not [span for span in parsed.spans if span.review_required]

    tables = [span for span in parsed.spans if span.kind == "table"]
    assert len(tables) == 3
    assert len(parsed.tables) == 3
    assert [span.section_id for span in tables] == ["annex:1", "annex:2", "annex:3"]
    assert tables[0].table_title.startswith(
        "SỐ LƯỢNG, CƠ CẤU NGẠCH CÔNG CHỨC TRONG CÁC CƠ QUAN, TỔ CHỨC HÀNH CHÍNH Ở TRUNG ƯƠNG"
    )
    assert tables[1].table_title.startswith(
        "CƠ CẤU NGẠCH CÔNG CHỨC TRONG CÁC CƠ QUAN, TỔ CHỨC HÀNH CHÍNH Ở ĐỊA PHƯƠNG"
    )
    assert tables[2].table_title.startswith("CƠ CẤU NGẠCH CÔNG CHỨC TRONG CÁC CƠ QUAN, TỔ CHỨC ...")
    for table, parsed_table in zip(tables, parsed.tables):
        assert table.table_title
        assert table.table_units
        assert "%" in table.table_units
        assert table.text.split("\n")[0].startswith("TT |")
        assert "người lập biểu" not in table.text.casefold()
        assert "Ghi chú:" not in table.text
        assert parsed_table.headers[0] == "TT"
        assert parsed_table.rows
    assert any(row[0].startswith("TỔNG CỘNG") for row in parsed.tables[0].rows)
    assert any(row[0] == "…" for row in parsed.tables[0].rows)

    notes = [span for span in parsed.spans if span.kind == "annex_note"]
    assert Counter(span.section_id for span in notes) == {
        "annex:1": 4,
        "annex:2": 3,
        "annex:3": 4,
    }
    by_id = {span.span_id: span for span in parsed.spans}
    for note in notes:
        assert not note.review_required
        assert note.parent_span_id is not None
        parent = by_id[note.parent_span_id]
        assert parent.kind == "table"
        assert parent.section_id == note.section_id
        assert note.structural_path == f"{parent.structural_path}/annex_note:{note.label}"
        assert note.text.startswith(f"{note.label}.")
    ordered = sorted(notes, key=lambda span: span.start)
    assert "4. Cột số (15) đến cột số (25) tính đến thời điểm lập báo cáo hằng năm." in ordered[-1].text
    assert ordered[0].text.startswith("1. Chỉ tính số lượng")
    assert any(block.kind == "signature_footer" for block in parsed.blocks)
    assert any(block.kind == "layout" for block in parsed.blocks)


def test_fixture_first_and_last_annex_notes_are_citable(tmp_path: Path) -> None:
    document = _annex_fixture_document()
    store = NationalStore(tmp_path)
    stored = store_document(store, document)
    parsed = parse_document(
        document,
        document_id=stored.document_id,
        revision_id=stored.revision_id,
    )
    store_parsed_document(store, parsed)
    store.create_snapshot("snap-annex", [stored.revision_id])
    notes = sorted(
        (span for span in parsed.spans if span.kind == "annex_note"),
        key=lambda span: span.start,
    )

    for note in (notes[0], notes[-1]):
        citation = citation_for(note.span_id, "snap-annex", store=store)
        assert citation.status == "valid", citation
        assert citation.span_kind == "annex_note"
        assert citation.quote == note.text
        assert citation.section_id == note.section_id
        assert citation.structural_path == note.structural_path


def test_annex_notes_without_a_parent_table_are_kept_and_flagged(tmp_path: Path) -> None:
    document = _source_document(
        """
        <p>PHỤ LỤC SỐ 01</p>
        <p>Ghi chú:</p>
        <p>1. Ghi chú không có bảng.</p>
        <p>2. Dòng thứ hai.</p>
        """
    )
    parsed = parse_document(document, document_id="doc-1", revision_id="rev-1")

    notes = [span for span in parsed.spans if span.kind == "annex_note"]
    assert [span.label for span in notes] == ["1", "2"]
    assert all(span.review_required for span in notes)
    assert all(span.review_reason == "unbound_annex_note" for span in notes)
    assert all(span.parent_span_id is None for span in notes)
    assert not any(span.review_reason == "orphan_clause" for span in parsed.spans)
    for span in notes:
        assert parsed.content_text[span.start : span.end] == span.text

    store = NationalStore(tmp_path)
    stored = store_document(store, document)
    reparsed = parse_document(
        document,
        document_id=stored.document_id,
        revision_id=stored.revision_id,
    )
    store_parsed_document(store, reparsed)
    store.create_snapshot("snap-unbound", [stored.revision_id])
    note = next(span for span in reparsed.spans if span.kind == "annex_note")
    citation = citation_for(note.span_id, "snap-unbound", store=store)
    assert citation.status == "review_required"
    assert citation.review_reason == "unbound_annex_note"


def test_annex_note_after_intervening_content_is_unbound() -> None:
    for intervening in ("Nội dung chen giữa bảng và ghi chú.", "1. Khoản chen giữa."):
        document = _source_document(
            f"""
            <p>PHỤ LỤC SỐ 01</p>
            <p>Bảng 1. Tiêu đề (Đơn vị: đồng)</p>
            <p>Hành vi | Mức phạt</p>
            <p>A | 100.000</p>
            <p>{intervening}</p>
            <p>Ghi chú:</p>
            <p>1. Ghi chú không còn gắn với bảng cũ.</p>
            """
        )
        parsed = parse_document(document, document_id="doc-1", revision_id="rev-1")
        note = next(span for span in parsed.spans if span.kind == "annex_note")
        assert note.parent_span_id is None
        assert note.review_required
        assert note.review_reason == "unbound_annex_note"


def test_annex_table_keeps_sparse_rows_stops_at_signature_and_flags_missing_context(
    tmp_path: Path,
) -> None:
    document = _source_document(
        """
        <p>PHỤ LỤC SỐ 01</p>
        <p>TT | Tên cơ quan | Ghi chú</p>
        <p>1 | Vụ A |</p>
        <p>… | | |</p>
        <p>2 | Vụ B |</p>
        <p>Người lập biểu (Ký và ghi rõ họ, tên) | Người đứng đầu | Ngày ...</p>
        <p>Ghi chú:</p>
        <p>1. Một ghi chú.</p>
        """
    )
    parsed = parse_document(document, document_id="doc-1", revision_id="rev-1")

    table = next(span for span in parsed.spans if span.kind == "table")
    assert table.review_required
    assert "table_missing_title" in (table.review_reason or "")
    assert "table_missing_unit" in (table.review_reason or "")
    assert "Người lập biểu" not in table.text
    assert "Ghi chú:" not in table.text
    assert any(row[0] == "…" for row in parsed.tables[0].rows)
    assert any(block.kind == "signature_footer" for block in parsed.blocks)

    note = next(span for span in parsed.spans if span.kind == "annex_note")
    assert note.parent_span_id == table.span_id
    assert not note.review_required
    store = NationalStore(tmp_path)
    stored = store_document(store, document)
    reparsed = parse_document(
        document,
        document_id=stored.document_id,
        revision_id=stored.revision_id,
    )
    store_parsed_document(store, reparsed)
    store.create_snapshot("snap-missing-context", [stored.revision_id])
    stored_note = next(span for span in reparsed.spans if span.kind == "annex_note")
    citation = citation_for(stored_note.span_id, "snap-missing-context", store=store)
    assert citation.status == "review_required"
    assert citation.review_reason in {"table_missing_context", "table_missing_title,table_missing_unit"}


def test_form_heading_opens_form_section_but_titles_table_right_under_empty_annex() -> None:
    document = _source_document(
        """
        <p>BIỂU MẪU SỐ 01</p>
        <p>Điều 1. Nội dung biểu mẫu</p>
        <p>Nội dung biểu mẫu.</p>
        <p>PHỤ LỤC SỐ 02</p>
        <p>BIỂU MẪU SỐ 02</p>
        <p>TT | Tên cơ quan | Ghi chú</p>
        <p>1 | Vụ A |</p>
        """
    )
    parsed = parse_document(document, document_id="doc-1", revision_id="rev-1")

    assert [section.kind for section in parsed.sections] == ["main", "form", "annex"]
    form_article = next(
        span for span in parsed.spans if span.section_id == "form:1" and span.kind == "article"
    )
    assert form_article.structural_path == "form:1/article:1"
    table = next(span for span in parsed.spans if span.kind == "table")
    assert table.section_id == "annex:2"
    assert table.table_title == "BIỂU MẪU SỐ 02"


def test_annex_headings_do_not_split_references_or_multiline_quotes() -> None:
    document = _source_document(
        """
        <p>Điều 1. Sửa đổi Phụ lục</p>
        <p>1. Bổ sung Phụ lục số 03 ban hành kèm theo Thông tư số 13/2022/TT-BNV.</p>
        <p>2. Sửa đổi Điều 3 Phụ lục số 01 như sau:</p>
        <p>"PHỤ LỤC SỐ 01</p>
        <p>PHỤ LỤC SỐ 02</p>
        <p>Nội dung trích sửa đổi."</p>
        <p>PHỤ LỤC SỐ 03</p>
        <p>Nội dung phụ lục thật.</p>
        """
    )
    parsed = parse_document(document, document_id="doc-1", revision_id="rev-1")

    assert [section.kind for section in parsed.sections] == ["main", "annex"]
    reference_clauses = [
        span for span in parsed.spans if span.kind == "clause" and span.label in {"1", "2"}
    ]
    assert len(reference_clauses) == 2
    assert "Phụ lục số 03" in reference_clauses[0].text
    quote = next(span for span in parsed.spans if span.kind == "quoted_amendment")
    assert "PHỤ LỤC SỐ 01" in quote.text
    assert "PHỤ LỤC SỐ 02" in quote.text
    assert "PHỤ LỤC SỐ 03" not in quote.text
    assert not quote.review_required


def test_annex_with_real_article_keeps_article_and_bound_notes() -> None:
    document = _source_document(
        """
        <p>PHỤ LỤC SỐ 01</p>
        <p>Điều 1. Nội dung phụ lục</p>
        <p>1. Khoản thật trong phụ lục.</p>
        <p>Bảng 1. Tiêu đề (Đơn vị: đồng)</p>
        <p>Hành vi | Mức phạt</p>
        <p>A | 100.000</p>
        <p>Ghi chú:</p>
        <p>1. Ghi chú sau bảng.</p>
        <p>Dòng nối của ghi chú.</p>
        """
    )
    parsed = parse_document(document, document_id="doc-1", revision_id="rev-1")

    article = next(
        span for span in parsed.spans if span.kind == "article" and span.section_id == "annex:1"
    )
    clause = next(
        span for span in parsed.spans if span.kind == "clause" and span.section_id == "annex:1"
    )
    assert clause.parent_span_id == article.span_id
    assert not clause.review_required
    table = next(span for span in parsed.spans if span.kind == "table")
    note = next(span for span in parsed.spans if span.kind == "annex_note")
    assert note.parent_span_id == table.span_id
    assert "Dòng nối của ghi chú." in note.text
    assert parsed.content_text[note.start : note.end] == note.text


def test_document_with_only_annex_table_is_structured_and_text_falls_back() -> None:
    structured = _source_document(
        """
        <p>PHỤ LỤC SỐ 01</p>
        <p>Bảng 1. Số liệu (Đơn vị: đồng)</p>
        <p>TT | Hạng mục | Giá trị</p>
        <p>1 | Một | 10</p>
        """
    )
    parsed = parse_document(structured, document_id="doc-1", revision_id="rev-1")
    assert [section.kind for section in parsed.sections] == ["main", "annex"]
    assert any(span.kind == "table" for span in parsed.spans)
    assert not any(span.review_reason == "unstructured_document" for span in parsed.spans)

    unstructured = _source_document(
        """
        <p>PHỤ LỤC SỐ 01</p>
        <p>Chỉ có chữ không phải bảng.</p>
        """
    )
    fallback = parse_document(unstructured, document_id="doc-2", revision_id="rev-2")
    assert len(fallback.spans) == 1
    assert fallback.spans[0].review_required
    assert fallback.spans[0].review_reason == "unstructured_document"
