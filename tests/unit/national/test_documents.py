"""Acceptance tests for detail ingestion, immutable objects and document identity."""

from __future__ import annotations

import base64
import hashlib
import json
from dataclasses import replace
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable

import pytest

from legal_scraper.national.__main__ import main as national_main
from legal_scraper.national.documents import (
    infer_document_scope,
    AttachmentRef,
    ObjectIntegrityError,
    SourceDocument,
    fetch_and_store_document,
    load_legal_payload,
    load_stored_source_document,
    normalize_legal_text,
    parse_detail_response,
    store_document,
)
from legal_scraper.national.enrich import enrich_documents
from legal_scraper.national.parse import parse_document, store_parsed_document
from legal_scraper.national.identity import (
    find_identity_candidates,
    resolve_identity,
)
from legal_scraper.national.source import (
    OfflineResponseMissingError,
    OfflineTransport,
    Portal,
    RawResponse,
    SchemaMismatchError,
    SourceConfig,
    SourceNotFoundError,
    TaxonomyCatalog,
    classify_field_bucket,
)
from legal_scraper.national.store import NationalStore


def _detail_payload(
    source_id: str,
    *,
    number: str | None = "35/2024/QH15",
    title: str = "Luật Đường bộ",
    issue_date: str | None = "2024-11-29T00:00:00",
    effect_date: str | None = "2025-01-01T00:00:00",
    expire_date: str | None = None,
    content: str | None = "<p>Điều 1. Phạm vi điều chỉnh</p><p>Luật này quy định...</p>",
    doc_type: str | None = "Luật",
    organs: list[str] | None = None,
    fields: list[str] | None = None,
    regions: list[str] | None = None,
    view_count: int = 1,
    files: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    data: dict[str, Any] = {
        "docGUId": source_id,
        "docName": title,
        "issueDate": issue_date,
        "effectDate": effect_date,
        "expireDate": expire_date,
        "viewCount": view_count,
        "updDateTime": "2026-12-15T00:00:00",
        "docContent": content,
        "docGroup": {"docGroupName": "Văn bản pháp quy"},
        "effectStatus": {"effectStatusName": "Còn hiệu lực"},
        "organs": [{"organName": name} for name in (organs or ["Quốc hội"])],
        "fields": [{"fieldName": name} for name in (fields or ["Giao thông"])],
        "_qtdcRaw": {"internal": "must-not-leak"},
    }
    if number is not None:
        data["docIdentity"] = number
    if doc_type is not None:
        data["docType"] = {"docTypeName": doc_type}
    if regions is not None:
        data["regions"] = [{"regionCode": item, "regionName": item} for item in regions]
    if files is not None:
        data["docFiles"] = files
    return {"success": True, "data": data}


def _response(payload: dict[str, Any], *, status: int = 200) -> RawResponse:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    return RawResponse(
        status_code=status,
        headers={"content-type": "application/json; charset=utf-8"},
        body=body,
        url="https://phapluat.gov.vn/api/legal-documents/detail",
    )


class DetailTransport:
    def __init__(self, handler: Callable[..., RawResponse]) -> None:
        self.handler = handler
        self.calls: list[dict[str, Any]] = []

    def request(
        self,
        method: str,
        url: str,
        *,
        json: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        timeout: float = 0.0,
        verify: bool = True,
        allow_redirects: bool = False,
        max_bytes: int = 0,
    ) -> RawResponse:
        call = {
            "method": method,
            "url": url,
            "json": json,
            "params": params,
            "headers": headers,
            "verify": verify,
            "allow_redirects": allow_redirects,
        }
        self.calls.append(call)
        return self.handler(
            method,
            url,
            json=json,
            params=params,
            headers=headers,
        )


def _parsed_doc(
    tmp_path: Path | None = None,
    *,
    source_id: str = "172475",
    number: str | None = "35/2024/QH15",
    title: str = "Luật Đường bộ",
    effect_date: str = "2025-01-01T00:00:00",
    content: str | None = "<p>Nội dung</p>",
    regions: list[str] | None = None,
    organs: list[str] | None = None,
    fields: list[str] | None = None,
    doc_type: str | None = "Luật",
    source: str = "phapluat.gov.vn",
    view_count: int = 1,
) -> SourceDocument:
    payload = _detail_payload(
        source_id,
        number=number,
        title=title,
        effect_date=effect_date,
        content=content,
        regions=regions,
        organs=organs,
        fields=fields,
        doc_type=doc_type,
        view_count=view_count,
    )
    return parse_detail_response(
        payload,
        source=source,
        source_id=source_id,
        source_url=f"https://phapluat.gov.vn/api/legal-documents/detail?docGUId={source_id}&tabName=noidung",
        readable_url=f"https://phapluat.gov.vn/legal-documents/{source_id}",
        response_hash=hashlib.sha256(
            json.dumps(payload, ensure_ascii=False).encode("utf-8")
        ).hexdigest(),
        fetched_at=datetime(2026, 12, 15, tzinfo=timezone.utc),
    )


def test_parse_detail_normalizes_content_and_strips_internal_metadata() -> None:
    payload = _detail_payload(
        "172475",
        content="<div><p>Điều&nbsp;1.</p><p>Phạm vi   điều chỉnh</p><table><tr><th>Mức</th><th>Tiền</th></tr><tr><td>1</td><td>100.000 đồng</td></tr></table></div>",
    )

    doc = parse_detail_response(
        payload,
        source="phapluat.gov.vn",
        source_id="172475",
        source_url="https://phapluat.gov.vn/api/legal-documents/detail?docGUId=172475&tabName=noidung",
        readable_url="https://phapluat.gov.vn/legal-documents/172475",
        response_hash="a" * 64,
        fetched_at=datetime(2026, 12, 15, tzinfo=timezone.utc),
    )

    assert doc.content_text == "Điều 1.\nPhạm vi điều chỉnh\nMức | Tiền\n1 | 100.000 đồng"
    assert "_qtdcRaw" not in doc.raw_metadata
    assert "docContent" not in doc.raw_metadata
    assert doc.title == "Luật Đường bộ"
    assert doc.document_number == "35/2024/QH15"
    assert doc.effect_date == date(2025, 1, 1)
    assert doc.missing_fields == ()
    assert normalize_legal_text(doc.content_text or "") == doc.content_text


def test_parse_detail_accepts_metadata_without_document_number(tmp_path: Path) -> None:
    payload = _detail_payload("legacy-1", number=None, title="Văn bản chỉ có tên")

    doc = parse_detail_response(
        payload,
        source="phapluat.gov.vn",
        source_id="legacy-1",
        source_url="https://phapluat.gov.vn/api/legal-documents/detail?docGUId=legacy-1&tabName=noidung",
        readable_url="https://phapluat.gov.vn/legal-documents/legacy-1",
        response_hash="b" * 64,
        fetched_at=datetime(2026, 12, 15, tzinfo=timezone.utc),
    )

    assert doc.document_number is None
    assert "document_number" in doc.missing_fields
    assert doc.title == "Văn bản chỉ có tên"

    store = NationalStore(tmp_path)
    stored = store_document(store, doc)
    stored_doc = store.get_document(stored.document_id)
    assert stored_doc is not None
    assert stored_doc["canonical_number"] is None
    assert "document_number" in json.loads(stored_doc["missing_fields_json"])


def test_parse_detail_rejects_mismatched_returned_id() -> None:
    payload = _detail_payload("another-id")

    with pytest.raises(SchemaMismatchError):
        parse_detail_response(
            payload,
            source="phapluat.gov.vn",
            source_id="172475",
            source_url="https://phapluat.gov.vn/api/legal-documents/detail?docGUId=172475&tabName=noidung",
            readable_url="https://phapluat.gov.vn/legal-documents/172475",
            response_hash="c" * 64,
            fetched_at=datetime(2026, 12, 15, tzinfo=timezone.utc),
        )


def test_parse_detail_rejects_success_false() -> None:
    payload = _detail_payload("172475")
    payload["success"] = False

    with pytest.raises(SchemaMismatchError):
        parse_detail_response(
            payload,
            source="phapluat.gov.vn",
            source_id="172475",
            source_url="https://phapluat.gov.vn/api/legal-documents/detail?docGUId=172475&tabName=noidung",
            readable_url="https://phapluat.gov.vn/legal-documents/172475",
            response_hash="e" * 64,
            fetched_at=datetime(2026, 12, 15, tzinfo=timezone.utc),
        )


def test_parse_detail_rejects_non_string_content() -> None:
    payload = _detail_payload("172475")
    payload["data"]["docContent"] = {"html": "not a string"}

    with pytest.raises(SchemaMismatchError):
        parse_detail_response(
            payload,
            source="phapluat.gov.vn",
            source_id="172475",
            source_url="https://phapluat.gov.vn/api/legal-documents/detail?docGUId=172475&tabName=noidung",
            readable_url="https://phapluat.gov.vn/legal-documents/172475",
            response_hash="d" * 64,
            fetched_at=datetime(2026, 12, 15, tzinfo=timezone.utc),
        )


def test_portal_detail_skips_summary_when_content_tab_has_required_data() -> None:
    payload = _detail_payload("172475", number="35/2024/QH15")
    transport = DetailTransport(lambda *args, **kwargs: _response(payload))
    portal = Portal(SourceConfig(), transport=transport)

    doc = portal.detail("172475")

    assert len(transport.calls) == 1
    assert transport.calls[0]["method"] == "GET"
    assert transport.calls[0]["params"] == {"docGUId": "172475", "tabName": "noidung"}
    assert transport.calls[0]["verify"] is True
    assert transport.calls[0]["allow_redirects"] is False
    assert doc.source_id == "172475"
    assert doc.content_text is not None


def test_portal_detail_fetches_summary_only_when_required_fields_are_missing() -> None:
    primary = _detail_payload("missing-date", issue_date=None, effect_date=None)
    summary = _detail_payload("missing-date", issue_date="2017-01-01", effect_date="2017-02-01")
    responses = [_response(primary), _response(summary)]
    transport = DetailTransport(lambda *args, **kwargs: responses.pop(0))
    portal = Portal(SourceConfig(), transport=transport)

    doc = portal.detail("missing-date")

    assert [call["params"]["tabName"] for call in transport.calls] == ["noidung", "tomtat"]
    assert doc.issue_date == date(2017, 1, 1)
    assert doc.effect_date == date(2017, 2, 1)
    assert doc.summary_response_hash is not None
    assert doc.missing_fields == ()


def test_portal_detail_404_raises_typed_not_found_without_extra_tab_request() -> None:
    transport = DetailTransport(
        lambda *args, **kwargs: _response({"success": False}, status=404)
    )
    portal = Portal(SourceConfig(), transport=transport)

    with pytest.raises(SourceNotFoundError) as excinfo:
        portal.detail("90bbf4e1-057f-ec00-7fc6-7d7f1c487a66")

    assert excinfo.value.source_id == "90bbf4e1-057f-ec00-7fc6-7d7f1c487a66"
    assert len(transport.calls) == 1


def test_offline_detail_uses_same_contract_and_never_falls_back(
    tmp_path: Path,
) -> None:
    export_path = tmp_path / "offline_detail.json"
    export_path.write_text(
        json.dumps(
            {
                "responses": [
                    {
                        "kind": "detail",
                        "source_id": "172475",
                        "tab": "noidung",
                        "payload": _detail_payload("172475"),
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    portal = Portal(
        SourceConfig(),
        transport=OfflineTransport.from_file(export_path),
    )

    doc = portal.detail("172475")
    assert doc.source_id == "172475"

    with pytest.raises(OfflineResponseMissingError):
        portal.detail("missing-id")


def test_store_document_reload_reuses_objects_and_revision(tmp_path: Path) -> None:
    store = NationalStore(tmp_path)
    doc = _parsed_doc(tmp_path)

    first = store_document(store, doc)
    second = store_document(store, doc)

    assert first.document_id == second.document_id
    assert first.revision_id == second.revision_id
    assert first.created_new_revision is True
    assert second.created_new_revision is False
    assert store.count_source_responses("phapluat.gov.vn", "172475") == 1
    assert store.count_legal_revisions(first.document_id) == 1
    assert store.count_objects(kind="response") == 1
    assert store.count_objects(kind="legal") == 1
    legal_files = list((store.objects_dir / "legal").iterdir())
    response_files = list((store.objects_dir / "response").iterdir())
    assert len(legal_files) == 1
    assert len(response_files) == 1
    assert store.get_source_record("phapluat.gov.vn", "172475")["fetch_status"] == "fetched"
    responses = store.get_source_responses("phapluat.gov.vn", "172475")
    assert len(responses) == 1
    assert "_qtdcRaw" not in responses[0]["metadata_json"]


def test_view_count_change_keeps_legal_revision_and_review_valid(tmp_path: Path) -> None:
    store = NationalStore(tmp_path)
    first_doc = _parsed_doc(view_count=1)
    first = store_document(store, first_doc)
    approval_id = store.approve_review(
        first.document_id,
        first.revision_id,
        approved_by="reviewer",
        basis="source-checked",
        effect_date="2025-01-01",
    )

    second_doc = _parsed_doc(view_count=999)
    second = store_document(store, second_doc)

    assert second.document_id == first.document_id
    assert second.revision_id == first.revision_id
    assert second.created_new_revision is False
    assert second.response_hash != first.response_hash
    assert store.count_legal_revisions(first.document_id) == 1
    assert store.count_objects(kind="legal") == 1
    assert store.review_approval_is_valid(approval_id) is True


def test_effect_date_change_invalidates_previous_review_approval(tmp_path: Path) -> None:
    store = NationalStore(tmp_path)
    first = store_document(store, _parsed_doc(effect_date="2025-01-01T00:00:00"))
    approval_id = store.approve_review(
        first.document_id,
        first.revision_id,
        approved_by="reviewer",
        basis="source-checked",
        effect_date="2025-01-01",
    )

    second = store_document(store, _parsed_doc(effect_date="2026-01-01T00:00:00"))

    assert second.document_id == first.document_id
    assert second.revision_id != first.revision_id
    assert second.created_new_revision is True
    assert approval_id in second.invalidated_approval_ids
    assert store.review_approval_is_valid(approval_id) is False
    approval = store.get_review_approval(approval_id)
    assert approval is not None
    assert approval["status"] == "invalidated"
    assert approval["invalidation_reason"] == "legal_revision_changed"
    assert store.get_legal_revision(first.revision_id) is not None


def test_infer_document_scope_preserves_district_and_central_levels() -> None:
    assert infer_document_scope(["UBND Quận 6"]) == (
        "Quận 6",
        "local",
        ("Quận 6",),
    )
    assert infer_document_scope(["HĐND Tỉnh Thái Nguyên"]) == (
        "Thái Nguyên",
        "local",
        ("Thái Nguyên",),
    )
    assert infer_document_scope(["Bộ Nội vụ"]) == (None, "central", ())


def test_identity_keeps_same_number_documents_in_different_localities_separate(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    dong_nai = _parsed_doc(
        source_id="c894c0b0-f51b-11f1-86fd-e30314437e16",
        number="134/2026/QĐ-UBND",
        title="Quy định Đồng Nai",
        regions=["Đồng Nai"],
        organs=["UBND tỉnh Đồng Nai"],
    )
    vinh_long = _parsed_doc(
        source_id="f3bc0220-f5d5-11f1-88b9-17b4b53c739d",
        number="134/2026/QĐ-UBND",
        title="Quy định Vĩnh Long",
        regions=["Vĩnh Long"],
        organs=["UBND tỉnh Vĩnh Long"],
    )

    first = store_document(store, dong_nai)
    second = store_document(store, vinh_long)

    assert first.document_id != second.document_id
    source_rows = store.list_source_documents()
    by_source_id = {row["source_id"]: row for row in source_rows}
    assert by_source_id[dong_nai.source_id]["document_id"] == first.document_id
    assert by_source_id[vinh_long.source_id]["document_id"] == second.document_id
    stored = store.get_document(second.document_id)
    assert stored is not None
    assert stored["jurisdiction"] == "Vĩnh Long"
    assert stored["level"] == "local"
    assert stored["title"] == "Quy định Vĩnh Long"


def test_identity_keeps_unconfirmed_candidates_separate_and_merges_when_confirmed(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    numeric = _parsed_doc(source_id="172475", number="35/2024/QH15", title="Luật Đường bộ")
    first = resolve_identity(numeric, store=store)

    uuid_doc = _parsed_doc(
        source_id="90bbf4e1-057f-8fc6-7d7f1c487a66",
        number="35/2024/QH15",
        title="Luật Đường bộ",
    )
    candidates = find_identity_candidates(
        store,
        document_number=uuid_doc.document_number,
        title=uuid_doc.title,
        issue_date=uuid_doc.issue_date,
        doc_type=uuid_doc.doc_type,
        organs=uuid_doc.organs,
        regions=uuid_doc.regions,
    )
    unconfirmed = resolve_identity(uuid_doc, store=store)

    assert any(candidate.document_id == first.document_id for candidate in candidates)
    assert unconfirmed.document_id != first.document_id
    assert unconfirmed.merged is False

    merged_doc = _parsed_doc(
        source_id="merge-uuid-1",
        number="35/2024/QH15",
        title="Luật Đường bộ",
    )
    confirmed = resolve_identity(
        merged_doc,
        store=store,
        confirm_document_id=first.document_id,
    )

    assert confirmed.document_id == first.document_id
    assert confirmed.merged is True
    source_ids = {
        row["source_id"]
        for row in store.list_source_documents(first.document_id)
    }
    assert source_ids == {"172475", "merge-uuid-1"}
    bases = {
        row["source_id"]: row["match_basis"]
        for row in store.list_source_documents(first.document_id)
    }
    assert bases["merge-uuid-1"] == "confirmed_merge"


def test_404_records_link_loss_preserves_evidence_and_returns_candidates(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    doc = _parsed_doc(
        source_id="90bbf4e1-057f-ec00-7fc6-7d7f1c487a66",
        number="35/2024/QH15",
        title="Luật Đường bộ",
    )
    stored = store_document(store, doc)
    transport = DetailTransport(
        lambda *args, **kwargs: _response({"success": False}, status=404)
    )
    portal = Portal(SourceConfig(), transport=transport)

    outcome = fetch_and_store_document(store, portal, doc.source_id)

    assert outcome.status == "link_lost"
    assert any(candidate.document_id == stored.document_id for candidate in outcome.candidates)
    source_link = store.get_source_document(doc.source, doc.source_id)
    assert source_link is not None
    assert source_link["document_id"] == stored.document_id
    assert source_link["link_status"] == "lost_404"
    assert len(store.get_link_losses(doc.source, doc.source_id)) == 1
    assert store.get_document(stored.document_id) is not None
    revision = store.get_legal_revision(stored.revision_id)
    assert revision is not None
    assert (store.data_dir / revision["object_path"]).exists()
    assert len(transport.calls) == 1


def test_missing_content_records_metadata_only_and_blocks_unpermitted_files(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    payload = _detail_payload(
        "metadata-only",
        content=None,
        files=[
            {
                "filePath": "https://static.luatvietnam.vn/file.pdf",
                "fileType": {"fileTypeName": "Văn bản gốc"},
                "dataSourceId": 44,
            }
        ],
    )
    doc = parse_detail_response(
        payload,
        source="phapluat.gov.vn",
        source_id="metadata-only",
        source_url="https://phapluat.gov.vn/api/legal-documents/detail?docGUId=metadata-only&tabName=noidung",
        readable_url="https://phapluat.gov.vn/legal-documents/metadata-only",
        response_hash="e" * 64,
        fetched_at=datetime(2026, 12, 15, tzinfo=timezone.utc),
    )

    stored = store_document(store, doc)

    assert stored.fetch_status == "metadata_only"
    assert store.get_source_record("phapluat.gov.vn", "metadata-only")["fetch_status"] == "metadata_only"
    attachments = store.get_attachments("phapluat.gov.vn", "metadata-only")
    assert len(attachments) == 1
    assert attachments[0]["status"] == "attachment_blocked"
    assert attachments[0]["allowed"] == 0


def test_permitted_scanned_attachment_enters_ocr_queue_with_pages_and_images(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    doc = SourceDocument(
        source="phapluat.gov.vn",
        source_id="scanned-1",
        document_number="03/2017/TT-BVHTTDL",
        issue_date=date(2017, 1, 1),
        title="Thông tư quét",
        content_html=None,
        attachments=(
            AttachmentRef(
                attachment_id="att-1",
                url="https://static.luatvietnam.vn/scan.pdf",
                file_type="Văn bản gốc",
                allowed=True,
                scanned=True,
                page_count=3,
                images=("page-1.png", "page-2.png", "page-3.png"),
            ),
        ),
    )

    stored = store_document(store, doc)

    assert stored.fetch_status == "ocr_review"
    queue = store.get_ocr_queue("phapluat.gov.vn", "scanned-1")
    assert len(queue) == 1
    assert queue[0]["attachment_id"] == "att-1"
    assert queue[0]["page_count"] == 3
    assert json.loads(queue[0]["images_json"]) == ["page-1.png", "page-2.png", "page-3.png"]
    attachments = store.get_attachments("phapluat.gov.vn", "scanned-1")
    assert attachments[0]["status"] == "ocr_review"
    assert attachments[0]["allowed"] == 1


def test_document_metadata_supports_multiple_fields_organs_and_regions_over_time(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    doc = _parsed_doc(
        source_id="multi-1",
        number="03/2017/TT-BVHTTDL",
        fields=["Lao động", "Thể dục thể thao"],
        organs=["Bộ Văn hóa", "Chính phủ"],
        regions=["79", "75"],
    )

    stored = store_document(store, doc)

    assert set(store.get_document_fields(stored.document_id)) == {"Lao động", "Thể dục thể thao"}
    assert set(store.get_document_organs(stored.document_id)) == {"Bộ Văn hóa", "Chính phủ"}
    regions = store.get_document_regions(stored.document_id)
    assert {row["region_code"] for row in regions} == {"79", "75"}
    assert all(row["valid_from"] == "2025-01-01" for row in regions)
    revision = store.get_legal_revision(stored.revision_id)
    assert revision is not None
    payload = load_legal_payload(store, stored.revision_id)
    assert payload["content_text"] == "Nội dung"
    assert payload["fields"] == ["Lao động", "Thể dục thể thao"]


def _raw_payload(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def _parse_with_raw(
    payload: dict[str, Any],
    *,
    source_id: str,
    tab: str = "noidung",
    taxonomy: TaxonomyCatalog | None = None,
) -> SourceDocument:
    raw = _raw_payload(payload)
    return parse_detail_response(
        payload,
        source="phapluat.gov.vn",
        source_id=source_id,
        source_url=(
            "https://phapluat.gov.vn/api/legal-documents/detail"
            f"?docGUId={source_id}&tabName={tab}"
        ),
        readable_url=f"https://phapluat.gov.vn/legal-documents/{source_id}",
        response_hash=hashlib.sha256(raw).hexdigest(),
        fetched_at=datetime(2026, 12, 15, 8, 0, tzinfo=timezone.utc),
        response_body=raw,
        response_tab=tab,
        taxonomy=taxonomy,
    )


def _export_entries(
    *,
    source_id: str,
    primary: dict[str, Any],
    summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    entries = []
    for tab, payload in (("noidung", primary), ("tomtat", summary)):
        if payload is None:
            continue
        raw = _raw_payload(payload)
        entries.append(
            {
                "kind": "detail",
                "source_id": source_id,
                "tab": tab,
                "status": 200,
                "headers": {"content-type": "application/json; charset=utf-8"},
                "source_url": (
                    "https://phapluat.gov.vn/api/legal-documents/detail"
                    f"?docGUId={source_id}&tabName={tab}"
                ),
                "readable_url": f"https://phapluat.gov.vn/legal-documents/{source_id}",
                "fetched_at": "2026-12-15T08:00:00+00:00",
                "response_hash": hashlib.sha256(raw).hexdigest(),
                "byte_size": len(raw),
                "body_base64": base64.b64encode(raw).decode("ascii"),
            }
        )
    return {"export_version": 1, "source": "phapluat.gov.vn", "responses": entries}


def test_summary_only_content_preserves_tab_provenance_and_metadata(tmp_path: Path) -> None:
    primary = _detail_payload("summary-1", content=None, fields=["Giao thông"])
    summary = _detail_payload(
        "summary-1",
        content="<p>Nội dung từ tóm tắt</p>",
        fields=["Giao thông"],
        view_count=2,
    )
    responses = [_response(primary), _response(summary)]
    portal = Portal(
        SourceConfig(),
        transport=DetailTransport(lambda *args, **kwargs: responses.pop(0)),
    )
    document = portal.detail("summary-1")

    assert document.content_text == "Nội dung từ tóm tắt"
    assert document.content_source_tab == "tomtat"
    assert document.raw_metadata.get("viewCount") == 1
    assert document.summary_raw_metadata.get("viewCount") == 2

    store = NationalStore(tmp_path / "store")
    stored = store_document(store, document)
    rows = store.get_source_responses("phapluat.gov.vn", "summary-1")
    by_tab = {row["tab"]: row for row in rows}
    assert set(by_tab) == {"noidung", "tomtat"}
    assert by_tab["noidung"]["legal_content_hash"] is None
    assert by_tab["tomtat"]["legal_content_hash"] == stored.legal_content_hash
    assert by_tab["noidung"]["source_url"].endswith("tabName=noidung")
    assert by_tab["tomtat"]["source_url"].endswith("tabName=tomtat")
    assert by_tab["noidung"]["metadata_json"] != by_tab["tomtat"]["metadata_json"]
    evidence = store.get_metadata_evidence(
        stored.revision_id,
        field_name="content_text",
    )
    assert len(evidence) == 1
    assert evidence[0]["source_tab"] == "tomtat"
    assert evidence[0]["source_hash"] == by_tab["tomtat"]["response_hash"]

    loaded = load_stored_source_document(store, "phapluat.gov.vn", "summary-1")
    assert loaded.content_text == "Nội dung từ tóm tắt"
    assert loaded.content_source_tab == "tomtat"
    assert loaded.response_hash == by_tab["noidung"]["response_hash"]
    assert loaded.summary_response_hash == by_tab["tomtat"]["response_hash"]
    assert loaded.source_url == by_tab["noidung"]["source_url"]
    assert loaded.summary_source_url == by_tab["tomtat"]["source_url"]
    assert loaded.summary_raw_metadata.get("viewCount") == 2

    object_path = (
        store.data_dir / str(by_tab["tomtat"]["object_path"])
    )
    object_path.write_bytes(b"tampered response bytes")
    with pytest.raises(ObjectIntegrityError):
        load_stored_source_document(store, "phapluat.gov.vn", "summary-1")
    revision_count = store.count_legal_revisions(stored.document_id)
    blocked = enrich_documents(store, ["summary-1"], mode="from_store")
    assert blocked["results"][0]["fields"]["content_text"]["status"] == "blocked"
    assert store.count_legal_revisions(stored.document_id) == revision_count


def test_stale_unlinked_summary_is_not_paired_with_newer_primary(tmp_path: Path) -> None:
    old_timestamp = datetime(2026, 12, 14, 8, 0, tzinfo=timezone.utc)
    old_primary = replace(
        _response(
            _detail_payload(
                "stale-summary-1",
                content=None,
                fields=["Giao thông"],
            )
        ),
        fetched_at=old_timestamp,
    )
    old_summary = replace(
        _response(
            _detail_payload(
                "stale-summary-1",
                content="<p>Nội dung cũ từ tóm tắt</p>",
                fields=["Giao thông"],
                view_count=5,
            )
        ),
        fetched_at=old_timestamp,
    )
    old_responses = [old_primary, old_summary]
    old_portal = Portal(
        SourceConfig(),
        transport=DetailTransport(lambda *args, **kwargs: old_responses.pop(0)),
    )
    store = NationalStore(tmp_path / "store")
    store_document(store, old_portal.detail("stale-summary-1"))

    new_payload = _detail_payload(
        "stale-summary-1",
        content="<p>Nội dung mới chỉ từ nội dung</p>",
        fields=["Chưa phân loại"],
        view_count=9,
    )
    new_raw = _raw_payload(new_payload)
    new_document = parse_detail_response(
        new_payload,
        source="phapluat.gov.vn",
        source_id="stale-summary-1",
        source_url=(
            "https://phapluat.gov.vn/api/legal-documents/detail"
            "?docGUId=stale-summary-1&tabName=noidung"
        ),
        readable_url="https://phapluat.gov.vn/legal-documents/stale-summary-1",
        response_hash=hashlib.sha256(new_raw).hexdigest(),
        fetched_at=datetime(2026, 12, 15, 8, 0, tzinfo=timezone.utc),
        response_body=new_raw,
        response_tab="noidung",
    )
    stored = store_document(store, new_document)
    store_parsed_document(
        store,
        parse_document(
            new_document,
            document_id=stored.document_id,
            revision_id=stored.revision_id,
        ),
        legal_revision_id=stored.revision_id,
    )
    responses = store.get_source_responses("phapluat.gov.vn", "stale-summary-1")
    summary_rows = [row for row in responses if row["tab"] == "tomtat"]
    primary_row = next(
        row for row in responses if row["response_hash"] == stored.response_hash
    )
    assert len(summary_rows) == 1
    assert summary_rows[0]["fetched_at"] != primary_row["fetched_at"]
    assert summary_rows[0]["legal_content_hash"] != stored.legal_content_hash

    loaded = load_stored_source_document(store, "phapluat.gov.vn", "stale-summary-1")
    assert loaded.content_text == "Nội dung mới chỉ từ nội dung"
    assert loaded.fields == ("Chưa phân loại",)
    assert loaded.raw_metadata.get("viewCount") == 9
    assert loaded.summary_response_hash is None
    assert loaded.summary_raw_metadata == {}
    assert loaded.response_hash == stored.response_hash
    assert loaded.metadata_evidence
    assert {
        (item.source_tab, item.source_hash) for item in loaded.metadata_evidence
    } == {("noidung", stored.response_hash)}

    revision_count = store.count_legal_revisions(stored.document_id)
    result = enrich_documents(store, ["stale-summary-1"], mode="from_store")
    entry = result["results"][0]
    assert entry["changed"] is False
    assert entry["fields"]["fields"]["status"] == "unchanged"
    assert store.count_legal_revisions(stored.document_id) == revision_count
    assert store.get_document(stored.document_id)["current_revision_id"] == stored.revision_id
    assert (
        store.get_legal_revision(stored.revision_id)["legal_content_hash"]
        == stored.legal_content_hash
    )


def test_enrich_blocks_and_preserves_legal_revision_when_legal_object_is_corrupt(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path / "store")
    document = _parse_with_raw(
        _detail_payload("corrupt-1"),
        source_id="corrupt-1",
    )
    stored = store_document(store, document)
    revision = store.get_legal_revision(stored.revision_id)
    assert revision is not None
    legal_path = store.data_dir / str(revision["object_path"])
    assert legal_path.exists()
    corrupt_bytes = b"{not-valid-legal-json"
    legal_path.write_bytes(corrupt_bytes)
    revision_count = store.count_legal_revisions(stored.document_id)
    current_hash = str(revision["legal_content_hash"])

    from_store = enrich_documents(store, ["corrupt-1"], mode="from_store")
    from_store_entry = from_store["results"][0]
    assert from_store_entry["reason"] == "blocked"
    assert from_store_entry["changed"] is False
    assert from_store_entry["fields"]["content_text"]["status"] == "blocked"

    portal_result = enrich_documents(
        store,
        ["corrupt-1"],
        mode="portal",
        portal=Portal(
            SourceConfig(),
            transport=DetailTransport(
                lambda *args, **kwargs: _response(
                    _detail_payload("corrupt-1", content="<p>Nội dung mới</p>")
                )
            ),
        ),
    )
    portal_entry = portal_result["results"][0]
    assert portal_entry["reason"] == "blocked"
    assert portal_entry["changed"] is False
    assert portal_entry["fields"]["content_text"]["status"] == "blocked"
    assert store.count_legal_revisions(stored.document_id) == revision_count
    current_revision = store.get_legal_revision(stored.revision_id)
    assert current_revision is not None
    assert current_revision["legal_content_hash"] == current_hash
    assert current_revision["object_path"] == revision["object_path"]
    assert store.get_document(stored.document_id)["current_revision_id"] == stored.revision_id
    assert legal_path.read_bytes() == corrupt_bytes


def test_enrich_taxonomy_decodes_ids_only_when_official_and_applicable(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    payload = _detail_payload("tax-1", fields=["placeholder"])
    payload["data"]["fields"] = []
    payload["data"].pop("docGroup", None)
    payload["data"]["docGroupId"] = "7"
    payload["data"]["fieldIds"] = ["10", "11"]
    document = _parse_with_raw(payload, source_id="tax-1")
    store = NationalStore(tmp_path / "store")
    stored = store_document(store, document)
    store_parsed_document(
        store,
        parse_document(
            document,
            document_id=stored.document_id,
            revision_id=stored.revision_id,
        ),
        legal_revision_id=stored.revision_id,
    )
    old_revision = stored.revision_id
    old_hash = store.get_legal_revision(old_revision)["legal_content_hash"]
    old_payload = load_legal_payload(store, old_revision)
    assert old_payload["doc_group"] is None
    assert old_payload["fields"] == []

    without_taxonomy = enrich_documents(store, ["tax-1"], mode="from_store")
    result = without_taxonomy["results"][0]
    assert result["changed"] is False
    assert result["fields"]["doc_group"]["status"] == "unavailable"
    assert result["fields"]["fields"]["status"] == "unavailable"
    assert store.count_legal_revisions(stored.document_id) == 1

    with pytest.raises(ValueError):
        TaxonomyCatalog.from_bytes(
            json.dumps(
                {
                    "official": False,
                    "source": "phapluat.gov.vn",
                    "version": "1",
                    "effective_from": "2024-01-01",
                    "mappings": {},
                }
            ).encode("utf-8")
        )
    with pytest.raises(ValueError, match="source"):
        TaxonomyCatalog.from_bytes(
            json.dumps(
                {
                    "official": True,
                    "source": "other.gov.vn",
                    "version": "1",
                    "effective_from": "2024-01-01",
                    "mappings": {},
                }
            ).encode("utf-8"),
            expected_source="phapluat.gov.vn",
        )
    with pytest.raises(ValueError, match="conflict"):
        TaxonomyCatalog.from_bytes(
            json.dumps(
                {
                    "official": True,
                    "source": "phapluat.gov.vn",
                    "version": "1",
                    "effective_from": "2024-01-01",
                    "mappings": {
                        "doc_group": [
                            {"id": "7", "name": "A"},
                            {"id": "7", "name": "B"},
                        ]
                    },
                }
            ).encode("utf-8")
        )

    taxonomy_data = {
        "official": True,
        "source": "phapluat.gov.vn",
        "version": "2024.1",
        "effective_from": "2024-01-01",
        "effective_to": "2025-12-31",
        "mappings": {
            "doc_group": {"7": "Văn bản pháp quy"},
            "fields": {"10": "Giao thông", "11": "Lao động"},
        },
    }
    taxonomy_path = tmp_path / "taxonomy.json"
    taxonomy_path.write_text(
        json.dumps(taxonomy_data, ensure_ascii=False),
        encoding="utf-8",
    )
    taxonomy = TaxonomyCatalog.from_file(
        taxonomy_path,
        expected_source="phapluat.gov.vn",
    )
    ids_file = tmp_path / "ids.txt"
    ids_file.write_text("tax-1\n", encoding="utf-8")
    code = national_main(
        [
            "enrich",
            "--data-dir",
            str(store.data_dir),
            "--ids-file",
            str(ids_file),
            "--from-store",
            "--taxonomy",
            str(taxonomy_path),
        ]
    )
    captured = capsys.readouterr()
    assert code == 0, captured.err
    cli_result = json.loads(captured.out)
    result = cli_result["results"][0]
    assert result["changed"] is True
    assert result["fields"]["doc_group"]["status"] == "resolved"
    assert result["fields"]["fields"]["status"] == "resolved"
    assert result["fields"]["majors"]["status"] == "unavailable"
    new_revision = store.get_document(stored.document_id)["current_revision_id"]
    assert new_revision != old_revision
    assert store.get_legal_revision(old_revision)["legal_content_hash"] == old_hash
    assert (store.data_dir / "objects" / "legal" / f"{old_hash}.json").exists()
    new_payload = load_legal_payload(store, new_revision)
    assert new_payload["doc_group"] == "Văn bản pháp quy"
    assert new_payload["fields"] == ["Giao thông", "Lao động"]
    taxonomy_hash = hashlib.sha256(taxonomy_path.read_bytes()).hexdigest()
    assert taxonomy.taxonomy_hash == taxonomy_hash
    assert (store.data_dir / "objects" / "taxonomy" / f"{taxonomy_hash}.json").is_file()
    assert store.count_objects(kind="taxonomy") == 1
    evidence = store.get_metadata_evidence(new_revision)
    assert any(
        item["field_name"] == "doc_group"
        and item["evidence_type"] == "official"
        and item["taxonomy_hash"] == taxonomy_hash
        and item["value"] == "Văn bản pháp quy"
        for item in evidence
    )
    assert {
        item["value"]
        for item in evidence
        if item["field_name"] == "fields"
        and item["evidence_type"] == "official"
        and item["taxonomy_hash"] == taxonomy_hash
    } == {"Giao thông", "Lao động"}

    revision_count = store.count_legal_revisions(stored.document_id)
    candidate_count = len(store.list_change_candidates())
    item_count = len(store.list_review_items())
    again = enrich_documents(
        store,
        ["tax-1"],
        mode="from_store",
        taxonomy=taxonomy,
    )
    assert again["results"][0]["changed"] is False
    assert store.count_legal_revisions(stored.document_id) == revision_count
    assert len(store.list_change_candidates()) == candidate_count
    assert len(store.list_review_items()) == item_count

    expired_payload = _detail_payload("tax-expired", fields=["placeholder"])
    expired_payload["data"]["fields"] = []
    expired_payload["data"].pop("docGroup", None)
    expired_payload["data"]["docGroupId"] = "7"
    expired_payload["data"]["fieldIds"] = ["10"]
    store_expired = NationalStore(tmp_path / "store-expired")
    expired_doc = _parse_with_raw(expired_payload, source_id="tax-expired")
    expired_stored = store_document(store_expired, expired_doc)
    store_parsed_document(
        store_expired,
        parse_document(
            expired_doc,
            document_id=expired_stored.document_id,
            revision_id=expired_stored.revision_id,
        ),
        legal_revision_id=expired_stored.revision_id,
    )
    expired_taxonomy = TaxonomyCatalog.from_bytes(
        json.dumps(
            {
                **taxonomy_data,
                "effective_from": "2025-01-01",
                "effective_to": None,
            }
        ).encode("utf-8"),
        expected_source="phapluat.gov.vn",
    )
    expired_result = enrich_documents(
        store_expired,
        ["tax-expired"],
        mode="from_store",
        taxonomy=expired_taxonomy,
    )
    assert expired_result["results"][0]["fields"]["doc_group"]["status"] == "unavailable"
    assert expired_result["results"][0]["changed"] is False


def test_enrich_majors_stores_inferred_hint_without_changing_legal_hash(
    tmp_path: Path,
) -> None:
    payload = _detail_payload("majors-1", fields=["placeholder"])
    payload["data"]["fields"] = []
    payload["data"].pop("docGroup", None)
    payload["data"]["majors"] = [{"majorName": "Nội vụ"}]
    document = _parse_with_raw(payload, source_id="majors-1")
    assert document.fields == ()
    assert document.doc_group is None
    assert document.legal_payload()["fields"] == []
    store = NationalStore(tmp_path / "store")
    stored = store_document(store, document)
    store_parsed_document(
        store,
        parse_document(
            document,
            document_id=stored.document_id,
            revision_id=stored.revision_id,
        ),
        legal_revision_id=stored.revision_id,
    )
    legal_hash = store.get_legal_revision(stored.revision_id)["legal_content_hash"]
    evidence = store.get_metadata_evidence(stored.revision_id)
    assert any(
        item["field_name"] == "fields"
        and item["evidence_type"] == "inferred"
        and item["value"] == "Nội vụ"
        for item in evidence
    )
    assert not any(
        item["value"] == "Nội vụ"
        and item["evidence_type"] == "official"
        for item in evidence
    )
    assert store.get_document(stored.document_id)["doc_group"] is None
    assert classify_field_bucket(store.get_document_fields(stored.document_id)) == "unclassified"

    result = enrich_documents(store, ["majors-1"], mode="from_store")
    entry = result["results"][0]
    assert entry["changed"] is False
    assert entry["fields"]["majors"]["status"] in {"unchanged", "resolved"}
    assert entry["fields"]["majors"]["after"] == ["Nội vụ"]
    assert entry["fields"]["doc_group"]["status"] == "unavailable"
    assert entry["fields"]["fields"]["status"] == "unavailable"
    assert store.get_document(stored.document_id)["current_revision_id"] == stored.revision_id
    assert store.get_legal_revision(stored.revision_id)["legal_content_hash"] == legal_hash


def test_two_tab_metadata_conflict_is_reviewable_and_idempotent(tmp_path: Path) -> None:
    primary = _detail_payload(
        "conflict-1",
        effect_date=None,
        fields=["Giao thông"],
    )
    summary = _detail_payload(
        "conflict-1",
        effect_date="2025-01-01T00:00:00",
        fields=["Lao động"],
    )
    responses = [_response(primary), _response(summary)]
    portal = Portal(
        SourceConfig(),
        transport=DetailTransport(lambda *args, **kwargs: responses.pop(0)),
    )
    document = portal.detail("conflict-1")
    assert document.effect_date == date(2025, 1, 1)
    assert document.fields == ("Giao thông",)
    assert {item["field_name"] for item in document.metadata_conflicts} == {"fields"}
    store = NationalStore(tmp_path / "store")
    stored = store_document(store, document)
    store_parsed_document(
        store,
        parse_document(
            document,
            document_id=stored.document_id,
            revision_id=stored.revision_id,
        ),
        legal_revision_id=stored.revision_id,
    )
    evidence = store.get_metadata_evidence(stored.revision_id, field_name="fields")
    assert {item["value"] for item in evidence} == {"Giao thông", "Lao động"}
    assert {item["evidence_type"] for item in evidence} == {"official"}
    conflict_items = store.list_review_items(kind="metadata_conflict")
    assert len(conflict_items) == 1
    assert conflict_items[0]["target_key"] == "fields"
    rows = store.get_source_responses("phapluat.gov.vn", "conflict-1")
    by_tab = {row["tab"]: row for row in rows}
    assert by_tab["noidung"]["metadata_json"] != by_tab["tomtat"]["metadata_json"]

    first = enrich_documents(store, ["conflict-1"], mode="from_store")
    assert first["results"][0]["fields"]["fields"]["status"] == "conflict"
    assert first["results"][0]["changed"] is False
    assert store.get_document(stored.document_id)["current_revision_id"] == stored.revision_id
    assert len(store.list_review_items(kind="metadata_conflict")) == 1
    second = enrich_documents(store, ["conflict-1"], mode="from_store")
    assert second["results"][0]["changed"] is False
    assert len(store.list_review_items(kind="metadata_conflict")) == 1
    assert store.list_change_candidates() == []


def test_offline_enrich_blocks_attachments_resolves_content_and_is_idempotent(
    tmp_path: Path,
) -> None:
    files = [
        {
            "filePath": (
                "/api/legal-documents/related-file?docGUId=empty-1"
                "&relatedId=1&fileName=empty-1_content.html"
            ),
            "fileName": "empty-1_content.html",
            "fileType": {"fileTypeName": "Văn bản gốc"},
        }
    ]
    primary = _detail_payload("empty-1", content=None, files=files)
    summary = _detail_payload("empty-1", content=None, files=files)
    export_one = tmp_path / "export1.json"
    export_one.write_text(
        json.dumps(
            _export_entries(source_id="empty-1", primary=primary, summary=summary),
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    store = NationalStore(tmp_path / "store")
    portal = Portal(
        SourceConfig(),
        transport=OfflineTransport.from_file(export_one),
    )
    result = enrich_documents(store, ["empty-1"], mode="portal", portal=portal)
    entry = result["results"][0]
    assert entry["changed"] is True
    assert entry["fields"]["content_text"]["status"] == "blocked"
    assert entry["fields"]["attachments"]["status"] == "blocked"
    link = store.get_source_document("phapluat.gov.vn", "empty-1")
    assert link is not None
    document_id = link["document_id"]
    old_revision = store.get_document(document_id)["current_revision_id"]
    source_record = store.get_source_record("phapluat.gov.vn", "empty-1")
    assert source_record["fetch_status"] == "metadata_only"
    attachments = store.get_attachments("phapluat.gov.vn", "empty-1")
    assert len(attachments) == 1
    assert attachments[0]["status"] == "attachment_blocked"
    assert attachments[0]["file_type"] == "Văn bản gốc"
    assert store.get_ocr_queue("phapluat.gov.vn", "empty-1") == []
    parsed = store.get_active_parsed_revision(old_revision)
    assert parsed is not None
    assert store.list_spans(parsed["revision_id"]) == []
    assert {row["tab"] for row in store.get_source_responses("phapluat.gov.vn", "empty-1")} == {
        "noidung",
        "tomtat",
    }

    revision_count = store.count_legal_revisions(document_id)
    candidate_count = len(store.list_change_candidates())
    item_count = len(store.list_review_items())
    again = enrich_documents(
        store,
        ["empty-1"],
        mode="portal",
        portal=Portal(
            SourceConfig(),
            transport=OfflineTransport.from_file(export_one),
        ),
    )
    assert again["results"][0]["changed"] is False
    assert store.count_legal_revisions(document_id) == revision_count
    assert len(store.list_change_candidates()) == candidate_count
    assert len(store.list_review_items()) == item_count

    content_html = "<p>Điều 1. Phạm vi điều chỉnh</p><p>Nội dung mới.</p>"
    primary_two = _detail_payload("empty-1", content=content_html, files=files)
    summary_two = _detail_payload("empty-1", content=content_html, files=files)
    export_two = tmp_path / "export2.json"
    export_two.write_text(
        json.dumps(
            _export_entries(
                source_id="empty-1",
                primary=primary_two,
                summary=summary_two,
            ),
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    resolved = enrich_documents(
        store,
        ["empty-1"],
        mode="portal",
        portal=Portal(
            SourceConfig(),
            transport=OfflineTransport.from_file(export_two),
        ),
    )
    resolved_entry = resolved["results"][0]
    assert resolved_entry["changed"] is True
    assert resolved_entry["fields"]["content_text"]["status"] == "resolved"
    new_revision = store.get_document(document_id)["current_revision_id"]
    assert new_revision != old_revision
    assert store.get_legal_revision(old_revision) is not None
    new_parsed = store.get_active_parsed_revision(new_revision)
    assert new_parsed is not None
    assert store.list_spans(new_parsed["revision_id"])
    assert store.get_source_record("phapluat.gov.vn", "empty-1")["fetch_status"] == "fetched"

    revision_count_two = store.count_legal_revisions(document_id)
    candidate_count_two = len(store.list_change_candidates())
    item_count_two = len(store.list_review_items())
    again_two = enrich_documents(
        store,
        ["empty-1"],
        mode="portal",
        portal=Portal(
            SourceConfig(),
            transport=OfflineTransport.from_file(export_two),
        ),
    )
    assert again_two["results"][0]["changed"] is False
    assert store.count_legal_revisions(document_id) == revision_count_two
    assert len(store.list_change_candidates()) == candidate_count_two
    assert len(store.list_review_items()) == item_count_two

    export_bad = tmp_path / "export_bad.json"
    bad_payload = json.loads(export_one.read_text(encoding="utf-8"))
    bad_payload["responses"][0]["response_hash"] = "0" * 64
    export_bad.write_text(json.dumps(bad_payload, ensure_ascii=False), encoding="utf-8")
    fresh_store = NationalStore(tmp_path / "store-fresh")
    bad_result = enrich_documents(
        fresh_store,
        ["empty-1"],
        mode="portal",
        portal=Portal(
            SourceConfig(),
            transport=OfflineTransport.from_file(export_bad),
        ),
    )
    assert bad_result["results"][0]["fields"]["content_text"]["status"] == "blocked"
    assert bad_result["results"][0]["changed"] is False
    assert fresh_store.get_source_document("phapluat.gov.vn", "empty-1") is None


def test_enrich_export_preserves_raw_bytes_urls_times_without_secret_headers(
    tmp_path: Path,
) -> None:
    payload = _detail_payload("export-1")

    def handler(*args: Any, **kwargs: Any) -> RawResponse:
        raw = _response(payload)
        return RawResponse(
            status_code=200,
            headers={
                "content-type": raw.headers["content-type"],
                "authorization": "Bearer SECRET",
                "set-cookie": "session=SECRET",
            },
            body=raw.body,
            url=raw.url,
        )

    store = NationalStore(tmp_path / "store")
    export_path = tmp_path / "saved-export.json"
    result = enrich_documents(
        store,
        ["export-1"],
        mode="portal",
        portal=Portal(SourceConfig(), transport=DetailTransport(handler)),
        save_export=export_path,
    )
    assert result["export_response_count"] == 1
    text = export_path.read_text(encoding="utf-8")
    assert "SECRET" not in text
    data = json.loads(text)
    entry = data["responses"][0]
    assert entry["source_id"] == "export-1"
    assert entry["tab"] == "noidung"
    raw_bytes = base64.b64decode(entry["body_base64"])
    assert entry["response_hash"] == hashlib.sha256(raw_bytes).hexdigest()
    assert json.loads(raw_bytes)["data"]["docGUId"] == "export-1"
    assert entry["source_url"].endswith("tabName=noidung")
    assert entry["fetched_at"]
    assert set(entry["headers"]) <= {"content-type"}

    replay = enrich_documents(
        store,
        ["export-1"],
        mode="portal",
        portal=Portal(
            SourceConfig(),
            transport=OfflineTransport.from_file(export_path),
        ),
    )
    assert replay["results"][0]["changed"] is False
    assert store.count_legal_revisions(
        store.get_source_document("phapluat.gov.vn", "export-1")["document_id"]
    ) == 1


def test_metadata_collection_replaces_placeholder_and_preserves_good_fields(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path / "store")
    placeholder_payload = _detail_payload("meta-replace", fields=["placeholder"])
    placeholder_payload["data"]["fields"] = [{"fieldName": "Chưa phân loại"}]
    placeholder_doc = _parse_with_raw(placeholder_payload, source_id="meta-replace")
    first = store_document(store, placeholder_doc)
    assert classify_field_bucket(
        store.get_document_fields(first.document_id)
    ) == "unclassified"

    corrected_payload = _detail_payload("meta-replace", fields=["Giao thông"])
    corrected_doc = _parse_with_raw(corrected_payload, source_id="meta-replace")
    second = store_document(store, corrected_doc)
    assert second.revision_id != first.revision_id
    assert set(store.get_document_fields(first.document_id)) == {"Giao thông"}
    assert store.get_source_record("phapluat.gov.vn", "meta-replace")[
        "field_bucket"
    ] == "classified"
    old_payload = load_legal_payload(store, first.revision_id)
    assert old_payload["fields"] == ["Chưa phân loại"]

    empty_payload = _detail_payload("meta-replace", fields=["placeholder"])
    empty_payload["data"]["fields"] = []
    empty_doc = _parse_with_raw(empty_payload, source_id="meta-replace")
    store_document(store, empty_doc)
    assert set(store.get_document_fields(first.document_id)) == {"Giao thông"}
    assert store.get_source_record("phapluat.gov.vn", "meta-replace")[
        "field_bucket"
    ] == "classified"
