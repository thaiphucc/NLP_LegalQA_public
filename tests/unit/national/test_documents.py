"""Acceptance tests for detail ingestion, immutable objects and document identity."""

from __future__ import annotations

import hashlib
import json
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable

import pytest

from legal_scraper.national.documents import (
    infer_document_scope,
    AttachmentRef,
    SourceDocument,
    fetch_and_store_document,
    load_legal_payload,
    normalize_legal_text,
    parse_detail_response,
    store_document,
)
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
