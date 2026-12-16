"""Acceptance tests for the two-role review workflow and CLI."""

from __future__ import annotations

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

import legal_scraper.national.__main__ as main_module
from legal_scraper.national.answers import Question
from legal_scraper.national.applicability import (
    approve_rule,
    register_rule,
    resolve_applicability,
)
from legal_scraper.national.changes import extract_changes, persist_changes
from legal_scraper.national.documents import SourceDocument, store_document
from legal_scraper.national.parse import ParsedDocument, parse_document, store_parsed_document
from legal_scraper.national.review import (
    ReviewError,
    decide_review,
    list_reviews,
    show_review,
)
from legal_scraper.national.search import Evidence
from legal_scraper.national.store import NationalStore


def _document(
    content_html: str,
    *,
    source_id: str,
    document_number: str,
    title: str = "Văn bản thử",
    organs: tuple[str, ...] = ("Quốc hội",),
    regions: tuple[str, ...] = (),
    doc_type: str = "Luật",
) -> SourceDocument:
    return SourceDocument(
        source="phapluat.gov.vn",
        source_id=source_id,
        document_number=document_number,
        title=title,
        issue_date=date(2024, 1, 1),
        effect_date=date(2025, 1, 1),
        doc_group="Văn bản pháp quy",
        doc_type=doc_type,
        effect_status="Còn hiệu lực",
        organs=organs,
        fields=("Hành chính",),
        regions=regions,
        content_html=content_html,
        raw_metadata={"docGUId": source_id},
        source_url=(
            "https://phapluat.gov.vn/api/legal-documents/detail"
            f"?docGUId={source_id}&tabName=noidung"
        ),
        readable_url=f"https://phapluat.gov.vn/legal-documents/{source_id}",
        fetched_at=datetime(2026, 12, 15, tzinfo=timezone.utc),
    )


def _persist_document(
    store: NationalStore,
    document: SourceDocument,
    *,
    parse: bool = True,
) -> tuple[dict, ParsedDocument | None]:
    stored = store_document(store, document)
    parsed = None
    if parse:
        parsed = parse_document(
            document,
            document_id=stored.document_id,
            revision_id=stored.revision_id,
        )
        store_parsed_document(store, parsed, legal_revision_id=stored.revision_id)
        persist_changes(store, extract_changes(parsed))
    return {
        "document_id": stored.document_id,
        "revision_id": stored.revision_id,
        "stored": stored,
    }, parsed


def _target_html(extra: str = "") -> str:
    return (
        "<p>Điều 1. Phạm vi điều chỉnh</p>"
        "<p>1. Khoản một.</p>"
        "<p>2. Nội dung khoản hai ban đầu.</p>"
        f"{extra}"
    )


def _source_html(index: int = 1) -> str:
    number = f"0{index}/2024/QH15"
    return f"""
        <p>Điều 1. Sửa đổi, bổ sung khoản 2 Điều 1 của Luật số {number}</p>
        <p>1. Sửa đổi khoản 2 Điều 1 như sau:</p>
        <p>"2. Nội dung sửa đổi."</p>
        <p>Điều 2. Hiệu lực thi hành</p>
        <p>Luật này có hiệu lực từ ngày 01/01/2025.</p>
    """


def _setup_fixture(
    tmp_path: Path,
    *,
    index: int = 1,
    source_html: str | None = None,
    target_html: str | None = None,
    target_organs: tuple[str, ...] = ("Quốc hội",),
    target_regions: tuple[str, ...] = (),
    extra_targets: list[tuple[str, str, str]] | None = None,
    snapshot_id: str | None = None,
) -> dict:
    store = NationalStore(tmp_path / f"store-{index}")
    number = f"0{index}/2024/QH15"
    target_document = _document(
        target_html or _target_html(),
        source_id=f"target-{index}",
        document_number=number,
        title=f"Luật đích {index}",
        organs=target_organs,
        regions=target_regions,
    )
    source_document = _document(
        source_html or _source_html(index),
        source_id=f"source-{index}",
        document_number=f"9{index}/2024/QH15",
        title=f"Luật nguồn {index}",
        organs=("Quốc hội",),
    )
    target_info, target_parsed = _persist_document(store, target_document)
    source_info, source_parsed = _persist_document(store, source_document)
    snapshot_revisions = [
        source_info["revision_id"],
        target_info["revision_id"],
    ]
    extra_info = []
    for extra_index, (extra_sid, extra_number, extra_html) in enumerate(
        extra_targets or [],
        start=1,
    ):
        extra_doc = _document(
            extra_html,
            source_id=extra_sid,
            document_number=extra_number,
            title=f"Văn bản phụ {extra_index}",
        )
        info, _ = _persist_document(store, extra_doc)
        extra_info.append(info)
        snapshot_revisions.append(info["revision_id"])
    snap = snapshot_id or f"snap-{index}"
    store.create_snapshot(snap, snapshot_revisions)
    candidates = [
        item
        for item in store.list_change_candidates()
        if item["source_revision_id"] == source_info["revision_id"]
    ]
    target_spans = store.list_spans(target_info["revision_id"])
    return {
        "store": store,
        "snapshot_id": snap,
        "target_document": target_document,
        "target_info": target_info,
        "target_parsed": target_parsed,
        "target_spans": target_spans,
        "source_document": source_document,
        "source_info": source_info,
        "source_parsed": source_parsed,
        "extra_targets": extra_info,
        "candidates": candidates,
        "candidate": candidates[0],
    }


def _find_span(spans: list[dict], *, kind: str, label: str | None = None) -> dict:
    for span in spans:
        if span["kind"] != kind:
            continue
        if label is not None and span["label"] != label:
            continue
        return span
    raise AssertionError(f"span not found: {kind} {label}")


def _proposal_from_show(
    store: NationalStore,
    candidate_id: str,
    *,
    overrides: dict | None = None,
) -> dict:
    proposal = dict(show_review(store, candidate_id)["proposal"])
    proposal["verified_until"] = "2026-12-31"
    proposal["central"] = True
    proposal["region_codes"] = []
    proposal["applies"] = True
    if overrides:
        proposal.update(overrides)
    return proposal


def _approve_both(
    store: NationalStore,
    candidate_id: str,
    proposal: dict,
    *,
    first_role: str = "source_maintainer",
    first_person: str = "Nguyen Van A",
    second_person: str = "Tran Thi B",
) -> dict:
    other_role = (
        "legal_reviewer" if first_role == "source_maintainer" else "source_maintainer"
    )
    decide_review(
        store,
        candidate_id,
        role=first_role,
        decision="approved",
        approved_by=first_person,
        basis="source location checked",
        proposal=proposal,
    )
    return decide_review(
        store,
        candidate_id,
        role=other_role,
        decision="approved",
        approved_by=second_person,
        basis="independent legal review",
        proposal=proposal,
    )


def _evidence_for_span(
    store: NationalStore,
    fixture: dict,
    span: dict,
    snapshot_id: str | None = None,
) -> Evidence:
    target = fixture["target_document"]
    return Evidence(
        snapshot_id=snapshot_id or fixture["snapshot_id"],
        passage_id=span["span_id"],
        span_id=span["span_id"],
        revision_id=fixture["target_info"]["revision_id"],
        document_id=fixture["target_info"]["document_id"],
        source=target.source,
        source_id=target.source_id,
        document_number=target.document_number,
        title=target.title,
        issuers=target.organs,
        fields=target.fields,
        regions=target.regions,
        jurisdiction=None,
        section_id=span["section_id"],
        structural_path=span["structural_path"],
        kind=span["kind"],
        label=span["label"],
        text=span["text"],
        start_offset=span["start_offset"],
        end_offset=span["end_offset"],
        parent_span_id=span["parent_span_id"],
        table_title=span["table_title"],
        table_units=tuple(json.loads(span["table_units_json"] or "[]")),
        review_required=bool(span["review_required"]),
        legal_content_hash=fixture["target_document"].legal_content_hash,
        score=100.0,
        match_reason="coordinate",
    )


def test_review_list_and_show_include_unvoted_and_missing_article_candidates(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fixture = _setup_fixture(tmp_path)
    store = fixture["store"]

    listing = list_reviews(store, limit=50)
    assert listing["total"] == 1
    assert listing["counts"]["ready_for_review"] == 1
    item = listing["items"][0]
    assert item["candidate_id"] == fixture["candidate"]["candidate_id"]
    assert item["state"] == "ready_for_review"
    assert item["decisions"] == []
    assert item["rule_id"] is None

    show = show_review(store, item["candidate_id"])
    assert show["state"] == "ready_for_review"
    assert show["source"]["quote"] == fixture["candidate"]["evidence_text"]
    assert show["source"]["structural_path"] == "main/article:1/clause:1"
    assert show["target"]["document_id"] == fixture["target_info"]["document_id"]
    assert show["target"]["span_id"]
    assert show["blocking_reasons"] == []
    assert set(show["proposal"]) >= {
        "snapshot_id",
        "source_revision_id",
        "source_span_id",
        "target_document_id",
        "target_revision_id",
        "target_scope",
        "target_span_id",
        "valid_from",
        "valid_to",
        "verified_until",
        "effective_date_basis",
        "central",
        "region_codes",
        "applies",
        "object_scope",
        "exceptions",
    }
    assert show["proposal"]["correction_basis"] is None

    missing_fixture = _setup_fixture(
        tmp_path,
        index=2,
        source_html=(
            "<p>Điều 1. Sửa đổi điểm a của Luật số 02/2024/QH15</p>"
            "<p>1. Sửa đổi điểm a như sau:</p>"
            '<p>"a) Nội dung được sửa đổi."</p>'
            "<p>Điều 2. Hiệu lực thi hành</p>"
            "<p>Luật này có hiệu lực từ ngày 01/01/2025.</p>"
        ),
        target_html=(
            "<p>Điều 1. Phạm vi điều chỉnh</p>"
            "<p>1. Khoản một.</p>"
            "<p>a) Điểm a.</p>"
        ),
    )
    missing_store = missing_fixture["store"]
    missing_candidate = missing_fixture["candidate"]
    assert missing_candidate["target_scope"] == "point"
    assert missing_candidate["target_article"] is None
    missing_listing = list_reviews(missing_store)
    assert missing_listing["counts"]["needs_evidence"] == 1
    missing_item = missing_listing["items"][0]
    assert missing_item["state"] == "needs_evidence"
    assert "missing_target_article" in missing_item["blocking_reasons"]
    assert missing_store.list_review_items() == []

    code = main_module.main(
        ["review", "list", "--data-dir", str(store.data_dir), "--limit", "50"]
    )
    captured = capsys.readouterr()
    assert code == 0
    payload = json.loads(captured.out)
    assert payload["total"] == 1
    assert payload["items"][0]["candidate_id"] == item["candidate_id"]

    code = main_module.main(
        [
            "review",
            "show",
            "--candidate-id",
            item["candidate_id"],
            "--data-dir",
            str(store.data_dir),
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    assert json.loads(captured.out)["state"] == "ready_for_review"

    code = main_module.main(
        ["review", "show", "--candidate-id", "missing", "--data-dir", str(store.data_dir)]
    )
    captured = capsys.readouterr()
    assert code == 2
    assert "unknown change candidate" in captured.err


def test_review_decide_requires_proposal_and_correction_for_missing_article(
    tmp_path: Path,
) -> None:
    fixture = _setup_fixture(
        tmp_path,
        index=2,
        source_html=(
            "<p>Điều 1. Sửa đổi điểm a của Luật số 02/2024/QH15</p>"
            "<p>1. Sửa đổi điểm a như sau:</p>"
            '<p>"a) Nội dung được sửa đổi."</p>'
            "<p>Điều 2. Hiệu lực thi hành</p>"
            "<p>Luật này có hiệu lực từ ngày 01/01/2025.</p>"
        ),
        target_html=(
            "<p>Điều 1. Phạm vi điều chỉnh</p>"
            "<p>1. Khoản một.</p>"
            "<p>a) Điểm a.</p>"
        ),
    )
    store = fixture["store"]
    candidate = fixture["candidate"]
    assert candidate["target_scope"] == "point"
    assert candidate["target_article"] is None
    original_row = dict(candidate)

    with pytest.raises(ReviewError):
        decide_review(
            store,
            candidate["candidate_id"],
            role="source_maintainer",
            decision="approved",
            approved_by="Nguyen Van A",
            basis="reviewed",
            proposal=None,
        )
    proposal = _proposal_from_show(store, candidate["candidate_id"])
    assert proposal["target_scope"] == "point"
    assert proposal["target_span_id"]
    with pytest.raises(ReviewError, match="correction_basis"):
        decide_review(
            store,
            candidate["candidate_id"],
            role="source_maintainer",
            decision="approved",
            approved_by="Nguyen Van A",
            basis="reviewed",
            proposal=proposal,
        )
    proposal["correction_basis"] = "Target point a is under Article 1 in the target text"
    first = decide_review(
        store,
        candidate["candidate_id"],
        role="source_maintainer",
        decision="approved",
        approved_by="Nguyen Van A",
        basis="reviewed with correction",
        proposal=proposal,
    )
    assert first["state"] == "awaiting_second_review"
    assert first["rule_id"] is None
    assert store.list_applicability_rules() == []
    unchanged = store.get_change_candidate(candidate["candidate_id"])
    assert unchanged["target_article"] is None
    assert unchanged["evidence_text"] == original_row["evidence_text"]
    assert unchanged["target_scope"] == "point"

    second = decide_review(
        store,
        candidate["candidate_id"],
        role="legal_reviewer",
        decision="approved",
        approved_by="Tran Thi B",
        basis="legal review with correction",
        proposal=proposal,
    )
    assert second["state"] == "approved"
    assert second["rule_id"]
    rule = store.get_applicability_rule(second["rule_id"])
    assert rule["target_article"] == "1"
    assert rule["target_point"] == "a"
    assert rule["candidate_id"] == candidate["candidate_id"]
    assert rule["target_document_id"] == fixture["target_info"]["document_id"]
    assert rule["target_span_id"] == proposal["target_span_id"]
    assert store.is_rule_approved(second["rule_id"]) is True


def test_review_widening_scope_to_document_requires_correction_basis(
    tmp_path: Path,
) -> None:
    fixture = _setup_fixture(tmp_path)
    store = fixture["store"]
    candidate = fixture["candidate"]
    assert candidate["target_scope"] == "clause"
    candidate_id = candidate["candidate_id"]
    proposal = _proposal_from_show(store, candidate_id)
    proposal.update({"target_scope": "document", "target_span_id": None})

    with pytest.raises(ReviewError, match="correction_basis") as excinfo:
        decide_review(
            store,
            candidate_id,
            role="source_maintainer",
            decision="approved",
            approved_by="Nguyen Van A",
            basis="reviewed",
            proposal=proposal,
        )
    assert "target_scope_changed" in str(excinfo.value)
    assert "target_coordinates_corrected" in str(excinfo.value)

    proposal["correction_basis"] = "The amendment replaces the whole target document"
    approved = _approve_both(store, candidate_id, proposal)
    assert approved["state"] == "approved"
    rule = store.get_applicability_rule(approved["rule_id"])
    assert rule["target_scope"] == "document"
    assert rule["target_article"] is None
    assert rule["target_clause"] is None
    assert rule["target_point"] is None
    unchanged = store.get_change_candidate(candidate_id)
    assert unchanged["target_scope"] == "clause"
    assert unchanged["target_article"] == candidate["target_article"]
    assert unchanged["target_clause"] == candidate["target_clause"]


def test_review_point_clause_coordinate_mismatch_requires_correction_basis(
    tmp_path: Path,
) -> None:
    fixture = _setup_fixture(
        tmp_path,
        index=2,
        source_html=(
            "<p>Điều 1. Sửa đổi điểm a khoản 1 Điều 1 của Luật số 02/2024/QH15</p>"
            "<p>1. Sửa đổi điểm a khoản 1 Điều 1 như sau:</p>"
            '<p>"a) Nội dung sửa đổi."</p>'
            "<p>Điều 2. Hiệu lực thi hành</p>"
            "<p>Luật này có hiệu lực từ ngày 01/01/2025.</p>"
        ),
        target_html=(
            "<p>Điều 1. Phạm vi điều chỉnh</p>"
            "<p>a) Điểm a.</p>"
        ),
    )
    store = fixture["store"]
    candidate = fixture["candidate"]
    assert candidate["target_scope"] == "point"
    assert candidate["target_article"] == "1"
    assert candidate["target_clause"] == "1"
    assert candidate["target_point"] == "a"
    point_span = next(
        span
        for span in fixture["target_spans"]
        if span["kind"] == "point" and span["label"] == "a"
    )
    assert "clause:" not in point_span["structural_path"]
    candidate_id = candidate["candidate_id"]
    proposal = _proposal_from_show(store, candidate_id)
    assert proposal["target_scope"] == "point"
    proposal["target_span_id"] = point_span["span_id"]

    with pytest.raises(ReviewError, match="correction_basis") as excinfo:
        decide_review(
            store,
            candidate_id,
            role="source_maintainer",
            decision="approved",
            approved_by="Nguyen Van A",
            basis="reviewed",
            proposal=proposal,
        )
    assert "target_coordinates_corrected" in str(excinfo.value)

    proposal["correction_basis"] = "Point a is directly under Article 1 in the target text"
    approved = _approve_both(store, candidate_id, proposal)
    assert approved["state"] == "approved"
    rule = store.get_applicability_rule(approved["rule_id"])
    assert rule["target_scope"] == "point"
    assert rule["target_article"] == "1"
    assert rule["target_clause"] is None
    assert rule["target_point"] == "a"
    assert rule["target_span_id"] == point_span["span_id"]

    inverse_fixture = _setup_fixture(
        tmp_path,
        index=3,
        source_html=(
            "<p>Điều 1. Sửa đổi điểm a Điều 1 của Luật số 03/2024/QH15</p>"
            "<p>1. Sửa đổi điểm a Điều 1 như sau:</p>"
            '<p>"a) Nội dung sửa đổi."</p>'
            "<p>Điều 2. Hiệu lực thi hành</p>"
            "<p>Luật này có hiệu lực từ ngày 01/01/2025.</p>"
        ),
        target_html=(
            "<p>Điều 1. Phạm vi điều chỉnh</p>"
            "<p>1. Khoản một.</p>"
            "<p>a) Điểm a.</p>"
        ),
    )
    inverse_store = inverse_fixture["store"]
    inverse_candidate = inverse_fixture["candidate"]
    assert inverse_candidate["target_scope"] == "point"
    assert inverse_candidate["target_article"] == "1"
    assert inverse_candidate["target_clause"] is None
    assert inverse_candidate["target_point"] == "a"
    inverse_point = next(
        span
        for span in inverse_fixture["target_spans"]
        if span["kind"] == "point" and span["label"] == "a"
    )
    assert "clause:1" in inverse_point["structural_path"]
    inverse_id = inverse_candidate["candidate_id"]
    inverse_proposal = _proposal_from_show(inverse_store, inverse_id)
    with pytest.raises(ReviewError, match="correction_basis"):
        decide_review(
            inverse_store,
            inverse_id,
            role="source_maintainer",
            decision="approved",
            approved_by="Nguyen Van A",
            basis="reviewed",
            proposal=inverse_proposal,
        )
    inverse_proposal["correction_basis"] = "Point a sits under clause 1 of Article 1"
    inverse_approved = _approve_both(inverse_store, inverse_id, inverse_proposal)
    inverse_rule = inverse_store.get_applicability_rule(inverse_approved["rule_id"])
    assert inverse_rule["target_scope"] == "point"
    assert inverse_rule["target_article"] == "1"
    assert inverse_rule["target_clause"] == "1"
    assert inverse_rule["target_point"] == "a"
    assert inverse_rule["target_span_id"] == inverse_point["span_id"]


def test_review_two_roles_distinct_people_proposal_match_replay_and_reject(
    tmp_path: Path,
) -> None:
    fixture = _setup_fixture(tmp_path)
    store = fixture["store"]
    candidate_id = fixture["candidate"]["candidate_id"]
    proposal = _proposal_from_show(store, candidate_id)

    first = decide_review(
        store,
        candidate_id,
        role="source_maintainer",
        decision="approved",
        approved_by="Nguyen  Văn A",
        basis="source checked",
        proposal=proposal,
    )
    assert first["state"] == "awaiting_second_review"
    assert store.list_applicability_rules() == []
    with pytest.raises(ReviewError):
        decide_review(
            store,
            candidate_id,
            role="source_maintainer",
            decision="approved",
            approved_by="Someone Else",
            basis="changed mind",
            proposal=proposal,
        )
    replay = decide_review(
        store,
        candidate_id,
        role="source_maintainer",
        decision="approved",
        approved_by="nguyen văn a",
        basis="source checked",
        proposal=proposal,
    )
    assert replay["replay"] is True
    assert replay["decision_id"] == first["decision_id"]

    with pytest.raises(ReviewError, match="different people"):
        decide_review(
            store,
            candidate_id,
            role="legal_reviewer",
            decision="approved",
            approved_by="NGUYEN VĂN A",
            basis="same person",
            proposal=proposal,
        )
    changed = dict(proposal)
    changed["verified_until"] = "2027-12-31"
    with pytest.raises(ReviewError, match="proposal differs"):
        decide_review(
            store,
            candidate_id,
            role="legal_reviewer",
            decision="approved",
            approved_by="Tran Thi B",
            basis="different proposal",
            proposal=changed,
        )
    second = decide_review(
        store,
        candidate_id,
        role="legal_reviewer",
        decision="approved",
        approved_by="Tran Thi B",
        basis="legal checked",
        proposal=proposal,
    )
    assert second["state"] == "approved"
    assert second["rule_id"]
    rule = store.get_applicability_rule(second["rule_id"])
    assert rule["review_status"] == "approved"
    decisions = store.list_review_decisions(candidate_id=candidate_id)
    assert len(decisions) == 2
    assert {item["rule_id"] for item in decisions} == {second["rule_id"]}
    assert {item["proposal_hash"] for item in decisions} == {first["proposal_hash"]}
    assert {item["approved_by"] for item in decisions} == {
        "Nguyen Văn A",
        "Tran Thi B",
    }
    replay_second = decide_review(
        store,
        candidate_id,
        role="legal_reviewer",
        decision="approved",
        approved_by="tran  thi b",
        basis="legal checked",
        proposal=proposal,
    )
    assert replay_second["replay"] is True
    assert replay_second["decision_id"] == second["decision_id"]
    assert len(store.list_review_decisions(candidate_id=candidate_id)) == 2

    reject_fixture = _setup_fixture(tmp_path, index=2)
    reject_store = reject_fixture["store"]
    reject_id = reject_fixture["candidate"]["candidate_id"]
    reject_proposal = _proposal_from_show(reject_store, reject_id)
    decide_review(
        reject_store,
        reject_id,
        role="source_maintainer",
        decision="approved",
        approved_by="Nguyen Van A",
        basis="source checked",
        proposal=reject_proposal,
    )
    rejected = decide_review(
        reject_store,
        reject_id,
        role="legal_reviewer",
        decision="rejected",
        approved_by="Tran Thi B",
        basis="not applicable",
    )
    assert rejected["state"] == "rejected"
    assert reject_store.list_applicability_rules() == []
    with pytest.raises(ReviewError):
        decide_review(
            reject_store,
            reject_id,
            role="source_maintainer",
            decision="approved",
            approved_by="Another Person",
            basis="reopen",
            proposal=reject_proposal,
        )
    with pytest.raises(ReviewError, match="rejected"):
        decide_review(
            reject_store,
            reject_id,
            role="source_maintainer",
            decision="needs_review",
            approved_by="Another Person",
            basis="try to reopen rejected candidate",
        )
    assert reject_store.get_change_candidate(reject_id)["status"] == "rejected"
    assert any(
        item["decision"] == "rejected" and item["status"] == "valid"
        for item in reject_store.list_review_decisions(candidate_id=reject_id)
    )
    assert show_review(reject_store, reject_id)["state"] == "rejected"

    order_fixture = _setup_fixture(tmp_path, index=3)
    order_store = order_fixture["store"]
    order_id = order_fixture["candidate"]["candidate_id"]
    order_proposal = _proposal_from_show(order_store, order_id)
    result = _approve_both(
        order_store,
        order_id,
        order_proposal,
        first_role="legal_reviewer",
        first_person="Le Van C",
        second_person="Pham Van D",
    )
    assert result["state"] == "approved"
    assert len(order_store.list_applicability_rules()) == 1


def test_review_needs_review_invalidates_votes_and_reuses_rule_after_new_votes(
    tmp_path: Path,
) -> None:
    fixture = _setup_fixture(tmp_path)
    store = fixture["store"]
    candidate_id = fixture["candidate"]["candidate_id"]
    proposal = _proposal_from_show(store, candidate_id)
    approved = _approve_both(store, candidate_id, proposal)
    rule_id = approved["rule_id"]
    assert rule_id
    assert store.is_rule_approved(rule_id) is True

    returned = decide_review(
        store,
        candidate_id,
        role="legal_reviewer",
        decision="needs_review",
        approved_by="Tran Thi C",
        basis="effective basis needs clearer evidence",
    )
    assert returned["state"] == "needs_evidence"
    assert returned["rule_id"] == rule_id
    rule = store.get_applicability_rule(rule_id)
    assert rule["review_status"] == "needs_review"
    assert store.is_rule_approved(rule_id) is False
    decisions = store.list_review_decisions(candidate_id=candidate_id)
    assert any(item["decision"] == "needs_review" for item in decisions)
    assert {
        item["status"] for item in decisions if item["decision"] == "approved"
    } == {"needs_review"}

    first = decide_review(
        store,
        candidate_id,
        role="legal_reviewer",
        decision="approved",
        approved_by="Le Van C",
        basis="legal re-review",
        proposal=proposal,
    )
    assert first["state"] == "awaiting_second_review"
    assert store.list_applicability_rules()[0]["rule_id"] == rule_id
    assert store.is_rule_approved(rule_id) is False
    second = decide_review(
        store,
        candidate_id,
        role="source_maintainer",
        decision="approved",
        approved_by="Pham Van D",
        basis="source re-review",
        proposal=proposal,
    )
    assert second["state"] == "approved"
    assert second["rule_id"] == rule_id
    assert store.is_rule_approved(rule_id) is True
    rules = store.list_applicability_rules()
    assert len(rules) == 1
    assert rules[0]["rule_id"] == rule_id
    assert len(store.list_review_decisions(candidate_id=candidate_id)) == 5


def test_review_duplicate_document_number_disambiguates_by_id_and_rejects_wrong_target(
    tmp_path: Path,
) -> None:
    duplicate_number = "02/2024/QH15"
    fixture = _setup_fixture(
        tmp_path,
        index=2,
        source_html=(
            f"<p>Điều 1. Sửa đổi khoản 2 Điều 1 của Luật số {duplicate_number}</p>"
            "<p>1. Sửa đổi khoản 2 Điều 1 như sau:</p>"
            '<p>"2. Nội dung sửa đổi."</p>'
            "<p>Điều 2. Hiệu lực thi hành</p>"
            "<p>Luật này có hiệu lực từ ngày 01/01/2025.</p>"
        ),
        extra_targets=[
            (
                "target-dup-2",
                duplicate_number,
                "<p>Điều 1. Phạm vi điều chỉnh</p>"
                "<p>1. Khoản một.</p>"
                "<p>2. Nội dung khoản hai ban đầu.</p>",
            ),
            (
                "target-other",
                "99/2024/QH15",
                "<p>Điều 1. Phạm vi điều chỉnh</p>"
                "<p>1. Khoản một.</p>"
                "<p>2. Nội dung khác.</p>",
            ),
        ],
    )
    store = fixture["store"]
    candidate_id = fixture["candidate"]["candidate_id"]
    show = show_review(store, candidate_id)
    assert show["state"] == "needs_evidence"
    assert "target_document_ambiguous" in show["blocking_reasons"]
    duplicate_matches = show["target"]["matches"]
    assert len(duplicate_matches) == 2
    other_duplicate_id = fixture["extra_targets"][0]["document_id"]
    unrelated_id = fixture["extra_targets"][1]["document_id"]

    proposal = show["proposal"]
    proposal.update(
        {
            "verified_until": "2026-12-31",
            "central": True,
            "region_codes": [],
            "applies": True,
        }
    )
    wrong_doc = dict(proposal)
    wrong_doc["target_document_id"] = unrelated_id
    wrong_doc["target_revision_id"] = fixture["extra_targets"][1]["revision_id"]
    wrong_doc["target_span_id"] = next(
        span["span_id"]
        for span in store.list_spans(fixture["extra_targets"][1]["revision_id"])
        if span["kind"] == "clause" and span["label"] == "2"
    )
    wrong_doc["correction_basis"] = "wrong duplicate chosen"
    with pytest.raises(ReviewError, match="number does not match"):
        decide_review(
            store,
            candidate_id,
            role="source_maintainer",
            decision="approved",
            approved_by="Nguyen Van A",
            basis="checked",
            proposal=wrong_doc,
        )
    cross_wired = dict(proposal)
    cross_wired["target_document_id"] = other_duplicate_id
    cross_wired["target_revision_id"] = fixture["target_info"]["revision_id"]
    cross_wired["correction_basis"] = "cross wired"
    with pytest.raises(ReviewError):
        decide_review(
            store,
            candidate_id,
            role="source_maintainer",
            decision="approved",
            approved_by="Nguyen Van A",
            basis="checked",
            proposal=cross_wired,
        )
    chosen = dict(proposal)
    chosen["target_document_id"] = other_duplicate_id
    chosen["target_revision_id"] = fixture["extra_targets"][0]["revision_id"]
    chosen["target_span_id"] = next(
        span["span_id"]
        for span in store.list_spans(fixture["extra_targets"][0]["revision_id"])
        if span["kind"] == "clause" and span["label"] == "2"
    )
    with pytest.raises(ReviewError, match="correction_basis"):
        decide_review(
            store,
            candidate_id,
            role="source_maintainer",
            decision="approved",
            approved_by="Nguyen Van A",
            basis="checked",
            proposal=chosen,
        )
    chosen["correction_basis"] = "Explicitly chose the second document with the same number"
    approved = _approve_both(store, candidate_id, chosen)
    assert approved["state"] == "approved"
    rule = store.get_applicability_rule(approved["rule_id"])
    assert rule["target_document_id"] == other_duplicate_id
    assert rule["target_document_number"] == duplicate_number
    other_span = next(
        span
        for span in store.list_spans(fixture["extra_targets"][0]["revision_id"])
        if span["kind"] == "clause" and span["label"] == "2"
    )
    evidence_chosen = Evidence(
        snapshot_id=fixture["snapshot_id"],
        passage_id=other_span["span_id"],
        span_id=other_span["span_id"],
        revision_id=fixture["extra_targets"][0]["revision_id"],
        document_id=other_duplicate_id,
        source="phapluat.gov.vn",
        source_id="target-dup-2",
        document_number=duplicate_number,
        title="Văn bản phụ 2",
        issuers=("Quốc hội",),
        fields=("Hành chính",),
        regions=(),
        jurisdiction=None,
        section_id=other_span["section_id"],
        structural_path=other_span["structural_path"],
        kind=other_span["kind"],
        label=other_span["label"],
        text=other_span["text"],
        start_offset=other_span["start_offset"],
        end_offset=other_span["end_offset"],
        parent_span_id=other_span["parent_span_id"],
        table_title=other_span["table_title"],
        table_units=(),
        review_required=False,
        legal_content_hash=None,
        score=100.0,
        match_reason="coordinate",
    )
    applicable = resolve_applicability(
        Question(
            query="Khoản 2 Điều 1 có áp dụng không?",
            mode="applicability",
            as_of=date(2025, 6, 1),
            jurisdiction="Thái Nguyên",
        ),
        [evidence_chosen],
        store=store,
        snapshot_id=fixture["snapshot_id"],
    )
    assert applicable.status == "answered"

    original_span = next(
        span
        for span in store.list_spans(fixture["target_info"]["revision_id"])
        if span["kind"] == "clause" and span["label"] == "2"
    )
    original_evidence = _evidence_for_span(store, fixture, original_span)
    other_document = resolve_applicability(
        Question(
            query="Khoản 2 Điều 1 có áp dụng không?",
            mode="applicability",
            as_of=date(2025, 6, 1),
            jurisdiction="Thái Nguyên",
        ),
        [original_evidence],
        store=store,
        snapshot_id=fixture["snapshot_id"],
    )
    assert other_document.status == "insufficient_evidence"
    assert other_document.citations == ()


def test_review_applicability_uses_dates_regions_and_verified_until(
    tmp_path: Path,
) -> None:
    fixture = _setup_fixture(
        tmp_path,
        target_organs=("UBND tỉnh Thái Nguyên",),
        target_regions=("Thái Nguyên",),
    )
    store = fixture["store"]
    candidate_id = fixture["candidate"]["candidate_id"]
    target_span = next(
        span
        for span in fixture["target_spans"]
        if span["kind"] == "clause" and span["label"] == "2"
    )
    base_rule = register_rule(
        store,
        document_id=fixture["target_info"]["document_id"],
        revision_id=fixture["target_info"]["revision_id"],
        span_id=target_span["span_id"],
        rule_kind="base",
        target_scope="document",
        valid_from=date(2024, 1, 1),
        valid_to=None,
        verified_until=date(2026, 12, 31),
        region_codes=("Thái Nguyên",),
        central=False,
    )
    approve_rule(store, base_rule)
    proposal = _proposal_from_show(
        store,
        candidate_id,
        overrides={
            "central": False,
            "region_codes": ["Thái Nguyên"],
        },
    )
    evidence = _evidence_for_span(store, fixture, target_span)

    def question(as_of: date, jurisdiction: str) -> Question:
        return Question(
            query="Khoản 2 Điều 1 có áp dụng không?",
            mode="applicability",
            as_of=as_of,
            jurisdiction=jurisdiction,
        )

    candidate_rules = [
        rule
        for rule in store.list_applicability_rules()
        if rule["candidate_id"] == candidate_id
    ]
    assert candidate_rules == []
    before_votes = resolve_applicability(
        question(date(2025, 6, 1), "Thái Nguyên"),
        [evidence],
        store=store,
        snapshot_id=fixture["snapshot_id"],
    )
    assert before_votes.status == "answered"
    assert {item["rule_id"] for item in before_votes.basis} == {base_rule}
    first_vote = decide_review(
        store,
        candidate_id,
        role="source_maintainer",
        decision="approved",
        approved_by="Nguyen Van A",
        basis="source checked",
        proposal=proposal,
    )
    assert first_vote["rule_id"] is None
    candidate_rules = [
        rule
        for rule in store.list_applicability_rules()
        if rule["candidate_id"] == candidate_id
    ]
    assert candidate_rules == []
    one_vote = resolve_applicability(
        question(date(2025, 6, 1), "Thái Nguyên"),
        [evidence],
        store=store,
        snapshot_id=fixture["snapshot_id"],
    )
    assert one_vote.status == "answered"
    assert {item["rule_id"] for item in one_vote.basis} == {base_rule}
    second_vote = decide_review(
        store,
        candidate_id,
        role="legal_reviewer",
        decision="approved",
        approved_by="Tran Thi B",
        basis="legal checked",
        proposal=proposal,
    )
    assert second_vote["rule_id"]
    candidate_rules = [
        rule
        for rule in store.list_applicability_rules()
        if rule["candidate_id"] == candidate_id
    ]
    assert len(candidate_rules) == 1
    assert len(store.list_applicability_rules()) == 2
    answered = resolve_applicability(
        question(date(2025, 6, 1), "Thái Nguyên"),
        [evidence],
        store=store,
        snapshot_id=fixture["snapshot_id"],
    )
    assert answered.status == "answered"
    assert answered.applicable is True
    assert {item["rule_id"] for item in answered.basis} == {
        base_rule,
        second_vote["rule_id"],
    }
    wrong_region = resolve_applicability(
        question(date(2025, 6, 1), "Hà Nội"),
        [evidence],
        store=store,
        snapshot_id=fixture["snapshot_id"],
    )
    assert wrong_region.status == "insufficient_evidence"
    assert wrong_region.reason == "jurisdiction_not_covered"
    beyond = resolve_applicability(
        question(date(2027, 1, 1), "Thái Nguyên"),
        [evidence],
        store=store,
        snapshot_id=fixture["snapshot_id"],
    )
    assert beyond.status == "insufficient_evidence"
    assert beyond.reason == "as_of_beyond_verified_range"
    assert beyond.citations == ()


def test_review_target_change_and_source_revert_invalidate_rules_and_votes(
    tmp_path: Path,
) -> None:
    fixture = _setup_fixture(tmp_path)
    store = fixture["store"]
    candidate_id = fixture["candidate"]["candidate_id"]
    proposal = _proposal_from_show(store, candidate_id)
    approved = _approve_both(store, candidate_id, proposal)
    rule_id = approved["rule_id"]
    assert rule_id
    assert store.is_rule_approved(rule_id) is True

    updated_target = replace(
        fixture["target_document"],
        content_html=_target_html("<p>Nội dung bổ sung mới.</p>"),
        content_text=None,
    )
    updated_target_info, updated_target_parsed = _persist_document(
        store,
        updated_target,
    )
    assert updated_target_info["revision_id"] != fixture["target_info"]["revision_id"]
    rule_after_target = store.get_applicability_rule(rule_id)
    assert rule_after_target["review_status"] == "needs_review"
    assert store.is_rule_approved(rule_id) is False
    decisions_after_target = store.list_review_decisions(candidate_id=candidate_id)
    assert {
        item["status"]
        for item in decisions_after_target
        if item["decision"] == "approved"
    } == {"needs_review"}
    candidate_after_target = store.get_change_candidate(candidate_id)
    assert candidate_after_target["status"] == "needs_review"
    show_target = show_review(store, candidate_id)
    assert show_target["state"] == "needs_evidence"

    store.create_snapshot(
        "snap-target-2",
        [
            candidate_after_target["source_revision_id"],
            updated_target_info["revision_id"],
        ],
    )
    new_target_span = next(
        span
        for span in store.list_spans(updated_target_info["revision_id"])
        if span["kind"] == "clause" and span["label"] == "2"
    )
    proposal_target_2 = dict(proposal)
    proposal_target_2.update(
        {
            "snapshot_id": "snap-target-2",
            "target_revision_id": updated_target_info["revision_id"],
            "target_span_id": new_target_span["span_id"],
        }
    )
    reapproved = _approve_both(
        store,
        candidate_id,
        proposal_target_2,
        first_person="Le Van C",
        second_person="Pham Van D",
    )
    assert reapproved["rule_id"] == rule_id
    assert reapproved["state"] == "approved"
    rule_reapproved = store.get_applicability_rule(rule_id)
    assert rule_reapproved["review_status"] == "approved"
    assert rule_reapproved["target_revision_id"] == updated_target_info["revision_id"]
    assert len(store.list_applicability_rules()) == 1
    decisions_after_reapproval = store.list_review_decisions(candidate_id=candidate_id)
    assert len(decisions_after_reapproval) == 4

    changed_source = replace(
        fixture["source_document"],
        content_html=(
            "<p>Điều 1. Sửa đổi, bổ sung khoản 2 Điều 1 của Luật số 01/2024/QH15</p>"
            "<p>1. Sửa đổi khoản 2 Điều 1 như sau:</p>"
            '<p>"2. Nội dung sửa đổi lần hai."</p>'
            "<p>Điều 2. Hiệu lực thi hành</p>"
            "<p>Luật này có hiệu lực từ ngày 01/01/2025.</p>"
        ),
        content_text=None,
    )
    changed_source_info, changed_source_parsed = _persist_document(
        store,
        changed_source,
    )
    old_show = show_review(store, candidate_id)
    assert old_show["state"] == "superseded"
    with pytest.raises(ReviewError):
        decide_review(
            store,
            candidate_id,
            role="source_maintainer",
            decision="approved",
            approved_by="Someone New",
            basis="cannot approve superseded",
            proposal=proposal_target_2,
        )
    changed_candidates = [
        item
        for item in store.list_change_candidates()
        if item["source_revision_id"] == changed_source_info["revision_id"]
    ]
    assert changed_candidates
    changed_candidate_id = changed_candidates[0]["candidate_id"]
    store.create_snapshot(
        "snap-source-2",
        [
            changed_source_info["revision_id"],
            updated_target_info["revision_id"],
        ],
    )
    changed_proposal = _proposal_from_show(store, changed_candidate_id)
    changed_proposal.update(
        {
            "snapshot_id": "snap-source-2",
            "target_document_id": updated_target_info["document_id"],
            "target_revision_id": updated_target_info["revision_id"],
            "target_span_id": new_target_span["span_id"],
            "verified_until": "2026-12-31",
            "central": True,
            "region_codes": [],
            "applies": True,
        }
    )
    changed_approved = _approve_both(
        store,
        changed_candidate_id,
        changed_proposal,
        first_person="Do Van E",
        second_person="Hoang Thi F",
    )
    changed_rule_id = changed_approved["rule_id"]
    assert changed_rule_id
    assert store.is_rule_approved(changed_rule_id) is True

    reverted = store_document(store, fixture["source_document"])
    assert reverted.revision_id == fixture["source_info"]["revision_id"]
    assert store.get_change_candidate(changed_candidate_id)["status"] == "superseded"
    reverted_rule = store.get_applicability_rule(changed_rule_id)
    assert reverted_rule["review_status"] == "needs_review"
    assert store.is_rule_approved(changed_rule_id) is False
    reverted_decisions = store.list_review_decisions(
        candidate_id=changed_candidate_id
    )
    assert {item["status"] for item in reverted_decisions} == {"needs_review"}


def test_review_decide_rolls_back_on_failure_and_serializes_concurrent_votes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = _setup_fixture(tmp_path)
    store = fixture["store"]
    candidate_id = fixture["candidate"]["candidate_id"]
    proposal = _proposal_from_show(store, candidate_id)
    decide_review(
        store,
        candidate_id,
        role="source_maintainer",
        decision="approved",
        approved_by="Nguyen Van A",
        basis="source checked",
        proposal=proposal,
    )
    original = NationalStore._refresh_rule_review_status

    def boom(self, connection, rule_id, timestamp):
        original(self, connection, rule_id, timestamp)
        raise RuntimeError("simulated post-write failure")

    monkeypatch.setattr(NationalStore, "_refresh_rule_review_status", boom)
    with pytest.raises(RuntimeError):
        decide_review(
            store,
            candidate_id,
            role="legal_reviewer",
            decision="approved",
            approved_by="Tran Thi B",
            basis="legal checked",
            proposal=proposal,
        )
    assert store.list_applicability_rules() == []
    decisions = store.list_review_decisions(candidate_id=candidate_id)
    assert len(decisions) == 1
    assert decisions[0]["decision_role"] == "source_maintainer"
    assert store.get_change_candidate(candidate_id)["status"] == "pending_review"
    monkeypatch.setattr(NationalStore, "_refresh_rule_review_status", original)
    completed = decide_review(
        store,
        candidate_id,
        role="legal_reviewer",
        decision="approved",
        approved_by="Tran Thi B",
        basis="legal checked",
        proposal=proposal,
    )
    assert completed["state"] == "approved"
    assert len(store.list_applicability_rules()) == 1

    concurrent_fixture = _setup_fixture(tmp_path, index=2)
    concurrent_store = concurrent_fixture["store"]
    concurrent_id = concurrent_fixture["candidate"]["candidate_id"]
    concurrent_proposal = _proposal_from_show(concurrent_store, concurrent_id)

    def approve(role: str, person: str) -> dict:
        return decide_review(
            concurrent_store,
            concurrent_id,
            role=role,
            decision="approved",
            approved_by=person,
            basis=f"{role} checked",
            proposal=concurrent_proposal,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(approve, "source_maintainer", "Nguyen Van A"),
            pool.submit(approve, "legal_reviewer", "Tran Thi B"),
        ]
        results = [future.result() for future in futures]
    assert {item["state"] for item in results} <= {
        "awaiting_second_review",
        "approved",
    }
    assert concurrent_store.list_applicability_rules()
    final_rule = concurrent_store.list_applicability_rules()[0]
    assert final_rule["review_status"] == "approved"
    assert concurrent_store.is_rule_approved(final_rule["rule_id"]) is True
    valid_decisions = [
        item
        for item in concurrent_store.list_review_decisions(candidate_id=concurrent_id)
        if item["status"] == "valid"
    ]
    assert len(valid_decisions) == 2
    assert {item["decision_role"] for item in valid_decisions} == {
        "source_maintainer",
        "legal_reviewer",
    }


def test_review_cli_exit_codes_and_storage_error(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = _setup_fixture(tmp_path)
    store = fixture["store"]
    data_dir = str(store.data_dir)
    candidate_id = fixture["candidate"]["candidate_id"]

    assert (
        main_module.main(
            ["review", "list", "--state", "invalid", "--data-dir", data_dir]
        )
        == 2
    )
    capsys.readouterr()
    assert (
        main_module.main(
            ["review", "decide", "--candidate-id", candidate_id, "--role", "invalid",
             "--decision", "approved", "--approved-by", "A", "--basis", "B",
             "--data-dir", data_dir]
        )
        == 2
    )
    capsys.readouterr()
    assert (
        main_module.main(
            ["review", "decide", "--candidate-id", candidate_id,
             "--role", "source_maintainer", "--decision", "approved",
             "--approved-by", "A", "--basis", "B", "--data-dir", data_dir]
        )
        == 2
    )
    capsys.readouterr()
    assert (
        main_module.main(
            ["review", "decide", "--candidate-id", "missing",
             "--role", "source_maintainer", "--decision", "rejected",
             "--approved-by", "A", "--basis", "B", "--data-dir", data_dir]
        )
        == 2
    )
    capsys.readouterr()

    changed_source = replace(
        fixture["source_document"],
        content_html=(
            "<p>Điều 1. Sửa đổi khoản 2 Điều 1 của Luật số 01/2024/QH15</p>"
            "<p>1. Sửa đổi khoản 2 Điều 1 như sau:</p>"
            '<p>"2. Nội dung khác."</p>'
            "<p>Điều 2. Hiệu lực thi hành</p>"
            "<p>Luật này có hiệu lực từ ngày 01/01/2025.</p>"
        ),
        content_text=None,
    )
    store_document(store, changed_source)
    assert (
        main_module.main(
            ["review", "show", "--candidate-id", candidate_id, "--data-dir", data_dir]
        )
        == 0
    )
    captured = capsys.readouterr()
    assert json.loads(captured.out)["state"] == "superseded"
    assert (
        main_module.main(
            ["review", "decide", "--candidate-id", candidate_id,
             "--role", "source_maintainer", "--decision", "rejected",
             "--approved-by", "A", "--basis", "B", "--data-dir", data_dir]
        )
        == 2
    )
    capsys.readouterr()

    class BrokenStore:
        def __init__(self, *args, **kwargs):
            raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(main_module, "NationalStore", BrokenStore)
    assert main_module.main(["review", "list", "--data-dir", data_dir]) == 1
    capsys.readouterr()


def test_candidate_persistence_is_idempotent_and_rejects_changed_evidence(
    tmp_path: Path,
) -> None:
    fixture = _setup_fixture(tmp_path)
    store = fixture["store"]
    candidate = fixture["candidate"]
    count_before = len(store.list_change_candidates())
    first = extract_changes(fixture["source_parsed"])
    store.save_change_candidates(first)
    assert len(store.list_change_candidates()) == count_before
    store.retire_change_candidates(candidate["source_revision_id"])
    assert store.get_change_candidate(candidate["candidate_id"])["status"] == "superseded"
    store.save_change_candidates(first)
    assert len(store.list_change_candidates()) == count_before
    assert store.get_change_candidate(candidate["candidate_id"])["status"] == "superseded"

    changed = replace(
        first[0],
        evidence_text=f"{first[0].evidence_text} bổ sung khác",
    )
    assert changed.candidate_id == first[0].candidate_id
    with pytest.raises(ValueError, match="content mismatch"):
        store.save_change_candidates([changed])
