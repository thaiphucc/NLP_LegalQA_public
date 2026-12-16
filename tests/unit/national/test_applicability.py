"""Acceptance tests for change extraction, reviews, and applicability intervals."""

from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime, timezone
from pathlib import Path

from _search_helpers import LocalSearchBackend
from legal_scraper.national.answers import Question, answer
from legal_scraper.national.applicability import (
    approve_rule,
    register_rule,
    resolve_applicability,
)
from legal_scraper.national.changes import extract_changes, persist_changes
from legal_scraper.national.documents import SourceDocument, store_document
from legal_scraper.national.parse import ParsedDocument, parse_document, store_parsed_document
from legal_scraper.national.search import Evidence
from legal_scraper.national.store import NationalStore


def _make_document(
    content_html: str,
    *,
    source_id: str = "doc-1",
    document_number: str = "35/2024/QH15",
    title: str = "Luật thử nghiệm",
    issue_date: date | None = date(2024, 1, 1),
    effect_date: date | None = date(2025, 1, 1),
    expire_date: date | None = None,
    effect_status: str = "Còn hiệu lực",
    regions: tuple[str, ...] = (),
    organs: tuple[str, ...] = ("Quốc hội",),
) -> SourceDocument:
    return SourceDocument(
        source="phapluat.gov.vn",
        source_id=source_id,
        document_number=document_number,
        title=title,
        issue_date=issue_date,
        effect_date=effect_date,
        expire_date=expire_date,
        doc_group="Văn bản pháp quy",
        doc_type="Luật",
        effect_status=effect_status,
        organs=organs,
        fields=("Giao thông",),
        regions=regions,
        content_html=content_html,
        raw_metadata={"docGUId": source_id},
        source_url=f"https://phapluat.gov.vn/api/legal-documents/detail?docGUId={source_id}&tabName=noidung",
        readable_url=f"https://phapluat.gov.vn/legal-documents/{source_id}",
        fetched_at=datetime(2026, 12, 15, tzinfo=timezone.utc),
    )


def _persist(
    store: NationalStore,
    document: SourceDocument,
    *,
    snapshot_id: str = "snap-1",
) -> tuple[str, str, ParsedDocument]:
    stored = store_document(store, document)
    parsed = parse_document(
        document,
        document_id=stored.document_id,
        revision_id=stored.revision_id,
    )
    store_parsed_document(store, parsed)
    store.create_snapshot(snapshot_id, [stored.revision_id])
    return stored.document_id, stored.revision_id, parsed


def _span(parsed: ParsedDocument, kind: str, label: str | None = None, path_part: str | None = None):
    for span in parsed.spans:
        if span.kind != kind:
            continue
        if label is not None and span.label != label:
            continue
        if path_part is not None and path_part not in span.structural_path:
            continue
        return span
    raise AssertionError(f"span not found: {kind} {label} {path_part}")


def _evidence(
    store: NationalStore,
    snapshot_id: str,
    document: SourceDocument,
    document_id: str,
    revision_id: str,
    span,
) -> Evidence:
    span_row = store.get_span(span.span_id)
    assert span_row is not None
    return Evidence(
        snapshot_id=snapshot_id,
        passage_id=span.span_id,
        span_id=span.span_id,
        revision_id=revision_id,
        document_id=document_id,
        source=document.source,
        source_id=document.source_id,
        document_number=document.document_number,
        title=document.title,
        issuers=document.organs,
        fields=document.fields,
        regions=document.regions,
        jurisdiction=None,
        section_id=span.section_id,
        structural_path=span.structural_path,
        kind=span.kind,
        label=span.label,
        text=span.text,
        start_offset=span.start,
        end_offset=span.end,
        parent_span_id=span.parent_span_id,
        table_title=span.table_title,
        table_units=span.table_units,
        review_required=span.review_required,
        legal_content_hash=document.legal_content_hash,
        score=100.0,
        match_reason="coordinate",
    )


def _rule(
    store: NationalStore,
    *,
    document_id: str,
    revision_id: str,
    span_id: str,
    **kwargs,
) -> str:
    return register_rule(
        store,
        document_id=document_id,
        revision_id=revision_id,
        span_id=span_id,
        **kwargs,
    )


def _approve(
    store: NationalStore,
    rule_id: str,
    *,
    document_id: str,
    revision_id: str,
    span_id: str,
    approved_by: str = "maintainer",
    legal_by: str = "independent reviewer",
) -> None:
    approve_rule(
        store,
        rule_id,
        source_approved_by=approved_by,
        source_basis="source location checked",
        legal_approved_by=legal_by,
        legal_basis="independent legal review",
    )


def test_extract_changes_classifies_targets_dates_and_ignores_plain_references() -> None:
    document = _make_document(
        """
        <p>Điều 1. Sửa đổi, bổ sung khoản 2 Điều 3 của Luật Đấu giá tài sản số 01/2016/QH14</p>
        <p>1. Sửa đổi, bổ sung khoản 2 Điều 3 như sau:</p>
        <p>"2. Nội dung thay thế."</p>
        <p>Điều 2. Bãi bỏ điểm a khoản 1 Điều 5</p>
        <p>Điều 3. Đình chỉ thi hành Điều 7</p>
        <p>Điều 4. Bổ sung Điều 9a</p>
        <p>Điều 5. Quy định chuyển tiếp</p>
        <p>Điều 6. Hiệu lực thi hành</p>
        <p>Luật này có hiệu lực từ ngày 01/01/2025.</p>
        <p>Điều 7. Dẫn chiếu</p>
        <p>Thực hiện theo quy định tại Điều 8 Luật khác.</p>
        """,
        source_id="amending-law",
        document_number="37/2024/QH15",
        title="Luật sửa đổi",
    )
    parsed = parse_document(document, document_id="doc-1", revision_id="rev-1")

    changes = extract_changes(parsed)

    types = {change.change_type for change in changes}
    assert {"amends", "repeals", "suspends", "supplements", "transitional"} <= types
    assert all(change.change_type != "related" for change in changes)
    assert not any(
        "Dẫn chiếu" in change.evidence_text or change.target.article == "8"
        for change in changes
    )
    assert all(change.effective_date == date(2025, 1, 1) for change in changes)
    assert all(change.effective_date_basis for change in changes)

    amended = next(change for change in changes if change.change_type == "amends")
    assert amended.target.article == "3"
    assert amended.target.clause == "2"
    assert amended.target.scope == "clause"
    assert amended.source_revision_id == "rev-1"
    assert amended.evidence_text.strip()
    assert amended.target.document_number == "01/2016/QH14"

    repealed = next(change for change in changes if change.change_type == "repeals")
    assert repealed.target.article == "5"
    assert repealed.target.clause == "1"
    assert repealed.target.point == "a"
    assert repealed.target.scope == "point"
    suspended = next(change for change in changes if change.change_type == "suspends")
    assert suspended.target.article == "7"
    supplemented = next(change for change in changes if change.change_type == "supplements")
    assert supplemented.target.article == "9a"
    assert supplemented.creates_target is True


def test_change_candidates_missing_target_date_or_conflict_enter_review_queue(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    document = _make_document(
        """
        <p>Điều 1. Bãi bỏ quy định cũ.</p>
        <p>Điều 2. Sửa đổi Điều 3.</p>
        <p>Điều 3. Bãi bỏ Điều 4.</p>
        <p>Điều 4. Bổ sung Điều 4.</p>
        """,
        source_id="queue-source",
        document_number="90/2024/QH15",
        effect_date=None,
    )
    _, revision_id, parsed = _persist(store, document, snapshot_id="snap-queue")
    candidates = extract_changes(parsed)

    queued = persist_changes(store, candidates)
    items = store.list_review_items()

    assert queued >= 3
    assert len(items) >= 3
    assert all(item["kind"] == "change_candidate" for item in items)
    assert all(item["status"] == "pending_review" for item in items)
    missing_sets = [
        set(__import__("json").loads(item["missing_fields_json"]))
        for item in items
    ]
    assert any("target" in fields for fields in missing_sets)
    assert any("effective_date" in fields for fields in missing_sets)
    assert any("conflict" in fields for fields in missing_sets)
    conflict_items = [
        item for item in items if "conflict" in set(__import__("json").loads(item["missing_fields_json"]))
    ]
    assert any(store.get_change_candidate(item["reference_id"])["conflict"] == 1 for item in conflict_items)


def test_review_decisions_require_both_roles_and_source_change_invalidates(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    document = _make_document(
        "<p>Điều 1. Phạm vi điều chỉnh</p><p>Nội dung ban đầu.</p>",
        source_id="review-doc",
    )
    document_id, revision_id, parsed = _persist(store, document, snapshot_id="snap-1")
    article = _span(parsed, "article", "1")
    rule_id = _rule(
        store,
        document_id=document_id,
        revision_id=revision_id,
        span_id=article.span_id,
        rule_kind="base",
        target_scope="document",
        valid_from=date(2025, 1, 1),
        valid_to=None,
        verified_until=date(2026, 12, 31),
    )

    assert store.is_rule_approved(rule_id) is False
    source_decision = store.record_review_decision(
        rule_id=rule_id,
        document_id=document_id,
        revision_id=revision_id,
        span_id=article.span_id,
        decision_role="source_maintainer",
        decision="approved",
        approved_by="maintainer-a",
        basis="source checked",
        scope={"target": "document"},
    )
    assert store.is_rule_approved(rule_id) is False
    legal_decision = store.record_review_decision(
        rule_id=rule_id,
        document_id=document_id,
        revision_id=revision_id,
        span_id=article.span_id,
        decision_role="legal_reviewer",
        decision="approved",
        approved_by="reviewer-b",
        basis="independent review",
        scope={"target": "document"},
    )
    assert store.is_rule_approved(rule_id) is True
    decisions = store.list_review_decisions(rule_id=rule_id)
    assert {item["decision_role"] for item in decisions} == {
        "source_maintainer",
        "legal_reviewer",
    }
    assert {item["approved_by"] for item in decisions} == {"maintainer-a", "reviewer-b"}
    assert all(item["status"] == "valid" for item in decisions)

    updated = replace(
        document,
        content_html="<p>Điều 1. Phạm vi điều chỉnh</p><p>Nội dung sửa đổi.</p>",
        content_text=None,
    )
    store_document(store, updated)
    refreshed_decisions = store.list_review_decisions(rule_id=rule_id)
    assert store.is_rule_approved(rule_id) is False
    assert {item["status"] for item in refreshed_decisions} == {"needs_review"}
    assert all(
        item["invalidation_reason"] == "source_or_relation_changed"
        for item in refreshed_decisions
    )
    assert source_decision != legal_decision


def test_applicability_before_at_and_after_transition_respects_half_open_interval(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    document = _make_document(
        "<p>Điều 1. Phạm vi điều chỉnh</p><p>Nội dung áp dụng.</p>",
        source_id="transition-doc",
    )
    document_id, revision_id, parsed = _persist(store, document, snapshot_id="snap-1")
    article = _span(parsed, "article", "1")
    evidence = _evidence(store, "snap-1", document, document_id, revision_id, article)
    version_one = _rule(
        store,
        document_id=document_id,
        revision_id=revision_id,
        span_id=article.span_id,
        rule_kind="base",
        target_scope="article",
        target_article="1",
        valid_from=date(2020, 1, 1),
        valid_to=date(2025, 1, 1),
        verified_until=date(2026, 12, 31),
    )
    version_two = _rule(
        store,
        document_id=document_id,
        revision_id=revision_id,
        span_id=article.span_id,
        rule_kind="base",
        target_scope="article",
        target_article="1",
        valid_from=date(2025, 1, 1),
        valid_to=None,
        verified_until=date(2026, 12, 31),
    )
    for rule_id in (version_one, version_two):
        _approve(
            store,
            rule_id,
            document_id=document_id,
            revision_id=revision_id,
            span_id=article.span_id,
        )

    before = resolve_applicability(
        Question(query="Điều 1 có áp dụng không?", mode="applicability", as_of=date(2024, 12, 31)),
        [evidence],
        store=store,
        snapshot_id="snap-1",
    )
    at_transition = resolve_applicability(
        Question(query="Điều 1 có áp dụng không?", mode="applicability", as_of=date(2025, 1, 1)),
        [evidence],
        store=store,
        snapshot_id="snap-1",
    )
    after = resolve_applicability(
        Question(query="Điều 1 có áp dụng không?", mode="applicability", as_of=date(2025, 6, 1)),
        [evidence],
        store=store,
        snapshot_id="snap-1",
    )
    beyond = resolve_applicability(
        Question(query="Điều 1 có áp dụng không?", mode="applicability", as_of=date(2027, 1, 1)),
        [evidence],
        store=store,
        snapshot_id="snap-1",
    )

    assert before.status == "answered" and before.applicable is True
    assert {item["rule_id"] for item in before.basis} == {version_one}
    assert at_transition.status == "answered" and at_transition.applicable is True
    assert {item["rule_id"] for item in at_transition.basis} == {version_two}
    assert after.status == "answered" and after.applicable is True
    assert {item["rule_id"] for item in after.basis} == {version_two}
    assert after.citations and all(citation.status == "valid" for citation in after.citations)
    assert beyond.status == "insufficient_evidence"
    assert beyond.reason == "as_of_beyond_verified_range"
    assert beyond.citations == ()


def test_applicability_partial_repeal_leaves_other_provision_applicable(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    document = _make_document(
        """
        <p>Điều 1. Phạm vi điều chỉnh</p>
        <p>1. Khoản một giữ nguyên.</p>
        <p>2. Khoản hai bị bãi bỏ.</p>
        <p>Điều 2. Quy định khác</p>
        <p>1. Khoản một điều hai.</p>
        """,
        source_id="partial-doc",
        effect_date=date(2020, 1, 1),
    )
    document_id, revision_id, parsed = _persist(store, document, snapshot_id="snap-1")
    article_one = _span(parsed, "article", "1")
    clause_one = _span(parsed, "clause", "1", "article:1")
    clause_two = _span(parsed, "clause", "2", "article:1")
    article_two = _span(parsed, "article", "2")
    evidence_clause_one = _evidence(store, "snap-1", document, document_id, revision_id, clause_one)
    evidence_clause_two = _evidence(store, "snap-1", document, document_id, revision_id, clause_two)
    evidence_article_two = _evidence(store, "snap-1", document, document_id, revision_id, article_two)
    base_rule = _rule(
        store,
        document_id=document_id,
        revision_id=revision_id,
        span_id=article_one.span_id,
        rule_kind="base",
        target_scope="document",
        valid_from=date(2020, 1, 1),
        valid_to=None,
        verified_until=date(2026, 12, 31),
    )
    _approve(
        store,
        base_rule,
        document_id=document_id,
        revision_id=revision_id,
        span_id=article_one.span_id,
    )
    repeal_rule = _rule(
        store,
        document_id=document_id,
        revision_id=revision_id,
        span_id=clause_two.span_id,
        rule_kind="repeal",
        target_scope="clause",
        target_article="1",
        target_clause="2",
        valid_from=date(2024, 1, 1),
        valid_to=None,
        verified_until=date(2026, 12, 31),
        applies=False,
    )
    _approve(
        store,
        repeal_rule,
        document_id=document_id,
        revision_id=revision_id,
        span_id=clause_two.span_id,
    )

    repealed = resolve_applicability(
        Question(query="Khoản 2 Điều 1 có áp dụng không?", mode="applicability", as_of=date(2024, 6, 1)),
        [evidence_clause_two],
        store=store,
        snapshot_id="snap-1",
    )
    untouched = resolve_applicability(
        Question(query="Khoản 1 Điều 1 có áp dụng không?", mode="applicability", as_of=date(2024, 6, 1)),
        [evidence_clause_one],
        store=store,
        snapshot_id="snap-1",
    )
    before_repeal = resolve_applicability(
        Question(query="Khoản 2 Điều 1 có áp dụng không?", mode="applicability", as_of=date(2023, 6, 1)),
        [evidence_clause_two],
        store=store,
        snapshot_id="snap-1",
    )
    other_article = resolve_applicability(
        Question(query="Điều 2 có áp dụng không?", mode="applicability", as_of=date(2024, 6, 1)),
        [evidence_article_two],
        store=store,
        snapshot_id="snap-1",
    )

    assert repealed.status == "answered" and repealed.applicable is False
    assert {item["rule_id"] for item in repealed.basis} == {base_rule, repeal_rule}
    assert {citation.span_id for citation in repealed.citations} == {
        article_one.span_id,
        clause_two.span_id,
    }
    assert untouched.status == "answered" and untouched.applicable is True
    assert {item["rule_id"] for item in untouched.basis} == {base_rule}
    assert before_repeal.status == "answered" and before_repeal.applicable is True
    assert other_article.status == "answered" and other_article.applicable is True


def test_applicability_transitional_rule_applies_with_matching_object(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    document = _make_document(
        "<p>Điều 1. Phạm vi điều chỉnh</p><p>Nội dung.</p>",
        source_id="trans-doc",
        effect_date=date(2020, 1, 1),
    )
    document_id, revision_id, parsed = _persist(store, document, snapshot_id="snap-1")
    article = _span(parsed, "article", "1")
    evidence = _evidence(store, "snap-1", document, document_id, revision_id, article)
    old_base = _rule(
        store,
        document_id=document_id,
        revision_id=revision_id,
        span_id=article.span_id,
        rule_kind="base",
        target_scope="article",
        target_article="1",
        valid_from=date(2020, 1, 1),
        valid_to=date(2025, 1, 1),
        verified_until=date(2026, 12, 31),
    )
    new_base = _rule(
        store,
        document_id=document_id,
        revision_id=revision_id,
        span_id=article.span_id,
        rule_kind="base",
        target_scope="article",
        target_article="1",
        valid_from=date(2025, 1, 1),
        valid_to=None,
        verified_until=date(2026, 12, 31),
    )
    transitional = _rule(
        store,
        document_id=document_id,
        revision_id=revision_id,
        span_id=article.span_id,
        rule_kind="transitional",
        target_scope="article",
        target_article="1",
        valid_from=date(2025, 1, 1),
        valid_to=date(2026, 1, 1),
        verified_until=date(2026, 12, 31),
        object_scope="hợp đồng cũ",
    )
    for rule_id in (old_base, new_base, transitional):
        _approve(
            store,
            rule_id,
            document_id=document_id,
            revision_id=revision_id,
            span_id=article.span_id,
        )

    during = resolve_applicability(
        Question(
            query="Hợp đồng cũ có áp dụng Điều 1 không?",
            mode="applicability",
            as_of=date(2025, 6, 1),
        ),
        [evidence],
        store=store,
        snapshot_id="snap-1",
    )
    after_transitional = resolve_applicability(
        Question(
            query="Hợp đồng cũ có áp dụng Điều 1 không?",
            mode="applicability",
            as_of=date(2026, 6, 1),
        ),
        [evidence],
        store=store,
        snapshot_id="snap-1",
    )

    assert during.status == "answered" and during.applicable is True
    assert transitional in {item["rule_id"] for item in during.basis}
    assert {item["rule_id"] for item in after_transitional.basis} == {new_base}


def test_applicability_region_periods_include_central_and_detect_conflict(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    document = _make_document(
        "<p>Điều 1. Phạm vi điều chỉnh</p><p>Nội dung địa bàn.</p>",
        source_id="region-doc",
        effect_date=date(2020, 1, 1),
        regions=("Đồng Nai",),
    )
    document_id, revision_id, parsed = _persist(store, document, snapshot_id="snap-1")
    article = _span(parsed, "article", "1")
    evidence = _evidence(store, "snap-1", document, document_id, revision_id, article)
    central = _rule(
        store,
        document_id=document_id,
        revision_id=revision_id,
        span_id=article.span_id,
        rule_kind="base",
        target_scope="document",
        valid_from=date(2020, 1, 1),
        valid_to=None,
        verified_until=date(2026, 12, 31),
        central=True,
    )
    old_local = _rule(
        store,
        document_id=document_id,
        revision_id=revision_id,
        span_id=article.span_id,
        rule_kind="base",
        target_scope="document",
        valid_from=date(2020, 1, 1),
        valid_to=date(2025, 1, 1),
        verified_until=date(2026, 12, 31),
        region_codes=("Đồng Nai",),
        central=False,
    )
    new_local = _rule(
        store,
        document_id=document_id,
        revision_id=revision_id,
        span_id=article.span_id,
        rule_kind="base",
        target_scope="document",
        valid_from=date(2025, 1, 1),
        valid_to=None,
        verified_until=date(2026, 12, 31),
        region_codes=("Đồng Nai",),
        central=False,
    )
    for rule_id in (central, old_local, new_local):
        _approve(
            store,
            rule_id,
            document_id=document_id,
            revision_id=revision_id,
            span_id=article.span_id,
        )

    old_time = resolve_applicability(
        Question(
            query="Quy định này có áp dụng không?",
            mode="applicability",
            as_of=date(2024, 6, 1),
            jurisdiction="Đồng Nai",
        ),
        [evidence],
        store=store,
        snapshot_id="snap-1",
    )
    merged_time = resolve_applicability(
        Question(
            query="Quy định này có áp dụng không?",
            mode="applicability",
            as_of=date(2025, 6, 1),
            jurisdiction="Đồng Nai",
        ),
        [evidence],
        store=store,
        snapshot_id="snap-1",
    )
    other_region = resolve_applicability(
        Question(
            query="Quy định này có áp dụng không?",
            mode="applicability",
            as_of=date(2025, 6, 1),
            jurisdiction="Vĩnh Long",
        ),
        [evidence],
        store=store,
        snapshot_id="snap-1",
    )
    missing_jurisdiction = resolve_applicability(
        Question(
            query="Quy định này có áp dụng không?",
            mode="applicability",
            as_of=date(2025, 6, 1),
        ),
        [evidence],
        store=store,
        snapshot_id="snap-1",
    )

    assert old_time.status == "answered" and old_time.applicable is True
    assert {item["rule_id"] for item in old_time.basis} == {central, old_local}
    assert merged_time.status == "answered" and merged_time.applicable is True
    assert {item["rule_id"] for item in merged_time.basis} == {central, new_local}
    assert other_region.status == "answered" and other_region.applicable is True
    assert {item["rule_id"] for item in other_region.basis} == {central}
    assert missing_jurisdiction.status == "needs_clarification"
    assert "jurisdiction" in missing_jurisdiction.missing_fields

    conflict_rule = _rule(
        store,
        document_id=document_id,
        revision_id=revision_id,
        span_id=article.span_id,
        rule_kind="repeal",
        target_scope="document",
        valid_from=date(2025, 1, 1),
        valid_to=None,
        verified_until=date(2026, 12, 31),
        region_codes=("Đồng Nai",),
        central=False,
        applies=False,
    )
    _approve(
        store,
        conflict_rule,
        document_id=document_id,
        revision_id=revision_id,
        span_id=article.span_id,
    )
    conflict = resolve_applicability(
        Question(
            query="Quy định này có áp dụng không?",
            mode="applicability",
            as_of=date(2025, 6, 1),
            jurisdiction="Đồng Nai",
        ),
        [evidence],
        store=store,
        snapshot_id="snap-1",
    )
    assert conflict.status == "insufficient_evidence"
    assert conflict.reason == "conflicting_reviewed_rules"
    assert conflict.citations == ()


def test_applicability_empty_effective_date_and_status_label_conflict(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path / "empty-date")
    document = _make_document(
        "<p>Điều 1. Phạm vi điều chỉnh</p><p>Nội dung.</p>",
        source_id="empty-date-doc",
        issue_date=date(2024, 1, 1),
        effect_date=None,
        effect_status="Còn hiệu lực",
    )
    document_id, revision_id, parsed = _persist(store, document, snapshot_id="snap-empty")
    article = _span(parsed, "article", "1")
    evidence = _evidence(store, "snap-empty", document, document_id, revision_id, article)
    undated_rule = _rule(
        store,
        document_id=document_id,
        revision_id=revision_id,
        span_id=article.span_id,
        rule_kind="base",
        target_scope="document",
        valid_from=None,
        valid_to=None,
        verified_until=date(2026, 12, 31),
    )
    _approve(
        store,
        undated_rule,
        document_id=document_id,
        revision_id=revision_id,
        span_id=article.span_id,
    )
    undated = resolve_applicability(
        Question(
            query="Quy định này có áp dụng không?",
            mode="applicability",
            as_of=date(2025, 6, 1),
        ),
        [evidence],
        store=store,
        snapshot_id="snap-empty",
    )

    assert undated.status == "insufficient_evidence"
    assert undated.reason == "missing_effective_date"
    assert undated.citations == ()

    labelled_store = NationalStore(tmp_path / "label-conflict")
    labelled_document = _make_document(
        "<p>Điều 1. Phạm vi điều chỉnh</p><p>Nội dung.</p>",
        source_id="label-doc",
        issue_date=date(2024, 1, 1),
        effect_date=date(2026, 1, 1),
        effect_status="Còn hiệu lực",
    )
    labelled_id, labelled_rev, labelled_parsed = _persist(
        labelled_store,
        labelled_document,
        snapshot_id="snap-label",
    )
    labelled_article = _span(labelled_parsed, "article", "1")
    labelled_evidence = _evidence(
        labelled_store,
        "snap-label",
        labelled_document,
        labelled_id,
        labelled_rev,
        labelled_article,
    )
    dated_rule = _rule(
        labelled_store,
        document_id=labelled_id,
        revision_id=labelled_rev,
        span_id=labelled_article.span_id,
        rule_kind="base",
        target_scope="document",
        valid_from=labelled_document.effect_date,
        valid_to=None,
        verified_until=date(2027, 12, 31),
    )
    _approve(
        labelled_store,
        dated_rule,
        document_id=labelled_id,
        revision_id=labelled_rev,
        span_id=labelled_article.span_id,
    )
    before_effect = resolve_applicability(
        Question(
            query="Quy định này có áp dụng không?",
            mode="applicability",
            as_of=date(2024, 6, 1),
        ),
        [labelled_evidence],
        store=labelled_store,
        snapshot_id="snap-label",
    )

    assert before_effect.status == "answered"
    assert before_effect.applicable is False
    assert before_effect.reason == "before_effective_date"
    assert "Còn hiệu lực" not in (before_effect.answer or "")


def test_applicability_unreviewed_rule_or_changed_source_blocks_conclusion(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    document = _make_document(
        "<p>Điều 1. Phạm vi điều chỉnh</p><p>Nội dung ban đầu.</p>",
        source_id="broken-doc",
        effect_date=date(2020, 1, 1),
    )
    document_id, revision_id, parsed = _persist(store, document, snapshot_id="snap-1")
    article = _span(parsed, "article", "1")
    evidence = _evidence(store, "snap-1", document, document_id, revision_id, article)
    base_rule = _rule(
        store,
        document_id=document_id,
        revision_id=revision_id,
        span_id=article.span_id,
        rule_kind="base",
        target_scope="document",
        valid_from=date(2020, 1, 1),
        valid_to=None,
        verified_until=date(2026, 12, 31),
    )
    _approve(
        store,
        base_rule,
        document_id=document_id,
        revision_id=revision_id,
        span_id=article.span_id,
    )
    repeal_rule = _rule(
        store,
        document_id=document_id,
        revision_id=revision_id,
        span_id=article.span_id,
        rule_kind="repeal",
        target_scope="document",
        valid_from=date(2024, 1, 1),
        valid_to=None,
        verified_until=date(2026, 12, 31),
        applies=False,
    )

    pending = resolve_applicability(
        Question(
            query="Quy định này có áp dụng không?",
            mode="applicability",
            as_of=date(2024, 6, 1),
        ),
        [evidence],
        store=store,
        snapshot_id="snap-1",
    )
    assert pending.status == "insufficient_evidence"
    assert pending.reason == "unreviewed_related_rule"
    assert pending.citations == ()

    _approve(
        store,
        repeal_rule,
        document_id=document_id,
        revision_id=revision_id,
        span_id=article.span_id,
    )
    approved = resolve_applicability(
        Question(
            query="Quy định này có áp dụng không?",
            mode="applicability",
            as_of=date(2024, 6, 1),
        ),
        [evidence],
        store=store,
        snapshot_id="snap-1",
    )
    assert approved.status == "answered" and approved.applicable is False

    updated = replace(
        document,
        content_html="<p>Điều 1. Phạm vi điều chỉnh</p><p>Nội dung đã thay đổi.</p>",
        content_text=None,
    )
    store_document(store, updated)
    assert store.is_rule_approved(repeal_rule) is False
    broken = resolve_applicability(
        Question(
            query="Quy định này có áp dụng không?",
            mode="applicability",
            as_of=date(2024, 6, 1),
        ),
        [evidence],
        store=store,
        snapshot_id="snap-1",
    )
    assert broken.status == "insufficient_evidence"
    assert broken.reason in {"unreviewed_related_rule", "applicability_rules_not_reviewed"}
    assert broken.citations == ()


def test_applicability_repeal_without_original_rule_is_broken_chain(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    document = _make_document(
        "<p>Điều 1. Phạm vi điều chỉnh</p><p>Nội dung.</p>",
        source_id="broken-chain-doc",
        effect_date=date(2020, 1, 1),
    )
    document_id, revision_id, parsed = _persist(store, document, snapshot_id="snap-1")
    article = _span(parsed, "article", "1")
    evidence = _evidence(store, "snap-1", document, document_id, revision_id, article)
    repeal_rule = _rule(
        store,
        document_id=document_id,
        revision_id=revision_id,
        span_id=article.span_id,
        rule_kind="repeal",
        target_scope="document",
        valid_from=date(2024, 1, 1),
        valid_to=None,
        verified_until=date(2026, 12, 31),
        applies=False,
    )
    _approve(
        store,
        repeal_rule,
        document_id=document_id,
        revision_id=revision_id,
        span_id=article.span_id,
    )

    decision = resolve_applicability(
        Question(
            query="Quy định này có áp dụng không?",
            mode="applicability",
            as_of=date(2024, 6, 1),
        ),
        [evidence],
        store=store,
        snapshot_id="snap-1",
    )

    assert decision.status == "insufficient_evidence"
    assert decision.reason == "broken_evidence_chain"
    assert decision.citations == ()


def test_answers_returns_answered_with_reviewed_applicability_chain(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path)
    document = _make_document(
        """
        <p>Điều 3. Giải thích từ ngữ</p>
        <p>2. Người lao động trong lĩnh vực thể dục thể thao gồm huấn luyện viên và vận động viên.</p>
        """,
        source_id="tt03-applicability",
        document_number="03/2017/TT-BVHTTDL",
        title="Thông tư 03/2017/TT-BVHTTDL",
        effect_date=date(2018, 1, 1),
    )
    document_id, revision_id, parsed = _persist(store, document, snapshot_id="snap-1")
    article = _span(parsed, "article", "3")
    rule_id = _rule(
        store,
        document_id=document_id,
        revision_id=revision_id,
        span_id=article.span_id,
        rule_kind="base",
        target_scope="document",
        valid_from=date(2018, 1, 1),
        valid_to=None,
        verified_until=date(2026, 12, 31),
    )
    _approve(
        store,
        rule_id,
        document_id=document_id,
        revision_id=revision_id,
        span_id=article.span_id,
    )
    backend = LocalSearchBackend(store)

    result = answer(
        Question(
            query="Thông tư 03/2017/TT-BVHTTDL có áp dụng cho tôi không?",
            mode="applicability",
            as_of=date(2025, 6, 1),
        ),
        store=store,
        backend=backend,
        snapshot_id="snap-1",
    )

    assert result.status == "answered"
    assert result.answer is not None
    assert "áp dụng" in result.answer.casefold()
    assert result.citations
    assert all(citation.status == "valid" for citation in result.citations)
    assert result.missing_fields == ()


def test_extract_changes_keeps_independent_evidence_and_merges_parent_child_duplicate() -> None:
    document = _make_document(
        """
        <p>Điều 1. Sửa đổi Điều 3</p>
        <p>1. Sửa đổi Điều 3 như sau:</p>
        <p>"Nội dung sửa đổi."</p>
        <p>Điều 2. Quy định khác</p>
        <p>1. Sửa đổi Điều 4 như sau:</p>
        <p>2. Sửa đổi Điều 4 như sau:</p>
        <p>Điều 3. Hiệu lực thi hành</p>
        <p>Luật này có hiệu lực từ ngày 01/01/2025.</p>
        """,
        source_id="independent-evidence",
        document_number="90/2024/QH15",
    )
    parsed = parse_document(document, document_id="doc-1", revision_id="rev-1")

    changes = extract_changes(parsed)

    target_three = [
        change
        for change in changes
        if change.change_type == "amends" and change.target.article == "3"
    ]
    assert len(target_three) == 1
    assert target_three[0].effective_date == date(2025, 1, 1)
    target_four = [
        change
        for change in changes
        if change.change_type == "amends" and change.target.article == "4"
    ]
    assert len(target_four) == 2
    assert len({change.source_span_id for change in target_four}) == 2
    assert all(change.conflict is False for change in target_four)


def test_extract_changes_flags_effective_date_exceptions_and_multiple_dates(
    tmp_path: Path,
) -> None:
    exception_document = _make_document(
        """
        <p>Điều 1. Sửa đổi Điều 3</p>
        <p>Điều 2. Hiệu lực thi hành</p>
        <p>Luật này có hiệu lực từ ngày 01/01/2025, trừ trường hợp quy định tại khoản 2.</p>
        """,
        source_id="date-exception",
        document_number="91/2024/QH15",
    )
    store = NationalStore(tmp_path)
    _, _, exception_parsed = _persist(
        store,
        exception_document,
        snapshot_id="snap-date-exception",
    )
    exception_changes = extract_changes(exception_parsed)
    assert exception_changes
    assert exception_changes[0].effective_date is None
    assert "effective_date_exception" in (exception_changes[0].review_reason or "")
    persist_changes(store, exception_changes)
    items = store.list_review_items()
    assert items
    assert any(
        "effective_date" in __import__("json").loads(item["missing_fields_json"])
        for item in items
    )

    multiple_document = _make_document(
        """
        <p>Điều 1. Sửa đổi Điều 3</p>
        <p>Điều 2. Hiệu lực thi hành</p>
        <p>Luật này có hiệu lực từ ngày 01/01/2025; riêng đối với hoạt động X có hiệu lực từ ngày 01/07/2025.</p>
        """,
        source_id="date-multiple",
        document_number="92/2024/QH15",
    )
    multiple_parsed = parse_document(
        multiple_document,
        document_id="doc-multiple",
        revision_id="rev-multiple",
    )
    multiple_changes = extract_changes(multiple_parsed)
    assert multiple_changes
    assert multiple_changes[0].effective_date is None
    assert "multiple_effective_dates" in (multiple_changes[0].review_reason or "")

def test_applicability_requires_exact_target_revision_and_span(tmp_path: Path) -> None:
    store = NationalStore(tmp_path)
    document = _make_document(
        "<p>Điều 1. Phạm vi điều chỉnh</p>"
        "<p>1. Khoản một.</p>"
        "<p>Nội dung ban đầu.</p>",
        source_id="target-id-doc",
        effect_date=date(2020, 1, 1),
    )
    document_id, revision_id, parsed = _persist(store, document, snapshot_id="snap-1")
    article = _span(parsed, "article", "1")
    clause = _span(parsed, "clause", "1")
    evidence = _evidence(store, "snap-1", document, document_id, revision_id, article)
    child_evidence = _evidence(
        store,
        "snap-1",
        document,
        document_id,
        revision_id,
        clause,
    )
    rule_id = _rule(
        store,
        document_id=document_id,
        revision_id=revision_id,
        span_id=article.span_id,
        rule_kind="base",
        target_scope="article",
        target_article="1",
        target_document_id=document_id,
        target_revision_id=revision_id,
        target_span_id=article.span_id,
        valid_from=date(2020, 1, 1),
        valid_to=None,
        verified_until=date(2026, 12, 31),
    )
    _approve(
        store,
        rule_id,
        document_id=document_id,
        revision_id=revision_id,
        span_id=article.span_id,
    )

    matched = resolve_applicability(
        Question(
            query="Điều 1 có áp dụng không?",
            mode="applicability",
            as_of=date(2024, 6, 1),
        ),
        [evidence],
        store=store,
        snapshot_id="snap-1",
    )
    assert matched.status == "answered"
    assert matched.applicable is True

    descendant = resolve_applicability(
        Question(
            query="Khoản 1 Điều 1 có áp dụng không?",
            mode="applicability",
            as_of=date(2024, 6, 1),
        ),
        [child_evidence],
        store=store,
        snapshot_id="snap-1",
    )
    assert descendant.status == "answered"
    assert descendant.applicable is True

    wrong_occurrence = replace(
        child_evidence,
        structural_path="main/article:1#2/clause:1",
    )
    wrong_occurrence_decision = resolve_applicability(
        Question(
            query="Khoản 1 Điều 1 có áp dụng không?",
            mode="applicability",
            as_of=date(2024, 6, 1),
        ),
        [wrong_occurrence],
        store=store,
        snapshot_id="snap-1",
    )
    assert wrong_occurrence_decision.status == "insufficient_evidence"
    assert wrong_occurrence_decision.reason == "applicability_rules_not_reviewed"

    wrong_revision = replace(evidence, revision_id="rev_other")
    wrong_revision_decision = resolve_applicability(
        Question(
            query="Điều 1 có áp dụng không?",
            mode="applicability",
            as_of=date(2024, 6, 1),
        ),
        [wrong_revision],
        store=store,
        snapshot_id="snap-1",
    )
    assert wrong_revision_decision.status == "insufficient_evidence"
    assert wrong_revision_decision.reason == "applicability_rules_not_reviewed"
