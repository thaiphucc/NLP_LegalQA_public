"""Answer construction for lookup and applicability modes."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field, replace
from datetime import date
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from legal_scraper.national.evidence import Citation, citation_for
from legal_scraper.national.graph import SnapshotNotReadyError, load_national_config
from legal_scraper.national.identity import normalize_document_number
from legal_scraper.national.search import (
    Evidence,
    Neo4jSearchBackend,
    SearchBackend,
    extract_document_numbers,
    parse_coordinate,
    search,
)
from legal_scraper.national.source import NationalError
from legal_scraper.national.store import NationalStore


logger = logging.getLogger(__name__)


_APPLICABILITY_MARKERS = (
    "còn áp dụng",
    "ap dung cho toi",
    "áp dụng cho tôi",
    "có áp dụng",
    "còn hiệu lực",
    "hết hiệu lực",
    "het hieu luc",
    "ngày hiệu lực",
    "hiệu lực từ",
    "hiệu lực khi nào",
    "bị bãi bỏ",
    "bị sửa đổi",
    "có bị thay thế",
    "áp dụng không",
    "có còn",
)
_CONTENT_MARKERS = (
    "định nghĩa",
    "dinh nghia",
    "quy định gì",
    "quy dinh gi",
    "phạm vi điều chỉnh",
    "pham vi dieu chinh",
    "sửa khoản",
    "sua khoan",
    "sửa đổi",
    "sua doi",
    "quy định thế nào",
    "quy dinh the nao",
    "là gì",
    "la gi",
    "bao gồm",
    "bao gom",
    "nội dung",
    "noi dung",
    "quy định về",
    "quy dinh ve",
    "thế nào",
    "the nao",
    "gồm những",
    "gom nhung",
    "những gì",
    "nhung gi",
)


class AnswerError(ValueError):
    """Invalid question input."""


class SynthesisError(NationalError):
    """The configured local synthesis model failed."""


@dataclass(frozen=True)
class SynthesisPoint:
    evidence_ids: tuple[str, ...]
    label: str | None = None


@dataclass(frozen=True)
class SynthesisProposal:
    points: tuple[SynthesisPoint, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "points": [
                {"evidence_ids": list(point.evidence_ids), "label": point.label}
                for point in self.points
            ]
        }


class SynthesisModel(Protocol):
    def propose(
        self,
        query: str,
        evidence: Sequence[dict[str, Any]],
    ) -> Any: ...


@dataclass(frozen=True)
class Question:
    query: str
    mode: str = "lookup"
    as_of: date | None = None
    jurisdiction: str | None = None
    document_id: str | None = None
    snapshot_id: str | None = None
    retrieval_mode: str | None = None


@dataclass(frozen=True)
class Answer:
    snapshot_id: str | None
    mode: str
    status: str
    reason: str | None = None
    answer: str | None = None
    citations: tuple[Citation, ...] = ()
    missing_fields: tuple[str, ...] = ()
    coverage: dict[str, Any] = field(default_factory=dict)
    candidates: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["citations"] = [citation.to_dict() for citation in self.citations]
        payload["missing_fields"] = list(self.missing_fields)
        payload["candidates"] = list(self.candidates)
        return payload


def classify_intent(query: str) -> str:
    lowered = (query or "").casefold()
    if any(marker in lowered for marker in _APPLICABILITY_MARKERS):
        return "applicability"
    if any(marker in lowered for marker in _CONTENT_MARKERS):
        return "content"
    if any(
        token in lowered
        for token in ("?", "gì", "nào", "thế nào", "bao nhiêu", "khi nào", "ở đâu", "ai")
    ) and (extract_document_numbers(query) or parse_coordinate(query)):
        return "content"
    if lowered.startswith(("luật ", "nghị định ", "thông tư ", "quyết định ", "nghị quyết ")):
        if extract_document_numbers(query):
            return "unclear"
        return "content"
    return "unclear"


def latest_ready_snapshot(store: NationalStore) -> str | None:
    getter = getattr(store, "get_active_snapshot_id", None)
    if callable(getter):
        active = getter()
        if not active:
            return None
        snapshot = store.get_snapshot(str(active))
        if snapshot is None or snapshot.get("status") != "ready":
            return None
        return str(active)
    snapshots = store.list_snapshots(status="ready")
    if not snapshots:
        return None
    return str(snapshots[-1]["snapshot_id"])


def _coverage_limits(store: NationalStore, snapshot_id: str) -> dict[str, Any]:
    snapshot = store.get_snapshot(snapshot_id) or {}
    coverage_path = snapshot.get("coverage_path")
    base: dict[str, Any] = {
        "snapshot_id": snapshot_id,
        "national_completeness": "unknown",
        "coverage_available": False,
    }
    if not coverage_path:
        return base
    path = Path(str(coverage_path))
    if not path.is_absolute():
        path = store.data_dir / path
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return base
    if not isinstance(payload, dict):
        return base
    return {
        "snapshot_id": snapshot_id,
        "national_completeness": payload.get("national_completeness", "unknown"),
        "inventory": payload.get("inventory"),
        "buckets": payload.get("buckets"),
        "errors": payload.get("errors", []),
        "coverage_available": True,
    }


def _coordinate_description(evidence: Evidence) -> str:
    segments: dict[str, str] = {}
    for part in evidence.structural_path.split("/"):
        base = part.split("#", 1)[0]
        if ":" in base:
            kind, label = base.split(":", 1)
            segments.setdefault(kind, label)
    parts: list[str] = []
    if "point" in segments:
        parts.append(f"điểm {segments['point']}")
    if "clause" in segments:
        parts.append(f"khoản {segments['clause']}")
    if "article" in segments:
        parts.append(f"Điều {segments['article']}")
    if evidence.kind == "table":
        if evidence.table_title:
            parts.insert(0, evidence.table_title)
        elif "table" in segments:
            parts.append(f"bảng {segments['table']}")
    return " ".join(parts)


def _build_answer_text(evidence: Evidence, quote: str) -> str:
    doc_label = evidence.document_number or evidence.title or evidence.source_id
    coordinate = _coordinate_description(evidence)
    prefix = f"Theo {doc_label}"
    if coordinate:
        prefix += f", {coordinate}"
    if evidence.kind == "table" and evidence.table_units:
        prefix += f" (đơn vị: {', '.join(evidence.table_units)})"
    return f"{prefix}: “{quote}”"


def _candidate_from_evidence(evidence: Evidence) -> dict[str, Any]:
    return {
        "document_id": evidence.document_id,
        "document_number": evidence.document_number,
        "title": evidence.title,
        "jurisdiction": evidence.jurisdiction,
        "regions": list(evidence.regions),
        "issuers": list(evidence.issuers),
        "source_id": evidence.source_id,
    }


def _candidate_matches_jurisdiction(candidate: dict[str, Any], wanted: str) -> bool:
    if not wanted:
        return False
    explicit = candidate.get("jurisdiction")
    if explicit and (wanted in str(explicit).casefold() or str(explicit).casefold() in wanted):
        return True
    for region in candidate.get("regions") or []:
        region_text = str(region).casefold()
        if wanted in region_text or region_text in wanted:
            return True
    return False


def _usable_evidence(evidence: list[Evidence]) -> list[Evidence]:
    return [
        item
        for item in evidence
        if not item.review_required and bool(item.text.strip())
    ]


def _parse_synthesis_proposal(proposal: Any) -> list[SynthesisPoint] | None:
    if isinstance(proposal, SynthesisProposal):
        raw_points: Any = proposal.points
    elif isinstance(proposal, Mapping):
        raw_points = proposal.get("points")
    elif isinstance(proposal, (list, tuple)):
        raw_points = proposal
    else:
        return None
    if not isinstance(raw_points, (list, tuple)):
        return None
    points: list[SynthesisPoint] = []
    for item in raw_points:
        if isinstance(item, SynthesisPoint):
            ids: Any = item.evidence_ids
            label = item.label
        elif isinstance(item, Mapping):
            ids = (
                item.get("evidence_ids")
                if item.get("evidence_ids") is not None
                else item.get("ids")
                if item.get("ids") is not None
                else item.get("passage_ids")
                if item.get("passage_ids") is not None
                else item.get("span_ids")
                if item.get("span_ids") is not None
                else []
            )
            label = item.get("label")
        else:
            return None
        if isinstance(ids, str):
            ids = [ids]
        if not isinstance(ids, (list, tuple, set)):
            return None
        cleaned = tuple(str(ident).strip() for ident in ids if str(ident).strip())
        points.append(
            SynthesisPoint(
                evidence_ids=cleaned,
                label=str(label) if label is not None else None,
            )
        )
    return points


def _synthesize_lookup_answer(
    question: Question,
    evidence: list[Evidence],
    *,
    store: NationalStore,
    snapshot_id: str,
    coverage: dict[str, Any],
    synthesis_model: SynthesisModel,
) -> Answer:
    context = [
        {
            "passage_id": item.passage_id,
            "span_id": item.span_id,
            "document_id": item.document_id,
            "title": item.title,
            "text": item.text,
        }
        for item in evidence
    ]
    try:
        proposal = synthesis_model.propose(question.query, context)
    except Exception as exc:
        logger.warning(
            "national_synthesis_model_failed",
            extra={"error_type": type(exc).__name__},
        )
        raise SynthesisError("local synthesis model failed") from exc
    points = _parse_synthesis_proposal(proposal)
    if points is None:
        return _reply(
            snapshot_id=snapshot_id,
            mode="lookup",
            status="insufficient_evidence",
            reason="synthesis_proposal_invalid",
            coverage=coverage,
        )
    lookup: dict[str, Evidence] = {}
    for item in evidence:
        lookup.setdefault(item.passage_id, item)
        lookup.setdefault(item.span_id, item)
    groups: list[list[Evidence]] = []
    rejected = 0
    for point in points:
        group: list[Evidence] = []
        seen_in_group: set[str] = set()
        for ident in point.evidence_ids:
            item = lookup.get(ident)
            if item is None:
                rejected += 1
                continue
            if item.passage_id in seen_in_group:
                continue
            seen_in_group.add(item.passage_id)
            group.append(item)
        if group:
            groups.append(group)
    if rejected:
        logger.warning(
            "national_synthesis_rejected_evidence_ids",
            extra={"rejected_count": rejected},
        )
    if not groups:
        return _reply(
            snapshot_id=snapshot_id,
            mode="lookup",
            status="insufficient_evidence",
            reason="synthesis_no_valid_evidence_ids",
            coverage=coverage,
        )
    citations: list[Citation] = []
    cited_passages: set[str] = set()
    answer_groups: list[str] = []
    used_passages: set[str] = set()
    for group in groups:
        group_lines: list[str] = []
        for item in group:
            if item.passage_id in used_passages:
                continue
            citation = citation_for(item.span_id, snapshot_id, store=store)
            if citation.status != "valid":
                continue
            used_passages.add(item.passage_id)
            group_lines.append(_build_answer_text(item, citation.quote or ""))
            if item.passage_id not in cited_passages:
                cited_passages.add(item.passage_id)
                citations.append(citation)
        if group_lines:
            answer_groups.append("\n".join(group_lines))
    if not citations:
        return _reply(
            snapshot_id=snapshot_id,
            mode="lookup",
            status="insufficient_evidence",
            reason="citation_verification_failed",
            coverage=coverage,
        )
    return _reply(
        snapshot_id=snapshot_id,
        mode="lookup",
        status="quoted",
        reason=None,
        coverage=coverage,
        answer="\n\n".join(answer_groups),
        citations=tuple(citations),
    )


def _reply(
    *,
    snapshot_id: str,
    mode: str,
    status: str,
    reason: str | None,
    coverage: dict[str, Any],
    answer: str | None = None,
    citations: tuple[Citation, ...] = (),
    missing_fields: tuple[str, ...] = (),
    candidates: tuple[dict[str, Any], ...] = (),
) -> Answer:
    return Answer(
        snapshot_id=snapshot_id,
        mode=mode,
        status=status,
        reason=reason,
        answer=answer,
        citations=citations,
        missing_fields=missing_fields,
        coverage=coverage,
        candidates=candidates,
    )


def _duplicate_documents(
    *,
    store: NationalStore,
    backend: SearchBackend,
    snapshot_id: str,
    query: str,
    evidence: list[Evidence],
    document_id: str | None,
    jurisdiction: str | None,
    coverage: dict[str, Any],
    mode: str = "lookup",
    retrieval_mode: str = "fulltext",
    embedding_provider: Any = None,
    embedding_spec: Any = None,
) -> tuple[list[Evidence] | None, Answer | None]:
    if document_id:
        return evidence, None
    numbers = extract_document_numbers(query)
    normalized_numbers = sorted(
        {
            normalized
            for number in numbers
            if (normalized := normalize_document_number(number))
        }
    )
    if not normalized_numbers:
        return evidence, None
    documents = backend.find_documents_by_number(snapshot_id, normalized_numbers)
    if len(documents) <= 1:
        return evidence, None
    evidence_by_doc = {item.document_id: item for item in evidence}
    candidates: list[dict[str, Any]] = []
    for summary in documents:
        item = evidence_by_doc.get(summary.document_id)
        if item is None:
            fetched = backend.passages_for_documents(
                snapshot_id,
                [summary.document_id],
                limit=1,
            )
            if fetched:
                record = fetched[0]
                candidates.append(
                    {
                        "document_id": summary.document_id,
                        "document_number": summary.canonical_number,
                        "title": summary.title,
                        "jurisdiction": record.jurisdiction or summary.jurisdiction,
                        "regions": list(record.regions),
                        "issuers": list(record.issuers),
                        "source_id": record.source_id,
                    }
                )
            else:
                candidates.append(
                    {
                        "document_id": summary.document_id,
                        "document_number": summary.canonical_number,
                        "title": summary.title,
                        "jurisdiction": summary.jurisdiction,
                        "regions": [],
                        "issuers": [],
                        "source_id": None,
                    }
                )
        else:
            candidates.append(_candidate_from_evidence(item))
    candidates.sort(key=lambda item: item["document_id"])
    if jurisdiction:
        wanted = jurisdiction.strip().casefold()
        matching = [
            candidate
            for candidate in candidates
            if _candidate_matches_jurisdiction(candidate, wanted)
        ]
        if len(matching) == 1:
            chosen_id = str(matching[0]["document_id"])
            filtered = [item for item in evidence if item.document_id == chosen_id]
            if not filtered:
                filtered = search(
                    query,
                    snapshot_id=snapshot_id,
                    jurisdiction=jurisdiction,
                    as_of=None,
                    backend=backend,
                    store=store,
                    document_id=chosen_id,
                    search_mode=retrieval_mode,
                    embedding_provider=embedding_provider,
                    embedding_spec=embedding_spec,
                )
            return filtered, None
    return None, _reply(
        snapshot_id=snapshot_id,
        mode=mode,
        status="needs_clarification",
        reason="duplicate_document_number",
        coverage=coverage,
        answer=(
            "Có nhiều văn bản cùng số hiệu. Vui lòng chọn địa bàn hoặc cơ quan "
            "ban hành để xác định đúng văn bản."
        ),
        missing_fields=("jurisdiction",),
        candidates=tuple(candidates),
    )


def _answer_lookup(
    question: Question,
    *,
    store: NationalStore,
    backend: SearchBackend,
    snapshot_id: str,
    coverage: dict[str, Any],
    embedding_provider: Any = None,
    embedding_spec: Any = None,
    synthesis_model: SynthesisModel | None = None,
) -> Answer:
    query = question.query.strip()
    evidence = search(
        query,
        snapshot_id=snapshot_id,
        jurisdiction=question.jurisdiction,
        as_of=question.as_of,
        backend=backend,
        store=store,
        document_id=question.document_id,
        search_mode=question.retrieval_mode,
        embedding_provider=embedding_provider,
        embedding_spec=embedding_spec,
    )
    filtered, clarification = _duplicate_documents(
        store=store,
        backend=backend,
        snapshot_id=snapshot_id,
        query=query,
        evidence=evidence,
        document_id=question.document_id,
        jurisdiction=question.jurisdiction,
        coverage=coverage,
        mode="lookup",
        retrieval_mode=question.retrieval_mode,
        embedding_provider=embedding_provider,
        embedding_spec=embedding_spec,
    )
    if clarification is not None:
        return clarification
    assert filtered is not None
    usable = _usable_evidence(filtered)
    if not usable:
        if filtered:
            return _reply(
                snapshot_id=snapshot_id,
                mode="lookup",
                status="insufficient_evidence",
                reason="evidence_requires_review",
                coverage=coverage,
            )
        return _reply(
            snapshot_id=snapshot_id,
            mode="lookup",
            status="out_of_coverage",
            reason="no_evidence_in_snapshot",
            coverage=coverage,
        )
    if synthesis_model is not None:
        return _synthesize_lookup_answer(
            question,
            usable,
            store=store,
            snapshot_id=snapshot_id,
            coverage=coverage,
            synthesis_model=synthesis_model,
        )

    citations: list[Citation] = []
    primary_evidence: Evidence | None = None
    primary_citation: Citation | None = None
    for item in usable:
        citation = citation_for(item.span_id, snapshot_id, store=store)
        if citation.status != "valid":
            continue
        citations.append(citation)
        if primary_citation is None:
            primary_citation = citation
            primary_evidence = item
        if len(citations) >= 3:
            break
    if primary_citation is None or primary_evidence is None:
        return _reply(
            snapshot_id=snapshot_id,
            mode="lookup",
            status="insufficient_evidence",
            reason="citation_verification_failed",
            coverage=coverage,
        )
    answer_text = _build_answer_text(primary_evidence, primary_citation.quote or "")
    return _reply(
        snapshot_id=snapshot_id,
        mode="lookup",
        status="quoted",
        reason=None,
        coverage=coverage,
        answer=answer_text,
        citations=tuple(citations),
    )


def _answer_applicability(
    question: Question,
    *,
    store: NationalStore,
    backend: SearchBackend,
    snapshot_id: str,
    coverage: dict[str, Any],
    embedding_provider: Any = None,
    embedding_spec: Any = None,
) -> Answer:
    query = question.query.strip()
    if question.as_of is None:
        return _reply(
            snapshot_id=snapshot_id,
            mode="applicability",
            status="needs_clarification",
            reason="missing_required_fields",
            coverage=coverage,
            answer="Vui lòng cung cấp ngày cần xét áp dụng (as_of).",
            missing_fields=("as_of",),
        )
    evidence = search(
        query,
        snapshot_id=snapshot_id,
        jurisdiction=question.jurisdiction,
        as_of=question.as_of,
        backend=backend,
        store=store,
        document_id=question.document_id,
        search_mode=question.retrieval_mode,
        embedding_provider=embedding_provider,
        embedding_spec=embedding_spec,
    )
    filtered, clarification = _duplicate_documents(
        store=store,
        backend=backend,
        snapshot_id=snapshot_id,
        query=query,
        evidence=evidence,
        document_id=question.document_id,
        jurisdiction=question.jurisdiction,
        coverage=coverage,
        mode="applicability",
        retrieval_mode=question.retrieval_mode,
        embedding_provider=embedding_provider,
        embedding_spec=embedding_spec,
    )
    if clarification is not None:
        return clarification
    assert filtered is not None
    usable = _usable_evidence(filtered)
    if not usable:
        if filtered:
            return _reply(
                snapshot_id=snapshot_id,
                mode="applicability",
                status="insufficient_evidence",
                reason="evidence_requires_review",
                coverage=coverage,
            )
        return _reply(
            snapshot_id=snapshot_id,
            mode="applicability",
            status="out_of_coverage",
            reason="no_evidence_in_snapshot",
            coverage=coverage,
        )
    from legal_scraper.national.applicability import resolve_applicability

    decision = resolve_applicability(
        question,
        filtered,
        store=store,
        snapshot_id=snapshot_id,
    )
    if decision.status == "needs_clarification":
        return _reply(
            snapshot_id=snapshot_id,
            mode="applicability",
            status="needs_clarification",
            reason=decision.reason,
            coverage=coverage,
            answer=decision.answer,
            missing_fields=decision.missing_fields,
        )
    if decision.status == "answered":
        return _reply(
            snapshot_id=snapshot_id,
            mode="applicability",
            status="answered",
            reason=decision.reason,
            coverage=coverage,
            answer=decision.answer,
            citations=decision.citations,
        )
    return _reply(
        snapshot_id=snapshot_id,
        mode="applicability",
        status="insufficient_evidence",
        reason=decision.reason,
        coverage=coverage,
        answer=decision.answer,
        citations=(),
        missing_fields=decision.missing_fields,
    )


def _answer_impl(
    question: Question,
    *,
    store: NationalStore,
    backend: SearchBackend,
    snapshot_id: str,
    embedding_provider: Any = None,
    embedding_spec: Any = None,
    synthesis_model: SynthesisModel | None = None,
) -> Answer:
    query = question.query.strip()
    if not query:
        raise AnswerError("query must be non-empty")
    if question.mode not in {"lookup", "applicability"}:
        raise AnswerError("mode must be lookup or applicability")
    if question.retrieval_mode is not None and question.retrieval_mode not in {
        "fulltext",
        "hybrid",
    }:
        raise AnswerError("retrieval_mode must be fulltext or hybrid")
    if question.retrieval_mode is None:
        pinned_getter = getattr(store, "get_pinned_snapshot_vector_index", None)
        if callable(pinned_getter):
            hybrid_record = pinned_getter(snapshot_id)
        elif hasattr(store, "get_snapshot_vector_index"):
            hybrid_record = store.get_snapshot_vector_index(snapshot_id, mode="hybrid")
        else:
            hybrid_record = None
        question = replace(
            question,
            retrieval_mode="hybrid" if hybrid_record is not None else "fulltext",
        )
    coverage = _coverage_limits(store, snapshot_id)
    intent = classify_intent(query)
    if question.mode == "lookup":
        if intent == "unclear":
            return _reply(
                snapshot_id=snapshot_id,
                mode="lookup",
                status="needs_clarification",
                reason="intent_unclear",
                coverage=coverage,
                answer=(
                    "Bạn muốn tra cứu nội dung quy định hay xác định quy định có áp dụng "
                    "cho trường hợp của mình?"
                ),
                missing_fields=("intent",),
            )
        if intent == "applicability":
            return _reply(
                snapshot_id=snapshot_id,
                mode="lookup",
                status="needs_clarification",
                reason="applicability_requires_applicability_mode",
                coverage=coverage,
                answer=(
                    "Câu hỏi yêu cầu kết luận áp dụng; vui lòng gửi lại với mode=applicability."
                ),
                missing_fields=("mode",),
            )
        return _answer_lookup(
            question,
            store=store,
            backend=backend,
            snapshot_id=snapshot_id,
            coverage=coverage,
            embedding_provider=embedding_provider,
            embedding_spec=embedding_spec,
            synthesis_model=synthesis_model,
        )
    # Applicability conclusions always stay with the reviewed rule resolver.
    return _answer_applicability(
        question,
        store=store,
        backend=backend,
        snapshot_id=snapshot_id,
        coverage=coverage,
        embedding_provider=embedding_provider,
        embedding_spec=embedding_spec,
    )


def answer(
    request: Question,
    *,
    store: NationalStore | None = None,
    backend: SearchBackend | None = None,
    snapshot_id: str | None = None,
    embedding_provider: Any = None,
    embedding_spec: Any = None,
    synthesis_model: SynthesisModel | None = None,
) -> Answer:
    store = store or NationalStore()
    owned_driver = False
    if backend is None:
        config = load_national_config()
        driver = config.create_driver()
        owned_driver = True
        backend = Neo4jSearchBackend(driver)
    try:
        effective_snapshot = snapshot_id or request.snapshot_id or latest_ready_snapshot(store)
        if not effective_snapshot:
            raise SnapshotNotReadyError("no ready national snapshot")
        return _answer_impl(
            request,
            store=store,
            backend=backend,
            snapshot_id=effective_snapshot,
            embedding_provider=embedding_provider,
            embedding_spec=embedding_spec,
            synthesis_model=synthesis_model,
        )
    finally:
        if owned_driver:
            driver.close()
