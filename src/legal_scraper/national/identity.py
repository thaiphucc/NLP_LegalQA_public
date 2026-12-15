"""Durable document identity and evidence-based source-ID crosswalk."""

from __future__ import annotations

import json
import re
import unicodedata
import uuid
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Any, Iterable, TYPE_CHECKING

from legal_scraper.national.source import parse_issue_date
from legal_scraper.national.store import NationalStore


if TYPE_CHECKING:
    from legal_scraper.national.documents import SourceDocument


_NUMBER_PATTERN = re.compile(r"\d+[A-Z]?/\d{4}/[A-Z0-9Đ.-]+")


@dataclass(frozen=True)
class IdentityCandidate:
    document_id: str
    score: float
    reasons: tuple[str, ...]
    conflicts: tuple[str, ...] = ()


@dataclass(frozen=True)
class IdentityDecision:
    document_id: str
    merged: bool
    basis: str
    candidates: tuple[IdentityCandidate, ...] = ()
    reason: str | None = None


def normalize_document_number(value: str | None) -> str | None:
    """Normalize a document number for candidate suggestions, never as a key."""
    if value is None:
        return None
    text = unicodedata.normalize("NFC", str(value)).upper().strip()
    if not text:
        return None
    for dash in ("–", "—", "−"):
        text = text.replace(dash, "-")
    match = _NUMBER_PATTERN.search(text)
    if match:
        return match.group(0).replace(" ", "")
    return re.sub(r"\s+", " ", text)


def _normalize_title(value: str | None) -> str:
    if not value:
        return ""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", value)).strip().casefold()


def _normalize_iso_date(value: Any) -> str:
    parsed = parse_issue_date(value)
    return parsed.isoformat() if parsed else ""


def _as_date(value: Any) -> date | None:
    return parse_issue_date(value)


def find_identity_candidates(
    store: NationalStore,
    *,
    document_number: str | None = None,
    title: str | None = None,
    issue_date: date | str | None = None,
    doc_type: str | None = None,
    organs: Iterable[str] = (),
    regions: Iterable[str] = (),
    exclude_document_id: str | None = None,
) -> list[IdentityCandidate]:
    """Suggest possible matches using metadata and content evidence only."""
    wanted_number = normalize_document_number(document_number)
    wanted_title = _normalize_title(title)
    wanted_date = _normalize_iso_date(issue_date)
    wanted_type = (doc_type or "").strip().casefold()
    wanted_organs = {str(item).strip().casefold() for item in organs if str(item).strip()}
    wanted_regions = {str(item).strip().casefold() for item in regions if str(item).strip()}

    candidates: list[IdentityCandidate] = []
    for document in store.list_documents():
        document_id = str(document["document_id"])
        if document_id == exclude_document_id:
            continue
        reasons: list[str] = []
        conflicts: list[str] = []
        score = 0.0
        doc_number = document.get("normalized_number") or normalize_document_number(
            document.get("canonical_number")
        )
        if wanted_number and doc_number and wanted_number == doc_number:
            score += 0.55
            reasons.append("document_number")
        doc_title = _normalize_title(document.get("title"))
        if wanted_title and doc_title and wanted_title == doc_title:
            score += 0.15
            reasons.append("title")
        doc_date = _normalize_iso_date(document.get("issue_date"))
        if wanted_date and doc_date and wanted_date == doc_date:
            score += 0.10
            reasons.append("issue_date")
        doc_type_value = str(document.get("doc_type") or "").strip().casefold()
        if wanted_type and doc_type_value and wanted_type == doc_type_value:
            score += 0.05
            reasons.append("doc_type")
        doc_organs = {
            item.strip().casefold()
            for item in store.get_document_organs(document_id)
            if item.strip()
        }
        if wanted_organs and doc_organs and wanted_organs & doc_organs:
            score += 0.05
            reasons.append("organs")
        doc_regions = {
            str(row["region_code"]).strip().casefold()
            for row in store.get_document_regions(document_id)
            if str(row["region_code"]).strip()
        }
        if wanted_regions and doc_regions:
            if wanted_regions & doc_regions:
                score += 0.05
                reasons.append("regions")
            else:
                conflicts.append("regions")
                score -= 0.10
        if not reasons or score <= 0:
            continue
        candidates.append(
            IdentityCandidate(
                document_id=document_id,
                score=round(score, 4),
                reasons=tuple(reasons),
                conflicts=tuple(conflicts),
            )
        )
    candidates.sort(key=lambda item: (-item.score, item.document_id))
    return candidates


def _candidate_evidence(candidates: Iterable[IdentityCandidate]) -> dict[str, Any]:
    return {
        "candidates": [
            {
                "document_id": candidate.document_id,
                "score": candidate.score,
                "reasons": list(candidate.reasons),
                "conflicts": list(candidate.conflicts),
            }
            for candidate in candidates
        ]
    }


def resolve_identity(
    record: "SourceDocument",
    *,
    store: NationalStore | None = None,
    confirm_document_id: str | None = None,
) -> IdentityDecision:
    """Resolve a source ID to a durable internal document ID."""
    store = store or NationalStore()
    existing = store.get_source_document(record.source, record.source_id)
    normalized_number = normalize_document_number(record.document_number)
    now = datetime.now(timezone.utc)
    if existing is not None:
        document_id = str(existing["document_id"])
        if existing.get("link_status") == "lost_404":
            store.restore_source_document(
                record.source,
                record.source_id,
                record=record,
                normalized_number=normalized_number,
                now=now,
            )
            return IdentityDecision(
                document_id=document_id,
                merged=False,
                basis="restored_source_link",
                reason=None,
            )
        store.touch_source_document(record.source, record.source_id, now=now)
        store.update_document_metadata(
            document_id,
            record=record,
            normalized_number=normalized_number,
            now=now,
        )
        return IdentityDecision(
            document_id=document_id,
            merged=False,
            basis="existing_source_link",
            reason=None,
        )

    candidates = find_identity_candidates(
        store,
        document_number=record.document_number,
        title=record.title,
        issue_date=record.issue_date,
        doc_type=record.doc_type,
        organs=record.organs,
        regions=record.regions,
        exclude_document_id=None,
    )
    evidence = _candidate_evidence(candidates)
    if confirm_document_id is not None:
        if store.get_document(confirm_document_id) is None:
            raise ValueError(f"unknown document_id for confirmed merge: {confirm_document_id}")
        store.link_document_record(
            document_id=confirm_document_id,
            record=record,
            normalized_number=normalized_number,
            match_basis="confirmed_merge",
            confidence=1.0,
            evidence=evidence,
            now=now,
        )
        return IdentityDecision(
            document_id=confirm_document_id,
            merged=True,
            basis="confirmed_merge",
            candidates=tuple(candidates),
            reason=None,
        )

    document_id = uuid.uuid4().hex
    store.create_document_record(
        document_id=document_id,
        record=record,
        normalized_number=normalized_number,
        source_match_basis="created_new",
        confidence=1.0,
        evidence=evidence,
        now=now,
    )
    return IdentityDecision(
        document_id=document_id,
        merged=False,
        basis="created_new",
        candidates=tuple(candidates),
        reason="no_confirmed_match" if candidates else "no_candidate_match",
    )


def record_link_loss(
    store: NationalStore,
    *,
    source: str,
    source_id: str,
    source_url: str | None = None,
    readable_url: str | None = None,
    status_code: int = 404,
    detected_at: datetime | None = None,
    reason: str = "http_404",
    detail: dict[str, Any] | None = None,
) -> None:
    """Record a lost detail link without deleting prior evidence."""
    store.record_link_loss(
        source=source,
        source_id=source_id,
        source_url=source_url,
        readable_url=readable_url,
        status_code=status_code,
        detected_at=detected_at,
        reason=reason,
        detail=detail or {},
    )


def find_loss_candidates(
    store: NationalStore,
    source: str,
    source_id: str,
) -> list[IdentityCandidate]:
    """Find candidate documents after a 404 using preserved metadata."""
    link = store.get_source_document(source, source_id)
    if link is not None:
        document = store.get_document(str(link["document_id"]))
        if document is not None:
            regions = [
                str(row["region_code"])
                for row in store.get_document_regions(str(document["document_id"]))
            ]
            return find_identity_candidates(
                store,
                document_number=document.get("canonical_number"),
                title=document.get("title"),
                issue_date=document.get("issue_date"),
                doc_type=document.get("doc_type"),
                organs=store.get_document_organs(str(document["document_id"])),
                regions=regions,
            )
    record = store.get_source_record(source, source_id)
    if record is None:
        return []
    try:
        organs_raw = json.loads(record.get("organs_json") or "[]")
    except json.JSONDecodeError:
        organs_raw = []
    try:
        regions_raw = json.loads(record.get("regions_json") or "[]")
    except json.JSONDecodeError:
        regions_raw = []
    return find_identity_candidates(
        store,
        document_number=record.get("document_number"),
        title=record.get("title"),
        issue_date=record.get("issue_date"),
        doc_type=record.get("doc_type"),
        organs=[str(item) for item in organs_raw],
        regions=[str(item) for item in regions_raw],
    )
