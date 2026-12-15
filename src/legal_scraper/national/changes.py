"""Explicit change-candidate extraction without turning references into amendments."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, replace
from datetime import date
from typing import Any, Iterable

from legal_scraper.national.identity import normalize_document_number
from legal_scraper.national.parse import ParsedDocument
from legal_scraper.national.search import extract_document_numbers
from legal_scraper.national.source import parse_issue_date
from legal_scraper.national.store import NationalStore


_CHANGE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "suspends",
        re.compile(
            r"(đình chỉ|dinh chi|tạm đình chỉ|tam dinh chi|tạm ngừng hiệu lực|tam ngung hieu luc)",
            re.IGNORECASE,
        ),
    ),
    ("repeals", re.compile(r"(bãi bỏ|bai bo|hủy bỏ|huy bo)", re.IGNORECASE)),
    ("amends", re.compile(r"(sửa đổi|sua doi)", re.IGNORECASE)),
    ("supplements", re.compile(r"(bổ sung|bo sung)", re.IGNORECASE)),
    ("replaces", re.compile(r"(thay thế|thay the)", re.IGNORECASE)),
    (
        "transitional",
        re.compile(
            r"(chuyển tiếp|chuyen tiep|giữ nguyên hiệu lực|giu nguyen hieu luc)",
            re.IGNORECASE,
        ),
    ),
)

_EFFECTIVE_DATE_PATTERNS = (
    re.compile(
        r"(?i)(?:có\s+hiệu\s+lực(?:\s+thi\s+hành)?|hiệu\s+lực\s+thi\s+hành|áp\s+dụng)"
        r"\s*(?:từ\s+ngày|kể\s+từ\s+ngày|vào\s+ngày)?\s*"
        r"(\d{1,2}[/-]\d{1,2}[/-]\d{4}|\d{4}-\d{2}-\d{2})"
    ),
    re.compile(
        r"(?i)(?:kể\s+từ\s+ngày|từ\s+ngày)\s*"
        r"(\d{1,2}[/-]\d{1,2}[/-]\d{4}|\d{4}-\d{2}-\d{2})"
    ),
)

_EFFECTIVE_DATE_EXCEPTION_RE = re.compile(
    r"(?<!\w)trừ(?!\w)|ngoại\s+lệ|ngoại\s+trừ|"
    r"không\s+áp\s+dụng\s+(?:đối\s+với|cho)|riêng\s+đối\s+với",
    re.IGNORECASE,
)

_DOCUMENT_SCOPE_RE = re.compile(
    r"(toàn\s+bộ|văn\s+bản\s+này|quy\s+định\s+này|luật\s+này|"
    r"nghị\s+định\s+này|thông\s+tư\s+này|quyết\s+định\s+này)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ChangeTarget:
    scope: str = "unknown"
    document_number: str | None = None
    article: str | None = None
    clause: str | None = None
    point: str | None = None

    @property
    def key(self) -> tuple[str, ...]:
        return (
            self.scope,
            self.document_number or "",
            self.article or "",
            self.clause or "",
            self.point or "",
        )


@dataclass(frozen=True)
class ChangeCandidate:
    candidate_id: str
    change_type: str
    source_revision_id: str
    source_span_id: str
    source_document_number: str | None
    target: ChangeTarget
    evidence_text: str
    effective_date: date | None
    effective_date_basis: str | None
    creates_target: bool = False
    conflict: bool = False
    review_reason: str | None = None
    status: str = "pending_review"


def _detect_change_type(text: str) -> str | None:
    for change_type, pattern in _CHANGE_PATTERNS:
        if pattern.search(text):
            return change_type
    return None


def _effective_date_matches(text: str) -> list[tuple[date, str]]:
    matches: list[tuple[date, str]] = []
    seen: set[tuple[date, str]] = set()
    for pattern_index, pattern in enumerate(_EFFECTIVE_DATE_PATTERNS):
        for match in pattern.finditer(text):
            if pattern_index == 1:
                lowered = text.casefold()
                if not any(
                    token in lowered
                    for token in ("hiệu lực", "áp dụng", "chuyển tiếp", "thi hành")
                ):
                    continue
            parsed = parse_issue_date(match.group(1))
            if parsed is None:
                continue
            basis = re.sub(r"\s+", " ", match.group(0)).strip()[:240]
            key = (parsed, basis)
            if key in seen:
                continue
            seen.add(key)
            matches.append(key)
    return matches


def _extract_effective_date(text: str) -> tuple[date | None, str | None]:
    matches = _effective_date_matches(text)
    if not matches:
        return None, None
    return matches[0]


def _effective_date_flags(text: str, matches: list[tuple[date, str]] | None = None) -> list[str]:
    found = matches if matches is not None else _effective_date_matches(text)
    flags: list[str] = []
    dates = {item[0] for item in found}
    if len(dates) > 1:
        flags.append("multiple_effective_dates")
    if found and _EFFECTIVE_DATE_EXCEPTION_RE.search(text):
        flags.append("effective_date_exception")
    return flags


def _combine_reasons(*values: str | None) -> str | None:
    parts: list[str] = []
    for value in values:
        if not value:
            continue
        for part in str(value).split(","):
            cleaned = part.strip()
            if cleaned and cleaned not in parts:
                parts.append(cleaned)
    return ",".join(parts) if parts else None


def _strip_source_article_heading(text: str, kind: str) -> str:
    if kind != "article":
        return text
    return re.sub(r"^Điều\s+\d+[a-zđ]?[\.:]?\s*", "", text, count=1, flags=re.IGNORECASE)


def _extract_target(
    raw_text: str,
    *,
    span_kind: str,
    change_type: str,
    source_document_number: str | None,
    context_text: str,
) -> ChangeTarget:
    text = _strip_source_article_heading(raw_text.strip(), span_kind)
    target_document_number: str | None = None
    numbers = extract_document_numbers(f"{text} {context_text}")
    source_norm = normalize_document_number(source_document_number)
    other_numbers = [
        number for number in numbers if normalize_document_number(number) != source_norm
    ]
    if other_numbers:
        target_document_number = other_numbers[0]
    elif numbers:
        target_document_number = numbers[0]

    article: str | None = None
    clause: str | None = None
    point: str | None = None

    point_match = re.search(
        r"điểm\s+([a-zđ])(?:\s+(?:của|thuộc))?\s*"
        r"(?:khoản\s+(\d+[a-zđ]?)(?:\s+(?:của|thuộc))?\s*)?"
        r"(?:điều\s+(\d+[a-zđ]?))?",
        text,
        re.IGNORECASE,
    )
    if point_match:
        point = point_match.group(1).casefold()
        if point_match.group(2):
            clause = point_match.group(2).casefold()
        if point_match.group(3):
            article = point_match.group(3).casefold()

    if clause is None and article is None and point is None:
        clause_match = re.search(
            r"khoản\s+(\d+[a-zđ]?)(?:\s+(?:của|thuộc))?\s*"
            r"(?:điều\s+(\d+[a-zđ]?))?",
            text,
            re.IGNORECASE,
        )
        if clause_match:
            clause = clause_match.group(1).casefold()
            if clause_match.group(2):
                article = clause_match.group(2).casefold()

    if article is None and point is None and clause is None:
        article_match = re.search(
            r"điều\s+(\d+[a-zđ]?)\b",
            text,
            re.IGNORECASE,
        )
        if article_match:
            article = article_match.group(1).casefold()

    if point:
        scope = "point"
    elif clause:
        scope = "clause"
    elif article:
        scope = "article"
    elif target_document_number or change_type == "transitional" or _DOCUMENT_SCOPE_RE.search(text):
        scope = "document"
        if (
            target_document_number is None
            and source_document_number
            and _DOCUMENT_SCOPE_RE.search(text)
        ):
            target_document_number = source_document_number
    else:
        scope = "unknown"
    return ChangeTarget(
        scope=scope,
        document_number=target_document_number,
        article=article,
        clause=clause,
        point=point,
    )


def _candidate_id(
    revision_id: str,
    span_id: str,
    change_type: str,
    target: ChangeTarget,
    evidence_text: str,
    *,
    effective_date: date | None = None,
    effective_date_basis: str | None = None,
) -> str:
    raw = (
        f"{revision_id}|{span_id}|{change_type}|{target.key}|{evidence_text}|"
        f"{effective_date.isoformat() if effective_date else ''}|{effective_date_basis or ''}"
    )
    return "chg_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def extract_changes(document: ParsedDocument) -> list[ChangeCandidate]:
    assert document is not None
    spans_by_id = {span.span_id: span for span in document.spans}
    existing_articles = {
        span.label for span in document.spans if span.kind == "article" and span.label
    }

    document_matches: list[tuple[date, str]] = []
    document_flags: set[str] = set()
    for span in sorted(document.spans, key=lambda item: item.start):
        lowered = span.text.casefold()
        if "hiệu lực" not in lowered:
            continue
        matches = _effective_date_matches(span.text)
        if not matches:
            continue
        found_date, found_basis = matches[0]
        document_matches.append((found_date, found_basis))
        document_flags.update(_effective_date_flags(span.text, matches))
    distinct_document_dates = {item[0] for item in document_matches}
    if len(distinct_document_dates) > 1:
        document_flags.add("multiple_effective_dates")
    document_effective_date: date | None = None
    document_effective_basis: str | None = None
    if document_matches and not document_flags:
        document_effective_date, document_effective_basis = document_matches[0]

    candidates: list[ChangeCandidate] = []
    accepted_by_key: dict[tuple[str, ...], list[tuple[Any, date | None, str | None, tuple[str, ...]]]] = {}
    for span in sorted(document.spans, key=lambda item: (item.end - item.start, item.start)):
        text = span.text.strip()
        if not text or span.kind in {"quoted_amendment", "annex_note"}:
            continue
        change_type = _detect_change_type(text)
        if change_type is None:
            continue
        context_parts = [span.text]
        parent_id = span.parent_span_id
        depth = 0
        while parent_id and depth < 3:
            parent = spans_by_id.get(parent_id)
            if parent is None:
                break
            context_parts.append(parent.text)
            parent_id = parent.parent_span_id
            depth += 1
        context_text = "\n".join(context_parts)
        target = _extract_target(
            span.text,
            span_kind=span.kind,
            change_type=change_type,
            source_document_number=document.document_number,
            context_text=context_text,
        )
        own_matches = _effective_date_matches(span.text)
        own_flags = _effective_date_flags(span.text, own_matches) if own_matches else []
        if own_matches:
            effective_date = own_matches[0][0] if not own_flags else None
            effective_date_basis = own_matches[0][1]
            date_flags = list(own_flags)
        elif document_effective_date is not None and not document_flags:
            effective_date = document_effective_date
            effective_date_basis = document_effective_basis or "document_effective_clause"
            date_flags = []
        else:
            effective_date = None
            effective_date_basis = None
            date_flags = sorted(document_flags)
        dedup_key = (change_type, *target.key)
        accepted = accepted_by_key.get(dedup_key, [])
        duplicate = False
        for prior_span, prior_date, prior_basis, prior_flags in accepted:
            if (
                span.start <= prior_span.start
                and span.end >= prior_span.end
                and prior_span.text
                and prior_span.text in span.text
                and (
                    effective_date,
                    effective_date_basis,
                    tuple(date_flags),
                )
                == (prior_date, prior_basis, prior_flags)
            ):
                duplicate = True
                break
        if duplicate:
            continue
        accepted_by_key.setdefault(dedup_key, []).append(
            (span, effective_date, effective_date_basis, tuple(date_flags))
        )
        creates_target = bool(
            change_type == "supplements"
            and target.article is not None
            and target.article not in existing_articles
        )
        review_reason = _combine_reasons(
            "missing_target" if target.scope == "unknown" else None,
            *date_flags,
        )
        candidates.append(
            ChangeCandidate(
                candidate_id=_candidate_id(
                    document.revision_id,
                    span.span_id,
                    change_type,
                    target,
                    span.text,
                    effective_date=effective_date,
                    effective_date_basis=effective_date_basis,
                ),
                change_type=change_type,
                source_revision_id=document.revision_id,
                source_span_id=span.span_id,
                source_document_number=document.document_number,
                target=target,
                evidence_text=span.text,
                effective_date=effective_date,
                effective_date_basis=effective_date_basis,
                creates_target=creates_target,
                review_reason=review_reason,
            )
        )

    groups: dict[tuple[str, str, str, str, str], list[int]] = {}
    for index, candidate in enumerate(candidates):
        target = candidate.target
        key = (
            normalize_document_number(target.document_number) or "",
            target.article or "",
            target.clause or "",
            target.point or "",
            target.scope,
        )
        groups.setdefault(key, []).append(index)
    for indices in groups.values():
        if len(indices) < 2:
            continue
        group = [candidates[index] for index in indices]
        change_types = {item.change_type for item in group}
        dates = {item.effective_date for item in group if item.effective_date is not None}
        if len(change_types) > 1 or len(dates) > 1:
            for index in indices:
                item = candidates[index]
                reason = (
                    f"{item.review_reason},conflicting_changes"
                    if item.review_reason
                    else "conflicting_changes"
                )
                candidates[index] = replace(
                    item,
                    conflict=True,
                    review_reason=reason,
                )

    candidates.sort(key=lambda item: (item.source_span_id, item.change_type, item.target.key))
    return candidates


def persist_changes(
    store: NationalStore,
    candidates: Iterable[ChangeCandidate],
    *,
    now: Any = None,
) -> int:
    return store.save_change_candidates(candidates, now=now)
