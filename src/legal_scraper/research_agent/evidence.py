"""Hard evidence checks and strict semantic-verification parsing."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Literal, Protocol, cast

from legal_scraper.research_agent.contracts import (
    AmendmentRelation,
    Claim,
    Evidence,
)

_VERDICTS = frozenset({"supported", "contradicted", "insufficient"})
_AMOUNT_SCALES = {
    "nghìn": Decimal("1000"),
    "ngàn": Decimal("1000"),
    "triệu": Decimal("1000000"),
    "tỷ": Decimal("1000000000"),
    "tỉ": Decimal("1000000000"),
}
_LOCATOR_RE = re.compile(
    r"(?:(?:điểm)\s+"
    r"(?P<points>[a-zđ0-9]{1,4}(?:\s*(?:,|và)\s*(?:điểm\s+)?[a-zđ0-9]{1,4})*)"
    r"(?:\s*,\s*|\s+)(?:của\s+|thuộc\s+)?)?"
    r"(?:(?:khoản)\s+"
    r"(?P<clauses>\d+[a-z]?(?:\s*(?:,|và)\s*(?:khoản\s+)?\d+[a-z]?)*)"
    r"(?:\s*,\s*|\s+)(?:của\s+|thuộc\s+)?)?"
    r"điều\s+(?P<articles>\d+[a-z]?(?:\s*(?:,|và)\s*(?:điều\s+)?\d+[a-z]?)*)",
    re.IGNORECASE | re.UNICODE,
)
_DOCUMENT_RE = re.compile(
    r"(?<![\w/])"
    r"(\d{1,4}/\d{4}/[A-Za-zĐđÂâÊêÔôƠơƯư0-9]+(?:-[A-Za-zĐđÂâÊêÔôƠơƯư0-9]+)*)"
    r"(?![\w/])",
    re.UNICODE,
)
_POINT_SPLIT_RE = re.compile(r"\s*(?:,|và)\s*", re.IGNORECASE)
_CLAUSE_SPLIT_RE = re.compile(r"\s*(?:,|và)\s*", re.IGNORECASE)
_ARTICLE_SPLIT_RE = re.compile(r"\s*(?:,|và)\s*", re.IGNORECASE)
_POINT_PREFIX_RE = re.compile(r"^điểm\s+", re.IGNORECASE)
_CLAUSE_PREFIX_RE = re.compile(r"^khoản\s+", re.IGNORECASE)
_ARTICLE_PREFIX_RE = re.compile(r"^điều\s+", re.IGNORECASE)
_AMOUNT_RE = re.compile(
    r"(?<![\w.,/])"
    r"(?P<number>\d{1,3}(?:[.,\s]\d{3})+|\d+(?:[.,]\d+)?)"
    r"(?:\s*(?P<scale>nghìn|ngàn|triệu|tỷ|tỉ)(?!\w))?"
    r"(?:\s*(?P<unit>đồng|vnđ|vnd|đ)(?!\w))?",
    re.IGNORECASE | re.UNICODE,
)
_RANGE_AMOUNT_RE = re.compile(
    r"(?<!\w)từ\s+"
    r"(?P<low_number>\d{1,3}(?:[.,\s]\d{3})+|\d+(?:[.,]\d+)?)"
    r"(?:\s*(?P<low_scale>nghìn|ngàn|triệu|tỷ|tỉ)(?!\w))?"
    r"(?:\s*(?P<low_unit>đồng|vnđ|vnd|đ)(?!\w))?"
    r"\s+(?:đến|tới)\s+"
    r"(?P<high_number>\d{1,3}(?:[.,\s]\d{3})+|\d+(?:[.,]\d+)?)"
    r"(?:\s*(?P<high_scale>nghìn|ngàn|triệu|tỷ|tỉ)(?!\w))?"
    r"(?:\s*(?P<high_unit>đồng|vnđ|vnd|đ)(?!\w))?",
    re.IGNORECASE | re.UNICODE,
)
_ISO_DATE_RE = re.compile(r"(?<!\d)(\d{4})-(\d{1,2})-(\d{1,2})(?!\d)")
_NUMERIC_DATE_RE = re.compile(r"(?<!\d)(\d{1,2})[/-](\d{1,2})[/-](\d{4})(?!\d)")
_WORD_DATE_RE = re.compile(
    r"ngày\s+(\d{1,2})\s+tháng\s+(\d{1,2})\s+năm\s+(\d{4})",
    re.IGNORECASE | re.UNICODE,
)
_MONTH_YEAR_RE = re.compile(
    r"tháng\s+(\d{1,2})\s*(?:/|năm\s*)\s*(\d{4})",
    re.IGNORECASE | re.UNICODE,
)
_SUBJECT_PATTERNS: dict[str, re.Pattern[str]] = {
    "pedestrian": re.compile(r"(?<!\w)người\s+đi\s+bộ(?!\w)", re.IGNORECASE),
    "bicycle": re.compile(r"(?<!\w)xe\s+đạp(?:\s+điện)?(?!\w)", re.IGNORECASE),
    "motorcycle": re.compile(
        r"(?<!\w)(?:"
        r"xe\s+máy(?!\s+chuyên\s+dùng)"
        r"|xe\s+máy\s+điện"
        r"|xe\s+mô\s+tô"
        r"|mô\s+tô"
        r"|xe\s+gắn\s+máy"
        r")(?!\w)",
        re.IGNORECASE,
    ),
    "car": re.compile(
        r"(?<!\w)(?:"
        r"xe\s+ô\s+tô"
        r"|ô\s+tô"
        r"|xe\s+hơi"
        r"|xe\s+con"
        r"|xe\s+tải"
        r"|xe\s+khách"
        r"|xe\s+buýt"
        r"|xe\s+bán\s+tải"
        r"|xe\s+đầu\s+kéo"
        r")(?!\w)",
        re.IGNORECASE,
    ),
}
_AMENDMENT_TERMS = (
    "bãi bỏ",
    "hủy bỏ",
    "sửa đổi",
    "bổ sung",
    "thay thế",
    "thay đổi",
    "đình chỉ",
)
_AMENDMENT_TYPE_GROUPS = (
    ("bãi bỏ", "hủy bỏ"),
    ("sửa đổi", "bổ sung"),
    ("thay thế",),
    ("thay đổi",),
    ("đình chỉ",),
)
_EFFECT_TERMS = ("hiệu lực", "có hiệu lực", "hiệu lực thi hành")
_TRANSITION_TERMS = (
    "chuyển tiếp",
    "trước ngày",
    "sau ngày",
    "xảy ra và kết thúc",
    "đã kết thúc",
    "đang thực hiện",
    "đang được thực hiện",
    "thời điểm thực hiện",
    "thời điểm phát hiện",
    "phát hiện hành vi",
)
_TRANSITION_CLAIM_TRIGGERS = _TRANSITION_TERMS
_BEHAVIOR_CONCLUSION_TERMS = (
    "áp dụng",
    "xử phạt",
    "xử lý",
    "hành vi",
    "phạt",
    "bị phạt",
    "phạt tiền",
    "vi phạm",
)
_CLAIM_BOUNDARY_RE = re.compile(r"[;\r\n]+|(?<=[.!?])\s+")
_EVIDENCE_SEGMENT_RE = re.compile(
    r"[;\r\n]+|(?<=[.!?])\s+|,\s*|\b(?:nhưng|tuy\s+nhiên|song)\b",
    re.IGNORECASE | re.UNICODE,
)
_CONTEXT_SNIPPET_RE = re.compile(
    r"[;\r\n]+|(?<=[.!?])\s+|,\s+",
    re.IGNORECASE | re.UNICODE,
)
_NEGATED_AMENDMENT_PREFIX_RE = re.compile(
    r"(?:^|[\s,;:])(?:không\s+phải|không|chưa|chẳng)\s+"
    r"(?:\w+\s+){0,3}"
    r"(?:(?:bị|được)\s+)?$",
    re.IGNORECASE | re.UNICODE,
)
_CLAIM_COMMA_SPLIT_RE = re.compile(r",\s+")
_CLAIM_COORDINATION_SPLIT_RE = re.compile(
    r"\b(?:trong\s+khi|và|nhưng|còn)\b",
    re.IGNORECASE | re.UNICODE,
)
_ACTIVE_STATUS_TERMS = ("còn hiệu lực", "đang có hiệu lực")
_INACTIVE_STATUS_TERMS = (
    "hết hiệu lực",
    "không còn hiệu lực",
    "bị thay thế",
    "bị bãi bỏ",
    "ngưng hiệu lực",
)


class EvidenceSource(Protocol):
    """Minimal run-scoped tool surface required for hard validation."""

    def get_evidence(self, evidence_id: str) -> Evidence | None: ...

    def observed_relations(self) -> list[AmendmentRelation]: ...


@dataclass(frozen=True)
class ValidationIssue:
    """A safe, content-free description of one failed hard check."""

    code: str
    claim_index: int
    evidence_id: str | None = None


Verdict = Literal["supported", "contradicted", "insufficient"]


@dataclass(frozen=True)
class SemanticVerdict:
    """One parsed semantic-verification response."""

    verdict: Verdict
    evidence_ids: tuple[str, ...]


class VerificationFormatError(ValueError):
    """A verification response violated the strict JSON contract."""

    code = "invalid_verification"

    def __init__(self) -> None:
        super().__init__("Invalid verification response.")


class UnsupportedVerdictError(ValueError):
    """A supported-claim restriction received a non-supported verdict."""

    code = "unsupported_verdict"

    def __init__(self) -> None:
        super().__init__("Only supported verdicts can restrict a claim.")


@dataclass(frozen=True)
class _ParsedUid:
    document: str
    article: str
    clause: str | None
    point: str | None
    label: Literal["Article", "Clause", "Point"]


@dataclass(frozen=True)
class _LocatorMention:
    article: str
    clause: str | None
    point: str | None
    document: str | None


def _normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip().casefold()


def _normalize_document(value: str) -> str:
    return re.sub(r"\s+", "", value).casefold()


def _normalize_value(value: str) -> str:
    return value.strip().casefold()


def parse_verification_response(
    content: object,
    allowed_evidence_ids: Collection[str],
) -> SemanticVerdict:
    """Parse the strict verification JSON without accepting extra fields."""

    if not isinstance(content, str):
        raise VerificationFormatError()
    try:
        payload = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        raise VerificationFormatError() from None
    if not isinstance(payload, dict) or set(payload) != {"verdict", "evidence_ids"}:
        raise VerificationFormatError()
    verdict = payload["verdict"]
    if not isinstance(verdict, str) or verdict not in _VERDICTS:
        raise VerificationFormatError()
    identifiers = payload["evidence_ids"]
    if not isinstance(identifiers, list) or any(
        not isinstance(identifier, str) for identifier in identifiers
    ):
        raise VerificationFormatError()
    if len(identifiers) != len(set(identifiers)):
        raise VerificationFormatError()
    allowed = set(allowed_evidence_ids)
    if not set(identifiers) <= allowed:
        raise VerificationFormatError()
    if verdict in {"supported", "contradicted"} and not identifiers:
        raise VerificationFormatError()
    return SemanticVerdict(
        verdict=cast(Verdict, verdict),
        evidence_ids=tuple(identifiers),
    )


def restrict_supported_claim(claim: Claim, verdict: SemanticVerdict) -> Claim:
    """Return a copy of *claim* citing only evidence confirmed as supported.

    ``verdict`` must be a supported :class:`SemanticVerdict` whose confirmed
    IDs form a non-empty, duplicate-free subset of ``claim.evidence_ids``.
    Confirmed IDs keep the claim's original order. A non-supported verdict
    raises :class:`UnsupportedVerdictError`; malformed verdict input raises
    :class:`VerificationFormatError`. Neither falls back to the original IDs.
    """

    if not isinstance(verdict, SemanticVerdict):
        raise VerificationFormatError()
    if verdict.verdict != "supported":
        raise UnsupportedVerdictError()
    confirmed = verdict.evidence_ids
    if not isinstance(confirmed, (tuple, list)):
        raise VerificationFormatError()
    if any(not isinstance(identifier, str) for identifier in confirmed):
        raise VerificationFormatError()
    if not confirmed:
        raise VerificationFormatError()
    if len(confirmed) != len(set(confirmed)):
        raise VerificationFormatError()
    if not set(confirmed) <= set(claim.evidence_ids):
        raise VerificationFormatError()
    confirmed_set = set(confirmed)
    restricted_ids = [
        evidence_id
        for evidence_id in claim.evidence_ids
        if evidence_id in confirmed_set
    ]
    return Claim.model_validate({**claim.model_dump(), "evidence_ids": restricted_ids})


def validate_claims(
    question: str,
    claims: Sequence[Claim],
    toolbox: EvidenceSource,
    *,
    question_context: str | None = None,
) -> list[ValidationIssue]:
    """Run every hard claim check that must not be bypassed by the verifier.

    ``question_context`` optionally supplies bounded user-role conversation
    context (including the current question); when absent, ``question`` is used.
    """

    effective_question = question if question_context is None else question_context
    issues: list[ValidationIssue] = []
    seen_targets: set[tuple[str, int, str | None]] = set()

    def add(code: str, claim_index: int, evidence_id: str | None = None) -> None:
        key = (code, claim_index, evidence_id)
        if key not in seen_targets:
            seen_targets.add(key)
            issues.append(
                ValidationIssue(
                    code=code, claim_index=claim_index, evidence_id=evidence_id
                )
            )

    for claim_index, claim in enumerate(claims):
        _validate_one_claim(
            question=effective_question,
            claim=claim,
            claim_index=claim_index,
            toolbox=toolbox,
            add=add,
        )
    return issues


def _validate_one_claim(
    *,
    question: str,
    claim: Claim,
    claim_index: int,
    toolbox: EvidenceSource,
    add: Callable[[str, int, str | None], None],
) -> None:
    cited: list[Evidence] = []
    parsed_by_id: dict[str, _ParsedUid] = {}
    for evidence_id in claim.evidence_ids:
        evidence = toolbox.get_evidence(evidence_id)
        if evidence is None:
            add("unknown_evidence", claim_index, evidence_id)
            continue
        cited.append(evidence)
        parsed = _parse_uid(evidence.uid)
        if parsed is None or parsed.label != evidence.label:
            add("uid_label_mismatch", claim_index, evidence_id)
            continue
        if evidence.document_number and _normalize_document(
            parsed.document
        ) != _normalize_document(evidence.document_number):
            add("metadata_mismatch", claim_index, evidence_id)
        if not evidence.uid_formatted.strip():
            add("metadata_mismatch", claim_index, evidence_id)
        parsed_by_id[evidence_id] = parsed

    if not cited:
        return

    cited_uids = {evidence.uid for evidence in cited}
    observed = toolbox.observed_relations()
    relevant_relations = [
        relation
        for relation in observed
        if _relation_touches_evidence(relation, cited_uids, parsed_by_id.values())
    ]
    allowed_parsed: list[_ParsedUid] = list(parsed_by_id.values())
    for relation in relevant_relations:
        if relation.scope not in {"direct", "via_parent"}:
            continue
        for candidate_uid in (
            relation.amending_uid,
            relation.amended_uid,
            relation.via_uid,
        ):
            if not candidate_uid:
                continue
            parsed_endpoint = _parse_uid(candidate_uid)
            if parsed_endpoint is not None:
                allowed_parsed.append(parsed_endpoint)

    mentions = _extract_locator_mentions(claim.text)
    claim_norm = _normalize_text(claim.text)
    fallback_target_mentions: set[_LocatorMention] = set()
    if not relevant_relations:
        for target_mentions, quote_mentions in _content_amendment_bindings(
            claim_norm, mentions, cited, parsed_by_id
        ):
            for target in target_mentions:
                if any(
                    _mentions_match_exact(quote_mention, target)
                    for quote_mention in quote_mentions
                ):
                    fallback_target_mentions.add(target)
    for mention in mentions:
        if (
            any(_uid_matches_mention(parsed, mention) for parsed in allowed_parsed)
            or mention in fallback_target_mentions
        ):
            continue
        add("locator_mismatch", claim_index, None)

    _check_amounts(claim.text, cited, claim_index, add)
    _check_dates(question, claim, cited, claim_index, add)
    _check_temporal_basis(question, claim_norm, claim.text, cited, claim_index, add)
    _check_subjects(claim.text, cited, claim_index, add)
    _check_amendments(
        claim_norm=claim_norm,
        claim_index=claim_index,
        mentions=mentions,
        cited=cited,
        cited_uids=cited_uids,
        parsed_by_id=parsed_by_id,
        relations=observed,
        add=add,
    )
    _check_contradictions(
        claim_norm=claim_norm,
        claim_index=claim_index,
        cited=cited,
        cited_uids=cited_uids,
        relations=observed,
        mentions=mentions,
        parsed_by_id=parsed_by_id,
        add=add,
    )


def _parse_uid(uid: str) -> _ParsedUid | None:
    parts = uid.split("::")
    if len(parts) not in {3, 5, 7} or not parts[0]:
        return None
    if parts[1].lower() != "article" or not parts[2]:
        return None
    article = parts[2]
    clause: str | None = None
    point: str | None = None
    if len(parts) >= 5:
        if parts[3].lower() != "clause" or not parts[4]:
            return None
        clause = parts[4]
    if len(parts) == 7:
        if parts[5].lower() != "point" or not parts[6]:
            return None
        point = parts[6]
    if point is not None:
        label: Literal["Article", "Clause", "Point"] = "Point"
    elif clause is not None:
        label = "Clause"
    else:
        label = "Article"
    return _ParsedUid(
        document=parts[0],
        article=article,
        clause=clause,
        point=point,
        label=label,
    )


def _extract_locator_mentions(text: str) -> list[_LocatorMention]:
    raw_mentions: list[tuple[int, int, str, str | None, str | None]] = []
    for match in _LOCATOR_RE.finditer(text):
        articles_group = match.group("articles")
        points_group = match.group("points")
        clauses_group = match.group("clauses")
        articles: list[str] = []
        for raw_article in _ARTICLE_SPLIT_RE.split(articles_group):
            article = _ARTICLE_PREFIX_RE.sub("", raw_article.strip()).strip()
            if article:
                articles.append(article)
        points: list[str | None] = []
        if points_group:
            for raw_point in _POINT_SPLIT_RE.split(points_group):
                point = _POINT_PREFIX_RE.sub("", raw_point.strip()).strip()
                if point:
                    points.append(point)
        if not points:
            points = [None]
        clauses: list[str | None] = []
        if clauses_group:
            for raw_clause in _CLAUSE_SPLIT_RE.split(clauses_group):
                clause = _CLAUSE_PREFIX_RE.sub("", raw_clause.strip()).strip()
                if clause:
                    clauses.append(clause)
        if not clauses:
            clauses = [None]
        for article in articles:
            for point in points:
                for clause in clauses:
                    raw_mentions.append(
                        (match.start(), match.end(), article, clause, point)
                    )
    raw_mentions.sort(key=lambda item: (item[0], item[2], item[3] or "", item[4] or ""))
    documents = [
        (match.start(), match.end(), match.group(1))
        for match in _DOCUMENT_RE.finditer(text)
    ]
    mentions: list[_LocatorMention] = []
    for start, end, article, clause, point in raw_mentions:
        next_starts = [other[0] for other in raw_mentions if other[0] > start]
        next_start = min(next_starts) if next_starts else len(text) + 1
        after = [
            doc
            for doc in documents
            if end <= doc[0] < next_start and doc[0] - end <= 120
        ]
        if after:
            document: str | None = after[0][2]
        else:
            before = [
                doc for doc in documents if doc[1] <= start and start - doc[1] <= 120
            ]
            document = before[-1][2] if before else None
        mentions.append(
            _LocatorMention(
                article=article, clause=clause, point=point, document=document
            )
        )
    return mentions


def _uid_matches_mention(parsed: _ParsedUid, mention: _LocatorMention) -> bool:
    if _normalize_value(parsed.article) != _normalize_value(mention.article):
        return False
    if mention.clause is not None:
        if parsed.clause is None or _normalize_value(parsed.clause) != _normalize_value(
            mention.clause
        ):
            return False
    if mention.point is not None:
        if parsed.point is None or _normalize_value(parsed.point) != _normalize_value(
            mention.point
        ):
            return False
    if mention.document is not None:
        if _normalize_document(parsed.document) != _normalize_document(
            mention.document
        ):
            return False
    return True


def _uid_matches_mention_exact(parsed: _ParsedUid, mention: _LocatorMention) -> bool:
    if _normalize_value(parsed.article) != _normalize_value(mention.article):
        return False
    if mention.document is not None and _normalize_document(
        parsed.document
    ) != _normalize_document(mention.document):
        return False
    if mention.point is not None:
        if parsed.point is None or _normalize_value(parsed.point) != _normalize_value(
            mention.point
        ):
            return False
        if mention.clause is not None:
            if parsed.clause is None or _normalize_value(
                parsed.clause
            ) != _normalize_value(mention.clause):
                return False
        return True
    if mention.clause is not None:
        if parsed.clause is None or _normalize_value(parsed.clause) != _normalize_value(
            mention.clause
        ):
            return False
        return parsed.point is None
    return parsed.clause is None and parsed.point is None


def _mentions_match_exact(
    quote_mention: _LocatorMention, claim_mention: _LocatorMention
) -> bool:
    if _normalize_value(quote_mention.article) != _normalize_value(
        claim_mention.article
    ):
        return False
    if claim_mention.document is not None:
        if quote_mention.document is None:
            return False
        if _normalize_document(quote_mention.document) != _normalize_document(
            claim_mention.document
        ):
            return False
    if claim_mention.point is not None:
        if quote_mention.point is None or _normalize_value(
            quote_mention.point
        ) != _normalize_value(claim_mention.point):
            return False
        if claim_mention.clause is not None:
            if quote_mention.clause is None or _normalize_value(
                quote_mention.clause
            ) != _normalize_value(claim_mention.clause):
                return False
        return True
    if claim_mention.clause is not None:
        if quote_mention.clause is None or _normalize_value(
            quote_mention.clause
        ) != _normalize_value(claim_mention.clause):
            return False
        return quote_mention.point is None
    return quote_mention.clause is None and quote_mention.point is None


def _is_ancestor(ancestor: _ParsedUid, descendant: _ParsedUid) -> bool:
    if _normalize_document(ancestor.document) != _normalize_document(
        descendant.document
    ):
        return False
    if _normalize_value(ancestor.article) != _normalize_value(descendant.article):
        return False
    if ancestor.point is not None:
        return False
    if ancestor.clause is not None:
        return descendant.clause is not None and _normalize_value(
            ancestor.clause
        ) == _normalize_value(descendant.clause)
    return True


def _relation_touches_evidence(
    relation: AmendmentRelation,
    cited_uids: set[str],
    cited_parsed: Collection[_ParsedUid],
) -> bool:
    if relation.amending_uid in cited_uids or relation.amended_uid in cited_uids:
        return True
    if relation.scope != "via_parent":
        return False
    amended_parsed = _parse_uid(relation.amended_uid)
    if amended_parsed is None:
        return False
    return any(_is_ancestor(amended_parsed, parsed) for parsed in cited_parsed)


def _relation_type_matches(claim_norm: str, relation_type: str) -> bool:
    relation_norm = _normalize_text(relation_type)
    checks = [
        any(term in relation_norm for term in group)
        for group in _AMENDMENT_TYPE_GROUPS
        if any(term in claim_norm for term in group)
    ]
    return bool(checks) and all(checks)


def _has_positive_amendment_term(claim_norm: str, segment_norm: str) -> bool:
    """Require each claimed amendment group to appear un-negated in this clause."""
    active_groups = [
        group
        for group in _AMENDMENT_TYPE_GROUPS
        if any(term in claim_norm for term in group)
    ]
    if not active_groups:
        return False
    for group in active_groups:
        occurrences = [
            match.start()
            for term in group
            for match in re.finditer(re.escape(term), segment_norm)
        ]
        if not occurrences:
            return False
        if any(
            _NEGATED_AMENDMENT_PREFIX_RE.search(segment_norm[:start])
            for start in occurrences
        ):
            return False
    return True


_SNIPPET_MAX_CHARS = 800
_TRANSITION_PATTERNS = tuple(
    re.compile(
        r"\b" + r"\s+".join(re.escape(word) for word in term.split()) + r"\b",
        re.IGNORECASE | re.UNICODE,
    )
    for term in _TRANSITION_TERMS
)
_DATE_PATTERNS = (_ISO_DATE_RE, _NUMERIC_DATE_RE, _WORD_DATE_RE, _MONTH_YEAR_RE)


def _temporal_match_span(text: str) -> tuple[int, int] | None:
    spans: list[tuple[int, int]] = []
    for pattern in (*_DATE_PATTERNS, *_TRANSITION_PATTERNS):
        match = pattern.search(text)
        if match is not None:
            spans.append(match.span())
    if not spans:
        return None
    return min(spans, key=lambda span: span[0])


def temporal_snippets(text: str) -> list[str]:
    """Return sentence/clause snippets containing dates or transition terms."""
    snippets: list[str] = []
    for part in _CONTEXT_SNIPPET_RE.split(text):
        cleaned = part.strip()
        if not cleaned:
            continue
        normalized = _normalize_text(cleaned)
        if not (
            _extract_dates(cleaned)
            or any(term in normalized for term in _TRANSITION_TERMS)
        ):
            continue
        if len(cleaned) > _SNIPPET_MAX_CHARS:
            span = _temporal_match_span(cleaned)
            if span is not None:
                half = _SNIPPET_MAX_CHARS // 2
                start = max(0, span[0] - half)
                end = min(len(cleaned), start + _SNIPPET_MAX_CHARS)
                start = max(0, end - _SNIPPET_MAX_CHARS)
                cleaned = cleaned[start:end].strip()
                if not cleaned:
                    continue
        snippets.append(cleaned)
    return snippets


def _relation_amended_matches_mention(
    relation: AmendmentRelation, mention: _LocatorMention
) -> bool:
    parsed = _parse_uid(relation.amended_uid)
    if parsed is None:
        return False
    if relation.scope == "direct":
        return _uid_matches_mention_exact(parsed, mention)
    if relation.scope == "via_parent":
        if _uid_matches_mention_exact(parsed, mention):
            return True
        if parsed.point is not None:
            return False
        return _mention_within_parsed(parsed, mention)
    return False


def _relation_amending_matches_mention(
    relation: AmendmentRelation, mention: _LocatorMention
) -> bool:
    parsed = _parse_uid(relation.amending_uid)
    return parsed is not None and _uid_matches_mention(parsed, mention)


def _is_repeal_or_replace_type(relation_type: str) -> bool:
    relation_norm = _normalize_text(relation_type)
    return any(term in relation_norm for term in ("bãi bỏ", "hủy bỏ", "thay thế"))


def _mention_within_parsed(parsed: _ParsedUid, mention: _LocatorMention) -> bool:
    if _normalize_value(parsed.article) != _normalize_value(mention.article):
        return False
    if mention.document is not None and _normalize_document(
        parsed.document
    ) != _normalize_document(mention.document):
        return False
    if parsed.clause is not None:
        if mention.clause is None or _normalize_value(
            parsed.clause
        ) != _normalize_value(mention.clause):
            return False
    return True


def _content_amendment_bindings(
    claim_norm: str,
    mentions: Sequence[_LocatorMention],
    cited: Sequence[Evidence],
    parsed_by_id: dict[str, _ParsedUid],
) -> list[tuple[list[_LocatorMention], list[_LocatorMention]]]:
    if not any(term in claim_norm for term in _AMENDMENT_TERMS):
        return []
    bindings: list[tuple[list[_LocatorMention], list[_LocatorMention]]] = []
    for evidence in cited:
        parsed_evidence = parsed_by_id.get(evidence.evidence_id)
        if parsed_evidence is None:
            continue
        if not any(
            _uid_matches_mention_exact(parsed_evidence, mention) for mention in mentions
        ):
            continue
        target_mentions = [
            mention
            for mention in mentions
            if not _uid_matches_mention(parsed_evidence, mention)
        ]
        if not target_mentions:
            continue
        relevant_quote_mentions: list[_LocatorMention] = []
        for segment in _EVIDENCE_SEGMENT_RE.split(evidence.quote):
            segment = segment.strip()
            if not segment:
                continue
            segment_norm = _normalize_text(segment)
            if not _has_positive_amendment_term(claim_norm, segment_norm):
                continue
            relevant_quote_mentions.extend(_extract_locator_mentions(segment))
        if not relevant_quote_mentions:
            continue
        if not all(
            any(
                _mentions_match_exact(quote_mention, target)
                for quote_mention in relevant_quote_mentions
            )
            for target in target_mentions
        ):
            continue
        bindings.append((target_mentions, relevant_quote_mentions))
    return bindings


def _content_amendment_fallback_satisfies(
    claim_norm: str,
    mentions: Sequence[_LocatorMention],
    cited: Sequence[Evidence],
    parsed_by_id: dict[str, _ParsedUid],
) -> bool:
    for target_mentions, quote_mentions in _content_amendment_bindings(
        claim_norm, mentions, cited, parsed_by_id
    ):
        if all(
            any(
                _mentions_match_exact(quote_mention, target)
                for quote_mention in quote_mentions
            )
            for target in target_mentions
        ):
            return True
    return False


def _check_amendments(
    *,
    claim_norm: str,
    claim_index: int,
    mentions: Sequence[_LocatorMention],
    cited: Sequence[Evidence],
    cited_uids: set[str],
    parsed_by_id: dict[str, _ParsedUid],
    relations: Sequence[AmendmentRelation],
    add: Callable[[str, int, str | None], None],
) -> None:
    if not any(term in claim_norm for term in _AMENDMENT_TERMS):
        return
    involved = [
        relation
        for relation in relations
        if _relation_touches_evidence(relation, cited_uids, parsed_by_id.values())
    ]
    if not involved:
        if _content_amendment_fallback_satisfies(
            claim_norm, mentions, cited, parsed_by_id
        ):
            return
        add("amendment_relation_missing", claim_index, None)
        return
    target_mentions = [
        mention
        for mention in mentions
        if not any(
            _relation_amending_matches_mention(relation, mention)
            for relation in involved
        )
    ]
    if not target_mentions:
        add("amendment_target_mismatch", claim_index, None)
        return
    target_unmatched = False
    type_mismatch = False
    for mention in target_mentions:
        matching_relations = [
            relation
            for relation in involved
            if relation.scope in {"direct", "via_parent"}
            and _relation_amended_matches_mention(relation, mention)
        ]
        if not matching_relations:
            target_unmatched = True
            continue
        if not any(
            _relation_type_matches(claim_norm, relation.relation_type)
            for relation in matching_relations
        ):
            type_mismatch = True
    if target_unmatched:
        add("amendment_target_mismatch", claim_index, None)
    elif type_mismatch:
        add("amendment_type_mismatch", claim_index, None)


def _evidence_text(evidence: Sequence[Evidence]) -> str:
    return _normalize_text(" ".join(item.quote for item in evidence))


def _extract_amounts(text: str) -> set[Decimal]:
    amounts: set[Decimal] = set()
    for match in _RANGE_AMOUNT_RE.finditer(text):
        low_scale = match.group("low_scale")
        low_unit = match.group("low_unit")
        high_scale = match.group("high_scale")
        high_unit = match.group("high_unit")
        if not any((low_scale, low_unit, high_scale, high_unit)):
            continue
        if low_scale is None and low_unit is None:
            low_scale = high_scale
        if high_scale is None and high_unit is None:
            high_scale = low_scale
        low_value = _parse_decimal(match.group("low_number"))
        high_value = _parse_decimal(match.group("high_number"))
        if low_value is None or high_value is None:
            continue
        if low_scale is not None:
            low_value *= _AMOUNT_SCALES[low_scale.casefold()]
        if high_scale is not None:
            high_value *= _AMOUNT_SCALES[high_scale.casefold()]
        amounts.update((low_value, high_value))
    for match in _AMOUNT_RE.finditer(text):
        scale = match.group("scale")
        unit = match.group("unit")
        if scale is None and unit is None:
            continue
        value = _parse_decimal(match.group("number"))
        if value is None:
            continue
        if scale is not None:
            value *= _AMOUNT_SCALES[scale.casefold()]
        amounts.add(value)
    return amounts


def _parse_decimal(raw: str) -> Decimal | None:
    text = re.sub(r"\s+", "", raw)
    if "." in text and "," in text:
        if text.rfind(",") > text.rfind("."):
            text = text.replace(".", "").replace(",", ".")
        else:
            text = text.replace(",", "")
    elif "," in text:
        if re.fullmatch(r"\d{1,3}(?:,\d{3})+", text):
            text = text.replace(",", "")
        else:
            text = text.replace(",", ".")
    elif "." in text and re.fullmatch(r"\d{1,3}(?:\.\d{3})+", text):
        text = text.replace(".", "")
    try:
        return Decimal(text)
    except InvalidOperation:
        return None


def _check_amounts(
    claim_text: str,
    cited: Sequence[Evidence],
    claim_index: int,
    add: Callable[[str, int, str | None], None],
) -> None:
    claim_amounts = _extract_amounts(claim_text)
    if not claim_amounts:
        return
    evidence_amounts: set[Decimal] = set()
    for item in cited:
        evidence_amounts |= _extract_amounts(item.quote)
    if not claim_amounts <= evidence_amounts:
        add("amount_mismatch", claim_index, None)


def _extract_dates(text: str) -> set[str]:
    tokens: set[str] = set()

    def add_date(day: int, month: int, year: int) -> None:
        if not (1 <= day <= 31 and 1 <= month <= 12 and 1000 <= year <= 9999):
            return
        tokens.add(f"{day:02d}/{month:02d}/{year}")
        tokens.add(f"month:{month:02d}/{year}")

    for match in _ISO_DATE_RE.finditer(text):
        add_date(int(match.group(3)), int(match.group(2)), int(match.group(1)))
    for match in _NUMERIC_DATE_RE.finditer(text):
        add_date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
    for match in _WORD_DATE_RE.finditer(text):
        add_date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
    for match in _MONTH_YEAR_RE.finditer(text):
        month = int(match.group(1))
        year = int(match.group(2))
        if 1 <= month <= 12 and 1000 <= year <= 9999:
            tokens.add(f"month:{month:02d}/{year}")
    return tokens


def _check_dates(
    question: str,
    claim: Claim,
    cited: Sequence[Evidence],
    claim_index: int,
    add: Callable[[str, int, str | None], None],
) -> None:
    claim_dates = _extract_dates(claim.text)
    if not claim_dates:
        return
    allowed = _extract_dates(question)
    for item in cited:
        allowed |= _extract_dates(item.quote)
        if item.effective_date:
            allowed |= _extract_dates(item.effective_date)
        if item.expire_date:
            allowed |= _extract_dates(item.expire_date)
    if not claim_dates <= allowed:
        add("date_mismatch", claim_index, None)


def _temporal_requirement(
    question: str, claim_norm: str, claim_text: str
) -> str | None:
    has_date = bool(_extract_dates(claim_text))
    has_transition_trigger = any(
        term in claim_norm for term in _TRANSITION_CLAIM_TRIGGERS
    )
    has_effect = "hiệu lực" in claim_norm
    has_behavior_conclusion = any(
        term in claim_norm for term in _BEHAVIOR_CONCLUSION_TERMS
    )
    question_norm = _normalize_text(question)
    question_temporal_context = bool(_extract_dates(question)) or any(
        term in question_norm for term in _TRANSITION_CLAIM_TRIGGERS
    )
    if has_transition_trigger:
        return "effect_transition"
    if has_date and has_behavior_conclusion:
        return "effect_transition"
    if question_temporal_context and has_behavior_conclusion:
        return "effect_transition"
    if has_date and has_effect:
        return "effect"
    if has_effect and any(
        term in claim_norm
        for term in ("từ ngày", "hiệu lực thi hành", "có hiệu lực từ")
    ):
        return "effect"
    return None


def _check_temporal_basis(
    question: str,
    claim_norm: str,
    claim_text: str,
    cited: Sequence[Evidence],
    claim_index: int,
    add: Callable[[str, int, str | None], None],
) -> None:
    requirement = _temporal_requirement(question, claim_norm, claim_text)
    if requirement is None:
        return
    evidence_norm = _evidence_text(cited)
    has_effect = any(term in evidence_norm for term in _EFFECT_TERMS)
    has_transition = any(term in evidence_norm for term in _TRANSITION_TERMS)
    if not has_effect or (requirement == "effect_transition" and not has_transition):
        add("temporal_basis_missing", claim_index, None)


def _subject_families(text: str) -> set[str]:
    families: set[str] = set()
    for family, pattern in _SUBJECT_PATTERNS.items():
        if pattern.search(text):
            families.add(family)
    return families


def _split_claim_segments(claim_text: str) -> list[str]:
    fragments: list[str] = []
    for boundary_part in _CLAIM_BOUNDARY_RE.split(claim_text):
        for comma_part in _CLAIM_COMMA_SPLIT_RE.split(boundary_part):
            for fragment in _CLAIM_COORDINATION_SPLIT_RE.split(comma_part):
                cleaned = fragment.strip()
                if cleaned:
                    fragments.append(cleaned)
    segments: list[tuple[str, set[str], set[Decimal]]] = []
    for fragment in fragments:
        families = _subject_families(fragment)
        amounts = _extract_amounts(fragment)
        if not segments:
            segments.append((fragment, families, amounts))
            continue
        current_text, current_families, current_amounts = segments[-1]
        current_complete = bool(current_families and current_amounts)
        fragment_complete = bool(families and amounts)
        if current_complete and fragment_complete:
            segments.append((fragment, families, amounts))
        else:
            segments[-1] = (
                f"{current_text} {fragment}".strip(),
                current_families | families,
                current_amounts | amounts,
            )
    return [text for text, _, _ in segments]


def _check_subjects(
    claim_text: str,
    cited: Sequence[Evidence],
    claim_index: int,
    add: Callable[[str, int, str | None], None],
) -> None:
    claim_families = _subject_families(claim_text)
    if not claim_families:
        return
    claim_amounts = _extract_amounts(claim_text)
    if not claim_amounts:
        return
    quote_data = [
        (_subject_families(item.quote), _extract_amounts(item.quote)) for item in cited
    ]
    evidence_families: set[str] = set()
    for families, _ in quote_data:
        evidence_families |= families
    if not claim_families <= evidence_families:
        add("subject_mismatch", claim_index, None)
    for segment in _split_claim_segments(claim_text):
        segment_families = _subject_families(segment)
        segment_amounts = _extract_amounts(segment)
        if not segment_families or not segment_amounts:
            continue
        family_association_missing = any(
            not any(
                family in families and bool(amounts & segment_amounts)
                for families, amounts in quote_data
            )
            for family in segment_families
        )
        amount_association_missing = any(
            not any(
                bool(families & segment_families) and amount in amounts
                for families, amounts in quote_data
            )
            for amount in segment_amounts
        )
        if family_association_missing or amount_association_missing:
            add("subject_amount_mismatch", claim_index, None)


def _check_contradictions(
    *,
    claim_norm: str,
    claim_index: int,
    cited: Sequence[Evidence],
    cited_uids: set[str],
    relations: Sequence[AmendmentRelation],
    mentions: Sequence[_LocatorMention],
    parsed_by_id: dict[str, _ParsedUid],
    add: Callable[[str, int, str | None], None],
) -> None:
    active_claim = any(term in claim_norm for term in _ACTIVE_STATUS_TERMS) and not any(
        term in claim_norm for term in _INACTIVE_STATUS_TERMS
    )
    inactive_claim = any(term in claim_norm for term in _INACTIVE_STATUS_TERMS)
    statuses = [
        _normalize_text(item.status)
        for item in cited
        if item.status is not None and item.status.strip()
    ]
    if mentions:
        scoped_statuses = [
            _normalize_text(item.status)
            for item in cited
            if item.status is not None
            and item.status.strip()
            and parsed_by_id.get(item.evidence_id) is not None
            and any(
                _uid_matches_mention_exact(parsed_by_id[item.evidence_id], mention)
                for mention in mentions
            )
        ]
    else:
        scoped_statuses = statuses
    connected_relations = [
        relation
        for relation in relations
        if _relation_touches_evidence(relation, cited_uids, parsed_by_id.values())
    ]
    repeal_targets_claim = False
    for relation in connected_relations:
        if not _is_repeal_or_replace_type(relation.relation_type):
            continue
        if mentions:
            if any(
                _relation_amended_matches_mention(relation, mention)
                for mention in mentions
            ):
                repeal_targets_claim = True
                break
        elif relation.amended_uid in cited_uids:
            repeal_targets_claim = True
            break
    if active_claim and (
        any(
            any(term in status for term in _INACTIVE_STATUS_TERMS)
            for status in scoped_statuses
        )
        or repeal_targets_claim
    ):
        add("contradiction_detected", claim_index, None)
        return
    if (
        inactive_claim
        and scoped_statuses
        and all(
            any(term in status for term in _ACTIVE_STATUS_TERMS)
            for status in scoped_statuses
        )
    ):
        if not repeal_targets_claim:
            add("contradiction_detected", claim_index, None)
            return
    quotes = _evidence_text(cited)
    if active_claim:
        status_active = any(
            any(term in status for term in _ACTIVE_STATUS_TERMS)
            for status in scoped_statuses
        )
        if not status_active and "hiệu lực" not in quotes:
            add("effect_basis_missing", claim_index, None)
    if inactive_claim:
        status_inactive = any(
            any(term in status for term in _INACTIVE_STATUS_TERMS)
            for status in scoped_statuses
        )
        quote_inactive = False
        for item in cited:
            quote_norm = _normalize_text(item.quote)
            if not any(
                term in quote_norm
                for term in (
                    "hết hiệu lực",
                    "không còn hiệu lực",
                    "bị thay thế",
                    "bị bãi bỏ",
                    "bãi bỏ",
                    "hủy bỏ",
                )
            ):
                continue
            if not mentions:
                quote_inactive = True
                break
            parsed_item = parsed_by_id.get(item.evidence_id)
            if parsed_item is not None and any(
                _uid_matches_mention_exact(parsed_item, mention) for mention in mentions
            ):
                quote_inactive = True
                break
            quote_mentions = _extract_locator_mentions(item.quote)
            if any(
                _mentions_match_exact(quote_mention, mention)
                for quote_mention in quote_mentions
                for mention in mentions
            ):
                quote_inactive = True
                break
        if not (status_inactive or quote_inactive or repeal_targets_claim):
            add("effect_basis_missing", claim_index, None)


__all__ = [
    "EvidenceSource",
    "SemanticVerdict",
    "UnsupportedVerdictError",
    "ValidationIssue",
    "Verdict",
    "VerificationFormatError",
    "parse_verification_response",
    "restrict_supported_claim",
    "temporal_snippets",
    "validate_claims",
]
