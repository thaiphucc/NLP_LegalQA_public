"""Reviewed applicability rules and conservative interval resolution."""

from __future__ import annotations

import json
import re
import unicodedata
import uuid
from dataclasses import asdict, dataclass
from datetime import date, datetime
from typing import Any, Iterable

from legal_scraper.national.evidence import Citation, citation_for
from legal_scraper.national.identity import normalize_document_number
from legal_scraper.national.source import parse_issue_date
from legal_scraper.national.store import NationalStore


RULE_KINDS = {
    "base",
    "transitional",
    "repeal",
    "suspend",
    "amend",
    "replace",
    "supplement",
    "exception",
}
TARGET_SCOPES = {"document", "article", "clause", "point", "unknown"}


@dataclass(frozen=True)
class Decision:
    status: str
    applicable: bool | None = None
    reason: str | None = None
    answer: str | None = None
    citations: tuple[Citation, ...] = ()
    missing_fields: tuple[str, ...] = ()
    basis: tuple[dict[str, Any], ...] = ()
    as_of: date | None = None
    jurisdiction: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["citations"] = [citation.to_dict() for citation in self.citations]
        return payload


def register_rule(
    store: NationalStore,
    *,
    revision_id: str,
    span_id: str,
    rule_kind: str,
    target_scope: str,
    document_id: str | None = None,
    target_document_number: str | None = None,
    target_article: str | None = None,
    target_clause: str | None = None,
    target_point: str | None = None,
    valid_from: date | None = None,
    valid_to: date | None = None,
    verified_until: date | None = None,
    region_codes: Iterable[str] = (),
    central: bool = True,
    object_scope: str | None = None,
    exceptions: Iterable[str] = (),
    applies: bool = True,
    effective_date_basis: str | None = None,
    review_status: str = "pending_review",
    target_document_id: str | None = None,
    target_revision_id: str | None = None,
    target_span_id: str | None = None,
    now: datetime | None = None,
) -> str:
    if rule_kind not in RULE_KINDS:
        raise ValueError(f"unknown rule kind: {rule_kind}")
    if target_scope not in TARGET_SCOPES:
        raise ValueError(f"unknown target scope: {target_scope}")
    if valid_from is not None and valid_to is not None and valid_to <= valid_from:
        raise ValueError("valid_to must be after valid_from (half-open interval)")
    rule_id = "rule_" + uuid.uuid4().hex
    store.save_applicability_rule(
        {
            "rule_id": rule_id,
            "document_id": document_id,
            "revision_id": revision_id,
            "span_id": span_id,
            "rule_kind": rule_kind,
            "target_scope": target_scope,
            "target_document_number": target_document_number,
            "target_article": target_article,
            "target_clause": target_clause,
            "target_point": target_point,
            "valid_from": valid_from,
            "valid_to": valid_to,
            "verified_until": verified_until,
            "region_codes": list(region_codes),
            "central": central,
            "object_scope": object_scope,
            "exceptions": list(exceptions),
            "applies": applies,
            "effective_date_basis": effective_date_basis,
            "review_status": review_status,
            "target_document_id": target_document_id,
            "target_revision_id": target_revision_id,
            "target_span_id": target_span_id,
        },
        now=now,
    )
    return rule_id


def approve_rule(
    store: NationalStore,
    rule_id: str,
    *,
    source_approved_by: str = "maintainer",
    source_basis: str = "source location checked",
    legal_approved_by: str = "independent legal reviewer",
    legal_basis: str = "independent legal review",
    scope: dict[str, Any] | None = None,
    target_key: str | None = None,
    now: datetime | None = None,
) -> tuple[str, str]:
    rule = store.get_applicability_rule(rule_id)
    if rule is None:
        raise ValueError(f"unknown applicability rule: {rule_id}")
    resolved_target_key = target_key or (
        f"{rule['target_scope']}:{rule.get('target_document_number') or ''}:"
        f"{rule.get('target_article') or ''}:{rule.get('target_clause') or ''}:"
        f"{rule.get('target_point') or ''}"
    )
    scope_payload = scope or {
        "rule_kind": rule["rule_kind"],
        "target_scope": rule["target_scope"],
    }
    common = {
        "rule_id": rule_id,
        "document_id": rule.get("document_id"),
        "revision_id": rule["revision_id"],
        "span_id": rule["span_id"],
        "decision": "approved",
        "scope": scope_payload,
        "target_key": resolved_target_key,
        "target_document_number": rule.get("target_document_number"),
        "change_type": rule["rule_kind"],
        "effective_date": rule.get("valid_from"),
        "now": now,
    }
    source_decision = store.record_review_decision(
        **common,
        decision_role="source_maintainer",
        approved_by=source_approved_by,
        basis=source_basis,
    )
    legal_decision = store.record_review_decision(
        **common,
        decision_role="legal_reviewer",
        approved_by=legal_approved_by,
        basis=legal_basis,
    )
    return source_decision, legal_decision


def _date_value(value: Any) -> date | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return parse_issue_date(value)


def _list_value(value: Any) -> list[str]:
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]
    if not value:
        return []
    try:
        payload = json.loads(str(value))
    except json.JSONDecodeError:
        return []
    if not isinstance(payload, list):
        return []
    return [str(item) for item in payload]


def _parse_rule(row: dict[str, Any]) -> dict[str, Any]:
    return {
        **row,
        "valid_from_date": _date_value(row.get("valid_from")),
        "valid_to_date": _date_value(row.get("valid_to")),
        "verified_until_date": _date_value(row.get("verified_until")),
        "region_codes": _list_value(row.get("region_codes_json")),
        "exceptions": _list_value(row.get("exceptions_json")),
        "central": bool(row.get("central", 1)),
        "applies": bool(row.get("applies", 1)),
    }


def _norm(text: str | None) -> str:
    if not text:
        return ""
    value = unicodedata.normalize("NFC", str(text)).casefold()
    return re.sub(r"\s+", " ", value).strip()


def _norm_admin(text: str | None) -> str:
    value = _norm(text)
    value = re.sub(r"^(?:tỉnh|thành phố|thanh pho|tp\.?|tp)\s+", "", value)
    value = value.replace("đ", "d")
    decomposed = unicodedata.normalize("NFKD", value)
    stripped = "".join(char for char in decomposed if not unicodedata.combining(char))
    return re.sub(r"\s+", " ", stripped).strip()


def _segments(path: str) -> set[str]:
    return {part.split("#", 1)[0] for part in (path or "").split("/")}


def _path_has(path: str, kind: str, label: str | None) -> bool:
    if not label:
        return True
    return f"{kind}:{str(label).casefold()}" in _segments(path)


def _path_has_exact(path: str, kind: str, label: str | None) -> bool:
    if not label:
        return False
    return f"{kind}:{str(label).casefold()}" in _segments(path)


def _target_matches(
    rule: dict[str, Any],
    evidence: Any,
    *,
    store: NationalStore | None = None,
    legal_revision_id: str | None = None,
) -> bool:
    strict = bool(
        rule.get("candidate_id")
        or rule.get("target_span_id")
        or rule.get("target_document_id")
        or rule.get("target_revision_id")
    )
    rule_target_revision = rule.get("target_revision_id")
    if rule_target_revision:
        if not legal_revision_id or str(legal_revision_id) != str(rule_target_revision):
            return False
    rule_target_span = rule.get("target_span_id")
    if rule_target_span:
        if store is None:
            return False
        target_span = store.get_span(str(rule_target_span))
        if target_span is None or str(
            target_span.get("revision_id") or ""
        ) != str(evidence.revision_id or ""):
            return False
        target_path = str(target_span.get("structural_path") or "")
        evidence_path = str(evidence.structural_path or "")
        if not target_path or (
            evidence_path != target_path
            and not evidence_path.startswith(target_path + "/")
        ):
            return False
    target_document_id = rule.get("target_document_id")
    if target_document_id:
        if str(evidence.document_id or "") != str(target_document_id):
            return False
    else:
        target_document_number = rule.get("target_document_number")
        if target_document_number:
            if normalize_document_number(target_document_number) != normalize_document_number(
                evidence.document_number
            ):
                return False
        else:
            rule_document_id = rule.get("document_id")
            if rule_document_id and evidence.document_id != rule_document_id:
                return False
            if not rule_document_id:
                return False
    scope = rule.get("target_scope")
    if scope == "unknown":
        return False
    if scope == "document":
        return True
    if strict:
        if scope == "article":
            return _path_has_exact(
                evidence.structural_path,
                "article",
                rule.get("target_article"),
            )
        if scope == "clause":
            if not _path_has_exact(
                evidence.structural_path,
                "article",
                rule.get("target_article"),
            ):
                return False
            return _path_has_exact(
                evidence.structural_path,
                "clause",
                rule.get("target_clause"),
            )
        if scope == "point":
            if not _path_has_exact(
                evidence.structural_path,
                "article",
                rule.get("target_article"),
            ):
                return False
            if rule.get("target_clause") and not _path_has_exact(
                evidence.structural_path,
                "clause",
                rule.get("target_clause"),
            ):
                return False
            return _path_has_exact(
                evidence.structural_path,
                "point",
                rule.get("target_point"),
            )
        return False
    if scope == "article":
        return _path_has(evidence.structural_path, "article", rule.get("target_article"))
    if scope == "clause":
        if rule.get("target_article") and not _path_has(
            evidence.structural_path,
            "article",
            rule.get("target_article"),
        ):
            return False
        return _path_has(evidence.structural_path, "clause", rule.get("target_clause"))
    if scope == "point":
        if rule.get("target_article") and not _path_has(
            evidence.structural_path,
            "article",
            rule.get("target_article"),
        ):
            return False
        if rule.get("target_clause") and not _path_has(
            evidence.structural_path,
            "clause",
            rule.get("target_clause"),
        ):
            return False
        return _path_has(evidence.structural_path, "point", rule.get("target_point"))
    return False


def _region_eligibility(rule: dict[str, Any], jurisdiction: str | None) -> tuple[bool, bool]:
    if rule["central"] or not rule["region_codes"]:
        return True, False
    if not jurisdiction:
        return False, True
    wanted = _norm_admin(jurisdiction)
    for code in rule["region_codes"]:
        normalized = _norm_admin(code)
        if normalized == wanted or normalized in wanted or wanted in normalized:
            return True, False
    return False, False


def _object_eligible(rule: dict[str, Any], query: str) -> bool:
    object_scope = rule.get("object_scope")
    if not object_scope:
        return True
    phrase = _norm(object_scope)
    query_norm = _norm(query)
    if phrase and phrase in query_norm:
        return True
    scope_tokens = set(re.findall(r"\w+", phrase))
    query_tokens = set(re.findall(r"\w+", query_norm))
    return bool(scope_tokens) and scope_tokens <= query_tokens


def _exceptions_match(rule: dict[str, Any], query: str) -> bool:
    query_norm = _norm(query)
    query_tokens = set(re.findall(r"\w+", query_norm))
    for exception in rule.get("exceptions") or []:
        phrase = _norm(exception)
        if not phrase:
            continue
        if phrase in query_norm:
            return True
        tokens = set(re.findall(r"\w+", phrase))
        if tokens and tokens <= query_tokens:
            return True
    return False


def _specificity(rule: dict[str, Any]) -> int:
    return {
        "point": 4,
        "clause": 3,
        "article": 2,
        "document": 1,
    }.get(str(rule.get("target_scope")), 0)


def _is_exclusion(rule: dict[str, Any]) -> bool:
    return (not rule["applies"]) or str(rule.get("rule_kind")) in {
        "repeal",
        "suspend",
        "exception",
    }


def _kind_priority(rule: dict[str, Any], exclusion: bool) -> int:
    if exclusion:
        return 10
    return {
        "transitional": 4,
        "replace": 3,
        "amend": 2,
        "supplement": 2,
        "base": 1,
    }.get(str(rule.get("rule_kind")), 1)


def _basis_entry(rule: dict[str, Any]) -> dict[str, Any]:
    return {
        "rule_id": rule["rule_id"],
        "rule_kind": rule.get("rule_kind"),
        "target_scope": rule.get("target_scope"),
        "target_document_number": rule.get("target_document_number"),
        "target_article": rule.get("target_article"),
        "target_clause": rule.get("target_clause"),
        "target_point": rule.get("target_point"),
        "valid_from": rule.get("valid_from"),
        "valid_to": rule.get("valid_to"),
        "verified_until": rule.get("verified_until"),
        "span_id": rule.get("span_id"),
    }


def _citations_for_rules(
    rules: list[dict[str, Any]],
    *,
    snapshot_id: str,
    store: NationalStore,
) -> tuple[tuple[Citation, ...], list[dict[str, Any]]] | None:
    citations: dict[str, Citation] = {}
    basis: list[dict[str, Any]] = []
    seen_rules: set[str] = set()
    for rule in rules:
        if rule["rule_id"] in seen_rules:
            continue
        seen_rules.add(rule["rule_id"])
        citation = citation_for(str(rule["span_id"]), snapshot_id, store=store)
        if citation.status != "valid":
            return None
        citations.setdefault(citation.span_id, citation)
        basis.append(_basis_entry(rule))
    if not citations:
        return None
    return tuple(citations.values()), basis


def resolve_applicability(
    question: Any,
    evidence: list[Any],
    *,
    store: NationalStore | None = None,
    snapshot_id: str | None = None,
) -> Decision:
    if store is None:
        return Decision(
            status="insufficient_evidence",
            reason="applicability_rules_not_reviewed",
        )
    as_of = getattr(question, "as_of", None)
    jurisdiction = getattr(question, "jurisdiction", None)
    query = getattr(question, "query", "") or ""
    if as_of is None:
        return Decision(
            status="needs_clarification",
            reason="missing_required_fields",
            answer="Vui lòng cung cấp ngày cần xét áp dụng (as_of).",
            missing_fields=("as_of",),
            jurisdiction=jurisdiction,
        )
    usable = [
        item
        for item in evidence
        if not item.review_required and str(item.text).strip()
    ]
    if not usable:
        return Decision(
            status="insufficient_evidence",
            reason="evidence_requires_review" if evidence else "no_evidence",
            as_of=as_of,
            jurisdiction=jurisdiction,
        )
    primary_pool = [
        item for item in usable if item.match_reason not in {"parent", "related"}
    ] or usable
    primary = sorted(primary_pool, key=lambda item: (-item.score, item.span_id))[0]
    effective_snapshot = (
        snapshot_id
        or getattr(question, "snapshot_id", None)
        or getattr(primary, "snapshot_id", None)
    )
    if not effective_snapshot:
        return Decision(
            status="insufficient_evidence",
            reason="missing_snapshot",
            as_of=as_of,
            jurisdiction=jurisdiction,
        )

    all_rules = [_parse_rule(row) for row in store.list_applicability_rules()]
    if not all_rules:
        return Decision(
            status="insufficient_evidence",
            reason="applicability_rules_not_reviewed",
            as_of=as_of,
            jurisdiction=jurisdiction,
        )
    evidence_revision_id = str(getattr(primary, "revision_id", "") or "")
    evidence_legal_revision_id = evidence_revision_id
    if evidence_revision_id:
        parsed_evidence = store.get_parsed_revision(evidence_revision_id)
        if parsed_evidence is not None:
            evidence_legal_revision_id = str(
                parsed_evidence.get("legal_revision_id") or evidence_revision_id
            )
    target_rules = [
        rule
        for rule in all_rules
        if _target_matches(
            rule,
            primary,
            store=store,
            legal_revision_id=evidence_legal_revision_id,
        )
    ]
    if not target_rules:
        return Decision(
            status="insufficient_evidence",
            reason="applicability_rules_not_reviewed",
            as_of=as_of,
            jurisdiction=jurisdiction,
        )

    if (
        any((not rule["central"]) and rule["region_codes"] for rule in target_rules)
        and not jurisdiction
    ):
        return Decision(
            status="needs_clarification",
            reason="missing_required_fields",
            answer="Văn bản có phạm vi địa bàn; vui lòng cung cấp địa bàn áp dụng.",
            missing_fields=("jurisdiction",),
            as_of=as_of,
            jurisdiction=jurisdiction,
        )

    eligible: list[tuple[dict[str, Any], bool]] = []
    future_rules: list[dict[str, Any]] = []
    expired_rules: list[dict[str, Any]] = []
    has_unreviewed = False
    has_missing_date = False
    has_missing_bound = False
    has_beyond_verified = False
    has_region_mismatch = False
    object_scoped_pending = False

    for rule in target_rules:
        region_ok, _ = _region_eligibility(rule, jurisdiction)
        if not region_ok:
            has_region_mismatch = True
            continue
        if not _object_eligible(rule, query):
            if rule.get("object_scope"):
                object_scoped_pending = True
            continue
        approved = (
            rule.get("review_status") == "approved"
            and store.is_rule_approved(str(rule["rule_id"]))
        )
        valid_from = rule["valid_from_date"]
        valid_to = rule["valid_to_date"]
        verified_until = rule["verified_until_date"]
        if not approved:
            if valid_from is None or (
                valid_from <= as_of and (valid_to is None or as_of < valid_to)
            ):
                has_unreviewed = True
            continue
        if valid_from is None:
            has_missing_date = True
            continue
        if verified_until is None:
            has_missing_bound = True
            continue
        if as_of > verified_until:
            has_beyond_verified = True
            continue
        active = valid_from <= as_of and (valid_to is None or as_of < valid_to)
        if active:
            eligible.append((rule, _is_exclusion(rule)))
        elif valid_from > as_of:
            future_rules.append(rule)
        elif valid_to is not None and valid_to <= as_of:
            expired_rules.append(rule)

    if has_unreviewed:
        return Decision(
            status="insufficient_evidence",
            reason="unreviewed_related_rule",
            as_of=as_of,
            jurisdiction=jurisdiction,
        )
    if has_missing_date:
        return Decision(
            status="insufficient_evidence",
            reason="missing_effective_date",
            as_of=as_of,
            jurisdiction=jurisdiction,
        )
    if has_missing_bound:
        return Decision(
            status="insufficient_evidence",
            reason="missing_verification_bound",
            as_of=as_of,
            jurisdiction=jurisdiction,
        )
    if has_beyond_verified:
        return Decision(
            status="insufficient_evidence",
            reason="as_of_beyond_verified_range",
            as_of=as_of,
            jurisdiction=jurisdiction,
        )

    if not eligible:
        if future_rules and expired_rules:
            return Decision(
                status="insufficient_evidence",
                reason="broken_evidence_chain",
                as_of=as_of,
                jurisdiction=jurisdiction,
            )
        conclusion_rules = future_rules or expired_rules
        if conclusion_rules:
            verified = _citations_for_rules(
                conclusion_rules,
                snapshot_id=effective_snapshot,
                store=store,
            )
            if verified is None:
                return Decision(
                    status="insufficient_evidence",
                    reason="citation_verification_failed",
                    as_of=as_of,
                    jurisdiction=jurisdiction,
                )
            citations, basis = verified
            reason = "before_effective_date" if future_rules else "after_valid_to"
            answer = f"Không áp dụng cho ngày {as_of.isoformat()}."
            return Decision(
                status="answered",
                applicable=False,
                reason=reason,
                answer=answer,
                citations=citations,
                basis=tuple(basis),
                as_of=as_of,
                jurisdiction=jurisdiction,
            )
        if object_scoped_pending:
            return Decision(
                status="needs_clarification",
                reason="missing_required_fields",
                answer="Vui lòng cung cấp đối tượng áp dụng cụ thể.",
                missing_fields=("object",),
                as_of=as_of,
                jurisdiction=jurisdiction,
            )
        if has_region_mismatch:
            return Decision(
                status="insufficient_evidence",
                reason="jurisdiction_not_covered",
                as_of=as_of,
                jurisdiction=jurisdiction,
            )
        return Decision(
            status="insufficient_evidence",
            reason="no_reviewed_rule_for_target",
            as_of=as_of,
            jurisdiction=jurisdiction,
        )

    conflict_groups: dict[tuple[date, int], set[bool]] = {}
    for rule, exclusion in eligible:
        key = (rule["valid_from_date"], _specificity(rule))
        conflict_groups.setdefault(key, set()).add(exclusion)
    if any(len(values) > 1 for values in conflict_groups.values()):
        return Decision(
            status="insufficient_evidence",
            reason="conflicting_reviewed_rules",
            as_of=as_of,
            jurisdiction=jurisdiction,
        )

    active_applicable = [rule for rule, exclusion in eligible if not exclusion]
    exception_hit = any(
        _exceptions_match(rule, query) for rule in active_applicable
    )
    winner_rule, winner_exclusion = max(
        eligible,
        key=lambda item: (
            item[0]["valid_from_date"],
            _specificity(item[0]),
            _kind_priority(item[0], item[1]),
        ),
    )

    applicable = not winner_exclusion and not exception_hit
    reason: str | None = None
    if exception_hit:
        applicable = False
        basis_rules = active_applicable or [winner_rule]
        reason = "exception_applies"
    elif winner_exclusion:
        applicable = False
        origins = active_applicable or [
            rule
            for rule in expired_rules
            if rule.get("rule_kind") == "base" and not _is_exclusion(rule)
        ]
        if not origins:
            return Decision(
                status="insufficient_evidence",
                reason="broken_evidence_chain",
                as_of=as_of,
                jurisdiction=jurisdiction,
            )
        basis_rules = origins + [winner_rule]
        winner_kind = str(winner_rule.get("rule_kind"))
        if winner_kind == "repeal":
            reason = "repealed"
        elif winner_kind == "suspend":
            reason = "suspended"
        elif winner_kind == "exception":
            reason = "exception_applies"
        else:
            reason = "not_applicable_reviewed_rule"
    else:
        basis_rules = active_applicable or [winner_rule]

    verified = _citations_for_rules(
        basis_rules,
        snapshot_id=effective_snapshot,
        store=store,
    )
    if verified is None:
        return Decision(
            status="insufficient_evidence",
            reason="citation_verification_failed",
            as_of=as_of,
            jurisdiction=jurisdiction,
        )
    citations, basis = verified
    answer_text = (
        f"Có áp dụng cho ngày {as_of.isoformat()}."
        if applicable
        else f"Không áp dụng cho ngày {as_of.isoformat()}."
    )
    return Decision(
        status="answered",
        applicable=applicable,
        reason=reason,
        answer=answer_text,
        citations=citations,
        basis=tuple(basis),
        as_of=as_of,
        jurisdiction=jurisdiction,
    )
