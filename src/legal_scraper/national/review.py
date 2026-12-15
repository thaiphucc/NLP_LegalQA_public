"""Human review queue and two-role change-candidate decisions."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
import uuid
from datetime import date, datetime, timezone
from typing import Any, Mapping

from legal_scraper.national.documents import canonical_json_bytes, load_legal_payload
from legal_scraper.national.evidence import citation_for
from legal_scraper.national.identity import normalize_document_number
from legal_scraper.national.store import (
    NationalStore,
    _decisions_approve_rule,
)


REVIEW_STATES = (
    "needs_evidence",
    "ready_for_review",
    "awaiting_second_review",
    "approved",
    "rejected",
    "superseded",
)
ROLES = {"source_maintainer", "legal_reviewer"}
DECISIONS = {"approved", "rejected", "needs_review"}
CHANGE_TYPE_TO_RULE_KIND = {
    "amends": "amend",
    "supplements": "supplement",
    "repeals": "repeal",
    "replaces": "replace",
    "suspends": "suspend",
    "transitional": "transitional",
}
PROPOSAL_REQUIRED_FIELDS = (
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
)


class ReviewError(ValueError):
    """Invalid review request, state, or proposal."""


class ReviewNotFoundError(LookupError):
    """Unknown review candidate."""


def _utc_now(now: datetime | None = None) -> str:
    value = now or datetime.now(timezone.utc)
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat()


def _normalize_person(name: str) -> str:
    value = unicodedata.normalize("NFC", str(name))
    value = re.sub(r"\s+", " ", value).strip()
    return value.casefold()


def _collapse_space(value: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(value))).strip()


def _parse_json_list(value: Any) -> list[str]:
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]
    if not value:
        return []
    try:
        payload = json.loads(str(value))
    except (TypeError, json.JSONDecodeError):
        return []
    if not isinstance(payload, list):
        return []
    return [str(item) for item in payload]


def _parse_json_object(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if not value:
        return {}
    try:
        payload = json.loads(str(value))
    except (TypeError, json.JSONDecodeError):
        return {}
    return dict(payload) if isinstance(payload, Mapping) else {}


_REVIEW_ROW_SQL = """
SELECT cc.*,
       pr.parser_version,
       pr.is_current AS parsed_is_current,
       COALESCE(pr.legal_revision_id, pr.revision_id) AS parsed_legal_revision_id,
       pr.legal_content_hash AS parsed_legal_content_hash,
       lr.document_id AS source_document_id,
       lr.document_number AS source_legal_document_number,
       lr.title AS source_title,
       lr.source AS source_name,
       lr.source_id AS source_id,
       lr.legal_content_hash AS source_legal_content_hash,
       lr.expire_date AS source_expire_date,
       lr.effect_status AS source_effect_status,
       lr.is_current AS source_legal_is_current,
       d.current_revision_id AS source_current_revision_id,
       sp.structural_path AS source_structural_path,
       sp.section_id AS source_section_id,
       sp.start_offset AS source_start_offset,
       sp.end_offset AS source_end_offset,
       sp.text AS source_span_text,
       sp.kind AS source_span_kind,
       sp.label AS source_span_label,
       sp.review_required AS source_span_review_required,
       sp.review_reason AS source_span_review_reason,
       ri.item_id AS review_item_id,
       ri.kind AS review_item_kind,
       ri.missing_fields_json AS review_item_missing_fields_json,
       ri.conflict AS review_item_conflict,
       ri.status AS review_item_status,
       ri.reason AS review_item_reason,
       ri.created_at AS review_item_created_at,
       ri.updated_at AS review_item_updated_at,
       rd.decision_id AS decision_id,
       rd.rule_id AS decision_rule_id,
       rd.candidate_id AS decision_candidate_id,
       rd.revision_id AS decision_revision_id,
       rd.span_id AS decision_span_id,
       rd.document_id AS decision_document_id,
       rd.decision_role AS decision_role,
       rd.decision AS decision_value,
       rd.approved_by AS decision_approved_by,
       rd.basis AS decision_basis,
       rd.proposal_hash AS decision_proposal_hash,
       rd.scope_json AS decision_scope_json,
       rd.target_key AS decision_target_key,
       rd.target_document_number AS decision_target_document_number,
       rd.change_type AS decision_change_type,
       rd.effective_date AS decision_effective_date,
       rd.status AS decision_status,
       rd.invalidated_at AS decision_invalidated_at,
       rd.invalidation_reason AS decision_invalidation_reason,
       rd.created_at AS decision_created_at,
       ar.rule_id AS rule_id,
       ar.document_id AS rule_document_id,
       ar.revision_id AS rule_revision_id,
       ar.span_id AS rule_span_id,
       ar.rule_kind AS rule_kind,
       ar.target_scope AS rule_target_scope,
       ar.target_document_number AS rule_target_document_number,
       ar.target_article AS rule_target_article,
       ar.target_clause AS rule_target_clause,
       ar.target_point AS rule_target_point,
       ar.target_document_id AS rule_target_document_id,
       ar.target_revision_id AS rule_target_revision_id,
       ar.target_span_id AS rule_target_span_id,
       ar.valid_from AS rule_valid_from,
       ar.valid_to AS rule_valid_to,
       ar.verified_until AS rule_verified_until,
       ar.region_codes_json AS rule_region_codes_json,
       ar.central AS rule_central,
       ar.object_scope AS rule_object_scope,
       ar.exceptions_json AS rule_exceptions_json,
       ar.applies AS rule_applies,
       ar.effective_date_basis AS rule_effective_date_basis,
       ar.review_status AS rule_review_status,
       ar.candidate_id AS rule_candidate_id,
       ar.created_at AS rule_created_at,
       ar.updated_at AS rule_updated_at
FROM change_candidates cc
JOIN parsed_revisions pr
  ON pr.revision_id = cc.source_revision_id
JOIN legal_revisions lr
  ON lr.revision_id = COALESCE(pr.legal_revision_id, pr.revision_id)
JOIN documents d
  ON d.document_id = lr.document_id
LEFT JOIN spans sp
  ON sp.span_id = cc.source_span_id
LEFT JOIN review_items ri
  ON ri.reference_id = cc.candidate_id AND ri.kind = 'change_candidate'
LEFT JOIN review_decisions rd
  ON rd.candidate_id = cc.candidate_id
LEFT JOIN applicability_rules ar
  ON ar.candidate_id = cc.candidate_id
"""

_CANDIDATE_KEYS = (
    "candidate_id",
    "source_revision_id",
    "source_span_id",
    "source_document_number",
    "change_type",
    "target_scope",
    "target_document_number",
    "target_article",
    "target_clause",
    "target_point",
    "evidence_text",
    "effective_date",
    "effective_date_basis",
    "creates_target",
    "conflict",
    "review_reason",
    "status",
    "extracted_at",
)


def _group_review_rows(rows: list[Any]) -> dict[str, dict[str, Any]]:
    entries: dict[str, dict[str, Any]] = {}
    for raw_row in rows:
        row = dict(raw_row)
        candidate_id = str(row["candidate_id"])
        entry = entries.get(candidate_id)
        if entry is None:
            candidate = {key: row.get(key) for key in _CANDIDATE_KEYS}
            candidate["creates_target"] = bool(candidate.get("creates_target"))
            candidate["conflict"] = bool(candidate.get("conflict"))
            entry = {
                "candidate": candidate,
                "source": {
                    "document_id": row.get("source_document_id"),
                    "legal_revision_id": row.get("parsed_legal_revision_id"),
                    "current_revision_id": row.get("source_current_revision_id"),
                    "parser_version": row.get("parser_version"),
                    "parsed_is_current": bool(row.get("parsed_is_current")),
                    "legal_is_current": bool(row.get("source_legal_is_current")),
                    "source": row.get("source_name"),
                    "source_id": row.get("source_id"),
                    "document_number": row.get("source_legal_document_number"),
                    "title": row.get("source_title"),
                    "legal_content_hash": row.get("source_legal_content_hash"),
                    "expire_date": row.get("source_expire_date"),
                    "effect_status": row.get("source_effect_status"),
                    "span_id": row.get("source_span_id"),
                    "span_text": row.get("source_span_text"),
                    "structural_path": row.get("source_structural_path"),
                    "section_id": row.get("source_section_id"),
                    "start_offset": row.get("source_start_offset"),
                    "end_offset": row.get("source_end_offset"),
                    "span_kind": row.get("source_span_kind"),
                    "span_label": row.get("source_span_label"),
                    "span_review_required": bool(row.get("source_span_review_required") or 0),
                    "span_review_reason": row.get("source_span_review_reason"),
                },
                "review_items": {},
                "decisions": {},
                "rule": None,
                "row": row,
            }
            entries[candidate_id] = entry
        elif entry["candidate"]["evidence_text"] is None:
            entry["candidate"]["evidence_text"] = row.get("evidence_text")

        if row.get("review_item_id"):
            item_id = str(row["review_item_id"])
            entry["review_items"].setdefault(
                item_id,
                {
                    "item_id": item_id,
                    "kind": row.get("review_item_kind"),
                    "missing_fields": _parse_json_list(
                        row.get("review_item_missing_fields_json")
                    ),
                    "conflict": bool(row.get("review_item_conflict") or 0),
                    "status": row.get("review_item_status"),
                    "reason": row.get("review_item_reason"),
                    "created_at": row.get("review_item_created_at"),
                    "updated_at": row.get("review_item_updated_at"),
                },
            )
        if row.get("decision_id"):
            decision_id = str(row["decision_id"])
            entry["decisions"].setdefault(
                decision_id,
                {
                    "decision_id": decision_id,
                    "candidate_id": row.get("decision_candidate_id"),
                    "rule_id": row.get("decision_rule_id"),
                    "document_id": row.get("decision_document_id"),
                    "revision_id": row.get("decision_revision_id"),
                    "span_id": row.get("decision_span_id"),
                    "decision_role": row.get("decision_role"),
                    "decision": row.get("decision_value"),
                    "approved_by": row.get("decision_approved_by"),
                    "basis": row.get("decision_basis"),
                    "proposal_hash": row.get("decision_proposal_hash"),
                    "scope": _parse_json_object(row.get("decision_scope_json")),
                    "target_key": row.get("decision_target_key"),
                    "target_document_number": row.get(
                        "decision_target_document_number"
                    ),
                    "change_type": row.get("decision_change_type"),
                    "effective_date": row.get("decision_effective_date"),
                    "status": row.get("decision_status"),
                    "invalidated_at": row.get("decision_invalidated_at"),
                    "invalidation_reason": row.get(
                        "decision_invalidation_reason"
                    ),
                    "created_at": row.get("decision_created_at"),
                },
            )
        if row.get("rule_id") and entry["rule"] is None:
            entry["rule"] = {
                "rule_id": row.get("rule_id"),
                "document_id": row.get("rule_document_id"),
                "revision_id": row.get("rule_revision_id"),
                "span_id": row.get("rule_span_id"),
                "rule_kind": row.get("rule_kind"),
                "target_scope": row.get("rule_target_scope"),
                "target_document_number": row.get("rule_target_document_number"),
                "target_article": row.get("rule_target_article"),
                "target_clause": row.get("rule_target_clause"),
                "target_point": row.get("rule_target_point"),
                "target_document_id": row.get("rule_target_document_id"),
                "target_revision_id": row.get("rule_target_revision_id"),
                "target_span_id": row.get("rule_target_span_id"),
                "valid_from": row.get("rule_valid_from"),
                "valid_to": row.get("rule_valid_to"),
                "verified_until": row.get("rule_verified_until"),
                "region_codes": _parse_json_list(row.get("rule_region_codes_json")),
                "central": bool(row.get("rule_central")),
                "object_scope": row.get("rule_object_scope"),
                "exceptions": _parse_json_list(row.get("rule_exceptions_json")),
                "applies": bool(row.get("rule_applies")),
                "effective_date_basis": row.get("rule_effective_date_basis"),
                "review_status": row.get("rule_review_status"),
                "candidate_id": row.get("rule_candidate_id"),
                "created_at": row.get("rule_created_at"),
                "updated_at": row.get("rule_updated_at"),
            }
    for entry in entries.values():
        entry["review_items"] = list(entry["review_items"].values())
        entry["decisions"] = list(entry["decisions"].values())
        entry["decisions"].sort(
            key=lambda item: (str(item.get("created_at") or ""), str(item["decision_id"]))
        )
    return entries


def _load_entries(
    connection: Any,
    *,
    candidate_id: str | None = None,
    current_only: bool = False,
) -> dict[str, dict[str, Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if candidate_id is not None:
        clauses.append("cc.candidate_id = ?")
        params.append(candidate_id)
    if current_only:
        clauses.append("d.current_revision_id = lr.revision_id")
        clauses.append("COALESCE(pr.legal_revision_id, pr.revision_id) = lr.revision_id")
        clauses.append("pr.is_current = 1")
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    rows = connection.execute(
        f"{_REVIEW_ROW_SQL} {where} ORDER BY cc.extracted_at, cc.candidate_id, rd.created_at, rd.decision_id, ri.item_id",
        tuple(params),
    ).fetchall()
    return _group_review_rows(rows)


def _documents_index(connection: Any) -> list[dict[str, Any]]:
    rows = connection.execute(
        """
        SELECT d.document_id, d.current_revision_id, d.normalized_number,
               d.canonical_number, lr.document_number, lr.title,
               lr.jurisdiction, lr.level, lr.source, lr.source_id,
               lr.is_current, lr.effect_status, lr.expire_date
        FROM documents d
        LEFT JOIN legal_revisions lr
          ON lr.revision_id = d.current_revision_id
        """
    ).fetchall()
    documents: list[dict[str, Any]] = []
    for raw_row in rows:
        row = dict(raw_row)
        raw_number = (
            row.get("document_number")
            or row.get("canonical_number")
            or row.get("normalized_number")
            or ""
        )
        row["normalized"] = normalize_document_number(str(raw_number))
        documents.append(row)
    return documents


def _active_parsed_revision(
    connection: Any,
    legal_revision_id: str | None,
) -> dict[str, Any] | None:
    if not legal_revision_id:
        return None
    row = connection.execute(
        """
        SELECT * FROM parsed_revisions
        WHERE COALESCE(legal_revision_id, revision_id) = ?
          AND is_current = 1
        ORDER BY parsed_at DESC, revision_id DESC
        LIMIT 1
        """,
        (legal_revision_id,),
    ).fetchone()
    return dict(row) if row is not None else None


def _span_row(connection: Any, span_id: str | None) -> dict[str, Any] | None:
    if not span_id:
        return None
    row = connection.execute(
        "SELECT * FROM spans WHERE span_id = ?",
        (span_id,),
    ).fetchone()
    return dict(row) if row is not None else None


def _path_coordinates(path: str | None) -> dict[str, str]:
    coordinates: dict[str, str] = {}
    for segment in str(path or "").split("/"):
        cleaned = segment.split("#", 1)[0]
        if ":" not in cleaned:
            continue
        kind, label = cleaned.split(":", 1)
        if kind in {"article", "clause", "point"} and kind not in coordinates:
            coordinates[kind] = label.casefold()
    return coordinates


def _candidate_target_problems(candidate: Mapping[str, Any]) -> list[str]:
    problems: list[str] = []
    scope = str(candidate.get("target_scope") or "unknown")
    if scope not in {"document", "article", "clause", "point"}:
        problems.append("missing_target_scope")
        return problems
    if scope == "document":
        if not candidate.get("target_document_number"):
            problems.append("missing_target_document")
        return problems
    if not candidate.get("target_document_number"):
        problems.append("missing_target_document")
    if scope == "article":
        if not candidate.get("target_article"):
            problems.append("missing_target_article")
    elif scope == "clause":
        if not candidate.get("target_article"):
            problems.append("missing_target_article")
        if not candidate.get("target_clause"):
            problems.append("missing_target_clause")
    elif scope == "point":
        if not candidate.get("target_article"):
            problems.append("missing_target_article")
        if not candidate.get("target_point"):
            problems.append("missing_target_point")
    return problems


def _resolve_target(
    connection: Any,
    candidate: Mapping[str, Any],
    documents: list[dict[str, Any]],
) -> dict[str, Any]:
    number = candidate.get("target_document_number")
    matches: list[dict[str, Any]] = []
    if number:
        normalized = normalize_document_number(str(number))
        matches = [
            document
            for document in documents
            if document["normalized"] and document["normalized"] == normalized
        ]
    result: dict[str, Any] = {
        "matches": [
            {
                "document_id": document["document_id"],
                "revision_id": document["current_revision_id"],
                "document_number": document.get("document_number"),
                "title": document.get("title"),
                "jurisdiction": document.get("jurisdiction"),
                "level": document.get("level"),
            }
            for document in matches
        ],
        "document": matches[0] if len(matches) == 1 else None,
        "ambiguous": len(matches) > 1,
        "not_found": bool(number) and not matches,
        "parsed_revision": None,
        "span": None,
        "span_matches": [],
    }
    if len(matches) == 1:
        document = matches[0]
        parsed = _active_parsed_revision(connection, document.get("current_revision_id"))
        result["parsed_revision"] = parsed
        if parsed is not None and candidate.get("target_scope") in {
            "article",
            "clause",
            "point",
        }:
            scope = str(candidate.get("target_scope"))
            spans = connection.execute(
                "SELECT * FROM spans WHERE revision_id = ? ORDER BY start_offset, span_id",
                (parsed["revision_id"],),
            ).fetchall()
            wanted_article = (
                str(candidate.get("target_article") or "").casefold() or None
            )
            wanted_clause = (
                str(candidate.get("target_clause") or "").casefold() or None
            )
            wanted_point = (
                str(candidate.get("target_point") or "").casefold() or None
            )
            for raw_span in spans:
                span = dict(raw_span)
                coordinates = _path_coordinates(span.get("structural_path"))
                if scope == "article":
                    if span.get("kind") != "article":
                        continue
                    if wanted_article and coordinates.get("article") != wanted_article:
                        continue
                elif scope == "clause":
                    if span.get("kind") != "clause":
                        continue
                    if wanted_clause and coordinates.get("clause") != wanted_clause:
                        continue
                    if (
                        wanted_article
                        and coordinates.get("article") != wanted_article
                    ):
                        continue
                else:
                    if span.get("kind") != "point":
                        continue
                    if wanted_point and coordinates.get("point") != wanted_point:
                        continue
                    if (
                        wanted_article
                        and coordinates.get("article") != wanted_article
                    ):
                        continue
                    if wanted_clause and coordinates.get("clause") != wanted_clause:
                        continue
                result["span_matches"].append(span)
            if len(result["span_matches"]) == 1:
                result["span"] = result["span_matches"][0]
    return result


def _source_is_expired(source: Mapping[str, Any], today: date) -> bool:
    status = str(source.get("effect_status") or "").casefold()
    if "hết hiệu lực" in status:
        return True
    expire_raw = source.get("expire_date")
    if expire_raw:
        try:
            expire = date.fromisoformat(str(expire_raw))
        except ValueError:
            return False
        if expire < today:
            return True
    return False


def _entry_is_current_pair(entry: Mapping[str, Any]) -> bool:
    source = entry["source"]
    legal_revision_id = source.get("legal_revision_id")
    return bool(
        legal_revision_id
        and source.get("current_revision_id") == legal_revision_id
        and source.get("parsed_is_current")
        and source.get("legal_is_current")
    )


def _review_item_blockers(entry: Mapping[str, Any]) -> list[str]:
    reasons: list[str] = []
    for item in entry["review_items"]:
        if str(item.get("status") or "") in {"superseded", "resolved", "rejected"}:
            continue
        for field in item.get("missing_fields") or []:
            mapping = {
                "target": "missing_target",
                "effective_date": "missing_effective_date",
                "conflict": "conflicting_changes",
            }
            reasons.append(mapping.get(str(field), str(field)))
        if item.get("reason"):
            reasons.append(str(item["reason"]))
    return reasons


def _blocking_reasons(
    connection: Any,
    entry: Mapping[str, Any],
    documents: list[dict[str, Any]],
    *,
    today: date,
) -> list[str]:
    candidate = entry["candidate"]
    source = entry["source"]
    reasons: list[str] = []
    if candidate.get("status") == "superseded":
        reasons.append("superseded")
    if not _entry_is_current_pair(entry):
        reasons.append("source_revision_not_current")
    if not source.get("span_text"):
        reasons.append("source_span_missing")
    if source.get("span_review_required"):
        reasons.append("source_span_requires_review")
    if _source_is_expired(source, today):
        reasons.append("source_expired")
    reasons.extend(_candidate_target_problems(candidate))
    review_reason = str(candidate.get("review_reason") or "")
    for part in [item.strip() for item in review_reason.split(",") if item.strip()]:
        if part in {
            "missing_target",
            "multiple_effective_dates",
            "effective_date_exception",
            "conflicting_changes",
        }:
            reasons.append(part)
        else:
            reasons.append(part)
    if candidate.get("conflict"):
        reasons.append("conflicting_changes")
    if not candidate.get("effective_date"):
        reasons.append("missing_effective_date")
    reasons.extend(_review_item_blockers(entry))

    resolution = _resolve_target(connection, candidate, documents)
    if resolution["not_found"]:
        reasons.append("target_document_not_found")
    elif resolution["ambiguous"]:
        reasons.append("target_document_ambiguous")
    elif resolution["document"] is None and candidate.get("target_scope") != "unknown":
        reasons.append("target_document_not_found")
    if resolution["document"] is not None:
        document = resolution["document"]
        if document.get("current_revision_id") is None:
            reasons.append("target_revision_missing")
        if resolution["parsed_revision"] is None and candidate.get(
            "target_scope"
        ) in {"article", "clause", "point"}:
            reasons.append("target_not_parsed")
        elif candidate.get("target_scope") in {"article", "clause", "point"}:
            matches = resolution["span_matches"]
            if not matches:
                if candidate.get("creates_target"):
                    reasons.append("new_target_unverified")
                else:
                    reasons.append("target_span_missing")
            elif len(matches) > 1:
                reasons.append("target_span_ambiguous")
            else:
                span = matches[0]
                if int(span.get("review_required") or 0):
                    reasons.append("target_span_requires_review")
                coordinates = _path_coordinates(span.get("structural_path"))
                scope = str(candidate.get("target_scope"))
                if scope == "article" and candidate.get("target_article"):
                    if coordinates.get("article") != str(
                        candidate["target_article"]
                    ).casefold():
                        reasons.append("target_coordinates_mismatch")
                elif scope == "clause":
                    if candidate.get("target_article") and coordinates.get(
                        "article"
                    ) != str(candidate["target_article"]).casefold():
                        reasons.append("target_coordinates_mismatch")
                    if candidate.get("target_clause") and coordinates.get(
                        "clause"
                    ) != str(candidate["target_clause"]).casefold():
                        reasons.append("target_coordinates_mismatch")
                elif scope == "point":
                    if candidate.get("target_article") and coordinates.get(
                        "article"
                    ) != str(candidate["target_article"]).casefold():
                        reasons.append("target_coordinates_mismatch")
                    if candidate.get("target_clause") and coordinates.get(
                        "clause"
                    ) != str(candidate["target_clause"]).casefold():
                        reasons.append("target_coordinates_mismatch")
                    if candidate.get("target_point") and coordinates.get(
                        "point"
                    ) != str(candidate["target_point"]).casefold():
                        reasons.append("target_coordinates_mismatch")
    deduped: list[str] = []
    for reason in reasons:
        if reason and reason not in deduped:
            deduped.append(reason)
    return deduped


def _compute_state(entry: Mapping[str, Any], blockers: list[str]) -> str:
    candidate = entry["candidate"]
    if (
        candidate.get("status") == "superseded"
        or not _entry_is_current_pair(entry)
    ):
        return "superseded"
    decisions = entry["decisions"]
    valid = [item for item in decisions if item.get("status") == "valid"]
    if candidate.get("status") == "rejected" or any(
        item.get("decision") == "rejected" for item in valid
    ):
        return "rejected"
    approved_votes = [
        item for item in valid if item.get("decision") == "approved"
    ]
    rule = entry.get("rule")
    if (
        rule is not None
        and str(rule.get("review_status") or "") == "approved"
        and _decisions_approve_rule(rule, decisions)
    ):
        return "approved"
    if len(approved_votes) == 1:
        return "awaiting_second_review"
    if len(approved_votes) >= 2:
        return "needs_evidence"
    if (
        candidate.get("status") == "needs_review"
        or blockers
        or any(item.get("decision") == "needs_review" for item in decisions)
    ):
        return "needs_evidence"
    return "ready_for_review"


def _serialize_list_item(
    entry: Mapping[str, Any],
    state: str,
    blockers: list[str],
) -> dict[str, Any]:
    candidate = entry["candidate"]
    source = entry["source"]
    rule = entry.get("rule")
    return {
        "candidate_id": candidate["candidate_id"],
        "state": state,
        "change_type": candidate.get("change_type"),
        "source_document_id": source.get("document_id"),
        "source_revision_id": candidate.get("source_revision_id"),
        "source_document_number": candidate.get("source_document_number"),
        "source_span_id": candidate.get("source_span_id"),
        "source_structural_path": source.get("structural_path"),
        "target_scope": candidate.get("target_scope"),
        "target_document_number": candidate.get("target_document_number"),
        "target_article": candidate.get("target_article"),
        "target_clause": candidate.get("target_clause"),
        "target_point": candidate.get("target_point"),
        "effective_date": candidate.get("effective_date"),
        "effective_date_basis": candidate.get("effective_date_basis"),
        "conflict": bool(candidate.get("conflict")),
        "review_reason": candidate.get("review_reason"),
        "blocking_reasons": blockers,
        "rule_id": rule.get("rule_id") if rule else None,
        "rule_status": rule.get("review_status") if rule else None,
        "decisions": [
            {
                "decision_id": item["decision_id"],
                "decision_role": item.get("decision_role"),
                "decision": item.get("decision"),
                "status": item.get("status"),
                "approved_by": item.get("approved_by"),
                "proposal_hash": item.get("proposal_hash"),
            }
            for item in entry["decisions"]
        ],
        "extracted_at": candidate.get("extracted_at"),
    }


def _proposal_snapshot_suggestion(
    connection: Any,
    source_revision_id: str,
    target_parsed_revision_id: str | None,
) -> str | None:
    rows = connection.execute(
        """
        SELECT s.snapshot_id, s.created_at
        FROM snapshots s
        JOIN snapshot_revisions sr ON sr.snapshot_id = s.snapshot_id
        WHERE s.status = 'ready' AND sr.revision_id = ?
        ORDER BY s.created_at DESC, s.snapshot_id DESC
        """,
        (source_revision_id,),
    ).fetchall()
    for raw_row in rows:
        row = dict(raw_row)
        if target_parsed_revision_id is None:
            return str(row["snapshot_id"])
        has_target = connection.execute(
            """
            SELECT 1 FROM snapshot_revisions
            WHERE snapshot_id = ? AND revision_id = ?
            """,
            (row["snapshot_id"], target_parsed_revision_id),
        ).fetchone()
        if has_target is not None:
            return str(row["snapshot_id"])
    return None


def _build_proposal_template(
    connection: Any,
    entry: Mapping[str, Any],
    documents: list[dict[str, Any]],
) -> dict[str, Any]:
    candidate = entry["candidate"]
    resolution = _resolve_target(connection, candidate, documents)
    document = resolution["document"]
    target_span = resolution["span"]
    parsed_revision = resolution["parsed_revision"]
    target_parsed_id = (
        str(parsed_revision["revision_id"]) if parsed_revision is not None else None
    )
    source_revision_id = str(candidate["source_revision_id"])
    snapshot_id = _proposal_snapshot_suggestion(
        connection,
        source_revision_id,
        target_parsed_id,
    )
    scope = str(candidate.get("target_scope") or "")
    return {
        "snapshot_id": snapshot_id,
        "source_revision_id": source_revision_id,
        "source_span_id": candidate.get("source_span_id"),
        "target_document_id": document["document_id"] if document else None,
        "target_revision_id": (
            document.get("current_revision_id") if document else None
        ),
        "target_scope": scope if scope in {"document", "article", "clause", "point"} else None,
        "target_span_id": target_span["span_id"] if target_span else None,
        "valid_from": candidate.get("effective_date"),
        "valid_to": None,
        "verified_until": None,
        "effective_date_basis": candidate.get("effective_date_basis"),
        "central": None,
        "region_codes": [],
        "applies": None,
        "object_scope": None,
        "exceptions": [],
        "correction_basis": None,
    }


def list_reviews(
    store: NationalStore,
    *,
    state: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> dict[str, Any]:
    if state is not None and state not in REVIEW_STATES:
        raise ReviewError(f"unknown review state: {state}")
    if limit < 1:
        raise ReviewError("limit must be >= 1")
    if offset < 0:
        raise ReviewError("offset must be >= 0")
    today = datetime.now(timezone.utc).date()
    with store._connect() as connection:
        entries = _load_entries(connection, current_only=True)
        documents = _documents_index(connection)
        counts = {name: 0 for name in REVIEW_STATES}
        rows: list[dict[str, Any]] = []
        for entry in entries.values():
            blockers = _blocking_reasons(connection, entry, documents, today=today)
            current_state = _compute_state(entry, blockers)
            counts[current_state] += 1
            if state is not None and current_state != state:
                continue
            rows.append(_serialize_list_item(entry, current_state, blockers))
    rows.sort(
        key=lambda item: (
            str(item.get("extracted_at") or ""),
            str(item["candidate_id"]),
        )
    )
    total = len(rows)
    page = rows[offset : offset + limit]
    return {
        "total": total,
        "counts": counts,
        "limit": limit,
        "offset": offset,
        "items": page,
    }


def show_review(store: NationalStore, candidate_id: str) -> dict[str, Any]:
    today = datetime.now(timezone.utc).date()
    with store._connect() as connection:
        entries = _load_entries(connection, candidate_id=candidate_id)
        if candidate_id not in entries:
            raise ReviewNotFoundError(f"unknown change candidate: {candidate_id}")
        entry = entries[candidate_id]
        documents = _documents_index(connection)
        blockers = _blocking_reasons(connection, entry, documents, today=today)
        state = _compute_state(entry, blockers)
        resolution = _resolve_target(connection, entry["candidate"], documents)
        proposal = _build_proposal_template(connection, entry, documents)
    candidate = entry["candidate"]
    source = entry["source"]
    target_span = resolution["span"]
    target_document = resolution["document"]
    parsed_revision = resolution["parsed_revision"]
    rule = entry.get("rule")
    stored_proposal = None
    stored_proposal_hash = None
    for decision in reversed(entry["decisions"]):
        if decision.get("status") == "valid" and decision.get("proposal_hash"):
            stored_proposal_hash = decision.get("proposal_hash")
            stored_proposal = decision.get("scope", {}).get("proposal")
            break
        if stored_proposal_hash is None and decision.get("proposal_hash"):
            stored_proposal_hash = decision.get("proposal_hash")
            stored_proposal = decision.get("scope", {}).get("proposal")
    return {
        "candidate_id": candidate_id,
        "state": state,
        "current_pair": _entry_is_current_pair(entry),
        "candidate": candidate,
        "source": {
            **source,
            "quote": candidate.get("evidence_text"),
            "document_number": candidate.get("source_document_number")
            or source.get("document_number"),
        },
        "target": {
            "scope": candidate.get("target_scope"),
            "document_number": candidate.get("target_document_number"),
            "article": candidate.get("target_article"),
            "clause": candidate.get("target_clause"),
            "point": candidate.get("target_point"),
            "document_id": target_document["document_id"] if target_document else None,
            "revision_id": (
                target_document.get("current_revision_id")
                if target_document
                else None
            ),
            "parsed_revision_id": (
                parsed_revision["revision_id"] if parsed_revision else None
            ),
            "span_id": target_span["span_id"] if target_span else None,
            "structural_path": (
                target_span.get("structural_path") if target_span else None
            ),
            "matches": resolution["matches"],
        },
        "blocking_reasons": blockers,
        "review_items": entry["review_items"],
        "decisions": entry["decisions"],
        "rule": rule,
        "proposal": proposal,
        "stored_proposal": stored_proposal,
        "stored_proposal_hash": stored_proposal_hash,
    }


def _parse_iso_date(value: Any, field: str, *, nullable: bool = False) -> date | None:
    if value is None:
        if nullable:
            return None
        raise ReviewError(f"proposal field {field} is required")
    if not isinstance(value, str):
        raise ReviewError(f"proposal field {field} must be an ISO date string")
    try:
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise ReviewError(f"proposal field {field} must be an ISO date") from exc
    if parsed.isoformat() != value:
        raise ReviewError(f"proposal field {field} must be an ISO date")
    return parsed


def _normalize_string_list(
    value: Any,
    field: str,
    *,
    allow_empty: bool = True,
) -> list[str]:
    if not isinstance(value, list):
        raise ReviewError(f"proposal field {field} must be a list")
    cleaned: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise ReviewError(f"proposal field {field} entries must be strings")
        text = _collapse_space(item)
        if not text:
            raise ReviewError(f"proposal field {field} entries must be non-empty")
        if text not in cleaned:
            cleaned.append(text)
    if not allow_empty and not cleaned:
        raise ReviewError(f"proposal field {field} must not be empty")
    return sorted(cleaned, key=lambda item: item.casefold())


def _validate_proposal(
    store: NationalStore,
    connection: Any,
    entry: Mapping[str, Any],
    proposal: Mapping[str, Any],
    *,
    today: date,
) -> tuple[dict[str, Any], str, dict[str, Any]]:
    if not isinstance(proposal, Mapping):
        raise ReviewError("proposal must be a JSON object")
    missing = [field for field in PROPOSAL_REQUIRED_FIELDS if field not in proposal]
    if missing:
        raise ReviewError(f"proposal missing required fields: {', '.join(missing)}")
    candidate = entry["candidate"]
    source = entry["source"]
    if not _entry_is_current_pair(entry):
        raise ReviewError("source revision is not the current legal/parse pair")
    if candidate.get("status") in {"superseded", "rejected"}:
        raise ReviewError(f"candidate cannot be approved from status {candidate.get('status')}")
    snapshot_id = proposal.get("snapshot_id")
    if not isinstance(snapshot_id, str) or not snapshot_id.strip():
        raise ReviewError("proposal field snapshot_id must be a non-empty string")
    snapshot_id = snapshot_id.strip()
    source_revision_id = proposal.get("source_revision_id")
    source_span_id = proposal.get("source_span_id")
    if source_revision_id != candidate.get("source_revision_id"):
        raise ReviewError("proposal source_revision_id does not match candidate evidence")
    if source_span_id != candidate.get("source_span_id"):
        raise ReviewError("proposal source_span_id does not match candidate evidence")
    target_document_id = proposal.get("target_document_id")
    target_revision_id = proposal.get("target_revision_id")
    if not isinstance(target_document_id, str) or not target_document_id.strip():
        raise ReviewError("proposal field target_document_id must be a non-empty string")
    if not isinstance(target_revision_id, str) or not target_revision_id.strip():
        raise ReviewError("proposal field target_revision_id must be a non-empty string")
    target_document_id = target_document_id.strip()
    target_revision_id = target_revision_id.strip()
    target_scope = proposal.get("target_scope")
    if target_scope not in {"document", "article", "clause", "point"}:
        raise ReviewError("proposal target_scope must be document, article, clause, or point")
    target_span_id = proposal.get("target_span_id")
    if target_scope == "document":
        if target_span_id is not None:
            raise ReviewError("proposal target_span_id must be null for document scope")
    else:
        if not isinstance(target_span_id, str) or not target_span_id.strip():
            raise ReviewError("proposal target_span_id is required for non-document scope")
        target_span_id = target_span_id.strip()
    valid_from = _parse_iso_date(proposal.get("valid_from"), "valid_from")
    assert valid_from is not None
    valid_to = _parse_iso_date(proposal.get("valid_to"), "valid_to", nullable=True)
    verified_until = _parse_iso_date(
        proposal.get("verified_until"),
        "verified_until",
    )
    assert verified_until is not None
    if valid_to is not None and valid_to <= valid_from:
        raise ReviewError("proposal valid_to must be after valid_from")
    if verified_until < valid_from:
        raise ReviewError("proposal verified_until must be on or after valid_from")
    effective_date_basis = proposal.get("effective_date_basis")
    if not isinstance(effective_date_basis, str) or not _collapse_space(
        effective_date_basis
    ):
        raise ReviewError("proposal effective_date_basis must be non-empty")
    effective_date_basis = _collapse_space(effective_date_basis)
    central = proposal.get("central")
    applies = proposal.get("applies")
    if not isinstance(central, bool):
        raise ReviewError("proposal central must be an explicit boolean")
    if not isinstance(applies, bool):
        raise ReviewError("proposal applies must be an explicit boolean")
    region_codes = _normalize_string_list(proposal.get("region_codes"), "region_codes")
    if central and region_codes:
        raise ReviewError("central applicability must not carry region codes")
    if not central and not region_codes:
        raise ReviewError("local applicability requires at least one region code")
    exceptions = _normalize_string_list(proposal.get("exceptions"), "exceptions")
    object_scope = proposal.get("object_scope")
    if object_scope is not None:
        if not isinstance(object_scope, str) or not _collapse_space(object_scope):
            raise ReviewError("proposal object_scope must be null or a non-empty string")
        object_scope = _collapse_space(object_scope)
    correction_basis = proposal.get("correction_basis")
    if correction_basis is not None:
        if not isinstance(correction_basis, str) or not _collapse_space(
            correction_basis
        ):
            raise ReviewError("proposal correction_basis must be null or a non-empty string")
        correction_basis = _collapse_space(correction_basis)
    change_type = str(candidate.get("change_type") or "")
    if change_type not in CHANGE_TYPE_TO_RULE_KIND:
        raise ReviewError(f"unsupported change type: {change_type}")
    rule_kind = CHANGE_TYPE_TO_RULE_KIND[change_type]
    if rule_kind in {"repeal", "suspend"} and applies is not False:
        raise ReviewError(f"{rule_kind} rules require applies=false")

    if not source.get("span_text"):
        raise ReviewError("source span is missing")
    if source.get("span_review_required"):
        raise ReviewError("source span requires review")
    if _source_is_expired(source, today):
        raise ReviewError("source revision is expired")
    source_legal_revision_id = source.get("legal_revision_id")
    legal_revision = store.get_legal_revision(str(source_legal_revision_id))
    if legal_revision is None:
        raise ReviewError("source legal revision is missing")
    try:
        legal_payload = load_legal_payload(store, str(source_legal_revision_id))
    except Exception as exc:
        raise ReviewError(f"source legal object failed integrity check: {exc}") from exc
    content_text = str(legal_payload.get("content_text") or "")
    if _collapse_space(effective_date_basis) not in _collapse_space(content_text):
        raise ReviewError(
            "effective_date_basis must quote the source legal revision verbatim"
        )

    snapshot_row = connection.execute(
        "SELECT * FROM snapshots WHERE snapshot_id = ?",
        (snapshot_id,),
    ).fetchone()
    if snapshot_row is None or str(snapshot_row["status"]) != "ready":
        raise ReviewError("proposal snapshot is missing or not ready")
    if connection.execute(
        """
        SELECT 1 FROM snapshot_revisions
        WHERE snapshot_id = ? AND revision_id = ?
        """,
        (snapshot_id, candidate.get("source_revision_id")),
    ).fetchone() is None:
        raise ReviewError("snapshot does not contain the source revision")

    citation = citation_for(
        str(candidate["source_span_id"]),
        snapshot_id,
        store=store,
    )
    if citation.status != "valid":
        raise ReviewError(
            f"source citation is not valid: {citation.review_reason or citation.status}"
        )
    if citation.quote != candidate.get("evidence_text"):
        raise ReviewError("candidate evidence quote does not match source revision")

    documents = _documents_index(connection)
    target_matches = [doc for doc in documents if doc["document_id"] == target_document_id]
    if not target_matches:
        raise ReviewError("target document does not exist")
    target_document = target_matches[0]
    target_number = str(target_document.get("document_number") or "")
    target_normalized = normalize_document_number(target_number)
    candidate_number = candidate.get("target_document_number")
    candidate_matches: list[dict[str, Any]] = []
    if candidate_number:
        candidate_normalized = normalize_document_number(str(candidate_number))
        if target_normalized != candidate_normalized:
            raise ReviewError("target document number does not match candidate evidence")
        candidate_matches = [
            document
            for document in documents
            if document["normalized"] == candidate_normalized
        ]
    if target_document.get("current_revision_id") != target_revision_id:
        raise ReviewError("target_revision_id is not the current target revision")
    if target_document.get("is_current") not in {1, True}:
        raise ReviewError("target revision is not current")
    target_legal = store.get_legal_revision(target_revision_id)
    if target_legal is None or str(target_legal.get("document_id")) != target_document_id:
        raise ReviewError("target revision does not belong to target document")
    if int(target_legal.get("is_current") or 0) != 1:
        raise ReviewError("target legal revision is not current")

    target_parsed = _active_parsed_revision(connection, target_revision_id)
    if target_parsed is None:
        raise ReviewError("target revision has no active parsed revision")
    if connection.execute(
        """
        SELECT 1 FROM snapshot_revisions
        WHERE snapshot_id = ? AND revision_id = ?
        """,
        (snapshot_id, target_parsed["revision_id"]),
    ).fetchone() is None:
        raise ReviewError("snapshot does not contain the target revision")

    derived_article: str | None = None
    derived_clause: str | None = None
    derived_point: str | None = None
    target_span: dict[str, Any] | None = None
    if target_scope != "document":
        target_span = _span_row(connection, target_span_id)
        if (
            target_span is None
            or str(target_span.get("revision_id")) != str(target_parsed["revision_id"])
        ):
            raise ReviewError("target_span_id does not exist in the target revision")
        if str(target_span.get("kind") or "") != target_scope:
            raise ReviewError("target_span_id does not match target_scope")
        if int(target_span.get("review_required") or 0):
            raise ReviewError("target span requires review")
        coordinates = _path_coordinates(target_span.get("structural_path"))
        if target_scope == "article":
            derived_article = coordinates.get("article")
            if not derived_article:
                raise ReviewError("target article span has no article coordinate")
        elif target_scope == "clause":
            derived_article = coordinates.get("article")
            derived_clause = coordinates.get("clause")
            if not derived_article or not derived_clause:
                raise ReviewError("target clause span requires article and clause coordinates")
        else:
            derived_article = coordinates.get("article")
            derived_point = coordinates.get("point")
            derived_clause = coordinates.get("clause")
            if not derived_article or not derived_point:
                raise ReviewError("target point span requires article and point coordinates")

    correction_needed: list[str] = []
    candidate_problems = _candidate_target_problems(candidate)
    correction_needed.extend(candidate_problems)
    if candidate.get("conflict"):
        correction_needed.append("conflicting_changes")
    review_reason = str(candidate.get("review_reason") or "")
    for flag in (
        "conflicting_changes",
        "multiple_effective_dates",
        "effective_date_exception",
    ):
        if flag in review_reason:
            correction_needed.append(flag)
    if not candidate_number:
        correction_needed.append("missing_target_document")
    elif len(candidate_matches) > 1:
        correction_needed.append("target_document_ambiguous")
    if candidate.get("effective_date") is None:
        correction_needed.append("missing_effective_date")
    elif str(candidate.get("effective_date")) != valid_from.isoformat():
        correction_needed.append("effective_date_changed")
    if review_reason:
        for part in [item.strip() for item in review_reason.split(",") if item.strip()]:
            if part not in {"missing_target"}:
                correction_needed.append(part)
    for item in entry["review_items"]:
        if str(item.get("status") or "") in {"superseded", "resolved", "rejected"}:
            continue
        for field in item.get("missing_fields") or []:
            correction_needed.append(str(field))

    if target_scope != "document":
        scope = str(candidate.get("target_scope") or "")
        if scope != target_scope:
            correction_needed.append("target_scope_changed")
        if scope == "article":
            if not candidate.get("target_article") or str(
                candidate.get("target_article")
            ).casefold() != derived_article:
                correction_needed.append("target_coordinates_corrected")
        elif scope == "clause":
            if not candidate.get("target_article") or str(
                candidate.get("target_article")
            ).casefold() != derived_article:
                correction_needed.append("target_coordinates_corrected")
            if not candidate.get("target_clause") or str(
                candidate.get("target_clause")
            ).casefold() != derived_clause:
                correction_needed.append("target_coordinates_corrected")
        elif scope == "point":
            if not candidate.get("target_article") or str(
                candidate.get("target_article")
            ).casefold() != derived_article:
                correction_needed.append("target_coordinates_corrected")
            if derived_clause is not None and (
                not candidate.get("target_clause")
                or str(candidate.get("target_clause")).casefold() != derived_clause
            ):
                correction_needed.append("target_coordinates_corrected")
            if not candidate.get("target_point") or str(
                candidate.get("target_point")
            ).casefold() != derived_point:
                correction_needed.append("target_coordinates_corrected")
    correction_needed = list(dict.fromkeys(correction_needed))
    if correction_needed and not correction_basis:
        raise ReviewError(
            "correction_basis is required for: " + ", ".join(correction_needed)
        )

    normalized_proposal = {
        "snapshot_id": snapshot_id,
        "source_revision_id": str(candidate["source_revision_id"]),
        "source_span_id": str(candidate["source_span_id"]),
        "target_document_id": target_document_id,
        "target_revision_id": target_revision_id,
        "target_scope": target_scope,
        "target_span_id": target_span_id,
        "valid_from": valid_from.isoformat(),
        "valid_to": valid_to.isoformat() if valid_to else None,
        "verified_until": verified_until.isoformat(),
        "effective_date_basis": effective_date_basis,
        "central": central,
        "region_codes": region_codes,
        "applies": applies,
        "object_scope": object_scope,
        "exceptions": exceptions,
        "correction_basis": correction_basis,
    }
    source_span = _span_row(connection, str(candidate["source_span_id"]))
    if source_span is None:
        raise ReviewError("source span row is missing")
    canonical_payload = {
        "candidate_id": str(candidate["candidate_id"]),
        "change_type": change_type,
        "rule_kind": rule_kind,
        "source_revision_id": str(candidate["source_revision_id"]),
        "source_span_id": str(candidate["source_span_id"]),
        "source_span_start": int(source_span.get("start_offset") or 0),
        "source_span_end": int(source_span.get("end_offset") or 0),
        "source_span_text_sha256": hashlib.sha256(
            str(source_span.get("text") or "").encode("utf-8")
        ).hexdigest(),
        "source_legal_content_hash": str(
            source.get("legal_content_hash") or ""
        ),
        **normalized_proposal,
    }
    proposal_hash = hashlib.sha256(
        canonical_json_bytes(canonical_payload)
    ).hexdigest()
    rule_fields = {
        "rule_kind": rule_kind,
        "target_scope": target_scope,
        "target_document_number": target_number or str(candidate_number or ""),
        "target_article": derived_article,
        "target_clause": derived_clause,
        "target_point": derived_point,
        "valid_from": valid_from.isoformat(),
        "valid_to": valid_to.isoformat() if valid_to else None,
        "verified_until": verified_until.isoformat(),
        "region_codes": region_codes,
        "central": central,
        "object_scope": object_scope,
        "exceptions": exceptions,
        "applies": applies,
        "effective_date_basis": effective_date_basis,
        "target_document_id": target_document_id,
        "target_revision_id": target_revision_id,
        "target_span_id": target_span_id,
    }
    return normalized_proposal, proposal_hash, rule_fields


def _entry_after_mutation(
    connection: Any,
    candidate_id: str,
    *,
    today: date,
) -> tuple[dict[str, Any], str, list[str]]:
    entries = _load_entries(connection, candidate_id=candidate_id)
    entry = entries[candidate_id]
    documents = _documents_index(connection)
    blockers = _blocking_reasons(connection, entry, documents, today=today)
    return entry, _compute_state(entry, blockers), blockers


def _decision_result(
    connection: Any,
    candidate_id: str,
    decision_row: Mapping[str, Any],
    *,
    today: date,
    replay: bool,
) -> dict[str, Any]:
    entry, state, _ = _entry_after_mutation(connection, candidate_id, today=today)
    current_decision = next(
        (
            item
            for item in entry["decisions"]
            if item["decision_id"] == decision_row["decision_id"]
        ),
        None,
    )
    rule = entry.get("rule")
    return {
        "candidate_id": candidate_id,
        "decision_id": decision_row["decision_id"],
        "role": decision_row.get("decision_role"),
        "decision": decision_row.get("decision"),
        "approved_by": current_decision.get("approved_by") if current_decision else decision_row.get("approved_by"),
        "basis": current_decision.get("basis") if current_decision else decision_row.get("basis"),
        "proposal_hash": (
            current_decision.get("proposal_hash")
            if current_decision
            else decision_row.get("proposal_hash")
        ),
        "rule_id": rule.get("rule_id") if rule else (
            current_decision.get("rule_id") if current_decision else decision_row.get("rule_id")
        ),
        "state": state,
        "replay": replay,
    }


def decide_review(
    store: NationalStore,
    candidate_id: str,
    *,
    role: str,
    decision: str,
    approved_by: str,
    basis: str,
    proposal: Mapping[str, Any] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    if role not in ROLES:
        raise ReviewError(f"unknown review role: {role}")
    if decision not in DECISIONS:
        raise ReviewError(f"unknown review decision: {decision}")
    if not isinstance(approved_by, str) or not _normalize_person(approved_by):
        raise ReviewError("approved_by must be non-empty")
    if not isinstance(basis, str) or not basis.strip():
        raise ReviewError("basis must be non-empty")
    timestamp = _utc_now(now)
    today = (now or datetime.now(timezone.utc)).astimezone(timezone.utc).date()
    cleaned_approved_by = _collapse_space(approved_by)
    cleaned_basis = _collapse_space(basis)

    with store.transaction() as connection:
        entries = _load_entries(connection, candidate_id=candidate_id)
        if candidate_id not in entries:
            raise ReviewNotFoundError(f"unknown change candidate: {candidate_id}")
        entry = entries[candidate_id]
        candidate = entry["candidate"]
        source = entry["source"]

        if decision == "needs_review":
            if (
                candidate.get("status") == "superseded"
                or not _entry_is_current_pair(entry)
            ):
                raise ReviewError("candidate is superseded")
            if candidate.get("status") == "rejected" or any(
                item.get("status") == "valid"
                and item.get("decision") == "rejected"
                for item in entry["decisions"]
            ):
                raise ReviewError("candidate is rejected and closed")
            valid_decisions = [
                item
                for item in entry["decisions"]
                if item.get("status") == "valid"
            ]
            latest_needs_review = next(
                (
                    item
                    for item in reversed(entry["decisions"])
                    if item.get("decision") == "needs_review"
                ),
                None,
            )
            if (
                latest_needs_review is not None
                and not valid_decisions
                and latest_needs_review.get("decision_role") == role
                and _normalize_person(str(latest_needs_review.get("approved_by") or ""))
                == _normalize_person(cleaned_approved_by)
                and _collapse_space(str(latest_needs_review.get("basis") or ""))
                == cleaned_basis
            ):
                return _decision_result(
                    connection,
                    candidate_id,
                    {
                        "decision_id": latest_needs_review["decision_id"],
                        "decision_role": latest_needs_review.get("decision_role"),
                        "decision": latest_needs_review.get("decision"),
                        "approved_by": latest_needs_review.get("approved_by"),
                        "basis": latest_needs_review.get("basis"),
                        "proposal_hash": latest_needs_review.get("proposal_hash"),
                        "rule_id": latest_needs_review.get("rule_id"),
                    },
                    today=today,
                    replay=True,
                )
            existing_rule = connection.execute(
                "SELECT * FROM applicability_rules WHERE candidate_id = ?",
                (candidate_id,),
            ).fetchone()
            rule_id = str(existing_rule["rule_id"]) if existing_rule is not None else None
            decision_id = store._record_review_decision_in_tx(
                connection,
                timestamp=timestamp,
                rule_id=rule_id,
                candidate_id=candidate_id,
                proposal_hash=None,
                document_id=source.get("document_id"),
                revision_id=str(candidate["source_revision_id"]),
                span_id=str(candidate["source_span_id"]),
                decision_role=role,
                decision="needs_review",
                approved_by=cleaned_approved_by,
                basis=cleaned_basis,
                scope={"existing_blockers": _blocking_reasons(
                    connection,
                    entry,
                    _documents_index(connection),
                    today=today,
                )},
                target_document_number=candidate.get("target_document_number"),
                change_type=candidate.get("change_type"),
                status="needs_review",
            )
            connection.execute(
                """
                UPDATE review_decisions
                SET status = 'needs_review', invalidated_at = ?,
                    invalidation_reason = 'review_needs_more_evidence'
                WHERE candidate_id = ? AND status = 'valid'
                """,
                (timestamp, candidate_id),
            )
            connection.execute(
                """
                UPDATE change_candidates
                SET status = 'needs_review'
                WHERE candidate_id = ?
                """,
                (candidate_id,),
            )
            if rule_id:
                connection.execute(
                    """
                    UPDATE applicability_rules
                    SET review_status = 'needs_review', updated_at = ?
                    WHERE rule_id = ?
                    """,
                    (timestamp, rule_id),
                )
            connection.execute(
                """
                UPDATE review_items
                SET status = 'pending_review', updated_at = ?
                WHERE reference_id = ? AND status IN ('resolved', 'rejected')
                """,
                (timestamp, candidate_id),
            )
            return _decision_result(
                connection,
                candidate_id,
                {
                    "decision_id": decision_id,
                    "decision_role": role,
                    "decision": "needs_review",
                    "approved_by": cleaned_approved_by,
                    "basis": cleaned_basis,
                    "proposal_hash": None,
                    "rule_id": rule_id,
                },
                today=today,
                replay=False,
            )

        existing_role = [
            item
            for item in entry["decisions"]
            if item.get("status") == "valid" and item.get("decision_role") == role
        ]
        if decision == "approved":
            if not isinstance(proposal, Mapping):
                raise ReviewError("approved decision requires a proposal JSON object")
            normalized_proposal, proposal_hash, rule_fields = _validate_proposal(
                store,
                connection,
                entry,
                proposal,
                today=today,
            )
        else:
            normalized_proposal = None
            proposal_hash = None
            rule_fields = None

        if existing_role:
            for existing in existing_role:
                if (
                    existing.get("decision") == decision
                    and _normalize_person(str(existing.get("approved_by") or ""))
                    == _normalize_person(cleaned_approved_by)
                    and _collapse_space(str(existing.get("basis") or ""))
                    == cleaned_basis
                    and (
                        decision != "approved"
                        or existing.get("proposal_hash") == proposal_hash
                    )
                ):
                    return _decision_result(
                        connection,
                        candidate_id,
                        existing,
                        today=today,
                        replay=True,
                    )
            raise ReviewError(
                f"a different valid {role} decision already exists for this candidate"
            )
        if candidate.get("status") in {"superseded", "rejected"}:
            entries_now, state_now, _ = _entry_after_mutation(
                connection,
                candidate_id,
                today=today,
            )
            if state_now == "superseded":
                raise ReviewError("candidate is superseded")
            if state_now == "rejected":
                raise ReviewError("candidate is rejected and closed")

        if decision == "approved":
            assert normalized_proposal is not None
            assert proposal_hash is not None
            assert rule_fields is not None
            other_valid = [
                item
                for item in entry["decisions"]
                if item.get("status") == "valid"
                and item.get("decision") == "approved"
                and item.get("decision_role") != role
            ]
            existing_rule = connection.execute(
                "SELECT * FROM applicability_rules WHERE candidate_id = ?",
                (candidate_id,),
            ).fetchone()
            if other_valid:
                other = other_valid[0]
                if other.get("proposal_hash") != proposal_hash:
                    raise ReviewError(
                        "proposal differs from the other reviewer's proposal"
                    )
                if (
                    _normalize_person(str(other.get("approved_by") or ""))
                    == _normalize_person(cleaned_approved_by)
                ):
                    raise ReviewError(
                        "the two approval roles must be different people"
                    )
                if existing_rule is not None:
                    rule_id = str(existing_rule["rule_id"])
                else:
                    rule_id = "rule_" + uuid.uuid4().hex
                rule_payload = {
                    "rule_id": rule_id,
                    "document_id": source.get("document_id"),
                    "revision_id": str(candidate["source_revision_id"]),
                    "span_id": str(candidate["source_span_id"]),
                    "review_status": "pending_review",
                    "candidate_id": candidate_id,
                    **rule_fields,
                }
                store._save_applicability_rule_in_tx(
                    connection,
                    rule_payload,
                    timestamp,
                )
                decision_id = store._record_review_decision_in_tx(
                    connection,
                    timestamp=timestamp,
                    rule_id=rule_id,
                    candidate_id=candidate_id,
                    proposal_hash=proposal_hash,
                    document_id=source.get("document_id"),
                    revision_id=str(candidate["source_revision_id"]),
                    span_id=str(candidate["source_span_id"]),
                    decision_role=role,
                    decision="approved",
                    approved_by=cleaned_approved_by,
                    basis=cleaned_basis,
                    scope={
                        "proposal": normalized_proposal,
                        "proposal_hash": proposal_hash,
                        "rule_kind": rule_fields["rule_kind"],
                    },
                    target_key=(
                        f"{rule_fields['target_scope']}:"
                        f"{rule_fields['target_document_number'] or ''}:"
                        f"{rule_fields['target_article'] or ''}:"
                        f"{rule_fields['target_clause'] or ''}:"
                        f"{rule_fields['target_point'] or ''}"
                    ),
                    target_document_number=rule_fields["target_document_number"],
                    change_type=rule_fields["rule_kind"],
                    effective_date=rule_fields["valid_from"],
                )
                connection.execute(
                    """
                    UPDATE review_decisions
                    SET rule_id = ?
                    WHERE candidate_id = ?
                      AND status = 'valid' AND decision = 'approved'
                    """,
                    (rule_id, candidate_id),
                )
                connection.execute(
                    """
                    UPDATE review_items
                    SET status = 'resolved', updated_at = ?
                    WHERE reference_id = ? AND status = 'pending_review'
                    """,
                    (timestamp, candidate_id),
                )
                connection.execute(
                    """
                    UPDATE change_candidates
                    SET status = 'approved'
                    WHERE candidate_id = ?
                    """,
                    (candidate_id,),
                )
                store._refresh_rule_review_status(connection, rule_id, timestamp)
                saved_rule = connection.execute(
                    "SELECT * FROM applicability_rules WHERE rule_id = ?",
                    (rule_id,),
                ).fetchone()
                saved_decisions = [
                    dict(row)
                    for row in connection.execute(
                        "SELECT * FROM review_decisions WHERE rule_id = ?",
                        (rule_id,),
                    ).fetchall()
                ]
                if saved_rule is None or not _decisions_approve_rule(
                    dict(saved_rule),
                    saved_decisions,
                ):
                    raise ReviewError("rule approval invariants were not satisfied")
                return _decision_result(
                    connection,
                    candidate_id,
                    {
                        "decision_id": decision_id,
                        "decision_role": role,
                        "decision": "approved",
                        "approved_by": cleaned_approved_by,
                        "basis": cleaned_basis,
                        "proposal_hash": proposal_hash,
                        "rule_id": rule_id,
                    },
                    today=today,
                    replay=False,
                )

            decision_id = store._record_review_decision_in_tx(
                connection,
                timestamp=timestamp,
                rule_id=None,
                candidate_id=candidate_id,
                proposal_hash=proposal_hash,
                document_id=source.get("document_id"),
                revision_id=str(candidate["source_revision_id"]),
                span_id=str(candidate["source_span_id"]),
                decision_role=role,
                decision="approved",
                approved_by=cleaned_approved_by,
                basis=cleaned_basis,
                scope={
                    "proposal": normalized_proposal,
                    "proposal_hash": proposal_hash,
                    "rule_kind": rule_fields["rule_kind"],
                },
                target_key=(
                    f"{rule_fields['target_scope']}:"
                    f"{rule_fields['target_document_number'] or ''}:"
                    f"{rule_fields['target_article'] or ''}:"
                    f"{rule_fields['target_clause'] or ''}:"
                    f"{rule_fields['target_point'] or ''}"
                ),
                target_document_number=rule_fields["target_document_number"],
                change_type=rule_fields["rule_kind"],
                effective_date=rule_fields["valid_from"],
            )
            connection.execute(
                """
                UPDATE change_candidates
                SET status = 'pending_review'
                WHERE candidate_id = ? AND status IN ('needs_review', 'pending_review')
                """,
                (candidate_id,),
            )
            return _decision_result(
                connection,
                candidate_id,
                {
                    "decision_id": decision_id,
                    "decision_role": role,
                    "decision": "approved",
                    "approved_by": cleaned_approved_by,
                    "basis": cleaned_basis,
                    "proposal_hash": proposal_hash,
                    "rule_id": None,
                },
                today=today,
                replay=False,
            )

        # rejected
        existing_rule = connection.execute(
            "SELECT * FROM applicability_rules WHERE candidate_id = ?",
            (candidate_id,),
        ).fetchone()
        rule_id = str(existing_rule["rule_id"]) if existing_rule is not None else None
        decision_id = store._record_review_decision_in_tx(
            connection,
            timestamp=timestamp,
            rule_id=rule_id,
            candidate_id=candidate_id,
            proposal_hash=None,
            document_id=source.get("document_id"),
            revision_id=str(candidate["source_revision_id"]),
            span_id=str(candidate["source_span_id"]),
            decision_role=role,
            decision="rejected",
            approved_by=cleaned_approved_by,
            basis=cleaned_basis,
            scope={},
            target_document_number=candidate.get("target_document_number"),
            change_type=candidate.get("change_type"),
            effective_date=candidate.get("effective_date"),
        )
        connection.execute(
            """
            UPDATE change_candidates
            SET status = 'rejected'
            WHERE candidate_id = ?
            """,
            (candidate_id,),
        )
        connection.execute(
            """
            UPDATE review_items
            SET status = 'rejected', updated_at = ?
            WHERE reference_id = ? AND status = 'pending_review'
            """,
            (timestamp, candidate_id),
        )
        if rule_id:
            connection.execute(
                """
                UPDATE applicability_rules
                SET review_status = 'rejected', updated_at = ?
                WHERE rule_id = ?
                """,
                (timestamp, rule_id),
            )
        return _decision_result(
            connection,
            candidate_id,
            {
                "decision_id": decision_id,
                "decision_role": role,
                "decision": "rejected",
                "approved_by": cleaned_approved_by,
                "basis": cleaned_basis,
                "proposal_hash": None,
                "rule_id": rule_id,
            },
            today=today,
            replay=False,
        )
