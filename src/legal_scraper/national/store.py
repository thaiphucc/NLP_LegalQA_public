"""SQLite bookkeeping for the national corpus pipeline.

The catalog is the single local system of record.  Writers use short
``BEGIN IMMEDIATE`` transactions and immutable schema migrations.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sqlite3
import struct
import tempfile
import unicodedata
import uuid
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

from legal_scraper.national.source import (
    NationalError,
    SearchPage,
    SourceRecord,
    classify_date_bucket,
    classify_field_bucket,
    classify_group_bucket,
    revision_id_for,
)


logger = logging.getLogger(__name__)

SCHEMA_VERSION = 9


def _normalize_person_name(name: str) -> str:
    value = unicodedata.normalize("NFC", str(name))
    value = re.sub(r"\s+", " ", value).strip()
    return value.casefold()


def _decisions_approve_rule(
    rule: Mapping[str, Any],
    decisions: Sequence[Mapping[str, Any]],
) -> bool:
    valid = [
        item
        for item in decisions
        if str(item.get("status") or "") == "valid"
    ]
    if any(str(item.get("decision") or "") == "rejected" for item in valid):
        return False
    approved = [
        item for item in valid if str(item.get("decision") or "") == "approved"
    ]
    by_role: dict[str, list[Mapping[str, Any]]] = {}
    for item in approved:
        by_role.setdefault(str(item.get("decision_role") or ""), []).append(item)
    source = by_role.get("source_maintainer", [])
    legal = by_role.get("legal_reviewer", [])
    if not source or not legal:
        return False
    source_persons = {
        _normalize_person_name(str(item.get("approved_by") or "")) for item in source
    }
    legal_persons = {
        _normalize_person_name(str(item.get("approved_by") or "")) for item in legal
    }
    if "" in source_persons or "" in legal_persons:
        return False
    if source_persons & legal_persons:
        return False
    if len(source_persons) != 1 or len(legal_persons) != 1:
        return False
    proposal_hashes = {item.get("proposal_hash") for item in approved}
    candidate_id = rule.get("candidate_id")
    if candidate_id:
        if len(proposal_hashes) != 1 or None in proposal_hashes:
            return False
        for item in approved:
            if str(item.get("candidate_id") or "") != str(candidate_id):
                return False
            if str(item.get("revision_id") or "") != str(rule.get("revision_id") or ""):
                return False
            if str(item.get("span_id") or "") != str(rule.get("span_id") or ""):
                return False
    elif len(proposal_hashes) > 1:
        return False
    return True


class SyncWriterBusyError(NationalError):
    """Another process currently owns the single sync writer lease."""


def default_data_dir() -> Path:
    """Return an on-disk data root outside the repository and sync folders."""
    env = os.environ.get("NATIONAL_DATA_DIR")
    if env:
        return Path(env).expanduser()
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "legalqa-national"
    if os.name == "nt":
        return Path.home() / "AppData" / "Local" / "legalqa-national"
    xdg = os.environ.get("XDG_DATA_HOME")
    if xdg:
        return Path(xdg) / "legalqa-national"
    return Path.home() / ".local" / "share" / "legalqa-national"


def _utc_now(now: datetime | None = None) -> str:
    value = now or datetime.now(timezone.utc)
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat()


def _iso_date(value: date | str) -> str:
    if isinstance(value, date):
        return value.isoformat()
    return str(value)


def _json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def _canonical_json_text(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )


def _canonical_json_sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json_text(value).encode("utf-8")).hexdigest()


def _json_list_value(value: Any) -> list[str]:
    if value is None or value == "":
        return []
    if isinstance(value, list):
        return [str(item) for item in value]
    try:
        parsed = json.loads(str(value))
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, list):
        return []
    return [str(item) for item in parsed]


def _snapshot_member_metadata(
    connection: sqlite3.Connection,
    revision_id: str,
) -> tuple[str, dict[str, Any], str]:
    parsed_row = connection.execute(
        "SELECT * FROM parsed_revisions WHERE revision_id = ?",
        (revision_id,),
    ).fetchone()
    if parsed_row is None:
        raise ValueError(f"snapshot references unknown revision: {revision_id}")
    parsed = dict(parsed_row)
    legal_revision_id = str(parsed.get("legal_revision_id") or revision_id)
    legal_row = connection.execute(
        "SELECT * FROM legal_revisions WHERE revision_id = ?",
        (legal_revision_id,),
    ).fetchone()
    if legal_row is None:
        raise ValueError(
            f"snapshot revision lacks legal revision: {revision_id}"
        )
    legal = dict(legal_row)
    document_id_raw = parsed.get("document_id") or legal.get("document_id")
    if not document_id_raw:
        raise ValueError(f"snapshot revision lacks document_id: {revision_id}")
    document_id = str(document_id_raw)
    document_row = connection.execute(
        "SELECT * FROM documents WHERE document_id = ?",
        (document_id,),
    ).fetchone()
    if document_row is None:
        raise ValueError(f"snapshot revision lacks document: {revision_id}")
    document = dict(document_row)
    active_row = connection.execute(
        """
        SELECT revision_id FROM parsed_revisions
        WHERE COALESCE(legal_revision_id, revision_id) = ?
          AND is_current = 1
        ORDER BY parsed_at DESC, revision_id DESC
        LIMIT 1
        """,
        (legal_revision_id,),
    ).fetchone()
    active_parsed_id = (
        str(active_row["revision_id"])
        if active_row is not None
        else str(document.get("current_revision_id") or "")
    )
    organs = sorted(
        str(row["organ_name"])
        for row in connection.execute(
            "SELECT organ_name FROM document_organs WHERE document_id = ?",
            (document_id,),
        ).fetchall()
        if str(row["organ_name"]).strip()
    )
    fields = sorted(
        str(row["field_name"])
        for row in connection.execute(
            "SELECT field_name FROM document_fields WHERE document_id = ?",
            (document_id,),
        ).fetchall()
        if str(row["field_name"]).strip()
    )
    regions = sorted(
        [
            {
                "region_code": str(row["region_code"]),
                "valid_from": str(row["valid_from"] or ""),
                "valid_to": row["valid_to"],
            }
            for row in connection.execute(
                """
                SELECT region_code, valid_from, valid_to
                FROM document_regions
                WHERE document_id = ?
                ORDER BY region_code, valid_from, valid_to
                """,
                (document_id,),
            ).fetchall()
        ],
        key=lambda item: (
            item["region_code"],
            item["valid_from"],
            str(item["valid_to"] or ""),
        ),
    )
    source_mappings: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for row in connection.execute(
        """
        SELECT source, source_id, match_basis, confidence, link_status
        FROM source_documents
        WHERE document_id = ?
        ORDER BY source, source_id
        """,
        (document_id,),
    ).fetchall():
        pair = (str(row["source"]), str(row["source_id"]))
        seen_pairs.add(pair)
        source_mappings.append(
            {
                "source": pair[0],
                "source_id": pair[1],
                "match_basis": str(row["match_basis"] or "recorded"),
                "confidence": float(row["confidence"] or 1.0),
                "link_status": str(row["link_status"] or "linked"),
            }
        )
    revision_pair = (str(parsed["source"]), str(parsed["source_id"]))
    if revision_pair not in seen_pairs:
        source_mappings.append(
            {
                "source": revision_pair[0],
                "source_id": revision_pair[1],
                "match_basis": "revision_source",
                "confidence": 1.0,
                "link_status": "linked",
            }
        )
    source_mappings.sort(key=lambda item: (item["source"], item["source_id"]))
    revision_fields = sorted(
        field
        for field in _json_list_value(legal.get("fields_json"))
        if str(field).strip()
    )
    revision_organs = sorted(
        organ
        for organ in _json_list_value(legal.get("organs_json"))
        if str(organ).strip()
    )
    revision_regions = sorted(
        region
        for region in _json_list_value(legal.get("regions_json"))
        if str(region).strip()
    )
    metadata: dict[str, Any] = {
        "document_id": document_id,
        "revision_id": revision_id,
        "legal_revision_id": legal_revision_id,
        "source": revision_pair[0],
        "source_id": revision_pair[1],
        "document": {
            "document_id": document_id,
            "canonical_number": document.get("canonical_number"),
            "normalized_number": document.get("normalized_number"),
            "title": document.get("title") or "",
            "source_title": document.get("source_title") or "",
            "issue_date": document.get("issue_date"),
            "effect_date": document.get("effect_date"),
            "expire_date": document.get("expire_date"),
            "doc_group": document.get("doc_group"),
            "doc_type": document.get("doc_type"),
            "effect_status": document.get("effect_status"),
            "jurisdiction": document.get("jurisdiction"),
            "level": document.get("level"),
            "current_revision_id": active_parsed_id,
            "missing_fields_json": document.get("missing_fields_json") or "[]",
        },
        "revision": {
            "revision_id": revision_id,
            "document_id": document_id,
            "source": revision_pair[0],
            "source_id": revision_pair[1],
            "legal_content_hash": legal.get("legal_content_hash"),
            "parsed_hash": parsed.get("parsed_hash"),
            "parser_version": parsed.get("parser_version"),
            "document_number": legal.get("document_number"),
            "title": legal.get("title") or "",
            "issue_date": legal.get("issue_date"),
            "effect_date": legal.get("effect_date"),
            "expire_date": legal.get("expire_date"),
            "doc_group": legal.get("doc_group"),
            "doc_type": legal.get("doc_type"),
            "effect_status": legal.get("effect_status"),
            "fields": revision_fields,
            "organs": revision_organs,
            "regions": revision_regions,
            "jurisdiction": legal.get("jurisdiction"),
            "level": legal.get("level"),
            "object_path": legal.get("object_path"),
            "parsed_object_path": parsed.get("object_path"),
            "legal_revision_id": legal_revision_id,
            "response_hash": legal.get("response_hash"),
            "is_current": active_parsed_id == revision_id,
        },
        "collections": {
            "organs": organs,
            "fields": fields,
            "regions": regions,
        },
        "source_mappings": source_mappings,
        "provenance": {
            "parser_version": parsed.get("parser_version"),
            "legal_content_hash": legal.get("legal_content_hash"),
            "parsed_hash": parsed.get("parsed_hash"),
            "response_hash": legal.get("response_hash"),
            "legal_object_path": legal.get("object_path"),
            "parsed_object_path": parsed.get("object_path"),
        },
        "selected_revision": {
            "revision_id": revision_id,
            "legal_revision_id": legal_revision_id,
            "document_current_revision_id": document.get("current_revision_id"),
            "active_parsed_revision_id": active_parsed_id,
        },
    }
    metadata_hash = _canonical_json_sha256(metadata)
    return metadata_hash, metadata, _canonical_json_text(metadata)


def _snapshot_metadata_hash(entries: Sequence[Mapping[str, Any]]) -> str:
    payload = [
        {
            "revision_id": str(entry["revision_id"]),
            "metadata_hash": str(entry["metadata_hash"]),
        }
        for entry in sorted(entries, key=lambda item: str(item["revision_id"]))
    ]
    return _canonical_json_sha256(payload)


def _store_atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
        temp_path = None
    finally:
        if temp_path is not None:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                logger.warning("failed to remove temporary file: %s", temp_path, exc_info=True)


def _discovery_key(
    source: str,
    source_id: str,
    discovery_kind: str,
    run_id: str | None,
    partition_id: str | None = None,
    page_index: int | None = None,
) -> str:
    raw = "|".join(
        [
            source,
            source_id,
            discovery_kind,
            run_id or "",
            partition_id or "",
            "" if page_index is None else str(page_index),
        ]
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


MIGRATIONS: list[tuple[int, tuple[str, ...]]] = [
    (
        1,
        (
            """
            CREATE TABLE runs (
                run_id TEXT PRIMARY KEY,
                source TEXT NOT NULL,
                start_date TEXT NOT NULL,
                end_date TEXT NOT NULL,
                filters_json TEXT NOT NULL,
                status TEXT NOT NULL,
                reason TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                finished_at TEXT
            )
            """,
            """
            CREATE TABLE partitions (
                run_id TEXT NOT NULL,
                partition_id TEXT NOT NULL,
                start_date TEXT NOT NULL,
                end_date TEXT NOT NULL,
                parent_partition_id TEXT,
                page_size INTEGER NOT NULL,
                status TEXT NOT NULL,
                reported_total INTEGER,
                pages_expected INTEGER,
                page_count INTEGER NOT NULL DEFAULT 0,
                row_count INTEGER NOT NULL DEFAULT 0,
                unique_id_count INTEGER NOT NULL DEFAULT 0,
                probe_fingerprint TEXT,
                reason TEXT,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (run_id, partition_id),
                FOREIGN KEY (run_id) REFERENCES runs(run_id),
                FOREIGN KEY (run_id, parent_partition_id)
                    REFERENCES partitions(run_id, partition_id)
            )
            """,
            """
            CREATE TABLE pages (
                run_id TEXT NOT NULL,
                partition_id TEXT NOT NULL,
                page_index INTEGER NOT NULL,
                row_amount INTEGER NOT NULL,
                fingerprint TEXT NOT NULL,
                reported_total INTEGER NOT NULL,
                doc_count INTEGER NOT NULL,
                fetched_at TEXT NOT NULL,
                PRIMARY KEY (run_id, partition_id, page_index),
                FOREIGN KEY (run_id, partition_id)
                    REFERENCES partitions(run_id, partition_id)
            )
            """,
            """
            CREATE TABLE source_records (
                source TEXT NOT NULL,
                source_id TEXT NOT NULL,
                document_number TEXT,
                issue_date TEXT,
                title TEXT NOT NULL DEFAULT '',
                doc_group TEXT,
                doc_type TEXT,
                fields_json TEXT NOT NULL DEFAULT '[]',
                organs_json TEXT NOT NULL DEFAULT '[]',
                regions_json TEXT NOT NULL DEFAULT '[]',
                effect_status TEXT,
                date_bucket TEXT NOT NULL DEFAULT 'undated',
                group_bucket TEXT NOT NULL DEFAULT 'unknown_group',
                field_bucket TEXT NOT NULL DEFAULT 'unclassified',
                first_run_id TEXT,
                last_seen_at TEXT NOT NULL,
                fetch_status TEXT NOT NULL DEFAULT 'pending',
                fetch_reason TEXT,
                parse_status TEXT NOT NULL DEFAULT 'pending',
                publish_status TEXT NOT NULL DEFAULT 'pending',
                review_status TEXT NOT NULL DEFAULT 'pending',
                PRIMARY KEY (source, source_id)
            )
            """,
            """
            CREATE TABLE page_records (
                run_id TEXT NOT NULL,
                partition_id TEXT NOT NULL,
                page_index INTEGER NOT NULL,
                source TEXT NOT NULL,
                source_id TEXT NOT NULL,
                ordinal INTEGER NOT NULL,
                PRIMARY KEY (run_id, partition_id, page_index, source, source_id),
                FOREIGN KEY (run_id, partition_id, page_index)
                    REFERENCES pages(run_id, partition_id, page_index),
                FOREIGN KEY (source, source_id)
                    REFERENCES source_records(source, source_id)
            )
            """,
            """
            CREATE TABLE discoveries (
                discovery_key TEXT PRIMARY KEY,
                source TEXT NOT NULL,
                source_id TEXT NOT NULL,
                discovery_kind TEXT NOT NULL,
                run_id TEXT,
                partition_id TEXT,
                page_index INTEGER,
                detail_json TEXT NOT NULL DEFAULT '{}',
                discovered_at TEXT NOT NULL,
                FOREIGN KEY (source, source_id)
                    REFERENCES source_records(source, source_id)
            )
            """,
            "CREATE INDEX idx_partitions_run ON partitions(run_id)",
            "CREATE INDEX idx_page_records_run_source ON page_records(run_id, source, source_id)",
            "CREATE INDEX idx_page_records_source ON page_records(source, source_id)",
            "CREATE INDEX idx_discoveries_run_kind ON discoveries(run_id, discovery_kind)",
            "CREATE INDEX idx_source_records_issue ON source_records(issue_date)",
        ),
    ),
    (
        2,
        (
            """
            CREATE TABLE documents (
                document_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                canonical_number TEXT,
                normalized_number TEXT,
                title TEXT NOT NULL DEFAULT '',
                source_title TEXT NOT NULL DEFAULT '',
                issue_date TEXT,
                effect_date TEXT,
                expire_date TEXT,
                doc_group TEXT,
                doc_type TEXT,
                effect_status TEXT,
                jurisdiction TEXT,
                level TEXT,
                current_revision_id TEXT,
                missing_fields_json TEXT NOT NULL DEFAULT '[]'
            )
            """,
            """
            CREATE TABLE source_documents (
                source TEXT NOT NULL,
                source_id TEXT NOT NULL,
                document_id TEXT NOT NULL,
                match_basis TEXT NOT NULL,
                confidence REAL NOT NULL DEFAULT 1.0,
                evidence_json TEXT NOT NULL DEFAULT '{}',
                link_status TEXT NOT NULL DEFAULT 'linked',
                first_seen_at TEXT NOT NULL,
                last_seen_at TEXT NOT NULL,
                PRIMARY KEY (source, source_id),
                FOREIGN KEY (document_id) REFERENCES documents(document_id)
            )
            """,
            """
            CREATE TABLE document_fields (
                document_id TEXT NOT NULL,
                field_name TEXT NOT NULL,
                PRIMARY KEY (document_id, field_name),
                FOREIGN KEY (document_id) REFERENCES documents(document_id)
            )
            """,
            """
            CREATE TABLE document_organs (
                document_id TEXT NOT NULL,
                organ_name TEXT NOT NULL,
                PRIMARY KEY (document_id, organ_name),
                FOREIGN KEY (document_id) REFERENCES documents(document_id)
            )
            """,
            """
            CREATE TABLE document_regions (
                document_id TEXT NOT NULL,
                region_code TEXT NOT NULL,
                valid_from TEXT NOT NULL,
                valid_to TEXT,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (document_id, region_code, valid_from),
                FOREIGN KEY (document_id) REFERENCES documents(document_id)
            )
            """,
            """
            CREATE TABLE link_losses (
                loss_id INTEGER PRIMARY KEY AUTOINCREMENT,
                source TEXT NOT NULL,
                source_id TEXT NOT NULL,
                detected_at TEXT NOT NULL,
                status_code INTEGER NOT NULL,
                source_url TEXT,
                readable_url TEXT,
                reason TEXT NOT NULL,
                detail_json TEXT NOT NULL DEFAULT '{}'
            )
            """,
            """
            CREATE TABLE objects (
                kind TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                object_path TEXT NOT NULL,
                byte_size INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (kind, content_hash)
            )
            """,
            """
            CREATE TABLE source_responses (
                source TEXT NOT NULL,
                source_id TEXT NOT NULL,
                response_hash TEXT NOT NULL,
                tab TEXT NOT NULL,
                source_url TEXT NOT NULL,
                readable_url TEXT,
                fetched_at TEXT NOT NULL,
                status_code INTEGER NOT NULL,
                converter_version TEXT NOT NULL,
                content_type TEXT,
                byte_size INTEGER NOT NULL,
                object_path TEXT NOT NULL,
                legal_content_hash TEXT,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                PRIMARY KEY (source, source_id, response_hash, tab)
            )
            """,
            """
            CREATE TABLE legal_revisions (
                revision_id TEXT PRIMARY KEY,
                document_id TEXT NOT NULL,
                legal_content_hash TEXT NOT NULL,
                response_hash TEXT,
                source TEXT NOT NULL,
                source_id TEXT NOT NULL,
                document_number TEXT,
                title TEXT NOT NULL DEFAULT '',
                issue_date TEXT,
                effect_date TEXT,
                expire_date TEXT,
                doc_group TEXT,
                doc_type TEXT,
                effect_status TEXT,
                fields_json TEXT NOT NULL DEFAULT '[]',
                organs_json TEXT NOT NULL DEFAULT '[]',
                regions_json TEXT NOT NULL DEFAULT '[]',
                jurisdiction TEXT,
                level TEXT,
                object_path TEXT NOT NULL,
                created_at TEXT NOT NULL,
                is_current INTEGER NOT NULL DEFAULT 1,
                UNIQUE (document_id, legal_content_hash),
                FOREIGN KEY (document_id) REFERENCES documents(document_id)
            )
            """,
            """
            CREATE TABLE review_approvals (
                approval_id TEXT PRIMARY KEY,
                document_id TEXT NOT NULL,
                revision_id TEXT NOT NULL,
                effect_date TEXT,
                scope_json TEXT NOT NULL DEFAULT '{}',
                approved_by TEXT NOT NULL,
                basis TEXT NOT NULL,
                created_at TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'valid',
                invalidated_at TEXT,
                invalidation_reason TEXT,
                FOREIGN KEY (document_id) REFERENCES documents(document_id),
                FOREIGN KEY (revision_id) REFERENCES legal_revisions(revision_id)
            )
            """,
            """
            CREATE TABLE attachments (
                attachment_id TEXT PRIMARY KEY,
                source TEXT NOT NULL,
                source_id TEXT NOT NULL,
                url TEXT,
                file_type TEXT,
                data_source_id TEXT,
                allowed INTEGER NOT NULL DEFAULT 0,
                scanned INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL,
                page_count INTEGER,
                images_json TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE ocr_queue (
                attachment_id TEXT PRIMARY KEY,
                source TEXT NOT NULL,
                source_id TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending_review',
                page_count INTEGER,
                images_json TEXT NOT NULL DEFAULT '[]',
                reason TEXT,
                queued_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (attachment_id) REFERENCES attachments(attachment_id)
            )
            """,
            "CREATE INDEX idx_documents_norm_number ON documents(normalized_number)",
            "CREATE INDEX idx_source_documents_doc ON source_documents(document_id)",
            "CREATE INDEX idx_legal_revisions_doc ON legal_revisions(document_id)",
            "CREATE INDEX idx_review_approvals_doc ON review_approvals(document_id)",
            "CREATE INDEX idx_link_losses_item ON link_losses(source, source_id)",
        ),
    ),
    (
        3,
        (
            """
            CREATE TABLE parsed_revisions (
                revision_id TEXT PRIMARY KEY,
                document_id TEXT,
                source TEXT NOT NULL,
                source_id TEXT NOT NULL,
                legal_content_hash TEXT NOT NULL,
                parsed_hash TEXT NOT NULL,
                parser_version TEXT NOT NULL,
                object_path TEXT NOT NULL,
                parsed_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE spans (
                span_id TEXT PRIMARY KEY,
                revision_id TEXT NOT NULL,
                document_id TEXT,
                source TEXT NOT NULL,
                source_id TEXT NOT NULL,
                section_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                label TEXT,
                structural_path TEXT NOT NULL,
                occurrence INTEGER NOT NULL DEFAULT 1,
                start_offset INTEGER NOT NULL,
                end_offset INTEGER NOT NULL,
                text TEXT NOT NULL,
                parent_span_id TEXT,
                heading TEXT,
                table_title TEXT,
                table_units_json TEXT NOT NULL DEFAULT '[]',
                amendment_target TEXT,
                review_required INTEGER NOT NULL DEFAULT 0,
                review_reason TEXT,
                FOREIGN KEY (revision_id) REFERENCES parsed_revisions(revision_id)
            )
            """,
            """
            CREATE TABLE snapshots (
                snapshot_id TEXT PRIMARY KEY,
                status TEXT NOT NULL DEFAULT 'ready',
                created_at TEXT NOT NULL,
                manifest_path TEXT,
                coverage_path TEXT
            )
            """,
            """
            CREATE TABLE snapshot_revisions (
                snapshot_id TEXT NOT NULL,
                revision_id TEXT NOT NULL,
                PRIMARY KEY (snapshot_id, revision_id),
                FOREIGN KEY (snapshot_id) REFERENCES snapshots(snapshot_id),
                FOREIGN KEY (revision_id) REFERENCES parsed_revisions(revision_id)
            )
            """,
            "CREATE INDEX idx_spans_revision ON spans(revision_id)",
            "CREATE INDEX idx_spans_source ON spans(source, source_id)",
            "CREATE INDEX idx_snapshot_revisions_revision ON snapshot_revisions(revision_id)",
        ),
    ),
    (
        4,
        (
            """
            CREATE TABLE change_candidates (
                candidate_id TEXT PRIMARY KEY,
                source_revision_id TEXT NOT NULL,
                source_span_id TEXT NOT NULL,
                source_document_number TEXT,
                change_type TEXT NOT NULL,
                target_scope TEXT NOT NULL,
                target_document_number TEXT,
                target_article TEXT,
                target_clause TEXT,
                target_point TEXT,
                evidence_text TEXT NOT NULL,
                effective_date TEXT,
                effective_date_basis TEXT,
                creates_target INTEGER NOT NULL DEFAULT 0,
                conflict INTEGER NOT NULL DEFAULT 0,
                review_reason TEXT,
                status TEXT NOT NULL DEFAULT 'pending_review',
                extracted_at TEXT NOT NULL,
                FOREIGN KEY (source_revision_id) REFERENCES parsed_revisions(revision_id)
            )
            """,
            """
            CREATE TABLE review_items (
                item_id TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                reference_id TEXT NOT NULL,
                source_revision_id TEXT,
                source_span_id TEXT,
                target_key TEXT,
                missing_fields_json TEXT NOT NULL DEFAULT '[]',
                conflict INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'pending_review',
                reason TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE review_decisions (
                decision_id TEXT PRIMARY KEY,
                rule_id TEXT,
                document_id TEXT,
                revision_id TEXT NOT NULL,
                span_id TEXT NOT NULL,
                decision_role TEXT NOT NULL,
                decision TEXT NOT NULL,
                approved_by TEXT NOT NULL,
                basis TEXT NOT NULL,
                scope_json TEXT NOT NULL DEFAULT '{}',
                target_key TEXT,
                target_document_number TEXT,
                change_type TEXT,
                effective_date TEXT,
                created_at TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'valid',
                invalidated_at TEXT,
                invalidation_reason TEXT
            )
            """,
            """
            CREATE TABLE applicability_rules (
                rule_id TEXT PRIMARY KEY,
                document_id TEXT,
                revision_id TEXT NOT NULL,
                span_id TEXT NOT NULL,
                rule_kind TEXT NOT NULL,
                target_scope TEXT NOT NULL,
                target_document_number TEXT,
                target_article TEXT,
                target_clause TEXT,
                target_point TEXT,
                valid_from TEXT,
                valid_to TEXT,
                verified_until TEXT,
                region_codes_json TEXT NOT NULL DEFAULT '[]',
                central INTEGER NOT NULL DEFAULT 1,
                object_scope TEXT,
                exceptions_json TEXT NOT NULL DEFAULT '[]',
                applies INTEGER NOT NULL DEFAULT 1,
                effective_date_basis TEXT,
                review_status TEXT NOT NULL DEFAULT 'pending_review',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """,
            "CREATE INDEX idx_change_candidates_revision ON change_candidates(source_revision_id)",
            "CREATE INDEX idx_review_items_status ON review_items(status, kind)",
            "CREATE INDEX idx_review_decisions_rule ON review_decisions(rule_id, status)",
            "CREATE INDEX idx_applicability_rules_document ON applicability_rules(document_id, target_document_number)",
        ),
    ),
    (
        5,
        (
            """
            CREATE TABLE embedding_vectors (
                vector_key TEXT PRIMARY KEY,
                input_hash TEXT NOT NULL,
                preprocessing TEXT NOT NULL,
                model_version TEXT NOT NULL,
                dimensions INTEGER NOT NULL,
                vector_blob BLOB NOT NULL,
                byte_size INTEGER NOT NULL,
                created_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE vector_chunks (
                chunk_id TEXT NOT NULL,
                vector_key TEXT NOT NULL,
                passage_id TEXT NOT NULL,
                revision_id TEXT NOT NULL,
                document_id TEXT,
                chunk_index INTEGER NOT NULL,
                structural_path TEXT NOT NULL,
                start_offset INTEGER NOT NULL,
                end_offset INTEGER NOT NULL,
                text TEXT NOT NULL,
                input_hash TEXT NOT NULL,
                chunking_version TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                PRIMARY KEY (chunk_id, vector_key),
                FOREIGN KEY (vector_key) REFERENCES embedding_vectors(vector_key)
            )
            """,
            "CREATE INDEX idx_vector_chunks_revision ON vector_chunks(revision_id, vector_key)",
            "CREATE INDEX idx_vector_chunks_passage ON vector_chunks(passage_id)",
            """
            CREATE TABLE snapshot_vector_indexes (
                snapshot_id TEXT NOT NULL,
                mode TEXT NOT NULL DEFAULT 'hybrid',
                model_name TEXT NOT NULL,
                model_version TEXT NOT NULL,
                preprocessing TEXT NOT NULL,
                dimensions INTEGER NOT NULL,
                chunking_version TEXT NOT NULL,
                index_name TEXT NOT NULL,
                chunk_count INTEGER NOT NULL,
                passage_count INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (
                    snapshot_id,
                    model_version,
                    preprocessing,
                    dimensions,
                    chunking_version
                )
            )
            """,
            """
            CREATE TABLE sync_state (
                key TEXT PRIMARY KEY,
                value_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE sync_runs (
                sync_id TEXT PRIMARY KEY,
                writer_id TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'running',
                started_at TEXT NOT NULL,
                finished_at TEXT,
                plan_json TEXT NOT NULL DEFAULT '{}',
                summary_json TEXT NOT NULL DEFAULT '{}',
                error TEXT,
                last_successful_sync TEXT
            )
            """,
            "CREATE INDEX idx_sync_runs_status ON sync_runs(status, finished_at)",
        ),
    ),
    (
        6,
        (
            "ALTER TABLE parsed_revisions ADD COLUMN legal_revision_id TEXT",
            "ALTER TABLE parsed_revisions ADD COLUMN is_current INTEGER NOT NULL DEFAULT 1",
            """
            UPDATE parsed_revisions
            SET legal_revision_id = revision_id
            WHERE legal_revision_id IS NULL
            """,
            "CREATE INDEX idx_parsed_legal_current ON parsed_revisions(legal_revision_id, is_current)",
            "CREATE INDEX idx_parsed_document_current ON parsed_revisions(document_id, is_current)",
        ),
    ),
    (
        7,
        (
            "ALTER TABLE review_decisions ADD COLUMN candidate_id TEXT",
            "ALTER TABLE review_decisions ADD COLUMN proposal_hash TEXT",
            "ALTER TABLE applicability_rules ADD COLUMN candidate_id TEXT",
            "ALTER TABLE applicability_rules ADD COLUMN target_document_id TEXT",
            "ALTER TABLE applicability_rules ADD COLUMN target_revision_id TEXT",
            "ALTER TABLE applicability_rules ADD COLUMN target_span_id TEXT",
            """
            CREATE UNIQUE INDEX idx_review_decisions_candidate_role
            ON review_decisions(candidate_id, decision_role)
            WHERE candidate_id IS NOT NULL AND status = 'valid'
            """,
            """
            CREATE UNIQUE INDEX idx_applicability_rules_candidate
            ON applicability_rules(candidate_id)
            WHERE candidate_id IS NOT NULL
            """,
            "CREATE INDEX idx_review_decisions_candidate ON review_decisions(candidate_id)",
            "CREATE INDEX idx_applicability_rules_target_doc ON applicability_rules(target_document_id)",
        ),
    ),
    (
        8,
        (
            """
            CREATE TABLE source_metadata_evidence (
                evidence_id TEXT PRIMARY KEY,
                revision_id TEXT NOT NULL,
                field_name TEXT NOT NULL,
                value TEXT NOT NULL,
                evidence_type TEXT NOT NULL,
                field_path TEXT NOT NULL,
                source_hash TEXT,
                source_tab TEXT,
                taxonomy_hash TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (revision_id) REFERENCES legal_revisions(revision_id)
            )
            """,
            "CREATE INDEX idx_metadata_evidence_revision ON source_metadata_evidence(revision_id, field_name)",
            "CREATE INDEX idx_metadata_evidence_source ON source_metadata_evidence(source_hash, source_tab)",
        ),
    ),
    (
        9,
        (
            """
            CREATE TABLE snapshot_revision_metadata (
                snapshot_id TEXT NOT NULL,
                revision_id TEXT NOT NULL,
                document_id TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                metadata_hash TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (snapshot_id, revision_id),
                FOREIGN KEY (snapshot_id) REFERENCES snapshots(snapshot_id),
                FOREIGN KEY (revision_id) REFERENCES parsed_revisions(revision_id)
            )
            """,
            "CREATE INDEX idx_snapshot_metadata_document ON snapshot_revision_metadata(snapshot_id, document_id)",
            "ALTER TABLE snapshots ADD COLUMN metadata_hash TEXT",
            "ALTER TABLE snapshots ADD COLUMN coverage_sha256 TEXT",
            "ALTER TABLE snapshots ADD COLUMN profile TEXT",
            "ALTER TABLE snapshots ADD COLUMN vector_index_name TEXT",
            "ALTER TABLE snapshots ADD COLUMN vector_model_name TEXT",
            "ALTER TABLE snapshots ADD COLUMN vector_model_version TEXT",
            "ALTER TABLE snapshots ADD COLUMN vector_preprocessing TEXT",
            "ALTER TABLE snapshots ADD COLUMN vector_dimensions INTEGER",
            "ALTER TABLE snapshots ADD COLUMN vector_chunking_version TEXT",
            "ALTER TABLE embedding_vectors ADD COLUMN model_name TEXT NOT NULL DEFAULT 'bkai-foundation-models/vietnamese-bi-encoder'",
            """
            CREATE TABLE snapshot_vector_indexes_v2 (
                snapshot_id TEXT NOT NULL,
                mode TEXT NOT NULL DEFAULT 'hybrid',
                model_name TEXT NOT NULL,
                model_version TEXT NOT NULL,
                preprocessing TEXT NOT NULL,
                dimensions INTEGER NOT NULL,
                chunking_version TEXT NOT NULL,
                index_name TEXT NOT NULL,
                chunk_count INTEGER NOT NULL,
                passage_count INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (
                    snapshot_id,
                    model_name,
                    model_version,
                    preprocessing,
                    dimensions,
                    chunking_version
                )
            )
            """,
            """
            INSERT INTO snapshot_vector_indexes_v2(
                snapshot_id, mode, model_name, model_version, preprocessing,
                dimensions, chunking_version, index_name, chunk_count,
                passage_count, created_at, updated_at
            )
            SELECT snapshot_id, mode, model_name, model_version, preprocessing,
                   dimensions, chunking_version, index_name, chunk_count,
                   passage_count, created_at, updated_at
            FROM snapshot_vector_indexes
            """,
            "DROP TABLE snapshot_vector_indexes",
            "ALTER TABLE snapshot_vector_indexes_v2 RENAME TO snapshot_vector_indexes",
            """
            CREATE TABLE active_snapshot (
                slot TEXT PRIMARY KEY CHECK (slot = 'serving'),
                snapshot_id TEXT NOT NULL,
                activated_at TEXT NOT NULL,
                manifest_hash TEXT,
                FOREIGN KEY (snapshot_id) REFERENCES snapshots(snapshot_id)
            )
            """,
            """
            INSERT OR IGNORE INTO active_snapshot(
                slot, snapshot_id, activated_at, manifest_hash
            )
            SELECT 'serving', snapshot_id, created_at, NULL
            FROM snapshots
            WHERE status = 'ready'
            ORDER BY created_at DESC, snapshot_id DESC
            LIMIT 1
            """,
        ),
    ),
]


class NationalStore:
    """File-and-SQLite store for catalog, objects, and releases."""

    def __init__(self, data_dir: str | Path | None = None) -> None:
        self.data_dir = (
            Path(data_dir).expanduser().resolve() if data_dir is not None else default_data_dir().resolve()
        )
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.objects_dir = self.data_dir / "objects"
        self.releases_dir = self.data_dir / "releases"
        self.runs_dir = self.data_dir / "runs"
        for directory in (self.objects_dir, self.releases_dir, self.runs_dir):
            directory.mkdir(parents=True, exist_ok=True)
        self.catalog_path = self.data_dir / "catalog.sqlite3"
        self.db_path = self.catalog_path
        self._ensure_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(
            str(self.catalog_path),
            timeout=30.0,
            isolation_level=None,
        )
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("PRAGMA busy_timeout = 30000")
            yield connection
        finally:
            connection.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                yield connection
                connection.execute("COMMIT")
            except BaseException:
                try:
                    connection.execute("ROLLBACK")
                except sqlite3.Error:
                    logger.warning("sqlite rollback failed", exc_info=True)
                raise

    def _ensure_schema(self) -> None:
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    applied_at TEXT NOT NULL
                )
                """
            )
            applied = {
                int(row["version"])
                for row in connection.execute("SELECT version FROM schema_migrations").fetchall()
            }
            for version, statements in MIGRATIONS:
                if version in applied:
                    continue
                connection.execute("BEGIN IMMEDIATE")
                try:
                    for statement in statements:
                        connection.execute(statement)
                    connection.execute(
                        "INSERT INTO schema_migrations(version, applied_at) VALUES (?, ?)",
                        (version, _utc_now()),
                    )
                    connection.execute("COMMIT")
                except BaseException:
                    try:
                        connection.execute("ROLLBACK")
                    except sqlite3.Error:
                        logger.warning("sqlite migration rollback failed", exc_info=True)
                    raise

    @staticmethod
    def _dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
        return dict(row) if row is not None else None

    # ── Runs and partitions ────────────────────────────────────────────────

    def create_run(
        self,
        source: str,
        start: date,
        end: date,
        filters: Mapping[str, Any],
        *,
        now: datetime | None = None,
    ) -> str:
        run_id = uuid.uuid4().hex
        timestamp = _utc_now(now)
        with self.transaction() as connection:
            connection.execute(
                """
                INSERT INTO runs(
                    run_id, source, start_date, end_date, filters_json,
                    status, reason, created_at, updated_at, finished_at
                ) VALUES (?, ?, ?, ?, ?, 'running', NULL, ?, ?, NULL)
                """,
                (
                    run_id,
                    source,
                    start.isoformat(),
                    end.isoformat(),
                    _json_text(filters),
                    timestamp,
                    timestamp,
                ),
            )
        return run_id

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        return self._dict(row)

    def latest_run(self, source: str | None = None) -> dict[str, Any] | None:
        with self._connect() as connection:
            if source is None:
                row = connection.execute(
                    "SELECT * FROM runs ORDER BY created_at DESC, rowid DESC LIMIT 1"
                ).fetchone()
            else:
                row = connection.execute(
                    "SELECT * FROM runs WHERE source = ? ORDER BY created_at DESC, rowid DESC LIMIT 1",
                    (source,),
                ).fetchone()
        return self._dict(row)

    def find_resumable_run(
        self,
        source: str,
        start: date,
        end: date,
        filters: Mapping[str, Any],
    ) -> dict[str, Any] | None:
        filters_text = _json_text(filters)
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT * FROM runs
                WHERE source = ? AND start_date = ? AND end_date = ?
                  AND filters_json = ?
                  AND status IN ('running', 'interrupted', 'incomplete')
                ORDER BY created_at DESC, rowid DESC
                LIMIT 1
                """,
                (source, start.isoformat(), end.isoformat(), filters_text),
            ).fetchone()
        return self._dict(row)

    def update_run_status(
        self,
        run_id: str,
        status: str,
        *,
        reason: str | None = None,
        finished: bool = False,
        now: datetime | None = None,
    ) -> None:
        timestamp = _utc_now(now)
        with self.transaction() as connection:
            connection.execute(
                """
                UPDATE runs
                SET status = ?, reason = ?, updated_at = ?, finished_at = ?
                WHERE run_id = ?
                """,
                (
                    status,
                    reason,
                    timestamp,
                    timestamp if finished else None,
                    run_id,
                ),
            )

    def ensure_partition(
        self,
        run_id: str,
        partition_id: str,
        start: date,
        end: date,
        *,
        page_size: int,
        parent_partition_id: str | None = None,
        status: str = "pending",
        now: datetime | None = None,
    ) -> None:
        timestamp = _utc_now(now)
        with self.transaction() as connection:
            connection.execute(
                """
                INSERT OR IGNORE INTO partitions(
                    run_id, partition_id, start_date, end_date, parent_partition_id,
                    page_size, status, reported_total, pages_expected, page_count,
                    row_count, unique_id_count, probe_fingerprint, reason, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, NULL, 0, 0, 0, NULL, NULL, ?)
                """,
                (
                    run_id,
                    partition_id,
                    start.isoformat(),
                    end.isoformat(),
                    parent_partition_id,
                    page_size,
                    status,
                    timestamp,
                ),
            )

    def get_partition(self, run_id: str, partition_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM partitions WHERE run_id = ? AND partition_id = ?",
                (run_id, partition_id),
            ).fetchone()
        return self._dict(row)

    def list_partitions(self, run_id: str) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM partitions
                WHERE run_id = ?
                ORDER BY start_date, end_date, partition_id
                """,
                (run_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def child_partitions(self, run_id: str, parent_partition_id: str) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM partitions
                WHERE run_id = ? AND parent_partition_id = ?
                ORDER BY start_date, end_date, partition_id
                """,
                (run_id, parent_partition_id),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_pages(self, run_id: str, partition_id: str) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM pages
                WHERE run_id = ? AND partition_id = ?
                ORDER BY page_index
                """,
                (run_id, partition_id),
            ).fetchall()
        return [dict(row) for row in rows]

    def page_source_ids(
        self,
        run_id: str,
        partition_id: str,
        page_index: int,
    ) -> list[str]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT source_id FROM page_records
                WHERE run_id = ? AND partition_id = ? AND page_index = ?
                ORDER BY ordinal
                """,
                (run_id, partition_id, page_index),
            ).fetchall()
        return [str(row["source_id"]) for row in rows]

    def count_pages(self, run_id: str, partition_id: str | None = None) -> int:
        with self._connect() as connection:
            if partition_id is None:
                row = connection.execute(
                    "SELECT COUNT(*) AS total FROM pages WHERE run_id = ?",
                    (run_id,),
                ).fetchone()
            else:
                row = connection.execute(
                    "SELECT COUNT(*) AS total FROM pages WHERE run_id = ? AND partition_id = ?",
                    (run_id, partition_id),
                ).fetchone()
        return int(row["total"]) if row is not None else 0

    # ── Source records, pages, and discoveries ─────────────────────────────

    def _upsert_source_record(
        self,
        connection: sqlite3.Connection,
        record: SourceRecord,
        *,
        range_start: date | None,
        range_end: date | None,
        run_id: str | None,
        timestamp: str,
    ) -> None:
        date_bucket = classify_date_bucket(record.issue_date, range_start, range_end)
        group_bucket = classify_group_bucket(record.doc_group)
        field_bucket = classify_field_bucket(record.fields)
        connection.execute(
            """
            INSERT INTO source_records(
                source, source_id, document_number, issue_date, title, doc_group,
                doc_type, fields_json, organs_json, regions_json, effect_status,
                date_bucket, group_bucket, field_bucket, first_run_id, last_seen_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(source, source_id) DO UPDATE SET
                document_number = COALESCE(excluded.document_number, source_records.document_number),
                issue_date = COALESCE(excluded.issue_date, source_records.issue_date),
                title = CASE
                    WHEN excluded.title != '' THEN excluded.title
                    ELSE source_records.title
                END,
                doc_group = CASE
                    WHEN ? = 'classified_group' THEN excluded.doc_group
                    WHEN source_records.group_bucket = 'classified_group' THEN source_records.doc_group
                    ELSE COALESCE(excluded.doc_group, source_records.doc_group)
                END,
                doc_type = COALESCE(excluded.doc_type, source_records.doc_type),
                fields_json = CASE
                    WHEN ? = 'classified' THEN excluded.fields_json
                    WHEN source_records.field_bucket = 'classified' THEN source_records.fields_json
                    ELSE excluded.fields_json
                END,
                organs_json = CASE
                    WHEN excluded.organs_json != '[]' THEN excluded.organs_json
                    ELSE source_records.organs_json
                END,
                regions_json = CASE
                    WHEN excluded.regions_json != '[]' THEN excluded.regions_json
                    ELSE source_records.regions_json
                END,
                effect_status = COALESCE(excluded.effect_status, source_records.effect_status),
                date_bucket = CASE
                    WHEN excluded.issue_date IS NOT NULL THEN excluded.date_bucket
                    WHEN source_records.issue_date IS NOT NULL THEN source_records.date_bucket
                    ELSE excluded.date_bucket
                END,
                group_bucket = CASE
                    WHEN ? = 'classified_group' THEN 'classified_group'
                    WHEN source_records.group_bucket = 'classified_group' THEN 'classified_group'
                    ELSE excluded.group_bucket
                END,
                field_bucket = CASE
                    WHEN ? = 'classified' THEN 'classified'
                    WHEN source_records.field_bucket = 'classified' THEN 'classified'
                    ELSE excluded.field_bucket
                END,
                last_seen_at = excluded.last_seen_at
            """,
            (
                record.source,
                record.source_id,
                record.document_number,
                record.issue_date.isoformat() if record.issue_date else None,
                record.title,
                record.doc_group,
                record.doc_type,
                json.dumps(list(record.fields), ensure_ascii=False),
                json.dumps(list(record.organs), ensure_ascii=False),
                json.dumps(list(record.regions), ensure_ascii=False),
                record.effect_status,
                date_bucket,
                group_bucket,
                field_bucket,
                run_id,
                timestamp,
                group_bucket,
                field_bucket,
                group_bucket,
                field_bucket,
            ),
        )

    def save_page(
        self,
        run_id: str,
        partition_id: str,
        page: SearchPage,
        *,
        expected_total: int,
        pages_expected: int,
        range_start: date,
        range_end: date,
        now: datetime | None = None,
    ) -> None:
        timestamp = _utc_now(now)
        unique_records: dict[str, tuple[int, SourceRecord]] = {}
        for index, record in enumerate(page.records):
            unique_records.setdefault(record.source_id, (index, record))
        with self.transaction() as connection:
            partition = connection.execute(
                "SELECT * FROM partitions WHERE run_id = ? AND partition_id = ?",
                (run_id, partition_id),
            ).fetchone()
            if partition is None:
                raise ValueError(f"unknown partition: {partition_id}")
            existing_page = connection.execute(
                """
                SELECT 1 FROM pages
                WHERE run_id = ? AND partition_id = ? AND page_index = ?
                """,
                (run_id, partition_id, page.page),
            ).fetchone()
            if existing_page is not None:
                raise ValueError(f"page already stored: {partition_id} page {page.page}")
            connection.execute(
                """
                INSERT INTO pages(
                    run_id, partition_id, page_index, row_amount,
                    fingerprint, reported_total, doc_count, fetched_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    partition_id,
                    page.page,
                    page.size,
                    page.fingerprint,
                    page.reported_total,
                    len(page.records),
                    timestamp,
                ),
            )
            for source_id, (ordinal, record) in unique_records.items():
                self._upsert_source_record(
                    connection,
                    record,
                    range_start=range_start,
                    range_end=range_end,
                    run_id=run_id,
                    timestamp=timestamp,
                )
                connection.execute(
                    """
                    INSERT OR IGNORE INTO page_records(
                        run_id, partition_id, page_index,
                        source, source_id, ordinal
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run_id,
                        partition_id,
                        page.page,
                        record.source,
                        source_id,
                        ordinal,
                    ),
                )
                key = _discovery_key(
                    record.source,
                    source_id,
                    "search",
                    run_id,
                    partition_id,
                    page.page,
                )
                connection.execute(
                    """
                    INSERT OR IGNORE INTO discoveries(
                        discovery_key, source, source_id, discovery_kind,
                        run_id, partition_id, page_index, detail_json, discovered_at
                    ) VALUES (?, ?, ?, 'search', ?, ?, ?, '{}', ?)
                    """,
                    (
                        key,
                        record.source,
                        source_id,
                        run_id,
                        partition_id,
                        page.page,
                        timestamp,
                    ),
                )
            self._refresh_partition_counts(
                connection,
                run_id,
                partition_id,
                reported_total=expected_total,
                pages_expected=pages_expected,
                page_size=page.size,
                status="in_progress",
                reason=None,
                timestamp=timestamp,
            )

    def _refresh_partition_counts(
        self,
        connection: sqlite3.Connection,
        run_id: str,
        partition_id: str,
        *,
        reported_total: int | None,
        pages_expected: int | None,
        page_size: int | None,
        status: str,
        reason: str | None,
        timestamp: str,
    ) -> None:
        counts = connection.execute(
            """
            SELECT
                COUNT(*) AS page_count,
                COALESCE(SUM(doc_count), 0) AS row_count
            FROM pages
            WHERE run_id = ? AND partition_id = ?
            """,
            (run_id, partition_id),
        ).fetchone()
        unique = connection.execute(
            """
            SELECT COUNT(DISTINCT source_id) AS unique_id_count
            FROM page_records
            WHERE run_id = ? AND partition_id = ?
            """,
            (run_id, partition_id),
        ).fetchone()
        connection.execute(
            """
            UPDATE partitions
            SET reported_total = ?, pages_expected = ?, page_size = ?,
                page_count = ?, row_count = ?, unique_id_count = ?,
                status = ?, reason = ?, updated_at = ?
            WHERE run_id = ? AND partition_id = ?
            """,
            (
                reported_total,
                pages_expected,
                page_size,
                int(counts["page_count"]),
                int(counts["row_count"]),
                int(unique["unique_id_count"]),
                status,
                reason,
                timestamp,
                run_id,
                partition_id,
            ),
        )

    def complete_partition(
        self,
        run_id: str,
        partition_id: str,
        *,
        now: datetime | None = None,
    ) -> None:
        timestamp = _utc_now(now)
        with self.transaction() as connection:
            partition = connection.execute(
                "SELECT * FROM partitions WHERE run_id = ? AND partition_id = ?",
                (run_id, partition_id),
            ).fetchone()
            if partition is None:
                raise ValueError(f"unknown partition: {partition_id}")
            self._refresh_partition_counts(
                connection,
                run_id,
                partition_id,
                reported_total=partition["reported_total"],
                pages_expected=partition["pages_expected"],
                page_size=partition["page_size"],
                status="complete",
                reason=None,
                timestamp=timestamp,
            )

    def mark_partition_split(
        self,
        run_id: str,
        partition_id: str,
        *,
        reported_total: int,
        probe_fingerprint: str,
        page_size: int,
        now: datetime | None = None,
    ) -> None:
        timestamp = _utc_now(now)
        with self.transaction() as connection:
            connection.execute(
                """
                UPDATE partitions
                SET status = 'split', reported_total = ?, probe_fingerprint = ?,
                    page_size = ?, page_count = 0, row_count = 0,
                    unique_id_count = 0, pages_expected = NULL,
                    reason = 'threshold', updated_at = ?
                WHERE run_id = ? AND partition_id = ?
                """,
                (reported_total, probe_fingerprint, page_size, timestamp, run_id, partition_id),
            )

    def mark_partition_unresolved(
        self,
        run_id: str,
        partition_id: str,
        *,
        reported_total: int,
        probe_fingerprint: str,
        reason: str,
        now: datetime | None = None,
    ) -> None:
        timestamp = _utc_now(now)
        with self.transaction() as connection:
            connection.execute(
                """
                UPDATE partitions
                SET status = 'unresolved_partition', reported_total = ?,
                    probe_fingerprint = ?, reason = ?, updated_at = ?
                WHERE run_id = ? AND partition_id = ?
                """,
                (reported_total, probe_fingerprint, reason, timestamp, run_id, partition_id),
            )

    def mark_partition_incomplete(
        self,
        run_id: str,
        partition_id: str,
        reason: str,
        *,
        now: datetime | None = None,
    ) -> None:
        timestamp = _utc_now(now)
        with self.transaction() as connection:
            connection.execute(
                """
                UPDATE partitions
                SET status = 'incomplete', reason = ?, updated_at = ?
                WHERE run_id = ? AND partition_id = ?
                """,
                (reason, timestamp, run_id, partition_id),
            )

    def mark_partition_blocked(
        self,
        run_id: str,
        partition_id: str,
        reason: str,
        *,
        now: datetime | None = None,
    ) -> None:
        timestamp = _utc_now(now)
        with self.transaction() as connection:
            connection.execute(
                """
                UPDATE partitions
                SET status = 'blocked', reason = ?, updated_at = ?
                WHERE run_id = ? AND partition_id = ?
                """,
                (reason, timestamp, run_id, partition_id),
            )

    def add_supplemental_records(
        self,
        records: Iterable[SourceRecord],
        *,
        discovery_kind: str,
        run_id: str | None = None,
        partition_id: str | None = None,
        range_start: date | None = None,
        range_end: date | None = None,
        detail: Mapping[str, Any] | None = None,
        now: datetime | None = None,
    ) -> int:
        timestamp = _utc_now(now)
        items = list(records)
        for record in items:
            if not record.source or not record.source_id:
                raise ValueError("supplemental record requires source and source_id")
        with self.transaction() as connection:
            for record in items:
                self._upsert_source_record(
                    connection,
                    record,
                    range_start=range_start,
                    range_end=range_end,
                    run_id=run_id,
                    timestamp=timestamp,
                )
                key = _discovery_key(
                    record.source,
                    record.source_id,
                    discovery_kind,
                    run_id,
                    partition_id,
                    None,
                )
                connection.execute(
                    """
                    INSERT OR IGNORE INTO discoveries(
                        discovery_key, source, source_id, discovery_kind,
                        run_id, partition_id, page_index, detail_json, discovered_at
                    ) VALUES (?, ?, ?, ?, ?, ?, NULL, ?, ?)
                    """,
                    (
                        key,
                        record.source,
                        record.source_id,
                        discovery_kind,
                        run_id,
                        partition_id,
                        _json_text(detail or {}),
                        timestamp,
                    ),
                )
        return len(items)

    def count_source_records(self, source: str | None = None) -> int:
        with self._connect() as connection:
            if source is None:
                row = connection.execute("SELECT COUNT(*) AS total FROM source_records").fetchone()
            else:
                row = connection.execute(
                    "SELECT COUNT(*) AS total FROM source_records WHERE source = ?",
                    (source,),
                ).fetchone()
        return int(row["total"]) if row is not None else 0

    def get_source_record(self, source: str, source_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM source_records WHERE source = ? AND source_id = ?",
                (source, source_id),
            ).fetchone()
        return self._dict(row)

    def run_source_ids(self, run_id: str) -> list[str]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT DISTINCT source_id
                FROM page_records
                WHERE run_id = ?
                ORDER BY source_id
                """,
                (run_id,),
            ).fetchall()
        return [str(row["source_id"]) for row in rows]

    def run_source_records(self, run_id: str) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT DISTINCT sr.*
                FROM source_records sr
                JOIN page_records pr
                  ON pr.source = sr.source AND pr.source_id = sr.source_id
                WHERE pr.run_id = ?
                ORDER BY sr.source, sr.source_id
                """,
                (run_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def discovery_source_ids(
        self,
        *,
        source: str | None = None,
        discovery_kind: str | None = None,
        run_id: str | None = None,
    ) -> set[str]:
        clauses: list[str] = []
        parameters: list[Any] = []
        if source is not None:
            clauses.append("source = ?")
            parameters.append(source)
        if discovery_kind is not None:
            clauses.append("discovery_kind = ?")
            parameters.append(discovery_kind)
        if run_id is not None:
            clauses.append("run_id = ?")
            parameters.append(run_id)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as connection:
            rows = connection.execute(
                f"SELECT DISTINCT source_id FROM discoveries{where}",
                parameters,
            ).fetchall()
        return {str(row["source_id"]) for row in rows}

    def run_discovery_counts(self, run_id: str) -> dict[str, int]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT discovery_kind, COUNT(DISTINCT source_id) AS total
                FROM discoveries
                WHERE run_id = ?
                GROUP BY discovery_kind
                """,
                (run_id,),
            ).fetchall()
        return {str(row["discovery_kind"]): int(row["total"]) for row in rows}

    def update_stage_status(
        self,
        source: str,
        source_id: str,
        *,
        stage: str,
        status: str,
        reason: str | None = None,
        now: datetime | None = None,
    ) -> None:
        allowed = {"fetch", "parse", "publish", "review"}
        if stage not in allowed:
            raise ValueError(f"unknown stage: {stage}")
        timestamp = _utc_now(now)
        with self.transaction() as connection:
            if stage == "fetch":
                connection.execute(
                    """
                    UPDATE source_records
                    SET fetch_status = ?, fetch_reason = ?, last_seen_at = ?
                    WHERE source = ? AND source_id = ?
                    """,
                    (status, reason, timestamp, source, source_id),
                )
            else:
                connection.execute(
                    f"""
                    UPDATE source_records
                    SET {stage}_status = ?, last_seen_at = ?
                    WHERE source = ? AND source_id = ?
                    """,
                    (status, timestamp, source, source_id),
                )

    # ── Documents and identity ─────────────────────────────────────────────

    def _record_dates(self, record: Any) -> tuple[str | None, str | None, str | None]:
        issue = getattr(record, "issue_date", None)
        effect = getattr(record, "effect_date", None)
        expire = getattr(record, "expire_date", None)
        return (
            issue.isoformat() if issue else None,
            effect.isoformat() if effect else None,
            expire.isoformat() if expire else None,
        )

    def _write_document_collections(
        self,
        connection: sqlite3.Connection,
        document_id: str,
        record: Any,
        *,
        effect_date_iso: str | None,
        expire_date_iso: str | None,
        timestamp: str,
    ) -> None:
        fields = tuple(getattr(record, "fields", ()) or ())
        organs = tuple(getattr(record, "organs", ()) or ())
        regions = tuple(getattr(record, "regions", ()) or ())
        existing_fields = [
            str(row["field_name"])
            for row in connection.execute(
                "SELECT field_name FROM document_fields WHERE document_id = ?",
                (document_id,),
            ).fetchall()
        ]
        incoming_classified = classify_field_bucket(fields) == "classified"
        existing_classified = classify_field_bucket(existing_fields) == "classified"
        if incoming_classified or not existing_classified:
            connection.execute(
                "DELETE FROM document_fields WHERE document_id = ?",
                (document_id,),
            )
            for field_name in fields:
                cleaned = str(field_name).strip()
                if cleaned:
                    connection.execute(
                        "INSERT OR IGNORE INTO document_fields(document_id, field_name) VALUES (?, ?)",
                        (document_id, cleaned),
                    )
        if organs:
            existing_organs = [
                str(row["organ_name"])
                for row in connection.execute(
                    "SELECT organ_name FROM document_organs WHERE document_id = ?",
                    (document_id,),
                ).fetchall()
            ]
            if sorted(existing_organs) != sorted(str(item).strip() for item in organs if str(item).strip()):
                connection.execute(
                    "DELETE FROM document_organs WHERE document_id = ?",
                    (document_id,),
                )
                for organ_name in organs:
                    cleaned = str(organ_name).strip()
                    if cleaned:
                        connection.execute(
                            "INSERT OR IGNORE INTO document_organs(document_id, organ_name) VALUES (?, ?)",
                            (document_id, cleaned),
                        )
        issue_date_iso = (
            record.issue_date.isoformat() if getattr(record, "issue_date", None) else None
        )
        valid_from = effect_date_iso or issue_date_iso or ""
        if regions:
            connection.execute(
                "DELETE FROM document_regions WHERE document_id = ?",
                (document_id,),
            )
            for region_code in regions:
                cleaned_region = str(region_code).strip()
                if not cleaned_region:
                    continue
                connection.execute(
                    """
                    INSERT INTO document_regions(
                        document_id, region_code, valid_from, valid_to, updated_at
                    ) VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(document_id, region_code, valid_from) DO UPDATE SET
                        valid_to = excluded.valid_to,
                        updated_at = excluded.updated_at
                    """,
                    (
                        document_id,
                        cleaned_region,
                        valid_from,
                        expire_date_iso,
                        timestamp,
                    ),
                )

    def _update_document_row(
        self,
        connection: sqlite3.Connection,
        document_id: str,
        record: Any,
        normalized_number: str | None,
        timestamp: str,
    ) -> None:
        issue_date_iso, effect_date_iso, expire_date_iso = self._record_dates(record)
        title = getattr(record, "title", "") or ""
        missing_fields = list(getattr(record, "missing_fields", ()) or ())
        existing_row = connection.execute(
            "SELECT doc_group FROM documents WHERE document_id = ?",
            (document_id,),
        ).fetchone()
        incoming_group = getattr(record, "doc_group", None)
        if (
            classify_group_bucket(incoming_group) != "classified_group"
            and existing_row is not None
            and classify_group_bucket(existing_row["doc_group"]) == "classified_group"
        ):
            incoming_group = existing_row["doc_group"]
        connection.execute(
            """
            UPDATE documents SET
                canonical_number = COALESCE(?, canonical_number),
                normalized_number = COALESCE(?, normalized_number),
                title = CASE WHEN ? != '' THEN ? ELSE title END,
                source_title = CASE WHEN ? != '' THEN ? ELSE source_title END,
                issue_date = COALESCE(?, issue_date),
                effect_date = COALESCE(?, effect_date),
                expire_date = COALESCE(?, expire_date),
                doc_group = COALESCE(?, doc_group),
                doc_type = COALESCE(?, doc_type),
                effect_status = COALESCE(?, effect_status),
                jurisdiction = COALESCE(?, jurisdiction),
                level = COALESCE(?, level),
                missing_fields_json = ?,
                updated_at = ?
            WHERE document_id = ?
            """,
            (
                getattr(record, "document_number", None),
                normalized_number,
                title,
                title,
                title,
                title,
                issue_date_iso,
                effect_date_iso,
                expire_date_iso,
                incoming_group,
                getattr(record, "doc_type", None),
                getattr(record, "effect_status", None),
                getattr(record, "jurisdiction", None),
                getattr(record, "level", None),
                json.dumps(missing_fields, ensure_ascii=False),
                timestamp,
                document_id,
            ),
        )

    def create_document_record(
        self,
        *,
        document_id: str,
        record: Any,
        normalized_number: str | None,
        source_match_basis: str,
        confidence: float = 1.0,
        evidence: Mapping[str, Any] | None = None,
        now: datetime | None = None,
    ) -> None:
        timestamp = _utc_now(now)
        issue_date_iso, effect_date_iso, expire_date_iso = self._record_dates(record)
        title = getattr(record, "title", "") or ""
        missing_fields = list(getattr(record, "missing_fields", ()) or ())
        with self.transaction() as connection:
            connection.execute(
                """
                INSERT INTO documents(
                    document_id, created_at, updated_at, canonical_number,
                    normalized_number, title, source_title, issue_date,
                    effect_date, expire_date, doc_group, doc_type, effect_status,
                    jurisdiction, level, current_revision_id, missing_fields_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)
                """,
                (
                    document_id,
                    timestamp,
                    timestamp,
                    getattr(record, "document_number", None),
                    normalized_number,
                    title,
                    title,
                    issue_date_iso,
                    effect_date_iso,
                    expire_date_iso,
                    getattr(record, "doc_group", None),
                    getattr(record, "doc_type", None),
                    getattr(record, "effect_status", None),
                    getattr(record, "jurisdiction", None),
                    getattr(record, "level", None),
                    json.dumps(missing_fields, ensure_ascii=False),
                ),
            )
            connection.execute(
                """
                INSERT INTO source_documents(
                    source, source_id, document_id, match_basis, confidence,
                    evidence_json, link_status, first_seen_at, last_seen_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'linked', ?, ?)
                """,
                (
                    record.source,
                    record.source_id,
                    document_id,
                    source_match_basis,
                    float(confidence),
                    _json_text(evidence or {}),
                    timestamp,
                    timestamp,
                ),
            )
            self._write_document_collections(
                connection,
                document_id,
                record,
                effect_date_iso=effect_date_iso,
                expire_date_iso=expire_date_iso,
                timestamp=timestamp,
            )

    def link_document_record(
        self,
        *,
        document_id: str,
        record: Any,
        normalized_number: str | None,
        match_basis: str,
        confidence: float = 1.0,
        evidence: Mapping[str, Any] | None = None,
        now: datetime | None = None,
    ) -> None:
        timestamp = _utc_now(now)
        _, effect_date_iso, expire_date_iso = self._record_dates(record)
        with self.transaction() as connection:
            self._update_document_row(
                connection,
                document_id,
                record,
                normalized_number,
                timestamp,
            )
            connection.execute(
                """
                INSERT INTO source_documents(
                    source, source_id, document_id, match_basis, confidence,
                    evidence_json, link_status, first_seen_at, last_seen_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'linked', ?, ?)
                ON CONFLICT(source, source_id) DO UPDATE SET
                    document_id = excluded.document_id,
                    match_basis = excluded.match_basis,
                    confidence = excluded.confidence,
                    evidence_json = excluded.evidence_json,
                    link_status = 'linked',
                    last_seen_at = excluded.last_seen_at
                """,
                (
                    record.source,
                    record.source_id,
                    document_id,
                    match_basis,
                    float(confidence),
                    _json_text(evidence or {}),
                    timestamp,
                    timestamp,
                ),
            )
            self._write_document_collections(
                connection,
                document_id,
                record,
                effect_date_iso=effect_date_iso,
                expire_date_iso=expire_date_iso,
                timestamp=timestamp,
            )

    def touch_source_document(
        self,
        source: str,
        source_id: str,
        *,
        now: datetime | None = None,
    ) -> None:
        timestamp = _utc_now(now)
        with self.transaction() as connection:
            connection.execute(
                """
                UPDATE source_documents
                SET last_seen_at = ?
                WHERE source = ? AND source_id = ?
                """,
                (timestamp, source, source_id),
            )

    def restore_source_document(
        self,
        source: str,
        source_id: str,
        *,
        record: Any,
        normalized_number: str | None,
        now: datetime | None = None,
    ) -> None:
        timestamp = _utc_now(now)
        _, effect_date_iso, expire_date_iso = self._record_dates(record)
        with self.transaction() as connection:
            link = connection.execute(
                """
                SELECT document_id FROM source_documents
                WHERE source = ? AND source_id = ?
                """,
                (source, source_id),
            ).fetchone()
            if link is None:
                return
            document_id = str(link["document_id"])
            connection.execute(
                """
                UPDATE source_documents
                SET link_status = 'linked', last_seen_at = ?
                WHERE source = ? AND source_id = ?
                """,
                (timestamp, source, source_id),
            )
            self._update_document_row(
                connection,
                document_id,
                record,
                normalized_number,
                timestamp,
            )
            self._write_document_collections(
                connection,
                document_id,
                record,
                effect_date_iso=effect_date_iso,
                expire_date_iso=expire_date_iso,
                timestamp=timestamp,
            )

    def update_document_metadata(
        self,
        document_id: str,
        *,
        record: Any,
        normalized_number: str | None,
        now: datetime | None = None,
    ) -> None:
        timestamp = _utc_now(now)
        _, effect_date_iso, expire_date_iso = self._record_dates(record)
        with self.transaction() as connection:
            self._update_document_row(
                connection,
                document_id,
                record,
                normalized_number,
                timestamp,
            )
            self._write_document_collections(
                connection,
                document_id,
                record,
                effect_date_iso=effect_date_iso,
                expire_date_iso=expire_date_iso,
                timestamp=timestamp,
            )

    def get_document(self, document_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM documents WHERE document_id = ?",
                (document_id,),
            ).fetchone()
        return self._dict(row)

    def list_documents(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM documents ORDER BY created_at, document_id"
            ).fetchall()
        return [dict(row) for row in rows]

    def get_source_document(self, source: str, source_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT * FROM source_documents
                WHERE source = ? AND source_id = ?
                """,
                (source, source_id),
            ).fetchone()
        return self._dict(row)

    def list_source_documents(self, document_id: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as connection:
            if document_id is None:
                rows = connection.execute(
                    "SELECT * FROM source_documents ORDER BY source, source_id"
                ).fetchall()
            else:
                rows = connection.execute(
                    """
                    SELECT * FROM source_documents
                    WHERE document_id = ?
                    ORDER BY source, source_id
                    """,
                    (document_id,),
                ).fetchall()
        return [dict(row) for row in rows]

    def get_document_fields(self, document_id: str) -> list[str]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT field_name FROM document_fields
                WHERE document_id = ? ORDER BY field_name
                """,
                (document_id,),
            ).fetchall()
        return [str(row["field_name"]) for row in rows]

    def get_document_organs(self, document_id: str) -> list[str]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT organ_name FROM document_organs
                WHERE document_id = ? ORDER BY organ_name
                """,
                (document_id,),
            ).fetchall()
        return [str(row["organ_name"]) for row in rows]

    def get_document_regions(self, document_id: str) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT document_id, region_code, valid_from, valid_to, updated_at
                FROM document_regions
                WHERE document_id = ?
                ORDER BY region_code, valid_from
                """,
                (document_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def update_document_scope(
        self,
        document_id: str,
        *,
        jurisdiction: str | None,
        level: str | None,
        region_codes: Iterable[str] = (),
        now: datetime | None = None,
    ) -> bool:
        timestamp = _utc_now(now)
        codes = sorted({str(code).strip() for code in region_codes if str(code).strip()})
        with self.transaction() as connection:
            document = connection.execute(
                "SELECT issue_date, effect_date FROM documents WHERE document_id = ?",
                (document_id,),
            ).fetchone()
            if document is None:
                return False
            connection.execute(
                """
                UPDATE documents
                SET jurisdiction = ?,
                    level = COALESCE(?, level),
                    updated_at = ?
                WHERE document_id = ?
                """,
                (jurisdiction, level, timestamp, document_id),
            )
            connection.execute(
                """
                UPDATE legal_revisions
                SET jurisdiction = ?,
                    level = COALESCE(?, level),
                    regions_json = ?
                WHERE document_id = ?
                """,
                (
                    jurisdiction,
                    level,
                    _json_text(codes),
                    document_id,
                ),
            )
            existing_regions = connection.execute(
                "SELECT region_code FROM document_regions WHERE document_id = ?",
                (document_id,),
            ).fetchall()
            for row in existing_regions:
                if str(row["region_code"]) not in codes:
                    connection.execute(
                        """
                        DELETE FROM document_regions
                        WHERE document_id = ? AND region_code = ?
                        """,
                        (document_id, row["region_code"]),
                    )
            if codes:
                valid_from = str(document["effect_date"] or document["issue_date"] or "")
                for code in codes:
                    connection.execute(
                        """
                        INSERT OR IGNORE INTO document_regions(
                            document_id, region_code, valid_from, valid_to, updated_at
                        ) VALUES (?, ?, ?, NULL, ?)
                        """,
                        (document_id, code, valid_from, timestamp),
                    )
        return True

    def _retire_change_candidates_in_tx(
        self,
        connection: sqlite3.Connection,
        revision_id: str,
        timestamp: str,
    ) -> int:
        candidates = connection.execute(
            "UPDATE change_candidates SET status = 'superseded' WHERE source_revision_id = ?",
            (revision_id,),
        ).rowcount
        connection.execute(
            """
            UPDATE review_items
            SET status = 'superseded', updated_at = ?
            WHERE source_revision_id = ? AND status = 'pending_review'
            """,
            (timestamp, revision_id),
        )
        return int(candidates)

    def retire_change_candidates(
        self,
        revision_id: str,
        *,
        now: datetime | None = None,
    ) -> int:
        timestamp = _utc_now(now)
        with self.transaction() as connection:
            return self._retire_change_candidates_in_tx(connection, revision_id, timestamp)

    def record_link_loss(
        self,
        *,
        source: str,
        source_id: str,
        source_url: str | None,
        readable_url: str | None,
        status_code: int,
        detected_at: datetime | None,
        reason: str,
        detail: Mapping[str, Any] | None = None,
    ) -> None:
        timestamp = _utc_now(detected_at)
        with self.transaction() as connection:
            connection.execute(
                """
                INSERT INTO link_losses(
                    source, source_id, detected_at, status_code,
                    source_url, readable_url, reason, detail_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    source,
                    source_id,
                    timestamp,
                    int(status_code),
                    source_url,
                    readable_url,
                    reason,
                    _json_text(detail or {}),
                ),
            )
            connection.execute(
                """
                UPDATE source_documents
                SET link_status = 'lost_404', last_seen_at = ?
                WHERE source = ? AND source_id = ?
                """,
                (timestamp, source, source_id),
            )
            connection.execute(
                """
                UPDATE source_records
                SET fetch_status = CASE
                        WHEN fetch_status = 'pending' THEN 'failed'
                        ELSE fetch_status
                    END,
                    fetch_reason = 'link_lost_404',
                    last_seen_at = ?
                WHERE source = ? AND source_id = ?
                """,
                (timestamp, source, source_id),
            )

    def get_link_losses(self, source: str, source_id: str) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM link_losses
                WHERE source = ? AND source_id = ?
                ORDER BY detected_at, loss_id
                """,
                (source, source_id),
            ).fetchall()
        return [dict(row) for row in rows]

    # ── Objects, responses, and legal revisions ─────────────────────────────

    def register_object(
        self,
        *,
        kind: str,
        content_hash: str,
        object_path: str,
        byte_size: int,
        now: datetime | None = None,
    ) -> bool:
        timestamp = _utc_now(now)
        with self.transaction() as connection:
            cursor = connection.execute(
                """
                INSERT OR IGNORE INTO objects(
                    kind, content_hash, object_path, byte_size, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (kind, content_hash, object_path, int(byte_size), timestamp),
            )
            return cursor.rowcount > 0

    def count_objects(self, kind: str | None = None) -> int:
        with self._connect() as connection:
            if kind is None:
                row = connection.execute("SELECT COUNT(*) AS total FROM objects").fetchone()
            else:
                row = connection.execute(
                    "SELECT COUNT(*) AS total FROM objects WHERE kind = ?",
                    (kind,),
                ).fetchone()
        return int(row["total"]) if row is not None else 0

    def record_source_response(
        self,
        *,
        source: str,
        source_id: str,
        response_hash: str,
        tab: str,
        source_url: str,
        readable_url: str | None,
        fetched_at: datetime | str,
        status_code: int,
        converter_version: str,
        content_type: str | None,
        byte_size: int,
        object_path: str,
        legal_content_hash: str | None,
        metadata: str | Mapping[str, Any],
        now: datetime | None = None,
    ) -> None:
        timestamp = _utc_now(now)
        if isinstance(fetched_at, datetime):
            fetched_iso = _utc_now(fetched_at)
        elif isinstance(fetched_at, str) and fetched_at:
            fetched_iso = fetched_at
        else:
            fetched_iso = timestamp
        metadata_json = metadata if isinstance(metadata, str) else _json_text(metadata)
        with self.transaction() as connection:
            connection.execute(
                """
                INSERT INTO source_responses(
                    source, source_id, response_hash, tab, source_url,
                    readable_url, fetched_at, status_code, converter_version,
                    content_type, byte_size, object_path, legal_content_hash,
                    metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(source, source_id, response_hash, tab) DO UPDATE SET
                    source_url = excluded.source_url,
                    readable_url = excluded.readable_url,
                    fetched_at = excluded.fetched_at,
                    status_code = excluded.status_code,
                    converter_version = excluded.converter_version,
                    content_type = excluded.content_type,
                    byte_size = excluded.byte_size,
                    object_path = excluded.object_path,
                    legal_content_hash = excluded.legal_content_hash,
                    metadata_json = excluded.metadata_json
                """,
                (
                    source,
                    source_id,
                    response_hash,
                    tab,
                    source_url,
                    readable_url,
                    fetched_iso,
                    int(status_code),
                    converter_version,
                    content_type,
                    int(byte_size),
                    object_path,
                    legal_content_hash,
                    metadata_json,
                ),
            )

    def get_source_responses(self, source: str, source_id: str) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM source_responses
                WHERE source = ? AND source_id = ?
                ORDER BY fetched_at, tab, response_hash
                """,
                (source, source_id),
            ).fetchall()
        return [dict(row) for row in rows]

    def save_metadata_evidence(
        self,
        revision_id: str,
        evidence: Iterable[Any],
        *,
        replace: bool = True,
        now: datetime | None = None,
    ) -> int:
        timestamp = _utc_now(now)
        rows: list[tuple[str, ...]] = []
        seen_ids: set[str] = set()
        for item in evidence:
            if isinstance(item, Mapping):
                field_name = str(item.get("field_name") or "").strip()
                value = str(item.get("value") or "").strip()
                evidence_type = str(item.get("evidence_type") or "").strip().casefold()
                field_path = str(item.get("field_path") or "").strip()
                source_hash = item.get("source_hash")
                source_tab = item.get("source_tab")
                taxonomy_hash = item.get("taxonomy_hash")
            else:
                field_name = str(getattr(item, "field_name", "") or "").strip()
                value = str(getattr(item, "value", "") or "").strip()
                evidence_type = str(getattr(item, "evidence_type", "") or "").strip().casefold()
                field_path = str(getattr(item, "field_path", "") or "").strip()
                source_hash = getattr(item, "source_hash", None)
                source_tab = getattr(item, "source_tab", None)
                taxonomy_hash = getattr(item, "taxonomy_hash", None)
            if not field_name or not value:
                continue
            if evidence_type not in {"official", "inferred"}:
                raise ValueError(f"invalid metadata evidence type: {evidence_type}")
            if not field_path:
                raise ValueError("metadata evidence requires field_path")
            raw_key = "|".join(
                [
                    str(revision_id),
                    field_name,
                    value,
                    evidence_type,
                    field_path,
                    str(source_hash or ""),
                    str(source_tab or ""),
                    str(taxonomy_hash or ""),
                ]
            )
            evidence_id = "mde_" + hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:32]
            if evidence_id in seen_ids:
                continue
            seen_ids.add(evidence_id)
            rows.append(
                (
                    evidence_id,
                    str(revision_id),
                    field_name,
                    value,
                    evidence_type,
                    field_path,
                    str(source_hash) if source_hash else None,
                    str(source_tab) if source_tab else None,
                    str(taxonomy_hash) if taxonomy_hash else None,
                    timestamp,
                )
            )
        with self.transaction() as connection:
            if replace:
                connection.execute(
                    "DELETE FROM source_metadata_evidence WHERE revision_id = ?",
                    (str(revision_id),),
                )
            for row in rows:
                connection.execute(
                    """
                    INSERT OR IGNORE INTO source_metadata_evidence(
                        evidence_id, revision_id, field_name, value,
                        evidence_type, field_path, source_hash, source_tab,
                        taxonomy_hash, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    row,
                )
        return len(rows)

    def get_metadata_evidence(
        self,
        revision_id: str | None = None,
        *,
        field_name: str | None = None,
        evidence_type: str | None = None,
    ) -> list[dict[str, Any]]:
        conditions: list[str] = []
        params: list[Any] = []
        if revision_id is not None:
            conditions.append("revision_id = ?")
            params.append(revision_id)
        if field_name is not None:
            conditions.append("field_name = ?")
            params.append(field_name)
        if evidence_type is not None:
            conditions.append("evidence_type = ?")
            params.append(evidence_type)
        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        with self._connect() as connection:
            rows = connection.execute(
                f"""
                SELECT * FROM source_metadata_evidence
                {where}
                ORDER BY revision_id, field_name, evidence_type, value, evidence_id
                """,
                tuple(params),
            ).fetchall()
        return [dict(row) for row in rows]

    def record_metadata_conflicts(
        self,
        revision_id: str,
        conflicts: Iterable[Mapping[str, Any]],
        *,
        now: datetime | None = None,
    ) -> int:
        timestamp = _utc_now(now)
        inserted = 0
        with self.transaction() as connection:
            for conflict in conflicts:
                field_name = str(conflict.get("field_name") or "").strip()
                if not field_name:
                    continue
                raw_key = f"{revision_id}|{field_name}"
                item_id = "metadata_conflict_" + hashlib.sha256(
                    raw_key.encode("utf-8")
                ).hexdigest()[:24]
                cursor = connection.execute(
                    """
                    INSERT INTO review_items(
                        item_id, kind, reference_id, source_revision_id,
                        source_span_id, target_key, missing_fields_json,
                        conflict, status, reason, created_at, updated_at
                    ) VALUES (?, 'metadata_conflict', ?, ?, NULL, ?, '[]', 1,
                              'pending_review', ?, ?, ?)
                    ON CONFLICT(item_id) DO NOTHING
                    """,
                    (
                        item_id,
                        str(revision_id),
                        str(revision_id),
                        field_name,
                        "metadata_conflict",
                        timestamp,
                        timestamp,
                    ),
                )
                inserted += int(cursor.rowcount)
        return inserted

    def count_source_responses(
        self,
        source: str | None = None,
        source_id: str | None = None,
    ) -> int:
        with self._connect() as connection:
            if source is None:
                row = connection.execute(
                    "SELECT COUNT(*) AS total FROM source_responses"
                ).fetchone()
            elif source_id is None:
                row = connection.execute(
                    "SELECT COUNT(*) AS total FROM source_responses WHERE source = ?",
                    (source,),
                ).fetchone()
            else:
                row = connection.execute(
                    """
                    SELECT COUNT(*) AS total FROM source_responses
                    WHERE source = ? AND source_id = ?
                    """,
                    (source, source_id),
                ).fetchone()
        return int(row["total"]) if row is not None else 0

    def _invalidate_approvals_in_tx(
        self,
        connection: sqlite3.Connection,
        document_id: str,
        timestamp: str,
        reason: str,
    ) -> list[str]:
        rows = connection.execute(
            """
            SELECT approval_id FROM review_approvals
            WHERE document_id = ? AND status = 'valid'
            """,
            (document_id,),
        ).fetchall()
        approval_ids = [str(row["approval_id"]) for row in rows]
        if approval_ids:
            connection.execute(
                """
                UPDATE review_approvals
                SET status = 'invalidated', invalidated_at = ?,
                    invalidation_reason = ?
                WHERE document_id = ? AND status = 'valid'
                """,
                (timestamp, reason, document_id),
            )
        return approval_ids

    def create_legal_revision(
        self,
        *,
        document_id: str,
        source: str,
        source_id: str,
        legal_content_hash: str,
        response_hash: str | None,
        document_number: str | None,
        title: str,
        issue_date: date | None,
        effect_date: date | None,
        expire_date: date | None,
        doc_group: str | None,
        doc_type: str | None,
        effect_status: str | None,
        fields: Iterable[str],
        organs: Iterable[str],
        regions: Iterable[str],
        jurisdiction: str | None,
        level: str | None,
        object_path: str,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        timestamp = _utc_now(now)
        issue_iso = issue_date.isoformat() if issue_date else None
        effect_iso = effect_date.isoformat() if effect_date else None
        expire_iso = expire_date.isoformat() if expire_date else None
        with self.transaction() as connection:
            existing = connection.execute(
                """
                SELECT revision_id FROM legal_revisions
                WHERE document_id = ? AND legal_content_hash = ?
                """,
                (document_id, legal_content_hash),
            ).fetchone()
            document_row = connection.execute(
                "SELECT current_revision_id FROM documents WHERE document_id = ?",
                (document_id,),
            ).fetchone()
            current_revision_id = (
                str(document_row["current_revision_id"])
                if document_row is not None and document_row["current_revision_id"]
                else None
            )
            if existing is not None:
                existing_id = str(existing["revision_id"])
                invalidated: list[str] = []
                if current_revision_id != existing_id:
                    invalidated = self._invalidate_approvals_in_tx(
                        connection,
                        document_id,
                        timestamp,
                        "legal_revision_changed",
                    )
                    connection.execute(
                        "UPDATE legal_revisions SET is_current = 0 WHERE document_id = ?",
                        (document_id,),
                    )
                    connection.execute(
                        "UPDATE legal_revisions SET is_current = 1 WHERE revision_id = ?",
                        (existing_id,),
                    )
                    connection.execute(
                        """
                        UPDATE documents SET current_revision_id = ?, updated_at = ?
                        WHERE document_id = ?
                        """,
                        (existing_id, timestamp, document_id),
                    )
                return {
                    "revision_id": existing_id,
                    "created_new": False,
                    "current_changed": current_revision_id != existing_id,
                    "previous_revision_id": current_revision_id,
                    "invalidated_approval_ids": tuple(invalidated),
                }

            invalidated = self._invalidate_approvals_in_tx(
                connection,
                document_id,
                timestamp,
                "legal_revision_changed",
            )
            revision_id = revision_id_for(document_id, legal_content_hash)
            connection.execute(
                "UPDATE legal_revisions SET is_current = 0 WHERE document_id = ?",
                (document_id,),
            )
            connection.execute(
                """
                INSERT INTO legal_revisions(
                    revision_id, document_id, legal_content_hash, response_hash,
                    source, source_id, document_number, title, issue_date,
                    effect_date, expire_date, doc_group, doc_type, effect_status,
                    fields_json, organs_json, regions_json, jurisdiction, level,
                    object_path, created_at, is_current
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                """,
                (
                    revision_id,
                    document_id,
                    legal_content_hash,
                    response_hash,
                    source,
                    source_id,
                    document_number,
                    title,
                    issue_iso,
                    effect_iso,
                    expire_iso,
                    doc_group,
                    doc_type,
                    effect_status,
                    json.dumps(list(fields), ensure_ascii=False),
                    json.dumps(list(organs), ensure_ascii=False),
                    json.dumps(list(regions), ensure_ascii=False),
                    jurisdiction,
                    level,
                    object_path,
                    timestamp,
                ),
            )
            connection.execute(
                """
                UPDATE documents SET
                    current_revision_id = ?, updated_at = ?,
                    canonical_number = COALESCE(?, canonical_number),
                    title = CASE WHEN ? != '' THEN ? ELSE title END,
                    issue_date = COALESCE(?, issue_date),
                    effect_date = COALESCE(?, effect_date),
                    expire_date = COALESCE(?, expire_date),
                    doc_group = COALESCE(?, doc_group),
                    doc_type = COALESCE(?, doc_type),
                    effect_status = COALESCE(?, effect_status),
                    jurisdiction = COALESCE(?, jurisdiction),
                    level = COALESCE(?, level)
                WHERE document_id = ?
                """,
                (
                    revision_id,
                    timestamp,
                    document_number,
                    title,
                    title,
                    issue_iso,
                    effect_iso,
                    expire_iso,
                    doc_group,
                    doc_type,
                    effect_status,
                    jurisdiction,
                    level,
                    document_id,
                ),
            )
            return {
                "revision_id": revision_id,
                "created_new": True,
                "current_changed": True,
                "previous_revision_id": current_revision_id,
                "invalidated_approval_ids": tuple(invalidated),
            }

    def get_legal_revision(self, revision_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM legal_revisions WHERE revision_id = ?",
                (revision_id,),
            ).fetchone()
        return self._dict(row)

    def get_current_revision(self, document_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT lr.* FROM legal_revisions lr
                JOIN documents d ON d.current_revision_id = lr.revision_id
                WHERE d.document_id = ?
                """,
                (document_id,),
            ).fetchone()
        return self._dict(row)

    def count_legal_revisions(self, document_id: str | None = None) -> int:
        with self._connect() as connection:
            if document_id is None:
                row = connection.execute(
                    "SELECT COUNT(*) AS total FROM legal_revisions"
                ).fetchone()
            else:
                row = connection.execute(
                    "SELECT COUNT(*) AS total FROM legal_revisions WHERE document_id = ?",
                    (document_id,),
                ).fetchone()
        return int(row["total"]) if row is not None else 0

    def approve_review(
        self,
        document_id: str,
        revision_id: str,
        *,
        approved_by: str,
        basis: str,
        effect_date: str | None = None,
        scope: Mapping[str, Any] | None = None,
        now: datetime | None = None,
    ) -> str:
        timestamp = _utc_now(now)
        revision = self.get_legal_revision(revision_id)
        if revision is None or revision["document_id"] != document_id:
            raise ValueError("revision does not belong to document")
        approval_id = uuid.uuid4().hex
        with self.transaction() as connection:
            connection.execute(
                """
                INSERT INTO review_approvals(
                    approval_id, document_id, revision_id, effect_date,
                    scope_json, approved_by, basis, created_at, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'valid')
                """,
                (
                    approval_id,
                    document_id,
                    revision_id,
                    effect_date,
                    _json_text(scope or {}),
                    approved_by,
                    basis,
                    timestamp,
                ),
            )
        return approval_id

    def get_review_approval(self, approval_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM review_approvals WHERE approval_id = ?",
                (approval_id,),
            ).fetchone()
        return self._dict(row)

    def review_approval_is_valid(self, approval_id: str) -> bool:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT ra.status, d.current_revision_id AS current_revision_id,
                       ra.revision_id AS revision_id
                FROM review_approvals ra
                JOIN documents d ON d.document_id = ra.document_id
                WHERE ra.approval_id = ?
                """,
                (approval_id,),
            ).fetchone()
        if row is None:
            return False
        return (
            row["status"] == "valid"
            and row["current_revision_id"] == row["revision_id"]
        )

    def invalidate_approvals(
        self,
        document_id: str,
        reason: str,
        *,
        now: datetime | None = None,
    ) -> list[str]:
        timestamp = _utc_now(now)
        with self.transaction() as connection:
            return self._invalidate_approvals_in_tx(
                connection,
                document_id,
                timestamp,
                reason,
            )

    # ── Attachments and OCR queue ──────────────────────────────────────────

    def upsert_attachments(
        self,
        *,
        source: str,
        source_id: str,
        attachments: Iterable[Any],
        now: datetime | None = None,
    ) -> None:
        timestamp = _utc_now(now)
        items = list(attachments)
        if not items:
            return
        with self.transaction() as connection:
            for attachment in items:
                allowed = bool(getattr(attachment, "allowed", False))
                scanned = bool(getattr(attachment, "scanned", False))
                if not allowed:
                    status = "attachment_blocked"
                elif scanned:
                    status = "ocr_review"
                else:
                    status = "available"
                images_json = json.dumps(
                    list(getattr(attachment, "images", ()) or ()),
                    ensure_ascii=False,
                )
                page_count = getattr(attachment, "page_count", None)
                connection.execute(
                    """
                    INSERT INTO attachments(
                        attachment_id, source, source_id, url, file_type,
                        data_source_id, allowed, scanned, status, page_count,
                        images_json, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(attachment_id) DO UPDATE SET
                        url = excluded.url,
                        file_type = excluded.file_type,
                        data_source_id = excluded.data_source_id,
                        allowed = excluded.allowed,
                        scanned = excluded.scanned,
                        status = excluded.status,
                        page_count = excluded.page_count,
                        images_json = excluded.images_json,
                        updated_at = excluded.updated_at
                    """,
                    (
                        attachment.attachment_id,
                        source,
                        source_id,
                        getattr(attachment, "url", None),
                        getattr(attachment, "file_type", None),
                        getattr(attachment, "data_source_id", None),
                        int(allowed),
                        int(scanned),
                        status,
                        page_count,
                        images_json,
                        timestamp,
                        timestamp,
                    ),
                )
                if status == "ocr_review":
                    connection.execute(
                        """
                        INSERT INTO ocr_queue(
                            attachment_id, source, source_id, status,
                            page_count, images_json, reason, queued_at, updated_at
                        ) VALUES (?, ?, ?, 'pending_review', ?, ?, ?, ?, ?)
                        ON CONFLICT(attachment_id) DO UPDATE SET
                            page_count = excluded.page_count,
                            images_json = excluded.images_json,
                            updated_at = excluded.updated_at
                        """,
                        (
                            attachment.attachment_id,
                            source,
                            source_id,
                            page_count,
                            images_json,
                            "scanned_attachment_pending_ocr",
                            timestamp,
                            timestamp,
                        ),
                    )

    def get_attachments(self, source: str, source_id: str) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM attachments
                WHERE source = ? AND source_id = ?
                ORDER BY created_at, attachment_id
                """,
                (source, source_id),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_ocr_queue(
        self,
        source: str | None = None,
        source_id: str | None = None,
    ) -> list[dict[str, Any]]:
        with self._connect() as connection:
            if source is None:
                rows = connection.execute(
                    "SELECT * FROM ocr_queue ORDER BY queued_at, attachment_id"
                ).fetchall()
            elif source_id is None:
                rows = connection.execute(
                    """
                    SELECT * FROM ocr_queue
                    WHERE source = ? ORDER BY queued_at, attachment_id
                    """,
                    (source,),
                ).fetchall()
            else:
                rows = connection.execute(
                    """
                    SELECT * FROM ocr_queue
                    WHERE source = ? AND source_id = ?
                    ORDER BY queued_at, attachment_id
                    """,
                    (source, source_id),
                ).fetchall()
        return [dict(row) for row in rows]

    def upsert_source_record_from_document(
        self,
        document: Any,
        *,
        fetch_status: str,
        fetch_reason: str | None,
        now: datetime | None = None,
    ) -> None:
        timestamp = _utc_now(now)
        with self.transaction() as connection:
            self._upsert_source_record(
                connection,
                document,
                range_start=None,
                range_end=None,
                run_id=None,
                timestamp=timestamp,
            )
            connection.execute(
                """
                UPDATE source_records
                SET fetch_status = ?, fetch_reason = ?, last_seen_at = ?
                WHERE source = ? AND source_id = ?
                """,
                (
                    fetch_status,
                    fetch_reason,
                    timestamp,
                    document.source,
                    document.source_id,
                ),
            )

    # ── Parsed revisions, spans, and snapshots ─────────────────────────────

    def save_parsed_document(
        self,
        parsed: Any,
        *,
        object_path: str,
        parsed_hash: str,
        legal_revision_id: str | None = None,
        is_current: bool = True,
        now: datetime | None = None,
        retire_revision_id: str | None = None,
        invalidate_dependencies: Mapping[str, Any] | None = None,
        candidates: Iterable[Any] | None = None,
    ) -> None:
        timestamp = _utc_now(now)
        effective_legal_revision_id = legal_revision_id or parsed.revision_id
        seen_span_ids: set[str] = set()
        for span in parsed.spans:
            if span.span_id in seen_span_ids:
                raise ValueError(f"duplicate span_id in parsed document: {span.span_id}")
            seen_span_ids.add(span.span_id)
        with self.transaction() as connection:
            if is_current:
                connection.execute(
                    """
                    UPDATE parsed_revisions
                    SET is_current = 0
                    WHERE COALESCE(legal_revision_id, revision_id) = ?
                      AND revision_id <> ?
                    """,
                    (effective_legal_revision_id, parsed.revision_id),
                )
            connection.execute(
                """
                INSERT INTO parsed_revisions(
                    revision_id, document_id, source, source_id,
                    legal_content_hash, parsed_hash, parser_version,
                    object_path, parsed_at, legal_revision_id, is_current
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(revision_id) DO UPDATE SET
                    document_id = excluded.document_id,
                    source = excluded.source,
                    source_id = excluded.source_id,
                    legal_content_hash = excluded.legal_content_hash,
                    parsed_hash = excluded.parsed_hash,
                    parser_version = excluded.parser_version,
                    object_path = excluded.object_path,
                    parsed_at = excluded.parsed_at,
                    legal_revision_id = excluded.legal_revision_id,
                    is_current = excluded.is_current
                """,
                (
                    parsed.revision_id,
                    parsed.document_id,
                    parsed.source,
                    parsed.source_id,
                    parsed.legal_content_hash,
                    parsed_hash,
                    parsed.parser_version,
                    object_path,
                    timestamp,
                    effective_legal_revision_id,
                    int(bool(is_current)),
                ),
            )
            connection.execute(
                "DELETE FROM spans WHERE revision_id = ?",
                (parsed.revision_id,),
            )
            for span in parsed.spans:
                connection.execute(
                    """
                    INSERT INTO spans(
                        span_id, revision_id, document_id, source, source_id,
                        section_id, kind, label, structural_path, occurrence,
                        start_offset, end_offset, text, parent_span_id, heading,
                        table_title, table_units_json, amendment_target,
                        review_required, review_reason
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        span.span_id,
                        parsed.revision_id,
                        parsed.document_id,
                        parsed.source,
                        parsed.source_id,
                        span.section_id,
                        span.kind,
                        span.label,
                        span.structural_path,
                        int(span.occurrence),
                        int(span.start),
                        int(span.end),
                        span.text,
                        span.parent_span_id,
                        span.heading,
                        span.table_title,
                        json.dumps(list(span.table_units), ensure_ascii=False),
                        span.amendment_target,
                        int(bool(span.review_required)),
                        span.review_reason,
                    ),
                )
            if retire_revision_id:
                self._retire_change_candidates_in_tx(
                    connection,
                    retire_revision_id,
                    timestamp,
                )
            if invalidate_dependencies:
                self._invalidate_review_dependencies_in_tx(
                    connection,
                    timestamp,
                    **dict(invalidate_dependencies),
                )
            if candidates is not None:
                self._save_change_candidates_in_tx(
                    connection,
                    list(candidates),
                    timestamp,
                )

    def get_parsed_revision(self, revision_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM parsed_revisions WHERE revision_id = ?",
                (revision_id,),
            ).fetchone()
        return self._dict(row)

    def get_active_parsed_revision(self, legal_revision_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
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
        return self._dict(row)

    def list_current_parsed_revisions(self, source: str | None = None) -> list[dict[str, Any]]:
        clauses = ["pr.is_current = 1"]
        params: list[Any] = []
        if source is not None:
            clauses.append("pr.source = ?")
            params.append(source)
        where = " AND ".join(clauses)
        with self._connect() as connection:
            rows = connection.execute(
                f"""
                SELECT pr.*
                FROM parsed_revisions pr
                JOIN documents d
                  ON d.current_revision_id = COALESCE(pr.legal_revision_id, pr.revision_id)
                WHERE {where}
                ORDER BY pr.document_id, pr.revision_id
                """,
                params,
            ).fetchall()
        return [dict(row) for row in rows]

    def get_span(self, span_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM spans WHERE span_id = ?",
                (span_id,),
            ).fetchone()
        return self._dict(row)

    def list_spans(self, revision_id: str) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM spans
                WHERE revision_id = ?
                ORDER BY start_offset, end_offset, span_id
                """,
                (revision_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def create_snapshot(
        self,
        snapshot_id: str,
        revision_ids: Iterable[str],
        *,
        status: str = "ready",
        manifest_path: str | None = None,
        coverage_path: str | None = None,
        now: datetime | None = None,
    ) -> str:
        timestamp = _utc_now(now)
        wanted = {str(item) for item in revision_ids}
        with self.transaction() as connection:
            for revision_id in wanted:
                row = connection.execute(
                    "SELECT 1 FROM parsed_revisions WHERE revision_id = ?",
                    (revision_id,),
                ).fetchone()
                if row is None:
                    raise ValueError(f"snapshot references unknown revision: {revision_id}")
            existing = connection.execute(
                "SELECT * FROM snapshots WHERE snapshot_id = ?",
                (snapshot_id,),
            ).fetchone()
            if existing is not None:
                existing_ids = {
                    str(row["revision_id"])
                    for row in connection.execute(
                        """
                        SELECT revision_id FROM snapshot_revisions
                        WHERE snapshot_id = ?
                        """,
                        (snapshot_id,),
                    ).fetchall()
                }
                if existing_ids != wanted:
                    raise ValueError("snapshot is immutable and already has different revisions")
                return snapshot_id
            metadata_entries: list[dict[str, Any]] = []
            for revision_id in sorted(wanted):
                metadata_hash, metadata, metadata_json = _snapshot_member_metadata(
                    connection,
                    revision_id,
                )
                metadata_entries.append(
                    {
                        "revision_id": revision_id,
                        "document_id": str(metadata["document_id"]),
                        "metadata_json": metadata_json,
                        "metadata_hash": metadata_hash,
                    }
                )
            snapshot_metadata_hash = _snapshot_metadata_hash(metadata_entries)
            effective_coverage_path = coverage_path
            effective_coverage_sha: str | None = None
            if coverage_path:
                source = Path(str(coverage_path))
                if not source.is_absolute():
                    source = self.data_dir / source
                if not source.is_file():
                    raise ValueError(f"snapshot coverage file is missing: {coverage_path}")
                raw_coverage = source.read_bytes()
                effective_coverage_sha = hashlib.sha256(raw_coverage).hexdigest()
                relative_coverage = (
                    Path("releases") / snapshot_id / "coverage.json"
                ).as_posix()
                target = self.data_dir / relative_coverage
                if target.exists():
                    if target.read_bytes() != raw_coverage:
                        raise ValueError(
                            f"snapshot coverage copy differs for {snapshot_id}"
                        )
                else:
                    _store_atomic_write(target, raw_coverage)
                effective_coverage_path = relative_coverage
            connection.execute(
                """
                INSERT INTO snapshots(
                    snapshot_id, status, created_at, manifest_path, coverage_path,
                    metadata_hash, coverage_sha256
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    snapshot_id,
                    status,
                    timestamp,
                    manifest_path,
                    effective_coverage_path,
                    snapshot_metadata_hash,
                    effective_coverage_sha,
                ),
            )
            for revision_id in sorted(wanted):
                connection.execute(
                    """
                    INSERT INTO snapshot_revisions(snapshot_id, revision_id)
                    VALUES (?, ?)
                    """,
                    (snapshot_id, revision_id),
                )
            for entry in metadata_entries:
                connection.execute(
                    """
                    INSERT INTO snapshot_revision_metadata(
                        snapshot_id, revision_id, document_id, metadata_json,
                        metadata_hash, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        snapshot_id,
                        entry["revision_id"],
                        entry["document_id"],
                        entry["metadata_json"],
                        entry["metadata_hash"],
                        timestamp,
                    ),
                )
        return snapshot_id

    def get_snapshot(self, snapshot_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM snapshots WHERE snapshot_id = ?",
                (snapshot_id,),
            ).fetchone()
        return self._dict(row)

    def get_active_snapshot_id(self) -> str | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT snapshot_id FROM active_snapshot WHERE slot = 'serving'"
            ).fetchone()
        return str(row["snapshot_id"]) if row is not None else None

    def get_active_snapshot(self) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT s.*, a.activated_at AS activated_at,
                       a.manifest_hash AS active_manifest_hash
                FROM active_snapshot a
                JOIN snapshots s ON s.snapshot_id = a.snapshot_id
                WHERE a.slot = 'serving'
                """
            ).fetchone()
        return self._dict(row)

    def set_active_snapshot(
        self,
        snapshot_id: str,
        *,
        manifest_hash: str | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        timestamp = _utc_now(now)
        with self.transaction() as connection:
            snapshot = connection.execute(
                "SELECT * FROM snapshots WHERE snapshot_id = ?",
                (snapshot_id,),
            ).fetchone()
            if snapshot is None:
                raise ValueError(f"unknown snapshot: {snapshot_id}")
            if str(snapshot["status"]) != "ready":
                raise ValueError(
                    f"snapshot is not ready for activation: {snapshot_id}"
                )
            previous = connection.execute(
                "SELECT snapshot_id FROM active_snapshot WHERE slot = 'serving'"
            ).fetchone()
            connection.execute(
                """
                INSERT INTO active_snapshot(
                    slot, snapshot_id, activated_at, manifest_hash
                ) VALUES ('serving', ?, ?, ?)
                ON CONFLICT(slot) DO UPDATE SET
                    snapshot_id = excluded.snapshot_id,
                    activated_at = excluded.activated_at,
                    manifest_hash = excluded.manifest_hash
                """,
                (snapshot_id, timestamp, manifest_hash),
            )
        return {
            "snapshot_id": snapshot_id,
            "previous_snapshot_id": (
                str(previous["snapshot_id"]) if previous is not None else None
            ),
            "activated_at": timestamp,
        }

    def snapshot_has_revision(self, snapshot_id: str, revision_id: str) -> bool:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT 1 FROM snapshot_revisions
                WHERE snapshot_id = ? AND revision_id = ?
                """,
                (snapshot_id, revision_id),
            ).fetchone()
        return row is not None

    def list_snapshot_revisions(self, snapshot_id: str) -> list[str]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT revision_id FROM snapshot_revisions
                WHERE snapshot_id = ?
                ORDER BY revision_id
                """,
                (snapshot_id,),
            ).fetchall()
        return [str(row["revision_id"]) for row in rows]

    def list_snapshot_revision_metadata(self, snapshot_id: str) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT snapshot_id, revision_id, document_id, metadata_json,
                       metadata_hash, created_at
                FROM snapshot_revision_metadata
                WHERE snapshot_id = ?
                ORDER BY revision_id
                """,
                (snapshot_id,),
            ).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            try:
                item["metadata"] = json.loads(str(item.pop("metadata_json")))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"invalid frozen snapshot metadata for {snapshot_id}"
                ) from exc
            result.append(item)
        return result

    def get_snapshot_revision_metadata(
        self,
        snapshot_id: str,
        revision_id: str,
    ) -> dict[str, Any] | None:
        for item in self.list_snapshot_revision_metadata(snapshot_id):
            if str(item["revision_id"]) == str(revision_id):
                return item
        return None

    def current_snapshot_metadata_hash(self, revision_ids: Iterable[str]) -> str:
        wanted = sorted({str(item) for item in revision_ids})
        entries: list[dict[str, Any]] = []
        with self._connect() as connection:
            for revision_id in wanted:
                metadata_hash, _, _ = _snapshot_member_metadata(
                    connection,
                    revision_id,
                )
                entries.append(
                    {
                        "revision_id": revision_id,
                        "metadata_hash": metadata_hash,
                    }
                )
        return _snapshot_metadata_hash(entries)

    def save_snapshot_metadata_rows(
        self,
        snapshot_id: str,
        entries: Sequence[Mapping[str, Any]],
        *,
        now: datetime | None = None,
    ) -> str:
        timestamp = _utc_now(now)
        normalized: list[dict[str, Any]] = []
        for entry in entries:
            metadata = entry.get("metadata")
            if metadata is None:
                metadata = json.loads(str(entry["metadata_json"]))
            metadata_json = _canonical_json_text(metadata)
            metadata_hash = _canonical_json_sha256(metadata)
            normalized.append(
                {
                    "revision_id": str(entry["revision_id"]),
                    "document_id": str(entry["document_id"]),
                    "metadata_json": metadata_json,
                    "metadata_hash": metadata_hash,
                }
            )
        snapshot_metadata_hash = _snapshot_metadata_hash(normalized)
        with self.transaction() as connection:
            snapshot = connection.execute(
                "SELECT snapshot_id FROM snapshots WHERE snapshot_id = ?",
                (snapshot_id,),
            ).fetchone()
            if snapshot is None:
                raise ValueError(f"unknown snapshot: {snapshot_id}")
            snapshot_revisions = {
                str(row["revision_id"])
                for row in connection.execute(
                    "SELECT revision_id FROM snapshot_revisions WHERE snapshot_id = ?",
                    (snapshot_id,),
                ).fetchall()
            }
            entry_revisions = {item["revision_id"] for item in normalized}
            if snapshot_revisions != entry_revisions:
                raise ValueError(
                    "snapshot metadata rows must match snapshot revisions"
                )
            connection.execute(
                "DELETE FROM snapshot_revision_metadata WHERE snapshot_id = ?",
                (snapshot_id,),
            )
            for item in sorted(normalized, key=lambda row: row["revision_id"]):
                connection.execute(
                    """
                    INSERT INTO snapshot_revision_metadata(
                        snapshot_id, revision_id, document_id, metadata_json,
                        metadata_hash, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        snapshot_id,
                        item["revision_id"],
                        item["document_id"],
                        item["metadata_json"],
                        item["metadata_hash"],
                        timestamp,
                    ),
                )
            connection.execute(
                "UPDATE snapshots SET metadata_hash = ? WHERE snapshot_id = ?",
                (snapshot_metadata_hash, snapshot_id),
            )
        return snapshot_metadata_hash

    def set_snapshot_coverage(
        self,
        snapshot_id: str,
        coverage_path: str | Path,
        *,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        del now
        path = Path(str(coverage_path))
        if not path.is_absolute():
            path = self.data_dir / path
        if not path.is_file():
            raise ValueError(f"snapshot coverage file is missing: {coverage_path}")
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        try:
            stored_path = path.resolve().relative_to(self.data_dir.resolve()).as_posix()
        except ValueError:
            stored_path = str(path.resolve())
        with self.transaction() as connection:
            snapshot = connection.execute(
                "SELECT snapshot_id FROM snapshots WHERE snapshot_id = ?",
                (snapshot_id,),
            ).fetchone()
            if snapshot is None:
                raise ValueError(f"unknown snapshot: {snapshot_id}")
            connection.execute(
                """
                UPDATE snapshots
                SET coverage_path = ?, coverage_sha256 = ?
                WHERE snapshot_id = ?
                """,
                (stored_path, digest, snapshot_id),
            )
        return {"coverage_path": stored_path, "coverage_sha256": digest}

    def update_snapshot_status(
        self,
        snapshot_id: str,
        status: str,
        *,
        manifest_path: str | None = None,
        coverage_path: str | None = None,
        now: datetime | None = None,
    ) -> None:
        with self.transaction() as connection:
            connection.execute(
                """
                UPDATE snapshots
                SET status = ?,
                    manifest_path = COALESCE(?, manifest_path),
                    coverage_path = COALESCE(?, coverage_path)
                WHERE snapshot_id = ?
                """,
                (status, manifest_path, coverage_path, snapshot_id),
            )

    def list_snapshots(self, status: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as connection:
            if status is None:
                rows = connection.execute(
                    "SELECT * FROM snapshots ORDER BY created_at, snapshot_id"
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT * FROM snapshots WHERE status = ? ORDER BY created_at, snapshot_id",
                    (status,),
                ).fetchall()
        return [dict(row) for row in rows]

    # ── Change candidates, review queue, and applicability rules ───────────

    @staticmethod
    def _value_iso(value: Any) -> str | None:
        if value is None:
            return None
        if isinstance(value, datetime):
            return _utc_now(value)
        if isinstance(value, date):
            return value.isoformat()
        text = str(value).strip()
        return text or None

    def _save_change_candidates_in_tx(
        self,
        connection: sqlite3.Connection,
        items: Sequence[Any],
        timestamp: str,
    ) -> int:
        queued = 0
        for candidate in items:
            target = getattr(candidate, "target", None)
            target_scope = str(getattr(target, "scope", "unknown"))
            target_document_number = getattr(target, "document_number", None)
            target_article = getattr(target, "article", None)
            target_clause = getattr(target, "clause", None)
            target_point = getattr(target, "point", None)
            effective_iso = self._value_iso(getattr(candidate, "effective_date", None))
            effective_basis = getattr(candidate, "effective_date_basis", None)
            source_document_number = getattr(candidate, "source_document_number", None)
            creates_target = int(bool(getattr(candidate, "creates_target", False)))
            conflict = int(bool(getattr(candidate, "conflict", False)))
            review_reason = getattr(candidate, "review_reason", None)
            extracted_at = getattr(candidate, "extracted_at", None)
            if not isinstance(extracted_at, str) or not extracted_at:
                extracted_at = timestamp
            content = (
                str(candidate.source_revision_id),
                str(candidate.source_span_id),
                source_document_number,
                str(candidate.change_type),
                target_scope,
                target_document_number,
                target_article,
                target_clause,
                target_point,
                str(candidate.evidence_text),
                effective_iso,
                effective_basis,
                creates_target,
                conflict,
                review_reason,
            )
            existing = connection.execute(
                "SELECT * FROM change_candidates WHERE candidate_id = ?",
                (candidate.candidate_id,),
            ).fetchone()
            if existing is not None:
                existing_content = (
                    str(existing["source_revision_id"]),
                    str(existing["source_span_id"]),
                    existing["source_document_number"],
                    str(existing["change_type"]),
                    str(existing["target_scope"]),
                    existing["target_document_number"],
                    existing["target_article"],
                    existing["target_clause"],
                    existing["target_point"],
                    str(existing["evidence_text"]),
                    existing["effective_date"],
                    existing["effective_date_basis"],
                    int(existing["creates_target"]),
                    int(existing["conflict"]),
                    existing["review_reason"],
                )
                if existing_content != content:
                    raise ValueError(
                        f"change candidate content mismatch for {candidate.candidate_id}"
                    )
            else:
                connection.execute(
                    """
                    INSERT INTO change_candidates(
                        candidate_id, source_revision_id, source_span_id,
                        source_document_number, change_type, target_scope,
                        target_document_number, target_article, target_clause,
                        target_point, evidence_text, effective_date,
                        effective_date_basis, creates_target, conflict,
                        review_reason, status, extracted_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        candidate.candidate_id,
                        candidate.source_revision_id,
                        candidate.source_span_id,
                        source_document_number,
                        candidate.change_type,
                        target_scope,
                        target_document_number,
                        target_article,
                        target_clause,
                        target_point,
                        candidate.evidence_text,
                        effective_iso,
                        effective_basis,
                        creates_target,
                        conflict,
                        review_reason,
                        getattr(candidate, "status", "pending_review"),
                        extracted_at,
                    ),
                )
            missing: list[str] = []
            if target_scope == "unknown" or (
                target_scope != "document"
                and not any((target_article, target_clause, target_point))
                and not target_document_number
            ):
                missing.append("target")
            if effective_iso is None:
                missing.append("effective_date")
            if conflict:
                missing.append("conflict")
            if missing:
                item_id = f"review_{candidate.candidate_id}"
                target_key = (
                    f"{target_scope}:{target_document_number or ''}:"
                    f"{target_article or ''}:{target_clause or ''}:{target_point or ''}"
                )
                reason = review_reason or (
                    "conflicting_changes"
                    if "conflict" in missing
                    else ("missing_target" if "target" in missing else "missing_effective_date")
                )
                inserted = connection.execute(
                    """
                    INSERT INTO review_items(
                        item_id, kind, reference_id, source_revision_id,
                        source_span_id, target_key, missing_fields_json,
                        conflict, status, reason, created_at, updated_at
                    ) VALUES (?, 'change_candidate', ?, ?, ?, ?, ?, ?, 'pending_review', ?, ?, ?)
                    ON CONFLICT(item_id) DO NOTHING
                    """,
                    (
                        item_id,
                        candidate.candidate_id,
                        candidate.source_revision_id,
                        candidate.source_span_id,
                        target_key,
                        json.dumps(missing, ensure_ascii=False),
                        conflict,
                        reason,
                        timestamp,
                        timestamp,
                    ),
                ).rowcount
                queued += int(inserted)
        return queued

    def save_change_candidates(
        self,
        candidates: Iterable[Any],
        *,
        now: datetime | None = None,
    ) -> int:
        timestamp = _utc_now(now)
        items = list(candidates)
        with self.transaction() as connection:
            return self._save_change_candidates_in_tx(connection, items, timestamp)

    def get_change_candidate(self, candidate_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM change_candidates WHERE candidate_id = ?",
                (candidate_id,),
            ).fetchone()
        return self._dict(row)

    def list_change_candidates(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM change_candidates ORDER BY extracted_at, candidate_id"
            ).fetchall()
        return [dict(row) for row in rows]

    def list_review_items(
        self,
        *,
        status: str | None = None,
        kind: str | None = None,
    ) -> list[dict[str, Any]]:
        conditions: list[str] = []
        params: list[Any] = []
        if status is not None:
            conditions.append("status = ?")
            params.append(status)
        if kind is not None:
            conditions.append("kind = ?")
            params.append(kind)
        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        with self._connect() as connection:
            rows = connection.execute(
                f"SELECT * FROM review_items {where} ORDER BY created_at, item_id",
                tuple(params),
            ).fetchall()
        return [dict(row) for row in rows]

    def _refresh_rule_review_status(
        self,
        connection: sqlite3.Connection,
        rule_id: str,
        timestamp: str,
    ) -> None:
        rule_row = connection.execute(
            "SELECT * FROM applicability_rules WHERE rule_id = ?",
            (rule_id,),
        ).fetchone()
        rows = connection.execute(
            "SELECT * FROM review_decisions WHERE rule_id = ?",
            (rule_id,),
        ).fetchall()
        decisions = [dict(row) for row in rows]
        if any(
            str(item.get("status")) == "valid"
            and str(item.get("decision")) == "rejected"
            for item in decisions
        ):
            review_status = "rejected"
        elif rule_row is not None and _decisions_approve_rule(
            dict(rule_row),
            decisions,
        ):
            review_status = "approved"
        else:
            review_status = "pending_review"
        connection.execute(
            """
            UPDATE applicability_rules
            SET review_status = ?, updated_at = ?
            WHERE rule_id = ?
            """,
            (review_status, timestamp, rule_id),
        )

    def _record_review_decision_in_tx(
        self,
        connection: sqlite3.Connection,
        *,
        timestamp: str,
        rule_id: str | None = None,
        candidate_id: str | None = None,
        proposal_hash: str | None = None,
        document_id: str | None = None,
        revision_id: str,
        span_id: str,
        decision_role: str,
        decision: str,
        approved_by: str,
        basis: str,
        scope: Mapping[str, Any] | None = None,
        target_key: str | None = None,
        target_document_number: str | None = None,
        change_type: str | None = None,
        effective_date: date | str | None = None,
        status: str = "valid",
        decision_id: str | None = None,
        invalidated_at: str | None = None,
        invalidation_reason: str | None = None,
    ) -> str:
        if decision_role not in {"source_maintainer", "legal_reviewer"}:
            raise ValueError(f"unknown review role: {decision_role}")
        if decision not in {"approved", "rejected", "needs_review"}:
            raise ValueError(f"unknown review decision: {decision}")
        if not str(approved_by).strip() or not str(basis).strip():
            raise ValueError("review decision requires approver and basis")
        decision_id = decision_id or uuid.uuid4().hex
        connection.execute(
            """
            INSERT INTO review_decisions(
                decision_id, rule_id, candidate_id, proposal_hash, document_id,
                revision_id, span_id, decision_role, decision, approved_by,
                basis, scope_json, target_key, target_document_number,
                change_type, effective_date, created_at, status,
                invalidated_at, invalidation_reason
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                decision_id,
                rule_id,
                candidate_id,
                proposal_hash,
                document_id,
                revision_id,
                span_id,
                decision_role,
                decision,
                str(approved_by),
                str(basis),
                _json_text(scope or {}),
                target_key,
                target_document_number,
                change_type,
                self._value_iso(effective_date),
                timestamp,
                status,
                invalidated_at,
                invalidation_reason,
            ),
        )
        if rule_id:
            self._refresh_rule_review_status(connection, rule_id, timestamp)
        return decision_id

    def record_review_decision(
        self,
        *,
        rule_id: str | None = None,
        candidate_id: str | None = None,
        proposal_hash: str | None = None,
        document_id: str | None = None,
        revision_id: str,
        span_id: str,
        decision_role: str,
        decision: str,
        approved_by: str,
        basis: str,
        scope: Mapping[str, Any] | None = None,
        target_key: str | None = None,
        target_document_number: str | None = None,
        change_type: str | None = None,
        effective_date: date | str | None = None,
        now: datetime | None = None,
    ) -> str:
        timestamp = _utc_now(now)
        with self.transaction() as connection:
            return self._record_review_decision_in_tx(
                connection,
                timestamp=timestamp,
                rule_id=rule_id,
                candidate_id=candidate_id,
                proposal_hash=proposal_hash,
                document_id=document_id,
                revision_id=revision_id,
                span_id=span_id,
                decision_role=decision_role,
                decision=decision,
                approved_by=approved_by,
                basis=basis,
                scope=scope,
                target_key=target_key,
                target_document_number=target_document_number,
                change_type=change_type,
                effective_date=effective_date,
            )

    def get_review_decision(self, decision_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM review_decisions WHERE decision_id = ?",
                (decision_id,),
            ).fetchone()
        return self._dict(row)

    def list_review_decisions(
        self,
        *,
        rule_id: str | None = None,
        candidate_id: str | None = None,
        status: str | None = None,
        document_id: str | None = None,
    ) -> list[dict[str, Any]]:
        conditions: list[str] = []
        params: list[Any] = []
        if rule_id is not None:
            conditions.append("rule_id = ?")
            params.append(rule_id)
        if candidate_id is not None:
            conditions.append("candidate_id = ?")
            params.append(candidate_id)
        if status is not None:
            conditions.append("status = ?")
            params.append(status)
        if document_id is not None:
            conditions.append("document_id = ?")
            params.append(document_id)
        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        with self._connect() as connection:
            rows = connection.execute(
                f"SELECT * FROM review_decisions {where} ORDER BY created_at, decision_id",
                tuple(params),
            ).fetchall()
        return [dict(row) for row in rows]

    def _save_applicability_rule_in_tx(
        self,
        connection: sqlite3.Connection,
        rule: Mapping[str, Any],
        timestamp: str,
    ) -> str:
        rule_id = str(rule["rule_id"])
        connection.execute(
            """
            INSERT OR REPLACE INTO applicability_rules(
                rule_id, document_id, revision_id, span_id, rule_kind,
                target_scope, target_document_number, target_article,
                target_clause, target_point, valid_from, valid_to,
                verified_until, region_codes_json, central, object_scope,
                exceptions_json, applies, effective_date_basis,
                review_status, candidate_id, target_document_id,
                target_revision_id, target_span_id, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                rule_id,
                rule.get("document_id"),
                rule["revision_id"],
                rule["span_id"],
                rule["rule_kind"],
                rule["target_scope"],
                rule.get("target_document_number"),
                rule.get("target_article"),
                rule.get("target_clause"),
                rule.get("target_point"),
                self._value_iso(rule.get("valid_from")),
                self._value_iso(rule.get("valid_to")),
                self._value_iso(rule.get("verified_until")),
                json.dumps(list(rule.get("region_codes") or []), ensure_ascii=False),
                int(bool(rule.get("central", True))),
                rule.get("object_scope"),
                json.dumps(list(rule.get("exceptions") or []), ensure_ascii=False),
                int(bool(rule.get("applies", True))),
                rule.get("effective_date_basis"),
                rule.get("review_status", "pending_review"),
                rule.get("candidate_id"),
                rule.get("target_document_id"),
                rule.get("target_revision_id"),
                rule.get("target_span_id"),
                timestamp,
                timestamp,
            ),
        )
        return rule_id

    def save_applicability_rule(
        self,
        rule: Mapping[str, Any],
        *,
        now: datetime | None = None,
    ) -> str:
        timestamp = _utc_now(now)
        with self.transaction() as connection:
            return self._save_applicability_rule_in_tx(connection, rule, timestamp)

    def get_applicability_rule(self, rule_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM applicability_rules WHERE rule_id = ?",
                (rule_id,),
            ).fetchone()
        return self._dict(row)

    def list_applicability_rules(
        self,
        *,
        document_id: str | None = None,
        review_status: str | None = None,
    ) -> list[dict[str, Any]]:
        conditions: list[str] = []
        params: list[Any] = []
        if document_id is not None:
            conditions.append("document_id = ?")
            params.append(document_id)
        if review_status is not None:
            conditions.append("review_status = ?")
            params.append(review_status)
        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        with self._connect() as connection:
            rows = connection.execute(
                f"SELECT * FROM applicability_rules {where} ORDER BY created_at, rule_id",
                tuple(params),
            ).fetchall()
        return [dict(row) for row in rows]

    def is_rule_approved(self, rule_id: str) -> bool:
        with self._connect() as connection:
            rule = connection.execute(
                "SELECT * FROM applicability_rules WHERE rule_id = ?",
                (rule_id,),
            ).fetchone()
            if rule is None or rule["review_status"] != "approved":
                return False
            rows = connection.execute(
                "SELECT * FROM review_decisions WHERE rule_id = ?",
                (rule_id,),
            ).fetchall()
        return _decisions_approve_rule(dict(rule), [dict(row) for row in rows])

    def _invalidate_review_dependencies_in_tx(
        self,
        connection: sqlite3.Connection,
        timestamp: str,
        *,
        document_id: str | None = None,
        revision_id: str | None = None,
        target_document_id: str | None = None,
        target_document_number: str | None = None,
        reason: str = "source_or_relation_changed",
    ) -> dict[str, list[str]]:
        from legal_scraper.national.identity import normalize_document_number

        norm_number = (
            normalize_document_number(target_document_number)
            if target_document_number
            else None
        )
        target_doc_id = target_document_id or document_id
        candidate_rows = connection.execute(
            """
            SELECT cc.candidate_id, cc.source_revision_id,
                   cc.target_document_number, cc.status,
                   COALESCE(pr.legal_revision_id, pr.revision_id) AS legal_revision_id,
                   lr.document_id AS source_document_id
            FROM change_candidates cc
            LEFT JOIN parsed_revisions pr
              ON pr.revision_id = cc.source_revision_id
            LEFT JOIN legal_revisions lr
              ON lr.revision_id = COALESCE(pr.legal_revision_id, pr.revision_id)
            """
        ).fetchall()
        matched_source_candidates: set[str] = set()
        matched_target_candidates: set[str] = set()
        for row in candidate_rows:
            candidate_id = str(row["candidate_id"])
            if revision_id and str(row["source_revision_id"] or "") == revision_id:
                matched_source_candidates.add(candidate_id)
            if document_id and str(row["source_document_id"] or "") == document_id:
                matched_source_candidates.add(candidate_id)
            if norm_number and row["target_document_number"]:
                if (
                    normalize_document_number(str(row["target_document_number"]))
                    == norm_number
                ):
                    matched_target_candidates.add(candidate_id)
        matched_candidates = matched_source_candidates | matched_target_candidates

        rule_rows = connection.execute(
            "SELECT * FROM applicability_rules"
        ).fetchall()
        matched_rule_ids: set[str] = set()
        for row in rule_rows:
            rule_id = str(row["rule_id"])
            matched = False
            if document_id and str(row["document_id"] or "") == document_id:
                matched = True
            if revision_id and str(row["revision_id"] or "") == revision_id:
                matched = True
            if target_doc_id:
                rule_target_id = row["target_document_id"]
                if rule_target_id:
                    if str(rule_target_id) == str(target_doc_id):
                        matched = True
                elif norm_number and row["target_document_number"]:
                    if (
                        normalize_document_number(str(row["target_document_number"]))
                        == norm_number
                    ):
                        matched = True
            elif (
                norm_number
                and not row["target_document_id"]
                and row["target_document_number"]
            ):
                if (
                    normalize_document_number(str(row["target_document_number"]))
                    == norm_number
                ):
                    matched = True
            if matched:
                matched_rule_ids.add(rule_id)

        decision_rows = connection.execute(
            "SELECT * FROM review_decisions WHERE status = 'valid'"
        ).fetchall()
        matched_decision_ids: set[str] = set()
        for row in decision_rows:
            decision_id = str(row["decision_id"])
            candidate_id = str(row["candidate_id"]) if row["candidate_id"] else None
            rule_id = str(row["rule_id"]) if row["rule_id"] else None
            matched = False
            if candidate_id and candidate_id in matched_candidates:
                matched = True
            if rule_id and rule_id in matched_rule_ids:
                matched = True
            if not matched:
                if document_id and str(row["document_id"] or "") == document_id:
                    matched = True
                if revision_id and str(row["revision_id"] or "") == revision_id:
                    matched = True
                if norm_number and not candidate_id and not rule_id:
                    if row["target_document_number"] and (
                        normalize_document_number(str(row["target_document_number"]))
                        == norm_number
                    ):
                        matched = True
            if matched:
                matched_decision_ids.add(decision_id)
                if rule_id:
                    matched_rule_ids.add(rule_id)

        target_only = matched_target_candidates - matched_source_candidates
        if target_only:
            placeholders = ",".join("?" for _ in target_only)
            connection.execute(
                f"""
                UPDATE change_candidates
                SET status = 'needs_review'
                WHERE candidate_id IN ({placeholders})
                  AND status NOT IN ('superseded', 'rejected')
                """,
                tuple(sorted(target_only)),
            )
        if matched_decision_ids:
            placeholders = ",".join("?" for _ in matched_decision_ids)
            connection.execute(
                f"""
                UPDATE review_decisions
                SET status = 'needs_review', invalidated_at = ?,
                    invalidation_reason = ?
                WHERE decision_id IN ({placeholders})
                """,
                (timestamp, reason, *sorted(matched_decision_ids)),
            )
        if matched_rule_ids:
            placeholders = ",".join("?" for _ in matched_rule_ids)
            connection.execute(
                f"""
                UPDATE applicability_rules
                SET review_status = 'needs_review', updated_at = ?
                WHERE rule_id IN ({placeholders})
                """,
                (timestamp, *sorted(matched_rule_ids)),
            )
        return {
            "decision_ids": sorted(matched_decision_ids),
            "rule_ids": sorted(matched_rule_ids),
            "candidate_ids": sorted(matched_candidates),
        }

    def invalidate_review_dependencies(
        self,
        *,
        document_id: str | None = None,
        revision_id: str | None = None,
        target_document_id: str | None = None,
        target_document_number: str | None = None,
        reason: str = "source_or_relation_changed",
        now: datetime | None = None,
    ) -> dict[str, list[str]]:
        timestamp = _utc_now(now)
        with self.transaction() as connection:
            return self._invalidate_review_dependencies_in_tx(
                connection,
                timestamp,
                document_id=document_id,
                revision_id=revision_id,
                target_document_id=target_document_id,
                target_document_number=target_document_number,
                reason=reason,
            )

    # ── Vectors and hybrid indexing ───────────────────────────────────────

    @staticmethod
    def pack_vector(vector: Sequence[float], dimensions: int) -> bytes:
        values = [float(item) for item in vector]
        if dimensions < 1 or len(values) != dimensions:
            raise ValueError(
                f"vector must have exactly {dimensions} dimensions, got {len(values)}"
            )
        return struct.pack(f"<{dimensions}f", *values)

    @staticmethod
    def unpack_vector(blob: bytes, dimensions: int) -> list[float]:
        if dimensions < 1:
            raise ValueError("dimensions must be >= 1")
        expected_size = dimensions * 4
        if len(blob) != expected_size:
            raise ValueError(
                f"packed vector size mismatch: expected {expected_size}, got {len(blob)}"
            )
        return list(struct.unpack(f"<{dimensions}f", blob))

    def save_embedding_vector(
        self,
        *,
        vector_key: str,
        input_hash: str,
        preprocessing: str,
        model_version: str,
        model_name: str = "",
        dimensions: int,
        vector: Sequence[float],
        now: datetime | None = None,
    ) -> bool:
        packed = self.pack_vector(vector, int(dimensions))
        timestamp = _utc_now(now)
        with self.transaction() as connection:
            cursor = connection.execute(
                """
                INSERT OR IGNORE INTO embedding_vectors(
                    vector_key, input_hash, preprocessing, model_version,
                    model_name, dimensions, vector_blob, byte_size, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    vector_key,
                    input_hash,
                    preprocessing,
                    model_version,
                    model_name,
                    int(dimensions),
                    packed,
                    len(packed),
                    timestamp,
                ),
            )
            if cursor.rowcount > 0:
                return True
            existing = connection.execute(
                """
                SELECT input_hash, preprocessing, model_version, model_name,
                       dimensions, vector_blob
                FROM embedding_vectors WHERE vector_key = ?
                """,
                (vector_key,),
            ).fetchone()
        if existing is None:
            raise ValueError("embedding vector insert failed")
        if (
            existing["input_hash"] != input_hash
            or existing["preprocessing"] != preprocessing
            or existing["model_version"] != model_version
            or existing["model_name"] != model_name
            or int(existing["dimensions"]) != int(dimensions)
            or bytes(existing["vector_blob"]) != packed
        ):
            raise ValueError(f"embedding vector conflict for key {vector_key}")
        return False

    def get_embedding_vector(self, vector_key: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM embedding_vectors WHERE vector_key = ?",
                (vector_key,),
            ).fetchone()
        if row is None:
            return None
        payload = dict(row)
        blob = bytes(payload.pop("vector_blob"))
        payload["vector"] = self.unpack_vector(blob, int(payload["dimensions"]))
        payload["vector_blob"] = blob
        return payload

    def count_embedding_vectors(
        self,
        *,
        model_name: str | None = None,
        model_version: str | None = None,
        preprocessing: str | None = None,
        dimensions: int | None = None,
    ) -> int:
        clauses: list[str] = []
        params: list[Any] = []
        if model_name is not None:
            clauses.append("model_name = ?")
            params.append(model_name)
        if model_version is not None:
            clauses.append("model_version = ?")
            params.append(model_version)
        if preprocessing is not None:
            clauses.append("preprocessing = ?")
            params.append(preprocessing)
        if dimensions is not None:
            clauses.append("dimensions = ?")
            params.append(int(dimensions))
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        with self._connect() as connection:
            row = connection.execute(
                f"SELECT COUNT(*) AS total FROM embedding_vectors{where}",
                tuple(params),
            ).fetchone()
        return int(row["total"]) if row is not None else 0

    def vector_storage_bytes(self) -> int:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT COALESCE(SUM(byte_size), 0) AS total FROM embedding_vectors"
            ).fetchone()
        return int(row["total"]) if row is not None else 0

    def save_vector_chunk(
        self,
        *,
        chunk_id: str,
        vector_key: str,
        passage_id: str,
        revision_id: str,
        document_id: str | None,
        chunk_index: int,
        structural_path: str,
        start_offset: int,
        end_offset: int,
        text: str,
        input_hash: str,
        chunking_version: str = "",
        now: datetime | None = None,
    ) -> bool:
        timestamp = _utc_now(now)
        with self.transaction() as connection:
            cursor = connection.execute(
                """
                INSERT OR IGNORE INTO vector_chunks(
                    chunk_id, vector_key, passage_id, revision_id, document_id,
                    chunk_index, structural_path, start_offset, end_offset,
                    text, input_hash, chunking_version, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    chunk_id,
                    vector_key,
                    passage_id,
                    revision_id,
                    document_id,
                    int(chunk_index),
                    structural_path,
                    int(start_offset),
                    int(end_offset),
                    text,
                    input_hash,
                    chunking_version,
                    timestamp,
                ),
            )
            return cursor.rowcount > 0

    @staticmethod
    def _vector_filters(
        *,
        model_name: str | None = None,
        model_version: str | None = None,
        preprocessing: str | None = None,
        dimensions: int | None = None,
        chunking_version: str | None = None,
    ) -> tuple[list[str], list[Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if model_name is not None:
            clauses.append("ev.model_name = ?")
            params.append(model_name)
        if model_version is not None:
            clauses.append("ev.model_version = ?")
            params.append(model_version)
        if preprocessing is not None:
            clauses.append("ev.preprocessing = ?")
            params.append(preprocessing)
        if dimensions is not None:
            clauses.append("ev.dimensions = ?")
            params.append(int(dimensions))
        if chunking_version is not None:
            clauses.append("vc.chunking_version = ?")
            params.append(chunking_version)
        return clauses, params

    def _vector_chunk_rows(
        self,
        extra_clauses: Sequence[str],
        extra_params: Sequence[Any],
        *,
        model_name: str | None = None,
        model_version: str | None = None,
        preprocessing: str | None = None,
        dimensions: int | None = None,
        chunking_version: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses = ["ev.input_hash = vc.input_hash", *extra_clauses]
        params = list(extra_params)
        filter_clauses, filter_params = self._vector_filters(
            model_name=model_name,
            model_version=model_version,
            preprocessing=preprocessing,
            dimensions=dimensions,
            chunking_version=chunking_version,
        )
        clauses.extend(filter_clauses)
        params.extend(filter_params)
        query = f"""
            SELECT vc.*, ev.model_name, ev.model_version, ev.preprocessing,
                   ev.dimensions, ev.vector_blob, ev.byte_size,
                   ev.created_at AS vector_created_at
            FROM vector_chunks vc
            JOIN embedding_vectors ev ON ev.vector_key = vc.vector_key
            WHERE {' AND '.join(clauses)}
            ORDER BY vc.revision_id, vc.chunk_index, vc.chunk_id, ev.model_version
        """
        with self._connect() as connection:
            rows = connection.execute(query, tuple(params)).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            payload = dict(row)
            blob = bytes(payload.pop("vector_blob"))
            payload["vector"] = self.unpack_vector(blob, int(payload["dimensions"]))
            result.append(payload)
        return result

    def list_vector_chunks_for_revision(
        self,
        revision_id: str,
        *,
        model_name: str | None = None,
        model_version: str | None = None,
        preprocessing: str | None = None,
        dimensions: int | None = None,
        chunking_version: str | None = None,
    ) -> list[dict[str, Any]]:
        return self._vector_chunk_rows(
            ["vc.revision_id = ?"],
            [revision_id],
            model_name=model_name,
            model_version=model_version,
            preprocessing=preprocessing,
            dimensions=dimensions,
            chunking_version=chunking_version,
        )

    def list_vector_chunks_for_snapshot(
        self,
        snapshot_id: str,
        *,
        model_name: str | None = None,
        model_version: str | None = None,
        preprocessing: str | None = None,
        dimensions: int | None = None,
        chunking_version: str | None = None,
    ) -> list[dict[str, Any]]:
        return self._vector_chunk_rows(
            [
                "vc.revision_id IN ("
                "SELECT revision_id FROM snapshot_revisions WHERE snapshot_id = ?"
                ")"
            ],
            [snapshot_id],
            model_name=model_name,
            model_version=model_version,
            preprocessing=preprocessing,
            dimensions=dimensions,
            chunking_version=chunking_version,
        )

    def count_vector_chunks(self, revision_id: str | None = None) -> int:
        with self._connect() as connection:
            if revision_id is None:
                row = connection.execute(
                    "SELECT COUNT(*) AS total FROM vector_chunks"
                ).fetchone()
            else:
                row = connection.execute(
                    "SELECT COUNT(*) AS total FROM vector_chunks WHERE revision_id = ?",
                    (revision_id,),
                ).fetchone()
        return int(row["total"]) if row is not None else 0

    def save_snapshot_vector_index(
        self,
        snapshot_id: str,
        *,
        mode: str,
        model_name: str,
        model_version: str,
        preprocessing: str,
        dimensions: int,
        chunking_version: str,
        index_name: str,
        chunk_count: int,
        passage_count: int,
        now: datetime | None = None,
    ) -> None:
        timestamp = _utc_now(now)
        with self.transaction() as connection:
            connection.execute(
                """
                INSERT INTO snapshot_vector_indexes(
                    snapshot_id, mode, model_name, model_version, preprocessing,
                    dimensions, chunking_version, index_name, chunk_count,
                    passage_count, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(
                    snapshot_id, model_name, model_version, preprocessing,
                    dimensions, chunking_version
                ) DO UPDATE SET
                    mode = excluded.mode,
                    index_name = excluded.index_name,
                    chunk_count = excluded.chunk_count,
                    passage_count = excluded.passage_count,
                    updated_at = excluded.updated_at
                """,
                (
                    snapshot_id,
                    mode,
                    model_name,
                    model_version,
                    preprocessing,
                    int(dimensions),
                    chunking_version,
                    index_name,
                    int(chunk_count),
                    int(passage_count),
                    timestamp,
                    timestamp,
                ),
            )

    def pin_snapshot_vector_config(
        self,
        snapshot_id: str,
        *,
        profile: str | None = None,
        index_name: str | None = None,
        model_name: str | None = None,
        model_version: str | None = None,
        preprocessing: str | None = None,
        dimensions: int | None = None,
        chunking_version: str | None = None,
        updated_at: str | None = None,
    ) -> None:
        del updated_at
        assignments = [
            "profile = COALESCE(?, profile)",
            "vector_index_name = ?",
            "vector_model_name = ?",
            "vector_model_version = ?",
            "vector_preprocessing = ?",
            "vector_dimensions = ?",
            "vector_chunking_version = ?",
        ]
        with self.transaction() as connection:
            snapshot = connection.execute(
                "SELECT snapshot_id FROM snapshots WHERE snapshot_id = ?",
                (snapshot_id,),
            ).fetchone()
            if snapshot is None:
                raise ValueError(f"unknown snapshot: {snapshot_id}")
            connection.execute(
                f"UPDATE snapshots SET {', '.join(assignments)} WHERE snapshot_id = ?",
                (
                    profile,
                    index_name,
                    model_name,
                    model_version,
                    preprocessing,
                    int(dimensions) if dimensions is not None else None,
                    chunking_version,
                    snapshot_id,
                ),
            )

    def get_pinned_snapshot_vector_index(
        self,
        snapshot_id: str,
    ) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT vi.*
                FROM snapshots s
                JOIN snapshot_vector_indexes vi
                  ON vi.snapshot_id = s.snapshot_id
                 AND vi.mode = 'hybrid'
                 AND vi.model_name = s.vector_model_name
                 AND vi.model_version = s.vector_model_version
                 AND vi.preprocessing = s.vector_preprocessing
                 AND vi.dimensions = s.vector_dimensions
                 AND vi.chunking_version = s.vector_chunking_version
                 AND vi.index_name = s.vector_index_name
                WHERE s.snapshot_id = ?
                ORDER BY vi.updated_at DESC, vi.rowid DESC
                LIMIT 1
                """,
                (snapshot_id,),
            ).fetchone()
        return self._dict(row)

    def get_snapshot_vector_index(
        self,
        snapshot_id: str,
        *,
        mode: str | None = None,
    ) -> dict[str, Any] | None:
        with self._connect() as connection:
            if mode is None:
                row = connection.execute(
                    """
                    SELECT * FROM snapshot_vector_indexes
                    WHERE snapshot_id = ?
                    ORDER BY updated_at DESC, created_at DESC, rowid DESC
                    LIMIT 1
                    """,
                    (snapshot_id,),
                ).fetchone()
            else:
                row = connection.execute(
                    """
                    SELECT * FROM snapshot_vector_indexes
                    WHERE snapshot_id = ? AND mode = ?
                    ORDER BY updated_at DESC, created_at DESC, rowid DESC
                    LIMIT 1
                    """,
                    (snapshot_id, mode),
                ).fetchone()
        return self._dict(row)

    def list_snapshot_vector_indexes(self, snapshot_id: str) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM snapshot_vector_indexes
                WHERE snapshot_id = ?
                ORDER BY created_at, model_version, preprocessing, dimensions
                """,
                (snapshot_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    # ── Sync state, single-writer lease, and runs ──────────────────────────

    def get_sync_state(self, key: str) -> Any | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT value_json FROM sync_state WHERE key = ?",
                (key,),
            ).fetchone()
        if row is None:
            return None
        try:
            return json.loads(str(row["value_json"]))
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid sync state JSON for {key}") from exc

    def set_sync_state(
        self,
        key: str,
        value: Any,
        *,
        now: datetime | None = None,
    ) -> None:
        timestamp = _utc_now(now)
        with self.transaction() as connection:
            connection.execute(
                """
                INSERT INTO sync_state(key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = excluded.updated_at
                """,
                (key, json.dumps(value, ensure_ascii=False, sort_keys=True), timestamp),
            )

    def acquire_sync_writer(
        self,
        writer_id: str,
        *,
        now: datetime | None = None,
        lease_seconds: int = 3600,
    ) -> None:
        cleaned = str(writer_id).strip()
        if not cleaned:
            raise ValueError("writer_id must be non-empty")
        if lease_seconds < 1:
            raise ValueError("lease_seconds must be >= 1")
        base = now or datetime.now(timezone.utc)
        if base.tzinfo is None:
            base = base.replace(tzinfo=timezone.utc)
        base = base.astimezone(timezone.utc)
        timestamp = base.isoformat()
        expires_at = (base + timedelta(seconds=lease_seconds)).isoformat()
        with self.transaction() as connection:
            row = connection.execute(
                "SELECT value_json FROM sync_state WHERE key = 'writer_lock'"
            ).fetchone()
            if row is not None:
                try:
                    current = json.loads(str(row["value_json"]))
                except json.JSONDecodeError as exc:
                    raise ValueError("invalid sync writer lock state") from exc
                current_expiry = str(current.get("expires_at") or "")
                if current_expiry and current_expiry > timestamp:
                    raise SyncWriterBusyError(
                        f"sync writer lease is held by {current.get('writer_id')}"
                    )
            payload = {
                "writer_id": cleaned,
                "acquired_at": timestamp,
                "expires_at": expires_at,
            }
            connection.execute(
                """
                INSERT INTO sync_state(key, value_json, updated_at)
                VALUES ('writer_lock', ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = excluded.updated_at
                """,
                (json.dumps(payload, ensure_ascii=False, sort_keys=True), timestamp),
            )

    def renew_sync_writer(
        self,
        writer_id: str,
        *,
        now: datetime | None = None,
        lease_seconds: int = 3600,
    ) -> str:
        cleaned = str(writer_id).strip()
        if not cleaned:
            raise ValueError("writer_id must be non-empty")
        if lease_seconds < 1:
            raise ValueError("lease_seconds must be >= 1")
        base = now or datetime.now(timezone.utc)
        if base.tzinfo is None:
            base = base.replace(tzinfo=timezone.utc)
        base = base.astimezone(timezone.utc)
        timestamp = base.isoformat()
        expires_at = (base + timedelta(seconds=lease_seconds)).isoformat()
        with self.transaction() as connection:
            row = connection.execute(
                "SELECT value_json FROM sync_state WHERE key = 'writer_lock'"
            ).fetchone()
            if row is None:
                raise SyncWriterBusyError("no active sync writer lease")
            try:
                current = json.loads(str(row["value_json"]))
            except json.JSONDecodeError as exc:
                raise ValueError("invalid sync writer lock state") from exc
            if current.get("writer_id") != cleaned:
                raise SyncWriterBusyError(
                    f"sync writer lease is held by {current.get('writer_id')}"
                )
            current_expiry = str(current.get("expires_at") or "")
            if not current_expiry or current_expiry <= timestamp:
                raise SyncWriterBusyError("sync writer lease has expired")
            payload = {
                "writer_id": cleaned,
                "acquired_at": current.get("acquired_at", timestamp),
                "expires_at": expires_at,
                "renewed_at": timestamp,
            }
            connection.execute(
                """
                UPDATE sync_state
                SET value_json = ?, updated_at = ?
                WHERE key = 'writer_lock'
                """,
                (json.dumps(payload, ensure_ascii=False, sort_keys=True), timestamp),
            )
        return expires_at

    def release_sync_writer(self, writer_id: str, *, now: datetime | None = None) -> bool:
        del now
        with self.transaction() as connection:
            row = connection.execute(
                "SELECT value_json FROM sync_state WHERE key = 'writer_lock'"
            ).fetchone()
            if row is None:
                return False
            try:
                current = json.loads(str(row["value_json"]))
            except json.JSONDecodeError as exc:
                raise ValueError("invalid sync writer lock state") from exc
            if current.get("writer_id") != writer_id:
                raise SyncWriterBusyError(
                    f"sync writer lease is held by {current.get('writer_id')}"
                )
            connection.execute("DELETE FROM sync_state WHERE key = 'writer_lock'")
            return True

    def record_sync_run(
        self,
        *,
        sync_id: str | None = None,
        writer_id: str = "sync",
        status: str = "completed",
        started_at: datetime | str | None = None,
        finished_at: datetime | str | None = None,
        plan: Mapping[str, Any] | None = None,
        summary: Mapping[str, Any] | None = None,
        error: str | None = None,
        now: datetime | None = None,
    ) -> str:
        sid = sync_id or ("sync_" + uuid.uuid4().hex[:24])
        if isinstance(started_at, str) and started_at:
            start_iso = started_at
        else:
            start_iso = _utc_now(started_at if isinstance(started_at, datetime) else now)
        if status == "running":
            finish_iso = None
        elif isinstance(finished_at, str) and finished_at:
            finish_iso = finished_at
        else:
            finish_iso = _utc_now(finished_at if isinstance(finished_at, datetime) else now)
        last_success = finish_iso if status == "completed" else None
        with self.transaction() as connection:
            connection.execute(
                """
                INSERT INTO sync_runs(
                    sync_id, writer_id, status, started_at, finished_at,
                    plan_json, summary_json, error, last_successful_sync
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(sync_id) DO UPDATE SET
                    writer_id = excluded.writer_id,
                    status = excluded.status,
                    started_at = excluded.started_at,
                    finished_at = excluded.finished_at,
                    plan_json = excluded.plan_json,
                    summary_json = excluded.summary_json,
                    error = excluded.error,
                    last_successful_sync = CASE
                        WHEN excluded.status = 'completed' THEN excluded.last_successful_sync
                        ELSE sync_runs.last_successful_sync
                    END
                """,
                (
                    sid,
                    writer_id,
                    status,
                    start_iso,
                    finish_iso,
                    json.dumps(dict(plan or {}), ensure_ascii=False, sort_keys=True),
                    json.dumps(dict(summary or {}), ensure_ascii=False, sort_keys=True),
                    error,
                    last_success,
                ),
            )
        return sid

    def finish_sync_run(
        self,
        sync_id: str,
        *,
        status: str,
        summary: Mapping[str, Any] | None = None,
        error: str | None = None,
        finished_at: datetime | None = None,
        now: datetime | None = None,
    ) -> None:
        finish_iso = _utc_now(finished_at or now)
        last_success = finish_iso if status == "completed" else None
        with self.transaction() as connection:
            connection.execute(
                """
                UPDATE sync_runs
                SET status = ?, finished_at = ?, summary_json = ?, error = ?,
                    last_successful_sync = COALESCE(?, last_successful_sync)
                WHERE sync_id = ?
                """,
                (
                    status,
                    finish_iso,
                    json.dumps(dict(summary or {}), ensure_ascii=False, sort_keys=True),
                    error,
                    last_success,
                    sync_id,
                ),
            )

    def get_sync_run(self, sync_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM sync_runs WHERE sync_id = ?",
                (sync_id,),
            ).fetchone()
        result = self._dict(row)
        if result is not None:
            result["plan"] = json.loads(result.pop("plan_json") or "{}")
            result["summary"] = json.loads(result.pop("summary_json") or "{}")
        return result

    def list_sync_runs(
        self,
        *,
        limit: int | None = 50,
        status: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"SELECT * FROM sync_runs{where} ORDER BY started_at DESC, sync_id DESC"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(int(limit))
        with self._connect() as connection:
            rows = connection.execute(sql, tuple(params)).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            payload = dict(row)
            payload["plan"] = json.loads(payload.pop("plan_json") or "{}")
            payload["summary"] = json.loads(payload.pop("summary_json") or "{}")
            results.append(payload)
        return results

    def latest_successful_sync(self) -> str | None:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT finished_at FROM sync_runs
                WHERE status = 'completed' AND finished_at IS NOT NULL
                ORDER BY finished_at DESC, sync_id DESC
                LIMIT 1
                """
            ).fetchone()
        return str(row["finished_at"]) if row is not None else None

    def source_ids_between(
        self,
        source: str,
        start: date,
        end: date,
    ) -> list[str]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT source_id FROM source_records
                WHERE source = ? AND issue_date IS NOT NULL
                  AND issue_date >= ? AND issue_date <= ?
                ORDER BY source_id
                """,
                (source, start.isoformat(), end.isoformat()),
            ).fetchall()
        return [str(row["source_id"]) for row in rows]

    def ingested_source_ids_between(
        self,
        source: str,
        start: date,
        end: date,
    ) -> list[str]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT sr.source_id
                FROM source_records sr
                JOIN source_documents sd
                  ON sd.source = sr.source AND sd.source_id = sr.source_id
                WHERE sr.source = ? AND sr.issue_date IS NOT NULL
                  AND sr.issue_date >= ? AND sr.issue_date <= ?
                ORDER BY sr.source_id
                """,
                (source, start.isoformat(), end.isoformat()),
            ).fetchall()
        return [str(row["source_id"]) for row in rows]

    def list_source_records(self, source: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as connection:
            if source is None:
                rows = connection.execute(
                    "SELECT * FROM source_records ORDER BY source, source_id"
                ).fetchall()
            else:
                rows = connection.execute(
                    """
                    SELECT * FROM source_records
                    WHERE source = ?
                    ORDER BY source_id
                    """,
                    (source,),
                ).fetchall()
        return [dict(row) for row in rows]

    def mark_published_for_snapshot(
        self,
        snapshot_id: str,
        *,
        now: datetime | None = None,
    ) -> int:
        timestamp = _utc_now(now)
        with self.transaction() as connection:
            rows = connection.execute(
                """
                SELECT DISTINCT sd.source, sd.source_id
                FROM snapshot_revisions sr
                JOIN parsed_revisions pr ON pr.revision_id = sr.revision_id
                JOIN documents d
                  ON d.current_revision_id = COALESCE(pr.legal_revision_id, pr.revision_id)
                JOIN source_documents sd ON sd.document_id = d.document_id
                WHERE sr.snapshot_id = ? AND sd.link_status = 'linked'
                """,
                (snapshot_id,),
            ).fetchall()
            for row in rows:
                connection.execute(
                    """
                    UPDATE source_records
                    SET publish_status = 'published', last_seen_at = ?
                    WHERE source = ? AND source_id = ?
                    """,
                    (timestamp, row["source"], row["source_id"]),
                )
        return len(rows)

    def corpus_coverage_counts(self) -> dict[str, Any]:
        with self._connect() as connection:
            source_ids = int(
                connection.execute(
                    "SELECT COUNT(*) AS total FROM source_documents"
                ).fetchone()["total"]
            )
            resolved_documents = int(
                connection.execute("SELECT COUNT(*) AS total FROM documents").fetchone()["total"]
            )
            documents_with_fulltext = int(
                connection.execute(
                    """
                    SELECT COUNT(*) AS total FROM documents d
                    WHERE EXISTS (
                        SELECT 1 FROM source_documents sd
                        JOIN source_records sr
                          ON sr.source = sd.source AND sr.source_id = sd.source_id
                        WHERE sd.document_id = d.document_id
                          AND sr.fetch_status = 'fetched'
                    )
                    OR EXISTS (
                        SELECT 1 FROM parsed_revisions pr
                        JOIN spans s ON s.revision_id = pr.revision_id
                        WHERE pr.document_id = d.document_id
                          AND pr.is_current = 1
                          AND COALESCE(pr.legal_revision_id, pr.revision_id) = d.current_revision_id
                    )
                    """
                ).fetchone()["total"]
            )
            documents_with_searchable_passages = int(
                connection.execute(
                    """
                    SELECT COUNT(DISTINCT pr.document_id) AS total
                    FROM parsed_revisions pr
                    JOIN spans s ON s.revision_id = pr.revision_id
                    JOIN documents d ON d.document_id = pr.document_id
                    WHERE pr.document_id IS NOT NULL
                      AND pr.is_current = 1
                      AND COALESCE(pr.legal_revision_id, pr.revision_id) = d.current_revision_id
                      AND COALESCE(s.review_required, 0) = 0
                    """
                ).fetchone()["total"]
            )
            total_rules = int(
                connection.execute(
                    "SELECT COUNT(*) AS total FROM applicability_rules"
                ).fetchone()["total"]
            )
            rule_rows = [
                dict(row)
                for row in connection.execute(
                    "SELECT * FROM applicability_rules"
                ).fetchall()
            ]
            decision_rows = [
                dict(row)
                for row in connection.execute(
                    "SELECT * FROM review_decisions WHERE status = 'valid'"
                ).fetchall()
            ]
            decisions_by_rule: dict[str, list[dict[str, Any]]] = {}
            for decision in decision_rows:
                if decision.get("rule_id"):
                    decisions_by_rule.setdefault(str(decision["rule_id"]), []).append(
                        decision
                    )
            approved_rule_rows = [
                rule
                for rule in rule_rows
                if str(rule.get("review_status") or "") == "approved"
                and _decisions_approve_rule(
                    rule,
                    decisions_by_rule.get(str(rule["rule_id"]), []),
                )
            ]
            approved_rules = len(approved_rule_rows)
            documents_with_reviewed_applicability = len(
                {
                    str(rule["document_id"])
                    for rule in approved_rule_rows
                    if rule.get("document_id")
                }
            )
            searchable_passages = int(
                connection.execute(
                    """
                    SELECT COUNT(*) AS total
                    FROM spans s
                    JOIN parsed_revisions pr ON pr.revision_id = s.revision_id
                    JOIN documents d ON d.document_id = pr.document_id
                    WHERE pr.is_current = 1
                      AND COALESCE(pr.legal_revision_id, pr.revision_id) = d.current_revision_id
                      AND COALESCE(s.review_required, 0) = 0
                    """
                ).fetchone()["total"]
            )
            total_spans = int(
                connection.execute(
                    """
                    SELECT COUNT(*) AS total
                    FROM spans s
                    JOIN parsed_revisions pr ON pr.revision_id = s.revision_id
                    JOIN documents d ON d.document_id = pr.document_id
                    WHERE pr.is_current = 1
                      AND COALESCE(pr.legal_revision_id, pr.revision_id) = d.current_revision_id
                    """
                ).fetchone()["total"]
            )
            embedding_vectors = int(
                connection.execute(
                    "SELECT COUNT(*) AS total FROM embedding_vectors"
                ).fetchone()["total"]
            )
            vector_bytes = int(
                connection.execute(
                    "SELECT COALESCE(SUM(byte_size), 0) AS total FROM embedding_vectors"
                ).fetchone()["total"]
            )
            vector_documents = int(
                connection.execute(
                    """
                    SELECT COUNT(DISTINCT vc.document_id) AS total
                    FROM vector_chunks vc
                    JOIN parsed_revisions pr ON pr.revision_id = vc.revision_id
                    JOIN documents d ON d.document_id = vc.document_id
                    WHERE vc.document_id IS NOT NULL
                      AND pr.is_current = 1
                      AND COALESCE(pr.legal_revision_id, pr.revision_id) = d.current_revision_id
                    """
                ).fetchone()["total"]
            )
        return {
            "source_ids": source_ids,
            "resolved_documents": resolved_documents,
            "documents_with_fulltext": documents_with_fulltext,
            "documents_with_searchable_passages": documents_with_searchable_passages,
            "documents_with_reviewed_applicability": documents_with_reviewed_applicability,
            "approved_rules": approved_rules,
            "total_rules": total_rules,
            "searchable_passages": searchable_passages,
            "total_spans": total_spans,
            "embedding_vectors": embedding_vectors,
            "vector_bytes": vector_bytes,
            "documents_with_vectors": vector_documents,
        }

    def corpus_quality_counts(self) -> dict[str, Any]:
        with self._connect() as connection:
            parsed_by_version = {
                str(row["parser_version"]): int(row["total"])
                for row in connection.execute(
                    """
                    SELECT parser_version, COUNT(*) AS total
                    FROM parsed_revisions
                    GROUP BY parser_version
                    ORDER BY parser_version
                    """
                ).fetchall()
            }
            active_versions = {
                str(row["parser_version"]): int(row["total"])
                for row in connection.execute(
                    """
                    SELECT parser_version, COUNT(*) AS total
                    FROM parsed_revisions
                    WHERE is_current = 1
                    GROUP BY parser_version
                    ORDER BY parser_version
                    """
                ).fetchall()
            }
            review_by_kind = {
                str(row["kind"]): int(row["total"])
                for row in connection.execute(
                    """
                    SELECT s.kind, COUNT(*) AS total
                    FROM spans s
                    JOIN parsed_revisions pr ON pr.revision_id = s.revision_id
                    JOIN documents d ON d.document_id = pr.document_id
                    WHERE pr.is_current = 1
                      AND COALESCE(pr.legal_revision_id, pr.revision_id) = d.current_revision_id
                      AND COALESCE(s.review_required, 0) = 1
                    GROUP BY s.kind
                    """
                ).fetchall()
            }
            span_kinds = {
                str(row["kind"]): int(row["total"])
                for row in connection.execute(
                    """
                    SELECT s.kind, COUNT(*) AS total
                    FROM spans s
                    JOIN parsed_revisions pr ON pr.revision_id = s.revision_id
                    JOIN documents d ON d.document_id = pr.document_id
                    WHERE pr.is_current = 1
                      AND COALESCE(pr.legal_revision_id, pr.revision_id) = d.current_revision_id
                    GROUP BY s.kind
                    """
                ).fetchall()
            }
            zero_span_documents = int(
                connection.execute(
                    """
                    SELECT COUNT(*) AS total
                    FROM documents d
                    JOIN parsed_revisions pr
                      ON pr.legal_revision_id = d.current_revision_id
                     AND pr.is_current = 1
                    WHERE NOT EXISTS (
                        SELECT 1 FROM spans s WHERE s.revision_id = pr.revision_id
                    )
                    """
                ).fetchone()["total"]
            )
            documents_total = int(
                connection.execute("SELECT COUNT(*) AS total FROM documents").fetchone()["total"]
            )
            metadata_counts = {
                "documents_with_jurisdiction": int(
                    connection.execute(
                        "SELECT COUNT(*) AS total FROM documents WHERE jurisdiction IS NOT NULL AND jurisdiction <> ''"
                    ).fetchone()["total"]
                ),
                "documents_with_level": int(
                    connection.execute(
                        "SELECT COUNT(*) AS total FROM documents WHERE level IS NOT NULL AND level <> ''"
                    ).fetchone()["total"]
                ),
                "documents_with_regions": int(
                    connection.execute(
                        "SELECT COUNT(DISTINCT document_id) AS total FROM document_regions"
                    ).fetchone()["total"]
                ),
                "documents_with_doc_group": int(
                    connection.execute(
                        "SELECT COUNT(*) AS total FROM documents WHERE doc_group IS NOT NULL AND doc_group <> ''"
                    ).fetchone()["total"]
                ),
                "documents_with_fields": int(
                    connection.execute(
                        "SELECT COUNT(DISTINCT document_id) AS total FROM document_fields"
                    ).fetchone()["total"]
                ),
            }
            duplicate_numbers = int(
                connection.execute(
                    """
                    SELECT COUNT(*) AS total FROM (
                        SELECT canonical_number
                        FROM documents
                        WHERE canonical_number IS NOT NULL AND canonical_number <> ''
                        GROUP BY canonical_number
                        HAVING COUNT(*) > 1
                    )
                    """
                ).fetchone()["total"]
            )
            change_status = {
                str(row["status"]): int(row["total"])
                for row in connection.execute(
                    "SELECT status, COUNT(*) AS total FROM change_candidates GROUP BY status"
                ).fetchall()
            }
            pending_review_items = int(
                connection.execute(
                    "SELECT COUNT(*) AS total FROM review_items WHERE status = 'pending_review'"
                ).fetchone()["total"]
            )
        return {
            "documents_total": documents_total,
            "active_parsed_by_version": active_versions,
            "parsed_by_version": parsed_by_version,
            "span_kinds": span_kinds,
            "review_required_by_kind": review_by_kind,
            "review_required_total": sum(review_by_kind.values()),
            "zero_span_documents": zero_span_documents,
            "metadata": metadata_counts,
            "duplicate_document_numbers": duplicate_numbers,
            "change_candidates_by_status": change_status,
            "pending_review_items": pending_review_items,
        }

    def corpus_breakdown_counts(self) -> dict[str, Any]:
        with self._connect() as connection:
            by_year = {
                str(row["bucket"]): int(row["total"])
                for row in connection.execute(
                    """
                    SELECT COALESCE(substr(issue_date, 1, 4), 'unknown') AS bucket,
                           COUNT(*) AS total
                    FROM documents
                    GROUP BY bucket
                    """
                ).fetchall()
            }
            by_doc_type = {
                str(row["bucket"]): int(row["total"])
                for row in connection.execute(
                    """
                    SELECT COALESCE(doc_type, 'unknown') AS bucket, COUNT(*) AS total
                    FROM documents GROUP BY bucket
                    """
                ).fetchall()
            }
            by_effect_status = {
                str(row["bucket"]): int(row["total"])
                for row in connection.execute(
                    """
                    SELECT COALESCE(effect_status, 'unknown') AS bucket, COUNT(*) AS total
                    FROM documents GROUP BY bucket
                    """
                ).fetchall()
            }
            by_level = {
                str(row["bucket"]): int(row["total"])
                for row in connection.execute(
                    """
                    SELECT
                        CASE
                            WHEN lower(COALESCE(d.level, '')) IN ('central', 'local')
                                THEN lower(d.level)
                            WHEN EXISTS (
                                SELECT 1 FROM document_regions dr
                                WHERE dr.document_id = d.document_id
                            ) THEN 'local'
                            WHEN EXISTS (
                                SELECT 1 FROM document_organs o
                                WHERE o.document_id = d.document_id
                                  AND (
                                    lower(o.organ_name) LIKE '%tỉnh%'
                                    OR lower(o.organ_name) LIKE '%tinh%'
                                    OR lower(o.organ_name) LIKE '%thành phố%'
                                    OR lower(o.organ_name) LIKE '%thanh pho%'
                                    OR lower(o.organ_name) LIKE '%ubnd%'
                                    OR lower(o.organ_name) LIKE '%hội đồng nhân dân%'
                                    OR lower(o.organ_name) LIKE '%hoi dong nhan dan%'
                                  )
                            ) THEN 'local'
                            WHEN EXISTS (
                                SELECT 1 FROM document_organs o
                                WHERE o.document_id = d.document_id
                            ) THEN 'central'
                            ELSE 'unknown'
                        END AS bucket,
                        COUNT(DISTINCT d.document_id) AS total
                    FROM documents d
                    GROUP BY bucket
                    """
                ).fetchall()
            }
            by_source: dict[str, int] = {}
            for row in connection.execute(
                """
                SELECT sd.source AS bucket, COUNT(DISTINCT sd.document_id) AS total
                FROM source_documents sd
                GROUP BY sd.source
                """
            ).fetchall():
                by_source[str(row["bucket"])] = int(row["total"])
            by_field = {
                str(row["field_name"]): int(row["total"])
                for row in connection.execute(
                    """
                    SELECT field_name, COUNT(DISTINCT document_id) AS total
                    FROM document_fields
                    GROUP BY field_name
                    """
                ).fetchall()
            }
        return {
            "by_source": by_source,
            "by_year": by_year,
            "by_level": by_level,
            "by_doc_type": by_doc_type,
            "by_effect_status": by_effect_status,
            "by_field": by_field,
        }
