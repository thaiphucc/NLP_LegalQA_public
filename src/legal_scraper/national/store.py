"""SQLite bookkeeping for the national corpus pipeline.

The catalog is the single local system of record.  Writers use short
``BEGIN IMMEDIATE`` transactions and immutable schema migrations.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

from legal_scraper.national.source import (
    SearchPage,
    SourceRecord,
    classify_date_bucket,
    classify_field_bucket,
    classify_group_bucket,
    revision_id_for,
)


logger = logging.getLogger(__name__)

SCHEMA_VERSION = 4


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
                doc_group = COALESCE(excluded.doc_group, source_records.doc_group),
                doc_type = COALESCE(excluded.doc_type, source_records.doc_type),
                fields_json = CASE
                    WHEN excluded.fields_json != '[]' THEN excluded.fields_json
                    ELSE source_records.fields_json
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
                    WHEN excluded.doc_group IS NOT NULL THEN excluded.group_bucket
                    ELSE source_records.group_bucket
                END,
                field_bucket = CASE
                    WHEN excluded.fields_json != '[]' THEN excluded.field_bucket
                    ELSE source_records.field_bucket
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
        for field_name in fields:
            connection.execute(
                "INSERT OR IGNORE INTO document_fields(document_id, field_name) VALUES (?, ?)",
                (document_id, str(field_name)),
            )
        for organ_name in organs:
            connection.execute(
                "INSERT OR IGNORE INTO document_organs(document_id, organ_name) VALUES (?, ?)",
                (document_id, str(organ_name)),
            )
        issue_date_iso = (
            record.issue_date.isoformat() if getattr(record, "issue_date", None) else None
        )
        valid_from = effect_date_iso or issue_date_iso or ""
        for region_code in regions:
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
                    str(region_code),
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
                getattr(record, "doc_group", None),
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
        now: datetime | None = None,
    ) -> None:
        timestamp = _utc_now(now)
        seen_span_ids: set[str] = set()
        for span in parsed.spans:
            if span.span_id in seen_span_ids:
                raise ValueError(f"duplicate span_id in parsed document: {span.span_id}")
            seen_span_ids.add(span.span_id)
        with self.transaction() as connection:
            connection.execute(
                """
                INSERT INTO parsed_revisions(
                    revision_id, document_id, source, source_id,
                    legal_content_hash, parsed_hash, parser_version,
                    object_path, parsed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(revision_id) DO UPDATE SET
                    document_id = excluded.document_id,
                    source = excluded.source,
                    source_id = excluded.source_id,
                    legal_content_hash = excluded.legal_content_hash,
                    parsed_hash = excluded.parsed_hash,
                    parser_version = excluded.parser_version,
                    object_path = excluded.object_path,
                    parsed_at = excluded.parsed_at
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

    def get_parsed_revision(self, revision_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM parsed_revisions WHERE revision_id = ?",
                (revision_id,),
            ).fetchone()
        return self._dict(row)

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
            connection.execute(
                """
                INSERT INTO snapshots(
                    snapshot_id, status, created_at, manifest_path, coverage_path
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (snapshot_id, status, timestamp, manifest_path, coverage_path),
            )
            for revision_id in sorted(wanted):
                connection.execute(
                    """
                    INSERT INTO snapshot_revisions(snapshot_id, revision_id)
                    VALUES (?, ?)
                    """,
                    (snapshot_id, revision_id),
                )
        return snapshot_id

    def get_snapshot(self, snapshot_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM snapshots WHERE snapshot_id = ?",
                (snapshot_id,),
            ).fetchone()
        return self._dict(row)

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

    def save_change_candidates(
        self,
        candidates: Iterable[Any],
        *,
        now: datetime | None = None,
    ) -> int:
        timestamp = _utc_now(now)
        queued = 0
        items = list(candidates)
        with self.transaction() as connection:
            for candidate in items:
                target = getattr(candidate, "target", None)
                target_scope = str(getattr(target, "scope", "unknown"))
                target_document_number = getattr(target, "document_number", None)
                target_article = getattr(target, "article", None)
                target_clause = getattr(target, "clause", None)
                target_point = getattr(target, "point", None)
                effective_iso = self._value_iso(getattr(candidate, "effective_date", None))
                extracted_at = getattr(candidate, "extracted_at", None)
                if not isinstance(extracted_at, str) or not extracted_at:
                    extracted_at = timestamp
                connection.execute(
                    """
                    INSERT OR REPLACE INTO change_candidates(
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
                        getattr(candidate, "source_document_number", None),
                        candidate.change_type,
                        target_scope,
                        target_document_number,
                        target_article,
                        target_clause,
                        target_point,
                        candidate.evidence_text,
                        effective_iso,
                        getattr(candidate, "effective_date_basis", None),
                        int(bool(getattr(candidate, "creates_target", False))),
                        int(bool(getattr(candidate, "conflict", False))),
                        getattr(candidate, "review_reason", None),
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
                if bool(getattr(candidate, "conflict", False)):
                    missing.append("conflict")
                if missing:
                    item_id = f"review_{candidate.candidate_id}"
                    target_key = (
                        f"{target_scope}:{target_document_number or ''}:"
                        f"{target_article or ''}:{target_clause or ''}:{target_point or ''}"
                    )
                    reason = getattr(candidate, "review_reason", None) or (
                        "conflicting_changes"
                        if "conflict" in missing
                        else ("missing_target" if "target" in missing else "missing_effective_date")
                    )
                    connection.execute(
                        """
                        INSERT INTO review_items(
                            item_id, kind, reference_id, source_revision_id,
                            source_span_id, target_key, missing_fields_json,
                            conflict, status, reason, created_at, updated_at
                        ) VALUES (?, 'change_candidate', ?, ?, ?, ?, ?, ?, 'pending_review', ?, ?, ?)
                        ON CONFLICT(item_id) DO UPDATE SET
                            missing_fields_json = excluded.missing_fields_json,
                            conflict = excluded.conflict,
                            status = 'pending_review',
                            reason = excluded.reason,
                            updated_at = excluded.updated_at
                        """,
                        (
                            item_id,
                            candidate.candidate_id,
                            candidate.source_revision_id,
                            candidate.source_span_id,
                            target_key,
                            json.dumps(missing, ensure_ascii=False),
                            int(bool(getattr(candidate, "conflict", False))),
                            reason,
                            timestamp,
                            timestamp,
                        ),
                    )
                    queued += 1
        return queued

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
        rows = connection.execute(
            """
            SELECT decision_role, decision, status
            FROM review_decisions
            WHERE rule_id = ?
            """,
            (rule_id,),
        ).fetchall()
        valid_rows = [row for row in rows if row["status"] == "valid"]
        if any(row["decision"] == "rejected" for row in valid_rows):
            review_status = "rejected"
        elif {
            str(row["decision_role"])
            for row in valid_rows
            if row["decision"] == "approved"
        } >= {"source_maintainer", "legal_reviewer"}:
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

    def record_review_decision(
        self,
        *,
        rule_id: str | None = None,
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
        if decision_role not in {"source_maintainer", "legal_reviewer"}:
            raise ValueError(f"unknown review role: {decision_role}")
        if decision not in {"approved", "rejected", "needs_review"}:
            raise ValueError(f"unknown review decision: {decision}")
        if not approved_by.strip() or not basis.strip():
            raise ValueError("review decision requires approver and basis")
        timestamp = _utc_now(now)
        decision_id = uuid.uuid4().hex
        with self.transaction() as connection:
            connection.execute(
                """
                INSERT INTO review_decisions(
                    decision_id, rule_id, document_id, revision_id, span_id,
                    decision_role, decision, approved_by, basis, scope_json,
                    target_key, target_document_number, change_type,
                    effective_date, created_at, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'valid')
                """,
                (
                    decision_id,
                    rule_id,
                    document_id,
                    revision_id,
                    span_id,
                    decision_role,
                    decision,
                    approved_by,
                    basis,
                    _json_text(scope or {}),
                    target_key,
                    target_document_number,
                    change_type,
                    self._value_iso(effective_date),
                    timestamp,
                ),
            )
            if rule_id:
                self._refresh_rule_review_status(connection, rule_id, timestamp)
        return decision_id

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
        status: str | None = None,
        document_id: str | None = None,
    ) -> list[dict[str, Any]]:
        conditions: list[str] = []
        params: list[Any] = []
        if rule_id is not None:
            conditions.append("rule_id = ?")
            params.append(rule_id)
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

    def save_applicability_rule(
        self,
        rule: Mapping[str, Any],
        *,
        now: datetime | None = None,
    ) -> str:
        timestamp = _utc_now(now)
        rule_id = str(rule["rule_id"])
        with self.transaction() as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO applicability_rules(
                    rule_id, document_id, revision_id, span_id, rule_kind,
                    target_scope, target_document_number, target_article,
                    target_clause, target_point, valid_from, valid_to,
                    verified_until, region_codes_json, central, object_scope,
                    exceptions_json, applies, effective_date_basis,
                    review_status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    timestamp,
                    timestamp,
                ),
            )
        return rule_id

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
                "SELECT review_status FROM applicability_rules WHERE rule_id = ?",
                (rule_id,),
            ).fetchone()
            if rule is None or rule["review_status"] != "approved":
                return False
            rows = connection.execute(
                """
                SELECT decision_role FROM review_decisions
                WHERE rule_id = ? AND status = 'valid' AND decision = 'approved'
                """,
                (rule_id,),
            ).fetchall()
        roles = {str(row["decision_role"]) for row in rows}
        return {"source_maintainer", "legal_reviewer"} <= roles

    def invalidate_review_dependencies(
        self,
        *,
        document_id: str | None = None,
        revision_id: str | None = None,
        target_document_number: str | None = None,
        reason: str = "source_or_relation_changed",
        now: datetime | None = None,
    ) -> dict[str, list[str]]:
        conditions: list[str] = []
        params: list[Any] = []
        if document_id:
            conditions.append("document_id = ?")
            params.append(document_id)
        if revision_id:
            conditions.append("revision_id = ?")
            params.append(revision_id)
        if target_document_number:
            conditions.append("target_document_number = ?")
            params.append(target_document_number)
        if not conditions:
            return {"decision_ids": [], "rule_ids": []}
        where = " OR ".join(conditions)
        timestamp = _utc_now(now)
        with self.transaction() as connection:
            decision_rows = connection.execute(
                f"""
                SELECT decision_id, rule_id FROM review_decisions
                WHERE status = 'valid' AND ({where})
                """,
                tuple(params),
            ).fetchall()
            decision_ids = [str(row["decision_id"]) for row in decision_rows]
            rule_ids = {str(row["rule_id"]) for row in decision_rows if row["rule_id"]}
            connection.execute(
                f"""
                UPDATE review_decisions
                SET status = 'needs_review', invalidated_at = ?,
                    invalidation_reason = ?
                WHERE status = 'valid' AND ({where})
                """,
                (timestamp, reason, *params),
            )
            rule_rows = connection.execute(
                f"SELECT rule_id FROM applicability_rules WHERE ({where})",
                tuple(params),
            ).fetchall()
            rule_ids.update(str(row["rule_id"]) for row in rule_rows)
            connection.execute(
                f"""
                UPDATE applicability_rules
                SET review_status = 'needs_review', updated_at = ?
                WHERE {where}
                """,
                (timestamp, *params),
            )
        return {"decision_ids": decision_ids, "rule_ids": sorted(rule_ids)}
