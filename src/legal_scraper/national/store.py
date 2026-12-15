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
)


logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1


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
