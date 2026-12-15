"""Isolated national Neo4j graph publication, verification, and read guards."""

from __future__ import annotations

import json
import logging
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence, TypeVar
from urllib.parse import urlsplit

from neo4j import GraphDatabase

from legal_scraper.national.source import NationalError
from legal_scraper.national.vectors import VECTOR_INDEX_NAME as HYBRID_VECTOR_INDEX_NAME


logger = logging.getLogger(__name__)
T = TypeVar("T")

ALLOWED_PROFILES = ("fulltext", "hybrid")
FULLTEXT_INDEX_NAME = "national_passage_fulltext"
VECTOR_INDEX_NAME = HYBRID_VECTOR_INDEX_NAME


class GraphConfigError(NationalError):
    """Missing or invalid national Neo4j configuration."""


class StoreIdentityError(NationalError):
    """Graph store identity marker is missing or does not match."""


class SnapshotNotReadyError(NationalError):
    """A snapshot is not ready for read access."""


class SnapshotImmutableError(NationalError):
    """Publication attempted to change an immutable ready snapshot."""


class ImportVerificationError(NationalError):
    """Published graph counts or indexes do not match the manifest."""


class PublishInterrupted(NationalError):
    """Deterministic interruption used to test recovery of an in-flight release."""

    def __init__(self, snapshot_id: str, publish_run_id: str, stage: str) -> None:
        self.snapshot_id = snapshot_id
        self.publish_run_id = publish_run_id
        self.stage = stage
        super().__init__(f"publish interrupted at {stage} for snapshot {snapshot_id}")


@dataclass(frozen=True)
class NationalNeo4jConfig:
    uri: str
    user: str
    password: str = field(repr=False)
    auth_file: Path = field(repr=False)
    store_id: str

    def create_driver(self) -> Any:
        return GraphDatabase.driver(
            self.uri,
            auth=(self.user, self.password),
            notifications_min_severity="OFF",
        )


@dataclass(frozen=True)
class ImportReport:
    snapshot_id: str
    publish_run_id: str
    status: str
    profile: str
    resumed: bool
    manifest_hash: str
    manifest_path: str | None
    counts_expected: dict[str, int]
    counts_actual: dict[str, int]
    relationships_expected: dict[str, int]
    relationships_actual: dict[str, int]
    unresolved_references: int
    unchanged_revisions: int
    updated_revisions: int
    indexes: dict[str, str]
    started_at: str
    finished_at: str
    errors: tuple[str, ...] = ()


def _now_iso(now: datetime | None = None) -> str:
    value = now or datetime.now(timezone.utc)
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat()


def load_national_config() -> NationalNeo4jConfig:
    """Load only the national env contract; never fall back to legacy config."""
    uri = os.environ.get("NATIONAL_NEO4J_URI", "").strip()
    auth_path_text = os.environ.get("NATIONAL_NEO4J_AUTH_FILE", "").strip()
    store_id = os.environ.get("NATIONAL_STORE_ID", "").strip()
    if not uri or not auth_path_text or not store_id:
        raise GraphConfigError(
            "NATIONAL_NEO4J_URI, NATIONAL_NEO4J_AUTH_FILE, and NATIONAL_STORE_ID are required"
        )
    parsed = urlsplit(uri)
    if parsed.scheme not in {"bolt", "neo4j", "bolt+s", "neo4j+s", "bolt+ssc", "neo4j+ssc"}:
        raise GraphConfigError("NATIONAL_NEO4J_URI must use a Bolt/Neo4j scheme")
    if not parsed.hostname:
        raise GraphConfigError("NATIONAL_NEO4J_URI must include a host")
    auth_path = Path(auth_path_text).expanduser()
    try:
        lines = auth_path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise GraphConfigError(f"cannot read NATIONAL_NEO4J_AUTH_FILE: {auth_path}") from exc
    credential_line = next(
        (line.strip() for line in lines if line.strip() and not line.lstrip().startswith("#")),
        "",
    )
    if "/" not in credential_line:
        raise GraphConfigError("NATIONAL_NEO4J_AUTH_FILE must contain user/password")
    user, password = credential_line.split("/", 1)
    user = user.strip()
    password = password.strip()
    if not user or not password:
        raise GraphConfigError("NATIONAL_NEO4J_AUTH_FILE requires non-empty user and password")
    return NationalNeo4jConfig(
        uri=uri,
        user=user,
        password=password,
        auth_file=auth_path,
        store_id=store_id,
    )


def iter_batches(
    rows: Iterable[Mapping[str, Any]],
    *,
    max_rows: int = 500,
    max_bytes: int = 1_000_000,
):
    """Yield row batches bounded by row count and canonical JSON byte size."""
    if max_rows < 1 or max_bytes < 1:
        raise ValueError("batch limits must be >= 1")
    batch: list[dict[str, Any]] = []
    batch_bytes = 0
    for row in rows:
        item = dict(row)
        encoded_size = len(
            json.dumps(
                item,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                default=str,
            ).encode("utf-8")
        )
        if encoded_size > max_bytes:
            raise ValueError("single row exceeds batch byte limit")
        if batch and (len(batch) >= max_rows or batch_bytes + encoded_size > max_bytes):
            yield batch
            batch = []
            batch_bytes = 0
        batch.append(item)
        batch_bytes += encoded_size
    if batch:
        yield batch


def initialize_store(driver: Any, store_id: str) -> None:
    """Deliberately initialize the store marker only on an empty graph."""
    cleaned = str(store_id).strip()
    if not cleaned:
        raise StoreIdentityError("store_id is required")
    with driver.session() as session:
        total = int(session.run("MATCH (n) RETURN count(n) AS total").single()["total"])
        if total > 0:
            rows = session.run(
                """
                MATCH (i:StoreIdentity {key: 'national_corpus'})
                RETURN i.store_id AS store_id
                """
            ).data()
            if len(rows) == 1 and rows[0]["store_id"] == cleaned:
                return
            raise StoreIdentityError(
                "non-empty graph does not carry the requested national store identity"
            )
        session.run(
            """
            CREATE CONSTRAINT store_identity_key_unique IF NOT EXISTS
            FOR (i:StoreIdentity) REQUIRE i.key IS UNIQUE
            """
        ).consume()
        session.run(
            """
            MERGE (i:StoreIdentity {key: 'national_corpus'})
            SET i.store_id = $store_id,
                i.schema_version = 1,
                i.created_at = $created_at
            """,
            store_id=cleaned,
            created_at=_now_iso(),
        ).consume()


def _node_upsert_query(label: str, key_property: str) -> str:
    return (
        f"UNWIND $rows AS row "
        f"MERGE (n:{label} {{{key_property}: row.{key_property}}}) "
        f"SET n = row"
    )


def _constraint_statements() -> tuple[tuple[str, str, str], ...]:
    return (
        ("document_id_unique", "Document", "document_id"),
        ("source_document_key_unique", "SourceDocument", "source_key"),
        ("revision_id_unique", "Revision", "revision_id"),
        ("provision_id_unique", "Provision", "provision_id"),
        ("passage_id_unique", "Passage", "passage_id"),
        ("snapshot_id_unique", "Snapshot", "snapshot_id"),
        (
            "snapshot_document_key_unique",
            "SnapshotDocument",
            "snapshot_document_key",
        ),
        ("organization_key_unique", "Organization", "organ_key"),
        ("field_key_unique", "Field", "field_key"),
        ("region_key_unique", "Region", "region_key"),
        ("unresolved_reference_key_unique", "UnresolvedReference", "reference_key"),
    )


def _ensure_snapshot_documents(
    snapshot_id: str,
    graph: Mapping[str, Any],
) -> dict[str, Any]:
    augmented = dict(graph)
    existing_edges = dict(graph.get("edges") or {})
    for name in (
        "snapshot_document",
        "snapshot_document_revision",
        "snapshot_document_document",
    ):
        existing_edges.setdefault(name, [])
    documents = {
        str(row.get("document_id") or ""): dict(row)
        for row in graph.get("documents", [])
        if str(row.get("document_id") or "")
    }
    source_mappings_by_document: dict[str, list[dict[str, Any]]] = {}
    for edge in existing_edges.get("source_document_map", []):
        document_id = str(edge.get("document_id") or "")
        source_mappings_by_document.setdefault(document_id, []).append(dict(edge))
    if not graph.get("snapshot_documents"):
        snapshot_documents: list[dict[str, Any]] = []
        snapshot_document_edges: list[dict[str, Any]] = []
        snapshot_document_revision_edges: list[dict[str, Any]] = []
        snapshot_document_document_edges: list[dict[str, Any]] = []
        for revision in graph.get("revisions", []):
            revision_id = str(revision.get("revision_id") or "")
            document_id = str(revision.get("document_id") or "")
            document = documents.get(document_id) or {}
            source = str(revision.get("source") or "")
            source_id = str(revision.get("source_id") or "")
            title = str(revision.get("title") or document.get("title") or "")
            number = revision.get("document_number") or document.get("canonical_number")
            mappings = source_mappings_by_document.get(document_id, [])
            confidence_values = [
                float(item.get("confidence") or 1.0) for item in mappings
            ] or [1.0]
            display_label = title or number or source_id
            key = f"{snapshot_id}:{revision_id}"
            snapshot_documents.append(
                {
                    "snapshot_document_key": key,
                    "snapshot_id": snapshot_id,
                    "revision_id": revision_id,
                    "document_id": document_id,
                    "source": source,
                    "source_id": source_id,
                    "canonical_number": document.get("canonical_number") or number,
                    "normalized_number": document.get("normalized_number"),
                    "document_number": revision.get("document_number"),
                    "title": title,
                    "display_label": display_label,
                    "issue_date": document.get("issue_date")
                    or revision.get("issue_date"),
                    "effect_date": document.get("effect_date")
                    or revision.get("effect_date"),
                    "expire_date": document.get("expire_date")
                    or revision.get("expire_date"),
                    "doc_group": revision.get("doc_group")
                    or document.get("doc_group"),
                    "doc_type": revision.get("doc_type") or document.get("doc_type"),
                    "effect_status": revision.get("effect_status")
                    or document.get("effect_status"),
                    "jurisdiction": revision.get("jurisdiction")
                    or document.get("jurisdiction"),
                    "level": revision.get("level") or document.get("level"),
                    "organs_json": revision.get("organs_json") or "[]",
                    "fields_json": revision.get("fields_json") or "[]",
                    "regions_json": revision.get("regions_json") or "[]",
                    "metadata_hash": "",
                    "legal_content_hash": revision.get("legal_content_hash"),
                    "parsed_hash": revision.get("parsed_hash"),
                    "parser_version": revision.get("parser_version"),
                    "response_hash": revision.get("response_hash"),
                    "legal_object_path": revision.get("object_path"),
                    "parsed_object_path": revision.get("parsed_object_path"),
                    "legal_revision_id": revision.get("legal_revision_id")
                    or revision_id,
                    "document_current_revision_id": document.get(
                        "current_revision_id"
                    ),
                    "active_parsed_revision_id": document.get(
                        "current_revision_id"
                    ),
                    "selected_revision_id": revision_id,
                    "is_current": bool(revision.get("is_current")),
                    "source_confidence": max(confidence_values),
                }
            )
            snapshot_document_edges.append(
                {
                    "snapshot_id": snapshot_id,
                    "snapshot_document_key": key,
                }
            )
            snapshot_document_revision_edges.append(
                {
                    "snapshot_document_key": key,
                    "revision_id": revision_id,
                    "document_id": document_id,
                }
            )
            snapshot_document_document_edges.append(
                {
                    "snapshot_document_key": key,
                    "document_id": document_id,
                }
            )
        augmented["snapshot_documents"] = sorted(
            snapshot_documents,
            key=lambda item: str(item["snapshot_document_key"]),
        )
        existing_edges["snapshot_document"] = snapshot_document_edges
        existing_edges["snapshot_document_revision"] = snapshot_document_revision_edges
        existing_edges["snapshot_document_document"] = snapshot_document_document_edges
    augmented["edges"] = existing_edges
    return augmented


class GraphPublisher:
    """Publish immutable manifests into the isolated national Neo4j store."""

    def __init__(
        self,
        driver: Any,
        store_id: str,
        *,
        max_rows: int = 500,
        max_bytes: int = 1_000_000,
    ) -> None:
        self.driver = driver
        self.store_id = str(store_id).strip()
        if not self.store_id:
            raise StoreIdentityError("store_id is required")
        self.max_rows = max_rows
        self.max_bytes = max_bytes

    def _session(self):
        return self.driver.session()

    def verify_store_identity(self) -> None:
        with self._session() as session:
            rows = session.run(
                """
                MATCH (i:StoreIdentity {key: 'national_corpus'})
                RETURN i.store_id AS store_id
                """
            ).data()
        if len(rows) != 1:
            raise StoreIdentityError("national store identity marker is missing or duplicated")
        if rows[0]["store_id"] != self.store_id:
            raise StoreIdentityError("national store identity marker does not match configuration")

    def _ensure_constraints(self) -> None:
        with self._session() as session:
            for name, label, prop in _constraint_statements():
                session.run(
                    f"CREATE CONSTRAINT {name} IF NOT EXISTS "
                    f"FOR (n:{label}) REQUIRE n.{prop} IS UNIQUE"
                ).consume()

    def _write_nodes(self, session: Any, label: str, key_property: str, rows: Sequence[Mapping[str, Any]]) -> None:
        if not rows:
            return
        query = _node_upsert_query(label, key_property)
        for batch in iter_batches(rows, max_rows=self.max_rows, max_bytes=self.max_bytes):
            session.execute_write(lambda tx, b=batch: tx.run(query, rows=b).consume())

    def _write_relationship(
        self,
        session: Any,
        name: str,
        query: str,
        rows: Sequence[Mapping[str, Any]],
        **params: Any,
    ) -> int:
        if not rows:
            return 0
        total = 0
        for batch in iter_batches(rows, max_rows=self.max_rows, max_bytes=self.max_bytes):
            matched = session.execute_write(
                lambda tx, b=batch, p=params: int(
                    tx.run(query, rows=b, **p).single()["matched"]
                )
            )
            if matched != len(batch):
                raise ImportVerificationError(
                    f"relationship {name} matched {matched} of {len(batch)} rows"
                )
            total += matched
        return total

    def _write_snapshot_document_layer(
        self,
        session: Any,
        snapshot_id: str,
        graph: Mapping[str, Any],
    ) -> None:
        snapshot_documents = list(graph.get("snapshot_documents", []))
        if not snapshot_documents:
            return
        self._write_nodes(
            session,
            "SnapshotDocument",
            "snapshot_document_key",
            snapshot_documents,
        )
        edges = graph.get("edges", {})
        self._write_relationship(
            session,
            "snapshot_document",
            """
            UNWIND $rows AS row
            MATCH (s:Snapshot {snapshot_id: row.snapshot_id})
            MATCH (sd:SnapshotDocument {snapshot_document_key: row.snapshot_document_key})
            MERGE (s)-[:HAS_SNAPSHOT_DOCUMENT]->(sd)
            RETURN count(*) AS matched
            """,
            edges.get("snapshot_document", []),
        )
        self._write_relationship(
            session,
            "snapshot_document_revision",
            """
            UNWIND $rows AS row
            MATCH (sd:SnapshotDocument {snapshot_document_key: row.snapshot_document_key})
            MATCH (r:Revision {revision_id: row.revision_id})
            MERGE (sd)-[:HAS_REVISION]->(r)
            RETURN count(*) AS matched
            """,
            edges.get("snapshot_document_revision", []),
        )
        self._write_relationship(
            session,
            "snapshot_document_document",
            """
            UNWIND $rows AS row
            MATCH (sd:SnapshotDocument {snapshot_document_key: row.snapshot_document_key})
            MATCH (d:Document {document_id: row.document_id})
            MERGE (sd)-[:REPRESENTS]->(d)
            RETURN count(*) AS matched
            """,
            edges.get("snapshot_document_document", []),
        )
        self._write_relationship(
            session,
            "source_document_map",
            """
            UNWIND $rows AS row
            MATCH (s:Snapshot {snapshot_id: $snapshot_id})
                  -[:HAS_SNAPSHOT_DOCUMENT]->(sd:SnapshotDocument {document_id: row.document_id})
            MATCH (src:SourceDocument {source_key: row.source_key})
            MERGE (sd)-[rel:SOURCE_MAPPING]->(src)
            SET rel.match_basis = row.match_basis,
                rel.confidence = row.confidence,
                rel.link_status = coalesce(row.link_status, 'linked')
            RETURN count(*) AS matched
            """,
            edges.get("source_document_map", []),
            snapshot_id=snapshot_id,
        )
        self._write_relationship(
            session,
            "source_document_revision",
            """
            UNWIND $rows AS row
            MATCH (s:Snapshot {snapshot_id: $snapshot_id})
                  -[:HAS_SNAPSHOT_DOCUMENT]->(sd:SnapshotDocument {revision_id: row.revision_id})
            MATCH (src:SourceDocument {source_key: row.source_key})
            MERGE (sd)-[:SOURCE_OF_REVISION]->(src)
            RETURN count(*) AS matched
            """,
            edges.get("source_document_revision", []),
            snapshot_id=snapshot_id,
        )
        metadata_edges = (
            (
                "document_organization",
                "document_id",
                "ISSUED_BY",
                "Organization",
                "organ_key",
                "document",
            ),
            (
                "document_field",
                "document_id",
                "HAS_FIELD",
                "Field",
                "field_key",
                "document",
            ),
            (
                "document_region",
                "document_id",
                "APPLIES_TO_REGION",
                "Region",
                "region_key",
                "document",
            ),
            (
                "revision_organization",
                "revision_id",
                "ISSUED_BY",
                "Organization",
                "organ_key",
                "revision",
            ),
            (
                "revision_field",
                "revision_id",
                "HAS_FIELD",
                "Field",
                "field_key",
                "revision",
            ),
            (
                "revision_region",
                "revision_id",
                "APPLIES_TO_REGION",
                "Region",
                "region_key",
                "revision",
            ),
        )
        for edge_name, match_field, rel_type, label, key_field, scope in metadata_edges:
            self._write_relationship(
                session,
                edge_name,
                f"""
                UNWIND $rows AS row
                MATCH (s:Snapshot {{snapshot_id: $snapshot_id}})
                      -[:HAS_SNAPSHOT_DOCUMENT]->(sd:SnapshotDocument {{{match_field}: row.{match_field}}})
                MATCH (target:{label} {{{key_field}: row.{key_field}}})
                MERGE (sd)-[rel:{rel_type} {{metadata_scope: '{scope}'}}]->(target)
                RETURN count(*) AS matched
                """,
                edges.get(edge_name, []),
                snapshot_id=snapshot_id,
            )

    def _ensure_and_verify_indexes(
        self,
        session: Any,
        profile: str,
        vector_index: Mapping[str, Any] | None = None,
    ) -> dict[str, str]:
        if profile not in ALLOWED_PROFILES:
            raise ValueError(f"unsupported national publish profile: {profile}")
        expected_vector: tuple[str, int] | None = None
        if profile == "hybrid":
            if not isinstance(vector_index, Mapping):
                raise ImportVerificationError(
                    "hybrid profile requires vector index metadata in the manifest"
                )
            index_name = str(vector_index.get("index_name") or "").strip()
            if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", index_name):
                raise ImportVerificationError("invalid hybrid vector index name")
            try:
                dimensions = int(vector_index.get("dimensions") or 0)
            except (TypeError, ValueError) as exc:
                raise ImportVerificationError("invalid hybrid vector dimensions") from exc
            if dimensions < 1 or dimensions > 4096:
                raise ImportVerificationError("hybrid vector dimensions are out of range")
            expected_vector = (index_name, dimensions)
        session.run(
            """
            CREATE FULLTEXT INDEX national_passage_fulltext IF NOT EXISTS
            FOR (p:Passage) ON EACH [p.text, p.heading, p.structural_path, p.table_title]
            """
        ).consume()
        if expected_vector is not None:
            index_name, dimensions = expected_vector
            session.run(
                f"""
                CREATE VECTOR INDEX {index_name} IF NOT EXISTS
                FOR (c:PassageChunk) ON (c.embedding)
                OPTIONS {{indexConfig: {{
                    `vector.dimensions`: {dimensions},
                    `vector.similarity_function`: 'cosine'
                }}}}
                """
            ).consume()
        required = {FULLTEXT_INDEX_NAME}
        if expected_vector is not None:
            required.add(expected_vector[0])
        deadline = time.monotonic() + 30.0
        while True:
            rows = session.run(
                "SHOW INDEXES YIELD name, state, options"
            ).data()
            by_name = {str(row["name"]): row for row in rows}
            if expected_vector is not None:
                index_name, dimensions = expected_vector
                row = by_name.get(index_name)
                options = row.get("options") if row is not None else None
                if isinstance(options, Mapping):
                    config = options.get("indexConfig")
                    if isinstance(config, Mapping):
                        actual_dimensions = config.get("vector.dimensions")
                        if (
                            actual_dimensions is not None
                            and int(actual_dimensions) != dimensions
                        ):
                            raise ImportVerificationError(
                                f"vector index {index_name} has dimensions "
                                f"{actual_dimensions}, expected {dimensions}"
                            )
            states = {
                name: str(row.get("state"))
                for name, row in by_name.items()
            }
            if all(states.get(name) == "ONLINE" for name in required):
                return {name: states[name] for name in sorted(required)}
            failed = [name for name in sorted(required) if states.get(name) == "FAILED"]
            if failed:
                raise ImportVerificationError(
                    f"index {', '.join(failed)} is FAILED"
                )
            if time.monotonic() > deadline:
                raise ImportVerificationError(
                    "indexes did not become ONLINE; "
                    f"states={{{', '.join(f'{name}: {states.get(name)}' for name in sorted(required))}}}"
                )
            time.sleep(0.2)

    def _verify_snapshot_counts(
        self,
        session: Any,
        snapshot_id: str,
        expected: Mapping[str, Any],
    ) -> tuple[dict[str, int], dict[str, int]]:
        node_queries: dict[str, str] = {
            "documents": """
                MATCH (s:Snapshot {snapshot_id: $snapshot_id})
                      -[:HAS_SNAPSHOT_DOCUMENT]->(sd:SnapshotDocument)
                RETURN count(DISTINCT sd.document_id) AS total
            """,
            "revisions": """
                MATCH (s:Snapshot {snapshot_id: $snapshot_id})-[:CONTAINS]->(r:Revision)
                RETURN count(DISTINCT r) AS total
            """,
            "provisions": """
                MATCH (s:Snapshot {snapshot_id: $snapshot_id})-[:CONTAINS]->(:Revision)
                      -[:HAS_PROVISION]->(p:Provision)
                RETURN count(DISTINCT p) AS total
            """,
            "passages": """
                MATCH (s:Snapshot {snapshot_id: $snapshot_id})-[:CONTAINS]->(:Revision)
                      -[:HAS_PROVISION]->(:Provision)-[:HAS_PASSAGE]->(pa:Passage)
                RETURN count(DISTINCT pa) AS total
            """,
            "passage_chunks": """
                MATCH (s:Snapshot {snapshot_id: $snapshot_id})-[:CONTAINS]->(:Revision)
                      -[:HAS_PROVISION]->(:Provision)-[:HAS_PASSAGE]->(:Passage)
                      -[:HAS_CHUNK]->(c:PassageChunk)
                WHERE s.profile = 'hybrid'
                  AND c.model_name = s.vector_model_name
                  AND c.model_version = s.vector_model_version
                  AND c.preprocessing = s.vector_preprocessing
                  AND c.dimensions = s.vector_dimensions
                  AND c.chunking_version = s.vector_chunking_version
                RETURN count(DISTINCT c) AS total
            """,
            "snapshot_documents": """
                MATCH (s:Snapshot {snapshot_id: $snapshot_id})
                      -[:HAS_SNAPSHOT_DOCUMENT]->(sd:SnapshotDocument)
                RETURN count(DISTINCT sd) AS total
            """,
            "source_documents": """
                MATCH (s:Snapshot {snapshot_id: $snapshot_id})
                      -[:HAS_SNAPSHOT_DOCUMENT]->(:SnapshotDocument)
                      -[:SOURCE_MAPPING]->(src:SourceDocument)
                RETURN count(DISTINCT src) AS total
            """,
            "organizations": """
                MATCH (s:Snapshot {snapshot_id: $snapshot_id})
                      -[:HAS_SNAPSHOT_DOCUMENT]->(:SnapshotDocument)
                      -[r:ISSUED_BY {metadata_scope: 'revision'}]->(o:Organization)
                RETURN count(DISTINCT o) AS total
            """,
            "fields": """
                MATCH (s:Snapshot {snapshot_id: $snapshot_id})
                      -[:HAS_SNAPSHOT_DOCUMENT]->(:SnapshotDocument)
                      -[r:HAS_FIELD {metadata_scope: 'revision'}]->(f:Field)
                RETURN count(DISTINCT f) AS total
            """,
            "regions": """
                MATCH (s:Snapshot {snapshot_id: $snapshot_id})
                      -[:HAS_SNAPSHOT_DOCUMENT]->(:SnapshotDocument)
                      -[r:APPLIES_TO_REGION {metadata_scope: 'revision'}]->(reg:Region)
                RETURN count(DISTINCT reg) AS total
            """,
            "unresolved_references": """
                MATCH (s:Snapshot {snapshot_id: $snapshot_id})
                      -[:HAS_UNRESOLVED_REFERENCE]->(u:UnresolvedReference)
                RETURN count(DISTINCT u) AS total
            """,
        }
        relationship_queries: dict[str, str] = {
            "snapshot_revision": """
                MATCH (s:Snapshot {snapshot_id: $snapshot_id})-[r:CONTAINS]->(:Revision)
                RETURN count(r) AS total
            """,
            "snapshot_document": """
                MATCH (s:Snapshot {snapshot_id: $snapshot_id})
                      -[r:HAS_SNAPSHOT_DOCUMENT]->(:SnapshotDocument)
                RETURN count(r) AS total
            """,
            "snapshot_document_revision": """
                MATCH (s:Snapshot {snapshot_id: $snapshot_id})
                      -[:HAS_SNAPSHOT_DOCUMENT]->(sd:SnapshotDocument)
                      -[r:HAS_REVISION]->(:Revision)
                RETURN count(r) AS total
            """,
            "snapshot_document_document": """
                MATCH (s:Snapshot {snapshot_id: $snapshot_id})
                      -[:HAS_SNAPSHOT_DOCUMENT]->(sd:SnapshotDocument)
                      -[r:REPRESENTS]->(:Document)
                RETURN count(r) AS total
            """,
            "document_revision": """
                MATCH (s:Snapshot {snapshot_id: $snapshot_id})-[:CONTAINS]->(:Revision)
                      <-[r:HAS_REVISION]-(:Document)
                RETURN count(r) AS total
            """,
            "revision_provision": """
                MATCH (s:Snapshot {snapshot_id: $snapshot_id})-[:CONTAINS]->(:Revision)
                      -[r:HAS_PROVISION]->(:Provision)
                RETURN count(r) AS total
            """,
            "provision_parent": """
                MATCH (s:Snapshot {snapshot_id: $snapshot_id})-[:CONTAINS]->(:Revision)
                      -[:HAS_PROVISION]->(:Provision)-[r:HAS_CHILD]->(:Provision)
                RETURN count(r) AS total
            """,
            "provision_passage": """
                MATCH (s:Snapshot {snapshot_id: $snapshot_id})-[:CONTAINS]->(:Revision)
                      -[:HAS_PROVISION]->(:Provision)-[r:HAS_PASSAGE]->(:Passage)
                RETURN count(r) AS total
            """,
            "passage_chunk": """
                MATCH (s:Snapshot {snapshot_id: $snapshot_id})-[:CONTAINS]->(:Revision)
                      -[:HAS_PROVISION]->(:Provision)-[:HAS_PASSAGE]->(:Passage)
                      -[r:HAS_CHUNK]->(c:PassageChunk)
                WHERE s.profile = 'hybrid'
                  AND c.model_name = s.vector_model_name
                  AND c.model_version = s.vector_model_version
                  AND c.preprocessing = s.vector_preprocessing
                  AND c.dimensions = s.vector_dimensions
                  AND c.chunking_version = s.vector_chunking_version
                RETURN count(r) AS total
            """,
            "source_document_map": """
                MATCH (s:Snapshot {snapshot_id: $snapshot_id})
                      -[:HAS_SNAPSHOT_DOCUMENT]->(:SnapshotDocument)
                      -[r:SOURCE_MAPPING]->(:SourceDocument)
                RETURN count(r) AS total
            """,
            "source_document_revision": """
                MATCH (s:Snapshot {snapshot_id: $snapshot_id})
                      -[:HAS_SNAPSHOT_DOCUMENT]->(:SnapshotDocument)
                      -[r:SOURCE_OF_REVISION]->(:SourceDocument)
                RETURN count(r) AS total
            """,
            "document_organization": """
                MATCH (s:Snapshot {snapshot_id: $snapshot_id})
                      -[:HAS_SNAPSHOT_DOCUMENT]->(:SnapshotDocument)
                      -[r:ISSUED_BY {metadata_scope: 'document'}]->(:Organization)
                RETURN count(r) AS total
            """,
            "document_field": """
                MATCH (s:Snapshot {snapshot_id: $snapshot_id})
                      -[:HAS_SNAPSHOT_DOCUMENT]->(:SnapshotDocument)
                      -[r:HAS_FIELD {metadata_scope: 'document'}]->(:Field)
                RETURN count(r) AS total
            """,
            "document_region": """
                MATCH (s:Snapshot {snapshot_id: $snapshot_id})
                      -[:HAS_SNAPSHOT_DOCUMENT]->(:SnapshotDocument)
                      -[r:APPLIES_TO_REGION {metadata_scope: 'document'}]->(:Region)
                RETURN count(r) AS total
            """,
            "revision_organization": """
                MATCH (s:Snapshot {snapshot_id: $snapshot_id})
                      -[:HAS_SNAPSHOT_DOCUMENT]->(:SnapshotDocument)
                      -[r:ISSUED_BY {metadata_scope: 'revision'}]->(:Organization)
                RETURN count(r) AS total
            """,
            "revision_field": """
                MATCH (s:Snapshot {snapshot_id: $snapshot_id})
                      -[:HAS_SNAPSHOT_DOCUMENT]->(:SnapshotDocument)
                      -[r:HAS_FIELD {metadata_scope: 'revision'}]->(:Field)
                RETURN count(r) AS total
            """,
            "revision_region": """
                MATCH (s:Snapshot {snapshot_id: $snapshot_id})
                      -[:HAS_SNAPSHOT_DOCUMENT]->(:SnapshotDocument)
                      -[r:APPLIES_TO_REGION {metadata_scope: 'revision'}]->(:Region)
                RETURN count(r) AS total
            """,
        }
        expected_nodes = {
            key: int(value)
            for key, value in expected.items()
            if key != "relationships"
        }
        expected_relationships = {
            key: int(value)
            for key, value in dict(expected.get("relationships") or {}).items()
        }
        actual_nodes: dict[str, int] = {}
        for key, query in node_queries.items():
            if key in expected_nodes:
                actual_nodes[key] = int(
                    session.run(query, snapshot_id=snapshot_id).single()["total"]
                )
        actual_relationships: dict[str, int] = {}
        for key, query in relationship_queries.items():
            if key in expected_relationships:
                actual_relationships[key] = int(
                    session.run(query, snapshot_id=snapshot_id).single()["total"]
                )
        differences: list[str] = []
        for key, value in expected_nodes.items():
            actual = actual_nodes.get(key)
            if actual != value:
                differences.append(f"node {key}: expected {value}, actual {actual}")
        for key, value in expected_relationships.items():
            actual = actual_relationships.get(key)
            if actual != value:
                differences.append(f"rel {key}: expected {value}, actual {actual}")
        if differences:
            raise ImportVerificationError("; ".join(differences))
        return actual_nodes, actual_relationships

    def publish_manifest(
        self,
        manifest: Mapping[str, Any],
        manifest_hash: str,
        *,
        profile: str = "fulltext",
        interrupt_after: str | None = None,
        now: datetime | None = None,
    ) -> ImportReport:
        if profile not in ALLOWED_PROFILES:
            raise ValueError(f"unsupported national publish profile: {profile}")
        vector_index = (
            dict(manifest.get("vector_index") or {})
            if profile == "hybrid"
            else None
        )
        if profile == "hybrid" and not vector_index:
            raise ImportVerificationError(
                "hybrid profile requires vector index metadata in the manifest"
            )
        vector_props = {
            "vector_index_name": None,
            "vector_model_name": None,
            "vector_model_version": None,
            "vector_preprocessing": None,
            "vector_dimensions": None,
            "vector_chunking_version": None,
        }
        if vector_index is not None:
            vector_props = {
                "vector_index_name": str(
                    vector_index.get("index_name") or VECTOR_INDEX_NAME
                ),
                "vector_model_name": str(vector_index.get("model_name") or ""),
                "vector_model_version": str(vector_index.get("model_version") or ""),
                "vector_preprocessing": str(vector_index.get("preprocessing") or ""),
                "vector_dimensions": int(vector_index.get("dimensions") or 0),
                "vector_chunking_version": str(
                    vector_index.get("chunking_version") or ""
                ),
            }
        self.verify_store_identity()
        self._ensure_constraints()
        snapshot_id = str(manifest["snapshot_id"])
        graph = _ensure_snapshot_documents(snapshot_id, dict(manifest["graph"]))
        expected = dict(manifest["expected_counts"])
        if "snapshot_documents" not in expected:
            expected["snapshot_documents"] = len(
                graph.get("snapshot_documents", [])
            )
        expected_relationships = dict(expected.get("relationships") or {})
        for edge_name in (
            "snapshot_document",
            "snapshot_document_revision",
            "snapshot_document_document",
        ):
            expected_relationships.setdefault(
                edge_name,
                len(graph.get("edges", {}).get(edge_name, [])),
            )
        expected["relationships"] = expected_relationships
        started_at = _now_iso(now)
        publish_run_id = uuid.uuid4().hex
        resumed = False
        updated_revisions: list[str] = []
        unchanged_revisions: list[str] = []

        with self._session() as session:
            existing = session.run(
                """
                MATCH (s:Snapshot {snapshot_id: $snapshot_id})
                RETURN s.status AS status, s.publish_run_id AS publish_run_id,
                       s.manifest_hash AS manifest_hash, s.created_at AS created_at
                """,
                snapshot_id=snapshot_id,
            ).single()
            if existing is not None:
                status = str(existing["status"])
                if status == "ready":
                    if existing["manifest_hash"] != manifest_hash:
                        raise SnapshotImmutableError(
                            "ready snapshot already has a different manifest hash"
                        )
                    self._write_snapshot_document_layer(session, snapshot_id, graph)
                    counts_actual, rel_actual = self._verify_snapshot_counts(session, snapshot_id, expected)
                    index_states = self._ensure_and_verify_indexes(
                        session, profile, vector_index
                    )
                    self.verify_store_identity()
                    finished_at = _now_iso(now)
                    return ImportReport(
                        snapshot_id=snapshot_id,
                        publish_run_id=str(existing["publish_run_id"]),
                        status="ready",
                        profile=profile,
                        resumed=False,
                        manifest_hash=manifest_hash,
                        manifest_path=None,
                        counts_expected={k: int(v) for k, v in expected.items() if k != "relationships"},
                        counts_actual=counts_actual,
                        relationships_expected={k: int(v) for k, v in expected["relationships"].items()},
                        relationships_actual=rel_actual,
                        unresolved_references=int(expected.get("unresolved_references", 0)),
                        unchanged_revisions=len(graph["revisions"]),
                        updated_revisions=0,
                        indexes=index_states,
                        started_at=started_at,
                        finished_at=finished_at,
                    )
                if status == "publishing":
                    if existing["manifest_hash"] not in {None, manifest_hash}:
                        raise SnapshotImmutableError(
                            "publishing snapshot already has a different manifest hash"
                        )
                    publish_run_id = str(existing["publish_run_id"] or publish_run_id)
                    resumed = True
                    session.execute_write(
                        lambda tx: tx.run(
                            """
                            MATCH (s:Snapshot {snapshot_id: $snapshot_id})
                            SET s.status = 'publishing',
                                s.publish_run_id = $publish_run_id,
                                s.manifest_hash = $manifest_hash,
                                s.metadata_hash = $metadata_hash,
                                s.resumed_at = $resumed_at,
                                s.profile = $profile,
                                s.vector_index_name = $vector_index_name,
                                s.vector_model_name = $vector_model_name,
                                s.vector_model_version = $vector_model_version,
                                s.vector_preprocessing = $vector_preprocessing,
                                s.vector_dimensions = $vector_dimensions,
                                s.vector_chunking_version = $vector_chunking_version
                            """,
                            snapshot_id=snapshot_id,
                            publish_run_id=publish_run_id,
                            manifest_hash=manifest_hash,
                            metadata_hash=str(manifest.get("metadata_hash") or ""),
                            resumed_at=_now_iso(now),
                            profile=profile,
                            **vector_props,
                        ).consume()
                    )
                else:
                    raise SnapshotImmutableError(f"snapshot has unsupported status: {status}")
            else:
                session.execute_write(
                    lambda tx: tx.run(
                        """
                        MERGE (s:Snapshot {snapshot_id: $snapshot_id})
                        SET s.status = 'publishing',
                            s.publish_run_id = $publish_run_id,
                            s.manifest_hash = $manifest_hash,
                            s.metadata_hash = $metadata_hash,
                            s.profile = $profile,
                            s.created_at = $created_at,
                            s.vector_index_name = $vector_index_name,
                            s.vector_model_name = $vector_model_name,
                            s.vector_model_version = $vector_model_version,
                            s.vector_preprocessing = $vector_preprocessing,
                            s.vector_dimensions = $vector_dimensions,
                            s.vector_chunking_version = $vector_chunking_version
                        """,
                        snapshot_id=snapshot_id,
                        publish_run_id=publish_run_id,
                        manifest_hash=manifest_hash,
                        metadata_hash=str(manifest.get("metadata_hash") or ""),
                        profile=profile,
                        created_at=_now_iso(now),
                        **vector_props,
                    ).consume()
                )

            revision_rows = list(graph.get("revisions", []))
            revision_ids = [str(row["revision_id"]) for row in revision_rows]
            existing_revisions: dict[str, dict[str, Any]] = {}
            for batch in iter_batches(
                ({"revision_id": item} for item in revision_ids),
                max_rows=self.max_rows,
                max_bytes=self.max_bytes,
            ):
                for row in session.run(
                    """
                    UNWIND $rows AS row
                    MATCH (r:Revision {revision_id: row.revision_id})
                    RETURN r.revision_id AS revision_id,
                           r.parsed_hash AS parsed_hash,
                           r.ingested_hash AS ingested_hash
                    """,
                    rows=batch,
                ).data():
                    existing_revisions[str(row["revision_id"])] = dict(row)
            changed_ids: set[str] = set()
            for row in revision_rows:
                revision_id = str(row["revision_id"])
                expected_parsed_hash = row.get("parsed_hash")
                existing_row = existing_revisions.get(revision_id)
                if (
                    existing_row is not None
                    and existing_row.get("parsed_hash") != expected_parsed_hash
                ):
                    raise ImportVerificationError(
                        "revision content differs for immutable revision: "
                        f"{revision_id}"
                    )
                if (
                    existing_row is not None
                    and existing_row.get("parsed_hash") == expected_parsed_hash
                    and existing_row.get("ingested_hash") == expected_parsed_hash
                ):
                    unchanged_revisions.append(revision_id)
                else:
                    changed_ids.add(revision_id)
                    updated_revisions.append(revision_id)

            self._write_nodes(session, "Document", "document_id", graph.get("documents", []))
            self._write_nodes(
                session,
                "SourceDocument",
                "source_key",
                graph.get("source_documents", []),
            )
            self._write_nodes(session, "Organization", "organ_key", graph.get("organizations", []))
            self._write_nodes(session, "Field", "field_key", graph.get("fields", []))
            self._write_nodes(session, "Region", "region_key", graph.get("regions", []))

            changed_revisions = [
                row for row in revision_rows if str(row["revision_id"]) in changed_ids
            ]
            changed_provisions = [
                row for row in graph.get("provisions", []) if str(row["revision_id"]) in changed_ids
            ]
            changed_passages = [
                row for row in graph.get("passages", []) if str(row["revision_id"]) in changed_ids
            ]
            self._write_nodes(session, "Revision", "revision_id", changed_revisions)
            self._write_nodes(session, "Provision", "provision_id", changed_provisions)
            self._write_nodes(session, "Passage", "passage_id", changed_passages)
            # Chunks may be newly indexed for a revision already ingested by a fulltext
            # snapshot, or may need re-upserting after an interrupted hybrid publish.
            self._write_nodes(
                session,
                "PassageChunk",
                "chunk_id",
                graph.get("passage_chunks", []),
            )
            self._write_nodes(
                session,
                "UnresolvedReference",
                "reference_key",
                graph.get("unresolved_references", []),
            )

            if changed_revisions:
                ingested_rows = [
                    {
                        "revision_id": row["revision_id"],
                        "parsed_hash": row["parsed_hash"],
                    }
                    for row in changed_revisions
                ]
                for batch in iter_batches(
                    ingested_rows,
                    max_rows=self.max_rows,
                    max_bytes=self.max_bytes,
                ):
                    session.execute_write(
                        lambda tx, b=batch: tx.run(
                            """
                            UNWIND $rows AS row
                            MATCH (r:Revision {revision_id: row.revision_id})
                            SET r.ingested_hash = row.parsed_hash
                            """,
                            rows=b,
                        ).consume()
                    )

            if interrupt_after == "provisions":
                raise PublishInterrupted(snapshot_id, publish_run_id, "provisions")

            edges = graph.get("edges", {})
            edge_queries: dict[str, str] = {
                "snapshot_revision": """
                    UNWIND $rows AS row
                    MATCH (s:Snapshot {snapshot_id: row.snapshot_id})
                    MATCH (r:Revision {revision_id: row.revision_id})
                    MERGE (s)-[:CONTAINS]->(r)
                    RETURN count(*) AS matched
                """,
                "document_revision": """
                    UNWIND $rows AS row
                    MATCH (d:Document {document_id: row.document_id})
                    MATCH (r:Revision {revision_id: row.revision_id})
                    MERGE (d)-[:HAS_REVISION]->(r)
                    RETURN count(*) AS matched
                """,
                "revision_provision": """
                    UNWIND $rows AS row
                    MATCH (r:Revision {revision_id: row.revision_id})
                    MATCH (p:Provision {provision_id: row.provision_id})
                    MERGE (r)-[:HAS_PROVISION]->(p)
                    RETURN count(*) AS matched
                """,
                "provision_parent": """
                    UNWIND $rows AS row
                    MATCH (p:Provision {provision_id: row.parent_provision_id})
                    MATCH (c:Provision {provision_id: row.child_provision_id})
                    MERGE (p)-[:HAS_CHILD]->(c)
                    RETURN count(*) AS matched
                """,
                "provision_passage": """
                    UNWIND $rows AS row
                    MATCH (p:Provision {provision_id: row.provision_id})
                    MATCH (pa:Passage {passage_id: row.passage_id})
                    MERGE (p)-[:HAS_PASSAGE]->(pa)
                    RETURN count(*) AS matched
                """,
                "passage_chunk": """
                    UNWIND $rows AS row
                    MATCH (pa:Passage {passage_id: row.passage_id})
                    MATCH (c:PassageChunk {chunk_id: row.chunk_id})
                    MERGE (pa)-[:HAS_CHUNK]->(c)
                    RETURN count(*) AS matched
                """,
            }
            relationship_actual: dict[str, int] = {}
            for name, query in edge_queries.items():
                relationship_actual[name] = self._write_relationship(
                    session,
                    name,
                    query,
                    edges.get(name, []),
                )
            self._write_snapshot_document_layer(session, snapshot_id, graph)

            unresolved_nodes = graph.get("unresolved_references", [])
            if unresolved_nodes:
                snapshot_links = [
                    {
                        "snapshot_id": snapshot_id,
                        "reference_key": row["reference_key"],
                    }
                    for row in unresolved_nodes
                ]
                self._write_relationship(
                    session,
                    "snapshot_unresolved",
                    """
                    UNWIND $rows AS row
                    MATCH (s:Snapshot {snapshot_id: row.snapshot_id})
                    MATCH (u:UnresolvedReference {reference_key: row.reference_key})
                    MERGE (s)-[:HAS_UNRESOLVED_REFERENCE]->(u)
                    RETURN count(*) AS matched
                    """,
                    snapshot_links,
                )
                revision_links = [
                    {
                        "revision_id": row["source_revision_id"],
                        "reference_key": row["reference_key"],
                    }
                    for row in unresolved_nodes
                ]
                self._write_relationship(
                    session,
                    "revision_unresolved",
                    """
                    UNWIND $rows AS row
                    MATCH (r:Revision {revision_id: row.revision_id})
                    MATCH (u:UnresolvedReference {reference_key: row.reference_key})
                    MERGE (r)-[:HAS_UNRESOLVED_REFERENCE]->(u)
                    RETURN count(*) AS matched
                    """,
                    revision_links,
                )

            index_states = self._ensure_and_verify_indexes(
                session, profile, vector_index
            )
            counts_actual, relationship_actual = self._verify_snapshot_counts(
                session,
                snapshot_id,
                expected,
            )
            self.verify_store_identity()
            session.execute_write(
                lambda tx: tx.run(
                    """
                    MATCH (s:Snapshot {snapshot_id: $snapshot_id})
                    SET s.status = 'ready',
                        s.ready_at = $ready_at,
                        s.manifest_hash = $manifest_hash,
                        s.metadata_hash = $metadata_hash
                    """,
                    snapshot_id=snapshot_id,
                    ready_at=_now_iso(now),
                    manifest_hash=manifest_hash,
                    metadata_hash=str(manifest.get("metadata_hash") or ""),
                ).consume()
            )

        finished_at = _now_iso(now)
        return ImportReport(
            snapshot_id=snapshot_id,
            publish_run_id=publish_run_id,
            status="ready",
            profile=profile,
            resumed=resumed,
            manifest_hash=manifest_hash,
            manifest_path=None,
            counts_expected={k: int(v) for k, v in expected.items() if k != "relationships"},
            counts_actual=counts_actual,
            relationships_expected={k: int(v) for k, v in expected["relationships"].items()},
            relationships_actual=relationship_actual,
            unresolved_references=int(expected.get("unresolved_references", 0)),
            unchanged_revisions=len(unchanged_revisions),
            updated_revisions=len(updated_revisions),
            indexes=index_states,
            started_at=started_at,
            finished_at=finished_at,
        )


def snapshot_state(driver: Any, snapshot_id: str) -> dict[str, Any] | None:
    with driver.session() as session:
        record = session.run(
            """
            MATCH (s:Snapshot {snapshot_id: $snapshot_id})
            RETURN s { .* } AS snapshot
            """,
            snapshot_id=snapshot_id,
        ).single()
    if record is None:
        return None
    return dict(record["snapshot"])


def assert_snapshot_ready(driver: Any, snapshot_id: str) -> dict[str, Any]:
    state = snapshot_state(driver, snapshot_id)
    if state is None:
        raise SnapshotNotReadyError(f"snapshot does not exist: {snapshot_id}")
    if state.get("status") != "ready":
        raise SnapshotNotReadyError(
            f"snapshot {snapshot_id} is {state.get('status')}, not ready"
        )
    return state


def read_with_guard(
    driver: Any,
    snapshot_id: str,
    work: Callable[[Any], T],
) -> T:
    """Run a read only while the snapshot is ready and its publication token is stable."""
    with driver.session() as session:
        transaction = session.begin_transaction()
        try:
            guard_query = """
                MATCH (s:Snapshot {snapshot_id: $snapshot_id})
                RETURN s.status AS status,
                       s.publish_run_id AS publish_run_id,
                       s.manifest_hash AS manifest_hash,
                       s.metadata_hash AS metadata_hash,
                       s.profile AS profile,
                       s.vector_index_name AS vector_index_name,
                       s.vector_model_name AS vector_model_name,
                       s.vector_model_version AS vector_model_version,
                       s.vector_preprocessing AS vector_preprocessing,
                       s.vector_dimensions AS vector_dimensions,
                       s.vector_chunking_version AS vector_chunking_version
            """
            before = transaction.run(
                guard_query,
                snapshot_id=snapshot_id,
            ).single()
            if (
                before is None
                or before["status"] != "ready"
                or not before["manifest_hash"]
            ):
                raise SnapshotNotReadyError(
                    f"snapshot {snapshot_id} is not ready for reading"
                )
            token = (
                before["publish_run_id"],
                before["manifest_hash"],
                before["metadata_hash"],
                before["profile"],
                before["vector_index_name"],
                before["vector_model_name"],
                before["vector_model_version"],
                before["vector_preprocessing"],
                before["vector_dimensions"],
                before["vector_chunking_version"],
            )
            result = work(transaction)
            after = transaction.run(
                guard_query,
                snapshot_id=snapshot_id,
            ).single()
            if after is None or after["status"] != "ready":
                raise SnapshotNotReadyError(
                    f"snapshot {snapshot_id} changed during read"
                )
            after_token = (
                after["publish_run_id"],
                after["manifest_hash"],
                after["metadata_hash"],
                after["profile"],
                after["vector_index_name"],
                after["vector_model_name"],
                after["vector_model_version"],
                after["vector_preprocessing"],
                after["vector_dimensions"],
                after["vector_chunking_version"],
            )
            if after_token != token:
                raise SnapshotNotReadyError(
                    f"snapshot {snapshot_id} changed during read"
                )
            transaction.commit()
            return result
        except BaseException:
            try:
                transaction.rollback()
            except Exception:
                logger.warning("Neo4j read transaction rollback failed", exc_info=True)
            raise


def list_snapshot_passages(driver: Any, snapshot_id: str) -> list[dict[str, Any]]:
    with driver.session() as session:
        rows = session.run(
            """
            MATCH (s:Snapshot {snapshot_id: $snapshot_id})-[:CONTAINS]->(:Revision)
                  -[:HAS_PROVISION]->(:Provision)-[:HAS_PASSAGE]->(p:Passage)
            RETURN DISTINCT p { .* } AS passage
            """,
            snapshot_id=snapshot_id,
        ).data()
    passages = [dict(row["passage"]) for row in rows]
    passages.sort(key=lambda item: str(item.get("passage_id") or ""))
    return passages


def get_revision(driver: Any, revision_id: str) -> dict[str, Any] | None:
    with driver.session() as session:
        row = session.run(
            "MATCH (r:Revision {revision_id: $revision_id}) RETURN r { .* } AS revision",
            revision_id=revision_id,
        ).single()
    return dict(row["revision"]) if row is not None else None


def get_passage(driver: Any, passage_id: str) -> dict[str, Any] | None:
    with driver.session() as session:
        row = session.run(
            "MATCH (p:Passage {passage_id: $passage_id}) RETURN p { .* } AS passage",
            passage_id=passage_id,
        ).single()
    return dict(row["passage"]) if row is not None else None


def get_document_current_revision(driver: Any, document_id: str) -> str | None:
    with driver.session() as session:
        row = session.run(
            """
            MATCH (d:Document {document_id: $document_id})
            RETURN d.current_revision_id AS revision_id
            """,
            document_id=document_id,
        ).single()
    if row is None:
        return None
    return row["revision_id"]


def count_unresolved_for_snapshot(driver: Any, snapshot_id: str) -> int:
    with driver.session() as session:
        row = session.run(
            """
            MATCH (s:Snapshot {snapshot_id: $snapshot_id})
                  -[:HAS_UNRESOLVED_REFERENCE]->(u:UnresolvedReference)
            RETURN count(DISTINCT u) AS total
            """,
            snapshot_id=snapshot_id,
        ).single()
    return int(row["total"]) if row is not None else 0
