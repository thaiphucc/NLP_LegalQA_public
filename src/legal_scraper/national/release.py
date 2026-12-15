"""Immutable release manifests, graph publication orchestration, and backups."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import os
import re
import shutil
import sqlite3
import tempfile
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from legal_scraper.national.graph import (
    ALLOWED_PROFILES,
    GraphConfigError,
    GraphPublisher,
    ImportReport,
    load_national_config,
)
from legal_scraper.national.source import NationalError
from legal_scraper.national.store import NationalStore
from legal_scraper.national.vectors import snapshot_hybrid_manifest_data


logger = logging.getLogger(__name__)

MANIFEST_VERSION = 1
EDGE_NAMES = (
    "snapshot_revision",
    "document_revision",
    "revision_provision",
    "provision_parent",
    "provision_passage",
    "passage_chunk",
    "source_document_map",
    "source_document_revision",
    "document_organization",
    "document_field",
    "document_region",
    "revision_organization",
    "revision_field",
    "revision_region",
)


class ReleaseManifestError(NationalError):
    """Manifest generation, immutability, or verification failed."""


class BackupIntegrityError(NationalError):
    """Backup or restore integrity verification failed."""


@dataclass(frozen=True)
class ManifestArtifact:
    snapshot_id: str
    manifest_hash: str
    path: Path
    payload: Mapping[str, Any]


@dataclass(frozen=True)
class BackupReport:
    path: str
    file_count: int
    total_bytes: int
    checksums_hash: str


def _now_iso(now: datetime | None = None) -> str:
    value = now or datetime.now(timezone.utc)
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat()


def _canonical_json_bytes(payload: Any) -> bytes:
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normal_key(value: str) -> str:
    text = unicodedata.normalize("NFC", str(value)).strip()
    return re.sub(r"\s+", " ", text).casefold()


def _dedup_rows(
    rows: Iterable[Mapping[str, Any]],
    key_fields: tuple[str, ...],
) -> list[dict[str, Any]]:
    deduped: dict[tuple[str, ...], dict[str, Any]] = {}
    for row in rows:
        key = tuple("" if row.get(field) is None else str(row.get(field)) for field in key_fields)
        deduped.setdefault(key, dict(row))
    return [
        deduped[key]
        for key in sorted(deduped)
    ]


def _parse_json_list(value: Any, *, field_name: str) -> list[str]:
    if value is None or value == "":
        return []
    if isinstance(value, list):
        return [str(item) for item in value]
    try:
        parsed = json.loads(str(value))
    except json.JSONDecodeError as exc:
        raise ReleaseManifestError(f"invalid JSON list in {field_name}") from exc
    if not isinstance(parsed, list):
        raise ReleaseManifestError(f"expected JSON list in {field_name}")
    return [str(item) for item in parsed]


def _edge(edges: dict[str, list[dict[str, Any]]], name: str, row: dict[str, Any]) -> None:
    edges[name].append(row)


def _finalize_edges(edges: dict[str, list[dict[str, Any]]]) -> dict[str, list[dict[str, Any]]]:
    key_fields: dict[str, tuple[str, ...]] = {
        "snapshot_revision": ("snapshot_id", "revision_id"),
        "document_revision": ("document_id", "revision_id"),
        "revision_provision": ("revision_id", "provision_id"),
        "provision_parent": ("parent_provision_id", "child_provision_id"),
        "provision_passage": ("provision_id", "passage_id"),
        "passage_chunk": ("passage_id", "chunk_id"),
        "source_document_map": ("source_key", "document_id"),
        "source_document_revision": ("source_key", "revision_id"),
        "document_organization": ("document_id", "organ_key"),
        "document_field": ("document_id", "field_key"),
        "document_region": ("document_id", "region_key"),
        "revision_organization": ("revision_id", "organ_key"),
        "revision_field": ("revision_id", "field_key"),
        "revision_region": ("revision_id", "region_key"),
    }
    return {
        name: _dedup_rows(edges.get(name, []), key_fields[name])
        for name in EDGE_NAMES
    }


def _expected_counts(graph: Mapping[str, Any]) -> dict[str, Any]:
    edges = graph["edges"]
    revision_organ_keys = {edge["organ_key"] for edge in edges["revision_organization"]}
    revision_field_keys = {edge["field_key"] for edge in edges["revision_field"]}
    revision_region_keys = {edge["region_key"] for edge in edges["revision_region"]}
    counts = {
        "documents": len(graph["documents"]),
        "revisions": len(graph["revisions"]),
        "provisions": len(graph["provisions"]),
        "passages": len(graph["passages"]),
        "source_documents": len(graph["source_documents"]),
        "organizations": len(revision_organ_keys),
        "fields": len(revision_field_keys),
        "regions": len(revision_region_keys),
        "unresolved_references": len(graph["unresolved_references"]),
        "relationships": {name: len(edges[name]) for name in EDGE_NAMES},
    }
    if "passage_chunks" in graph:
        counts["passage_chunks"] = len(graph["passage_chunks"])
    return counts


def build_manifest(
    store: NationalStore,
    snapshot_id: str,
    *,
    profile: str = "fulltext",
) -> dict[str, Any]:
    if profile not in ALLOWED_PROFILES:
        raise ValueError(f"unsupported national publish profile: {profile}")
    snapshot = store.get_snapshot(snapshot_id)
    if snapshot is None:
        raise ReleaseManifestError(f"unknown snapshot: {snapshot_id}")
    revision_ids = store.list_snapshot_revisions(snapshot_id)
    if not revision_ids:
        raise ReleaseManifestError(f"snapshot has no parsed revisions: {snapshot_id}")

    documents: dict[str, dict[str, Any]] = {}
    source_documents: dict[str, dict[str, Any]] = {}
    revisions: dict[str, dict[str, Any]] = {}
    provisions: dict[str, dict[str, Any]] = {}
    passages: dict[str, dict[str, Any]] = {}
    organizations: dict[str, dict[str, Any]] = {}
    fields: dict[str, dict[str, Any]] = {}
    regions: dict[str, dict[str, Any]] = {}
    unresolved: dict[str, dict[str, Any]] = {}
    edges: dict[str, list[dict[str, Any]]] = {name: [] for name in EDGE_NAMES}

    for revision_id in sorted(revision_ids):
        parsed_rev = store.get_parsed_revision(revision_id)
        if parsed_rev is None:
            raise ReleaseManifestError(f"missing persisted revision: {revision_id}")
        legal_revision_id = str(
            parsed_rev.get("legal_revision_id") or revision_id
        )
        legal_rev = store.get_legal_revision(legal_revision_id)
        if legal_rev is None:
            raise ReleaseManifestError(f"missing persisted revision: {revision_id}")
        document_id = parsed_rev.get("document_id") or legal_rev.get("document_id")
        if not document_id:
            raise ReleaseManifestError(f"revision lacks document_id: {revision_id}")
        document = store.get_document(str(document_id))
        if document is None:
            raise ReleaseManifestError(f"missing document for revision: {revision_id}")
        active_parsed = store.get_active_parsed_revision(legal_revision_id)
        current_parsed_id = (
            str(active_parsed["revision_id"])
            if active_parsed is not None
            else str(document.get("current_revision_id") or "")
        )

        fields_json = str(legal_rev.get("fields_json") or "[]")
        organs_json = str(legal_rev.get("organs_json") or "[]")
        regions_json = str(legal_rev.get("regions_json") or "[]")
        revision_fields = _parse_json_list(fields_json, field_name="fields_json")
        revision_organs = _parse_json_list(organs_json, field_name="organs_json")
        revision_regions = _parse_json_list(regions_json, field_name="regions_json")

        revision_row = {
            "revision_id": revision_id,
            "document_id": document_id,
            "source": parsed_rev["source"],
            "source_id": parsed_rev["source_id"],
            "legal_content_hash": parsed_rev["legal_content_hash"],
            "parsed_hash": parsed_rev["parsed_hash"],
            "parser_version": parsed_rev["parser_version"],
            "document_number": legal_rev.get("document_number"),
            "title": legal_rev.get("title") or "",
            "issue_date": legal_rev.get("issue_date"),
            "effect_date": legal_rev.get("effect_date"),
            "expire_date": legal_rev.get("expire_date"),
            "doc_group": legal_rev.get("doc_group"),
            "doc_type": legal_rev.get("doc_type"),
            "effect_status": legal_rev.get("effect_status"),
            "fields_json": fields_json,
            "organs_json": organs_json,
            "regions_json": regions_json,
            "jurisdiction": legal_rev.get("jurisdiction"),
            "level": legal_rev.get("level"),
            "object_path": legal_rev["object_path"],
            "parsed_object_path": parsed_rev["object_path"],
            "legal_revision_id": legal_revision_id,
            "is_current": current_parsed_id == revision_id,
        }
        revisions[revision_id] = revision_row
        _edge(
            edges,
            "snapshot_revision",
            {"snapshot_id": snapshot_id, "revision_id": revision_id},
        )
        _edge(
            edges,
            "document_revision",
            {"document_id": document_id, "revision_id": revision_id},
        )

        documents[str(document_id)] = {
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
            "current_revision_id": current_parsed_id,
            "missing_fields_json": document.get("missing_fields_json") or "[]",
            "updated_at": document.get("updated_at"),
        }

        document_fields = store.get_document_fields(str(document_id))
        document_organs = store.get_document_organs(str(document_id))
        document_regions = store.get_document_regions(str(document_id))
        for field_name in document_fields:
            field_key = _normal_key(field_name)
            fields.setdefault(field_key, {"field_key": field_key, "name": field_name})
            _edge(
                edges,
                "document_field",
                {"document_id": document_id, "field_key": field_key},
            )
        for organ_name in document_organs:
            organ_key = _normal_key(organ_name)
            organizations.setdefault(organ_key, {"organ_key": organ_key, "name": organ_name})
            _edge(
                edges,
                "document_organization",
                {"document_id": document_id, "organ_key": organ_key},
            )
        region_rows_by_code: dict[str, list[dict[str, Any]]] = {}
        for region in document_regions:
            code = str(region["region_code"])
            valid_from = str(region.get("valid_from") or "")
            region_key = f"{document_id}:{code}:{valid_from}"
            region_row = {
                "region_key": region_key,
                "document_id": document_id,
                "region_code": code,
                "valid_from": valid_from,
                "valid_to": region.get("valid_to"),
            }
            regions.setdefault(region_key, region_row)
            region_rows_by_code.setdefault(code, []).append(region_row)
            _edge(
                edges,
                "document_region",
                {"document_id": document_id, "region_key": region_key},
            )

        revision_source_key = f"{parsed_rev['source']}:{parsed_rev['source_id']}"
        source_rows = store.list_source_documents(str(document_id))
        found_revision_source = False
        for source_row in source_rows:
            source_key = f"{source_row['source']}:{source_row['source_id']}"
            source_documents.setdefault(
                source_key,
                {
                    "source_key": source_key,
                    "source": source_row["source"],
                    "source_id": source_row["source_id"],
                },
            )
            _edge(
                edges,
                "source_document_map",
                {
                    "source_key": source_key,
                    "document_id": document_id,
                    "match_basis": source_row.get("match_basis") or "recorded",
                    "confidence": float(source_row.get("confidence") or 1.0),
                },
            )
            if source_key == revision_source_key:
                found_revision_source = True
        if not found_revision_source:
            source_documents.setdefault(
                revision_source_key,
                {
                    "source_key": revision_source_key,
                    "source": parsed_rev["source"],
                    "source_id": parsed_rev["source_id"],
                },
            )
            _edge(
                edges,
                "source_document_map",
                {
                    "source_key": revision_source_key,
                    "document_id": document_id,
                    "match_basis": "revision_source",
                    "confidence": 1.0,
                },
            )
        _edge(
            edges,
            "source_document_revision",
            {"source_key": revision_source_key, "revision_id": revision_id},
        )

        for organ_name in revision_organs:
            organ_key = _normal_key(organ_name)
            organizations.setdefault(organ_key, {"organ_key": organ_key, "name": organ_name})
            _edge(
                edges,
                "revision_organization",
                {"revision_id": revision_id, "organ_key": organ_key},
            )
        for field_name in revision_fields:
            field_key = _normal_key(field_name)
            fields.setdefault(field_key, {"field_key": field_key, "name": field_name})
            _edge(
                edges,
                "revision_field",
                {"revision_id": revision_id, "field_key": field_key},
            )
        revision_date = legal_rev.get("effect_date") or legal_rev.get("issue_date") or ""
        for region_code in revision_regions:
            candidates = region_rows_by_code.get(region_code) or []
            if candidates:
                chosen = next(
                    (row for row in candidates if row["valid_from"] == revision_date),
                    sorted(candidates, key=lambda row: row["valid_from"])[0],
                )
            else:
                region_key = f"{document_id}:{region_code}:"
                chosen = {
                    "region_key": region_key,
                    "document_id": document_id,
                    "region_code": region_code,
                    "valid_from": "",
                    "valid_to": None,
                }
                regions.setdefault(region_key, chosen)
            _edge(
                edges,
                "revision_region",
                {"revision_id": revision_id, "region_key": chosen["region_key"]},
            )

        spans = store.list_spans(revision_id)
        span_ids = {str(span["span_id"]) for span in spans}
        for span in spans:
            span_id = str(span["span_id"])
            provision_row = {
                "provision_id": span_id,
                "revision_id": revision_id,
                "document_id": document_id,
                "source": span["source"],
                "source_id": span["source_id"],
                "section_id": span["section_id"],
                "kind": span["kind"],
                "label": span.get("label"),
                "structural_path": span["structural_path"],
                "occurrence": int(span.get("occurrence") or 1),
                "start_offset": int(span["start_offset"]),
                "end_offset": int(span["end_offset"]),
                "text": span["text"],
                "parent_span_id": span.get("parent_span_id"),
                "heading": span.get("heading"),
                "table_title": span.get("table_title"),
                "table_units_json": span.get("table_units_json") or "[]",
                "amendment_target": span.get("amendment_target"),
                "review_required": bool(span.get("review_required")),
                "review_reason": span.get("review_reason"),
            }
            passage_row = {
                "passage_id": span_id,
                "span_id": span_id,
                "revision_id": revision_id,
                "document_id": document_id,
                "source": span["source"],
                "source_id": span["source_id"],
                "text": span["text"],
                "heading": span.get("heading"),
                "structural_path": span["structural_path"],
                "kind": span["kind"],
                "label": span.get("label"),
                "section_id": span["section_id"],
                "start_offset": int(span["start_offset"]),
                "end_offset": int(span["end_offset"]),
                "table_title": span.get("table_title"),
                "table_units_json": span.get("table_units_json") or "[]",
                "review_required": bool(span.get("review_required")),
                "legal_content_hash": parsed_rev["legal_content_hash"],
                "parsed_hash": parsed_rev["parsed_hash"],
                "searchable": True,
            }
            provisions[span_id] = provision_row
            passages[span_id] = passage_row
            _edge(
                edges,
                "revision_provision",
                {"revision_id": revision_id, "provision_id": span_id},
            )
            _edge(
                edges,
                "provision_passage",
                {"provision_id": span_id, "passage_id": span_id},
            )
            parent_span_id = span.get("parent_span_id")
            if parent_span_id:
                if str(parent_span_id) in span_ids:
                    _edge(
                        edges,
                        "provision_parent",
                        {
                            "parent_provision_id": str(parent_span_id),
                            "child_provision_id": span_id,
                            "revision_id": revision_id,
                        },
                    )
                else:
                    reference_id = "unres_" + _sha256_bytes(
                        f"{revision_id}|{span_id}|provision|{parent_span_id}|missing_parent_provision".encode(
                            "utf-8"
                        )
                    )[:24]
                    unresolved[reference_id] = {
                        "reference_key": reference_id,
                        "reference_id": reference_id,
                        "source_revision_id": revision_id,
                        "source_span_id": span_id,
                        "target_kind": "provision",
                        "target_id": str(parent_span_id),
                        "reason": "missing_parent_provision",
                        "evidence_text": str(span["text"])[:500],
                        "status": "unresolved",
                    }

    ordered_revisions = [revisions[key] for key in sorted(revisions)]
    vector_index: dict[str, Any] | None = None
    chunk_rows: list[dict[str, Any]] = []
    if profile == "hybrid":
        vector_index, chunks = snapshot_hybrid_manifest_data(store, snapshot_id)
        for chunk in sorted(
            chunks,
            key=lambda item: (
                str(item["revision_id"]),
                str(item["passage_id"]),
                int(item["chunk_index"]),
                str(item["chunk_id"]),
            ),
        ):
            passage_id = str(chunk["passage_id"])
            revision_id = str(chunk["revision_id"])
            if passage_id not in passages:
                raise ReleaseManifestError(
                    f"vector chunk references unknown passage: {passage_id}"
                )
            if str(passages[passage_id]["revision_id"]) != revision_id:
                raise ReleaseManifestError(
                    f"vector chunk revision mismatch for passage: {passage_id}"
                )
            row = {
                "chunk_id": str(chunk["chunk_id"]),
                "passage_id": passage_id,
                "revision_id": revision_id,
                "document_id": chunk.get("document_id"),
                "chunk_index": int(chunk["chunk_index"]),
                "structural_path": str(chunk["structural_path"]),
                "start_offset": int(chunk["start_offset"]),
                "end_offset": int(chunk["end_offset"]),
                "text": str(chunk["text"]),
                "vector_key": str(chunk["vector_key"]),
                "model_version": str(chunk["model_version"]),
                "preprocessing": str(chunk["preprocessing"]),
                "dimensions": int(chunk["dimensions"]),
                "chunking_version": str(chunk["chunking_version"]),
                "embedding": [float(value) for value in chunk["vector"]],
            }
            chunk_rows.append(row)
            _edge(
                edges,
                "passage_chunk",
                {
                    "passage_id": passage_id,
                    "chunk_id": row["chunk_id"],
                    "revision_id": revision_id,
                },
            )
    graph = {
        "documents": [documents[key] for key in sorted(documents)],
        "source_documents": [source_documents[key] for key in sorted(source_documents)],
        "revisions": ordered_revisions,
        "provisions": [
            provisions[key]
            for key in sorted(
                provisions,
                key=lambda item: (
                    provisions[item]["revision_id"],
                    provisions[item]["start_offset"],
                    item,
                ),
            )
        ],
        "passages": [
            passages[key]
            for key in sorted(
                passages,
                key=lambda item: (
                    passages[item]["revision_id"],
                    passages[item]["start_offset"],
                    item,
                ),
            )
        ],
        "organizations": [organizations[key] for key in sorted(organizations)],
        "fields": [fields[key] for key in sorted(fields)],
        "regions": [regions[key] for key in sorted(regions)],
        "edges": _finalize_edges(edges),
        "unresolved_references": [unresolved[key] for key in sorted(unresolved)],
    }
    if profile == "hybrid":
        graph["passage_chunks"] = chunk_rows
    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "snapshot_id": snapshot_id,
        "created_at": snapshot.get("created_at"),
        "profile": profile,
        "coverage_path": snapshot.get("coverage_path"),
        "revisions": ordered_revisions,
        "graph": graph,
        "expected_counts": _expected_counts(graph),
    }
    if vector_index is not None:
        manifest["vector_index"] = vector_index
    return manifest


def verify_manifest(store: NationalStore, manifest: Mapping[str, Any]) -> None:
    snapshot_id = str(manifest.get("snapshot_id") or "")
    snapshot = store.get_snapshot(snapshot_id)
    if snapshot is None:
        raise ReleaseManifestError(f"manifest snapshot missing from catalog: {snapshot_id}")
    snapshot_revision_ids = set(store.list_snapshot_revisions(snapshot_id))
    manifest_revision_ids = {str(row["revision_id"]) for row in manifest.get("revisions", [])}
    if snapshot_revision_ids != manifest_revision_ids:
        raise ReleaseManifestError("manifest revision list does not match snapshot revisions")
    graph = manifest.get("graph")
    if not isinstance(graph, Mapping):
        raise ReleaseManifestError("manifest missing graph section")
    provisions_by_revision: dict[str, set[str]] = {}
    passages_by_revision: dict[str, set[str]] = {}
    for row in graph.get("provisions", []):
        provisions_by_revision.setdefault(str(row["revision_id"]), set()).add(
            str(row["provision_id"])
        )
    for row in graph.get("passages", []):
        passages_by_revision.setdefault(str(row["revision_id"]), set()).add(
            str(row["passage_id"])
        )
    for revision_row in manifest.get("revisions", []):
        revision_id = str(revision_row["revision_id"])
        parsed_rev = store.get_parsed_revision(revision_id)
        if parsed_rev is None:
            raise ReleaseManifestError(f"manifest revision missing from catalog: {revision_id}")
        legal_revision_id = str(
            parsed_rev.get("legal_revision_id") or revision_id
        )
        legal_rev = store.get_legal_revision(legal_revision_id)
        if legal_rev is None:
            raise ReleaseManifestError(f"manifest revision missing from catalog: {revision_id}")
        legal_path = store.data_dir / str(legal_rev["object_path"])
        parsed_path = store.data_dir / str(parsed_rev["object_path"])
        try:
            legal_hash = _sha256_file(legal_path)
            parsed_hash = _sha256_file(parsed_path)
        except OSError as exc:
            raise ReleaseManifestError(f"manifest object missing for {revision_id}") from exc
        if legal_hash != legal_rev["legal_content_hash"] or legal_hash != revision_row.get(
            "legal_content_hash"
        ):
            raise ReleaseManifestError(f"legal object hash mismatch for {revision_id}")
        if parsed_hash != parsed_rev["parsed_hash"] or parsed_hash != revision_row.get(
            "parsed_hash"
        ):
            raise ReleaseManifestError(f"parsed object hash mismatch for {revision_id}")
        spans = store.list_spans(revision_id)
        span_ids = {str(span["span_id"]) for span in spans}
        if provisions_by_revision.get(revision_id, set()) != span_ids:
            raise ReleaseManifestError(f"manifest provisions do not match catalog spans: {revision_id}")
        if passages_by_revision.get(revision_id, set()) != span_ids:
            raise ReleaseManifestError(f"manifest passages do not match catalog spans: {revision_id}")
    profile = str(manifest.get("profile") or "fulltext")
    chunks = graph.get("passage_chunks")
    if profile == "hybrid":
        vector_index = manifest.get("vector_index")
        if not isinstance(vector_index, Mapping):
            raise ReleaseManifestError("hybrid manifest missing vector_index metadata")
        dimensions = int(vector_index.get("dimensions") or 0)
        if dimensions < 1:
            raise ReleaseManifestError("hybrid manifest has invalid vector dimensions")
        if not isinstance(chunks, list) or not chunks:
            raise ReleaseManifestError("hybrid manifest missing passage chunks")
        seen_chunks: set[str] = set()
        for chunk in chunks:
            chunk_id = str(chunk.get("chunk_id") or "")
            passage_id = str(chunk.get("passage_id") or "")
            revision_id = str(chunk.get("revision_id") or "")
            if not chunk_id or chunk_id in seen_chunks:
                raise ReleaseManifestError("hybrid manifest has missing or duplicate chunk_id")
            seen_chunks.add(chunk_id)
            if passage_id not in passages_by_revision.get(revision_id, set()):
                raise ReleaseManifestError(
                    f"hybrid manifest chunk does not map to a passage: {chunk_id}"
                )
            embedding = chunk.get("embedding")
            if not isinstance(embedding, list) or len(embedding) != dimensions:
                raise ReleaseManifestError(
                    f"hybrid manifest chunk has invalid embedding: {chunk_id}"
                )
    elif chunks:
        raise ReleaseManifestError("fulltext manifest must not contain passage chunks")
    expected = _expected_counts(graph)
    if expected != manifest.get("expected_counts"):
        raise ReleaseManifestError("manifest expected counts do not match manifest rows")


def _atomic_write(path: Path, data: bytes) -> None:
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


def _write_immutable(path: Path, data: bytes) -> None:
    if path.exists():
        if path.read_bytes() != data:
            raise ReleaseManifestError(f"immutable release file differs: {path}")
        return
    _atomic_write(path, data)


def write_manifest(store: NationalStore, manifest: Mapping[str, Any]) -> ManifestArtifact:
    snapshot_id = str(manifest["snapshot_id"])
    manifest_bytes = _canonical_json_bytes(manifest)
    manifest_hash = _sha256_bytes(manifest_bytes)
    release_dir = store.releases_dir / snapshot_id
    manifest_path = release_dir / "manifest.json"
    sha_path = release_dir / "manifest.sha256"
    _write_immutable(manifest_path, manifest_bytes)
    _write_immutable(sha_path, (manifest_hash + "\n").encode("utf-8"))
    return ManifestArtifact(
        snapshot_id=snapshot_id,
        manifest_hash=manifest_hash,
        path=manifest_path,
        payload=manifest,
    )


def load_manifest(store: NationalStore, snapshot_id: str) -> ManifestArtifact:
    release_dir = store.releases_dir / snapshot_id
    manifest_path = release_dir / "manifest.json"
    sha_path = release_dir / "manifest.sha256"
    try:
        manifest_bytes = manifest_path.read_bytes()
        recorded_hash = sha_path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise ReleaseManifestError(f"manifest files missing for {snapshot_id}") from exc
    actual_hash = _sha256_bytes(manifest_bytes)
    if actual_hash != recorded_hash:
        raise ReleaseManifestError(f"manifest hash mismatch for {snapshot_id}")
    try:
        payload = json.loads(manifest_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ReleaseManifestError(f"manifest JSON invalid for {snapshot_id}") from exc
    if not isinstance(payload, dict):
        raise ReleaseManifestError("manifest payload must be an object")
    return ManifestArtifact(
        snapshot_id=snapshot_id,
        manifest_hash=actual_hash,
        path=manifest_path,
        payload=payload,
    )


def publish(
    snapshot_id: str,
    *,
    store: NationalStore | None = None,
    driver: Any = None,
    store_id: str | None = None,
    profile: str = "fulltext",
    interrupt_after: str | None = None,
    now: datetime | None = None,
) -> ImportReport:
    store = store or NationalStore()
    snapshot = store.get_snapshot(snapshot_id)
    if snapshot is None:
        raise ReleaseManifestError(f"unknown snapshot: {snapshot_id}")
    owned_driver = False
    if driver is None:
        config = load_national_config()
        if store_id is not None and store_id != config.store_id:
            raise GraphConfigError("store_id does not match NATIONAL_STORE_ID")
        effective_store_id = config.store_id
        driver = config.create_driver()
        owned_driver = True
    else:
        effective_store_id = str(store_id or os.environ.get("NATIONAL_STORE_ID", "")).strip()
        if not effective_store_id:
            raise GraphConfigError("store_id is required when driver is supplied")
    try:
        publisher = GraphPublisher(driver, effective_store_id)
        publisher.verify_store_identity()
        manifest = build_manifest(store, snapshot_id, profile=profile)
        verify_manifest(store, manifest)
        artifact = write_manifest(store, manifest)
        relative_manifest = str(artifact.path.relative_to(store.data_dir))
        store.update_snapshot_status(
            snapshot_id,
            "publishing",
            manifest_path=relative_manifest,
            coverage_path=snapshot.get("coverage_path"),
            now=now,
        )
        report = publisher.publish_manifest(
            manifest,
            artifact.manifest_hash,
            profile=profile,
            interrupt_after=interrupt_after,
            now=now,
        )
        store.update_snapshot_status(
            snapshot_id,
            "ready",
            manifest_path=relative_manifest,
            coverage_path=snapshot.get("coverage_path"),
            now=now,
        )
        return dataclasses.replace(report, manifest_path=str(artifact.path))
    finally:
        if owned_driver:
            driver.close()


def create_backup(
    store: NationalStore,
    backup_dir: str | Path,
    *,
    now: datetime | None = None,
) -> BackupReport:
    target = Path(backup_dir).expanduser().resolve()
    if target == store.data_dir:
        raise BackupIntegrityError("backup directory must differ from live data directory")
    if target.exists():
        if not target.is_dir() or any(target.iterdir()):
            raise BackupIntegrityError("backup target must be absent or empty")
    target.mkdir(parents=True, exist_ok=True)
    source_connection = sqlite3.connect(str(store.catalog_path))
    destination_connection = sqlite3.connect(str(target / "catalog.sqlite3"))
    try:
        source_connection.backup(destination_connection)
    finally:
        destination_connection.close()
        source_connection.close()
    for dirname in ("objects", "releases", "runs"):
        source_dir = store.data_dir / dirname
        if source_dir.exists():
            shutil.copytree(source_dir, target / dirname)
    files: dict[str, dict[str, Any]] = {}
    total_bytes = 0
    for path in sorted(target.rglob("*")):
        if not path.is_file() or path.name == "checksums.json":
            continue
        relative = path.relative_to(target).as_posix()
        data = path.read_bytes()
        files[relative] = {"sha256": _sha256_bytes(data), "size": len(data)}
        total_bytes += len(data)
    checksums_payload = {
        "file_count": len(files),
        "total_bytes": total_bytes,
        "files": files,
    }
    checksums_bytes = _canonical_json_bytes(checksums_payload)
    _atomic_write(target / "checksums.json", checksums_bytes)
    return BackupReport(
        path=str(target),
        file_count=len(files),
        total_bytes=total_bytes,
        checksums_hash=_sha256_bytes(checksums_bytes),
    )


def _load_checksums(backup_dir: Path) -> tuple[dict[str, Any], bytes]:
    checksums_path = backup_dir / "checksums.json"
    try:
        checksums_bytes = checksums_path.read_bytes()
    except OSError as exc:
        raise BackupIntegrityError(f"backup checksums missing: {checksums_path}") from exc
    try:
        payload = json.loads(checksums_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BackupIntegrityError("backup checksums file is invalid JSON") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("files"), dict):
        raise BackupIntegrityError("backup checksums file is missing files map")
    return payload, checksums_bytes


def verify_backup(backup_dir: str | Path) -> dict[str, Any]:
    base = Path(backup_dir).expanduser().resolve()
    payload, checksums_bytes = _load_checksums(base)
    files = payload["files"]
    total_bytes = 0
    for relative, meta in files.items():
        relative_path = Path(str(relative))
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise BackupIntegrityError(f"unsafe backup path: {relative}")
        full_path = base / relative_path
        if not full_path.is_file():
            raise BackupIntegrityError(f"backup file missing: {relative}")
        data = full_path.read_bytes()
        expected_sha = str((meta or {}).get("sha256") or "")
        expected_size = int((meta or {}).get("size", -1))
        if len(data) != expected_size or _sha256_bytes(data) != expected_sha:
            raise BackupIntegrityError(f"backup file hash mismatch: {relative}")
        total_bytes += len(data)
    if int(payload.get("file_count", -1)) != len(files):
        raise BackupIntegrityError("backup file count mismatch")
    if int(payload.get("total_bytes", -1)) != total_bytes:
        raise BackupIntegrityError("backup total byte count mismatch")
    return {
        "file_count": len(files),
        "total_bytes": total_bytes,
        "checksums_hash": _sha256_bytes(checksums_bytes),
    }


def restore_backup(backup_dir: str | Path, target_dir: str | Path) -> NationalStore:
    source = Path(backup_dir).expanduser().resolve()
    target = Path(target_dir).expanduser().resolve()
    verify_backup(source)
    if target == source:
        raise BackupIntegrityError("restore target must differ from backup source")
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise BackupIntegrityError("restore target must be absent or empty")
    target.mkdir(parents=True, exist_ok=True)
    payload, _ = _load_checksums(source)
    files = payload["files"]
    for relative, meta in files.items():
        relative_path = Path(str(relative))
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise BackupIntegrityError(f"unsafe backup path: {relative}")
        source_file = source / relative_path
        target_file = target / relative_path
        target_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_file, target_file)
        data = target_file.read_bytes()
        if len(data) != int(meta["size"]) or _sha256_bytes(data) != meta["sha256"]:
            raise BackupIntegrityError(f"restored file hash mismatch: {relative}")
    return NationalStore(target)
