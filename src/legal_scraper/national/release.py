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

MANIFEST_VERSION = 2
EDGE_NAMES = (
    "snapshot_revision",
    "snapshot_document",
    "snapshot_document_revision",
    "snapshot_document_document",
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
METADATA_EDGE_NAMES = (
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
        "snapshot_document": ("snapshot_id", "snapshot_document_key"),
        "snapshot_document_revision": ("snapshot_document_key", "revision_id"),
        "snapshot_document_document": ("snapshot_document_key", "document_id"),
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
    revision_organ_keys = {
        edge["organ_key"] for edge in edges.get("revision_organization", [])
    }
    revision_field_keys = {
        edge["field_key"] for edge in edges.get("revision_field", [])
    }
    revision_region_keys = {
        edge["region_key"] for edge in edges.get("revision_region", [])
    }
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
        "relationships": {
            name: len(edges[name])
            for name in EDGE_NAMES
            if name in edges or "snapshot_documents" in graph
        },
    }
    if "snapshot_documents" in graph:
        counts["snapshot_documents"] = len(graph["snapshot_documents"])
    if "passage_chunks" in graph:
        counts["passage_chunks"] = len(graph["passage_chunks"])
    return counts


def _load_frozen_snapshot_metadata(
    store: NationalStore,
    snapshot_id: str,
) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    snapshot = store.get_snapshot(snapshot_id)
    if snapshot is None:
        raise ReleaseManifestError(f"unknown snapshot: {snapshot_id}")
    revision_ids = set(store.list_snapshot_revisions(snapshot_id))
    rows = store.list_snapshot_revision_metadata(snapshot_id)
    if not rows:
        raise ReleaseManifestError(
            f"snapshot frozen metadata is missing: {snapshot_id}; run migrate-snapshots"
        )
    by_revision: dict[str, dict[str, Any]] = {}
    for row in rows:
        revision_id = str(row.get("revision_id") or "")
        if revision_id in by_revision:
            raise ReleaseManifestError(
                f"duplicate frozen metadata row for revision: {revision_id}"
            )
        metadata = row.get("metadata")
        if not isinstance(metadata, Mapping):
            raise ReleaseManifestError(
                f"invalid frozen metadata shape for revision: {revision_id}"
            )
        computed = _sha256_bytes(_canonical_json_bytes(metadata))
        if computed != str(row.get("metadata_hash") or ""):
            raise ReleaseManifestError(
                f"frozen metadata hash mismatch for revision: {revision_id}"
            )
        by_revision[revision_id] = row
    if set(by_revision) != revision_ids:
        raise ReleaseManifestError(
            "snapshot frozen metadata does not match snapshot revisions"
        )
    snapshot_hash = _sha256_bytes(
        _canonical_json_bytes(
            [
                {
                    "revision_id": revision_id,
                    "metadata_hash": str(by_revision[revision_id]["metadata_hash"]),
                }
                for revision_id in sorted(by_revision)
            ]
        )
    )
    if str(snapshot.get("metadata_hash") or "") != snapshot_hash:
        raise ReleaseManifestError(
            f"snapshot metadata hash mismatch for snapshot: {snapshot_id}"
        )
    return (
        snapshot,
        [by_revision[revision_id] for revision_id in sorted(by_revision)],
        snapshot_hash,
    )


def _metadata_graph_from_rows(
    snapshot_id: str,
    metadata_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    documents: dict[str, dict[str, Any]] = {}
    source_documents: dict[str, dict[str, Any]] = {}
    revisions: dict[str, dict[str, Any]] = {}
    organizations: dict[str, dict[str, Any]] = {}
    fields: dict[str, dict[str, Any]] = {}
    regions: dict[str, dict[str, Any]] = {}
    snapshot_documents: list[dict[str, Any]] = []
    edges: dict[str, list[dict[str, Any]]] = {name: [] for name in EDGE_NAMES}

    for row in sorted(metadata_rows, key=lambda item: str(item["revision_id"])):
        revision_id = str(row["revision_id"])
        metadata = row["metadata"]
        document = metadata.get("document") or {}
        revision = metadata.get("revision") or {}
        collections = metadata.get("collections") or {}
        document_id = str(metadata.get("document_id") or document.get("document_id") or "")
        if not document_id:
            raise ReleaseManifestError(
                f"frozen metadata lacks document_id: {revision_id}"
            )
        document_row = {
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
            "current_revision_id": document.get("current_revision_id"),
            "missing_fields_json": document.get("missing_fields_json") or "[]",
        }
        previous_document = documents.get(document_id)
        if previous_document is not None and _canonical_json_bytes(
            previous_document
        ) != _canonical_json_bytes(document_row):
            raise ReleaseManifestError(
                f"conflicting frozen document metadata for {document_id}"
            )
        documents[document_id] = document_row

        revision_fields = [
            str(item) for item in (revision.get("fields") or [])
        ]
        revision_organs = [
            str(item) for item in (revision.get("organs") or [])
        ]
        revision_regions = [
            str(item) for item in (revision.get("regions") or [])
        ]
        source = str(metadata.get("source") or revision.get("source") or "")
        source_id = str(metadata.get("source_id") or revision.get("source_id") or "")
        revision_row = {
            "revision_id": revision_id,
            "document_id": document_id,
            "source": source,
            "source_id": source_id,
            "legal_content_hash": revision.get("legal_content_hash"),
            "parsed_hash": revision.get("parsed_hash"),
            "parser_version": revision.get("parser_version"),
            "document_number": revision.get("document_number"),
            "title": revision.get("title") or "",
            "issue_date": revision.get("issue_date"),
            "effect_date": revision.get("effect_date"),
            "expire_date": revision.get("expire_date"),
            "doc_group": revision.get("doc_group"),
            "doc_type": revision.get("doc_type"),
            "effect_status": revision.get("effect_status"),
            "fields_json": json.dumps(revision_fields, ensure_ascii=False),
            "organs_json": json.dumps(revision_organs, ensure_ascii=False),
            "regions_json": json.dumps(revision_regions, ensure_ascii=False),
            "jurisdiction": revision.get("jurisdiction"),
            "level": revision.get("level"),
            "object_path": revision.get("object_path"),
            "parsed_object_path": revision.get("parsed_object_path"),
            "legal_revision_id": revision.get("legal_revision_id")
            or metadata.get("legal_revision_id"),
            "is_current": bool(revision.get("is_current")),
            "metadata_hash": str(row["metadata_hash"]),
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

        document_fields = [str(item) for item in (collections.get("fields") or [])]
        document_organs = [str(item) for item in (collections.get("organs") or [])]
        document_regions = list(collections.get("regions") or [])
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
            organizations.setdefault(
                organ_key,
                {"organ_key": organ_key, "name": organ_name},
            )
            _edge(
                edges,
                "document_organization",
                {"document_id": document_id, "organ_key": organ_key},
            )
        region_rows_by_code: dict[str, list[dict[str, Any]]] = {}
        for region in document_regions:
            code = str(region.get("region_code") or "")
            if not code:
                continue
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

        source_mappings = [dict(item) for item in (metadata.get("source_mappings") or [])]
        if not any(
            str(item.get("source") or "") == source
            and str(item.get("source_id") or "") == source_id
            for item in source_mappings
        ):
            source_mappings.append(
                {
                    "source": source,
                    "source_id": source_id,
                    "match_basis": "revision_source",
                    "confidence": 1.0,
                    "link_status": "linked",
                }
            )
        source_mappings.sort(
            key=lambda item: (
                str(item.get("source") or ""),
                str(item.get("source_id") or ""),
            )
        )
        for mapping in source_mappings:
            mapping_source = str(mapping.get("source") or "")
            mapping_source_id = str(mapping.get("source_id") or "")
            source_key = f"{mapping_source}:{mapping_source_id}"
            source_documents.setdefault(
                source_key,
                {
                    "source_key": source_key,
                    "source": mapping_source,
                    "source_id": mapping_source_id,
                },
            )
            _edge(
                edges,
                "source_document_map",
                {
                    "source_key": source_key,
                    "document_id": document_id,
                    "match_basis": mapping.get("match_basis") or "recorded",
                    "confidence": float(mapping.get("confidence") or 1.0),
                    "link_status": mapping.get("link_status") or "linked",
                },
            )
        _edge(
            edges,
            "source_document_revision",
            {
                "source_key": f"{source}:{source_id}",
                "revision_id": revision_id,
            },
        )

        for organ_name in revision_organs:
            organ_key = _normal_key(organ_name)
            organizations.setdefault(
                organ_key,
                {"organ_key": organ_key, "name": organ_name},
            )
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
        revision_date = (
            revision.get("effect_date") or revision.get("issue_date") or ""
        )
        for region_code in revision_regions:
            candidates = region_rows_by_code.get(region_code) or []
            if candidates:
                chosen = next(
                    (item for item in candidates if item["valid_from"] == revision_date),
                    sorted(candidates, key=lambda item: item["valid_from"])[0],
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

        selected = metadata.get("selected_revision") or {}
        provenance = metadata.get("provenance") or {}
        title = revision_row["title"] or document_row["title"]
        number = revision_row["document_number"] or document_row["canonical_number"]
        display_label = title or number or source_id
        confidence_values = [
            float(item.get("confidence") or 1.0) for item in source_mappings
        ] or [1.0]
        snapshot_document_key = f"{snapshot_id}:{revision_id}"
        snapshot_documents.append(
            {
                "snapshot_document_key": snapshot_document_key,
                "snapshot_id": snapshot_id,
                "revision_id": revision_id,
                "document_id": document_id,
                "source": source,
                "source_id": source_id,
                "canonical_number": document_row["canonical_number"] or number,
                "normalized_number": document_row["normalized_number"],
                "document_number": revision_row["document_number"],
                "title": title,
                "display_label": display_label,
                "issue_date": document_row["issue_date"]
                or revision_row["issue_date"],
                "effect_date": document_row["effect_date"]
                or revision_row["effect_date"],
                "expire_date": document_row["expire_date"]
                or revision_row["expire_date"],
                "doc_group": revision_row["doc_group"] or document_row["doc_group"],
                "doc_type": revision_row["doc_type"] or document_row["doc_type"],
                "effect_status": revision_row["effect_status"]
                or document_row["effect_status"],
                "jurisdiction": revision_row["jurisdiction"]
                or document_row["jurisdiction"],
                "level": revision_row["level"] or document_row["level"],
                "organs_json": revision_row["organs_json"],
                "fields_json": revision_row["fields_json"],
                "regions_json": revision_row["regions_json"],
                "metadata_hash": str(row["metadata_hash"]),
                "legal_content_hash": revision_row["legal_content_hash"],
                "parsed_hash": revision_row["parsed_hash"],
                "parser_version": revision_row["parser_version"],
                "response_hash": provenance.get("response_hash")
                or revision.get("response_hash"),
                "legal_object_path": revision_row["object_path"],
                "parsed_object_path": revision_row["parsed_object_path"],
                "legal_revision_id": revision_row["legal_revision_id"],
                "document_current_revision_id": selected.get(
                    "document_current_revision_id"
                )
                or document_row["current_revision_id"],
                "active_parsed_revision_id": selected.get(
                    "active_parsed_revision_id"
                )
                or document_row["current_revision_id"],
                "selected_revision_id": selected.get("revision_id") or revision_id,
                "is_current": revision_row["is_current"],
                "source_confidence": max(confidence_values),
            }
        )
        _edge(
            edges,
            "snapshot_document",
            {
                "snapshot_id": snapshot_id,
                "snapshot_document_key": snapshot_document_key,
            },
        )
        _edge(
            edges,
            "snapshot_document_revision",
            {
                "snapshot_document_key": snapshot_document_key,
                "revision_id": revision_id,
                "document_id": document_id,
            },
        )
        _edge(
            edges,
            "snapshot_document_document",
            {
                "snapshot_document_key": snapshot_document_key,
                "document_id": document_id,
            },
        )

    return {
        "documents": [documents[key] for key in sorted(documents)],
        "source_documents": [source_documents[key] for key in sorted(source_documents)],
        "revisions": [revisions[key] for key in sorted(revisions)],
        "organizations": [organizations[key] for key in sorted(organizations)],
        "fields": [fields[key] for key in sorted(fields)],
        "regions": [regions[key] for key in sorted(regions)],
        "snapshot_documents": sorted(
            snapshot_documents,
            key=lambda item: str(item["snapshot_document_key"]),
        ),
        "edges": _finalize_edges(edges),
    }


def build_manifest(
    store: NationalStore,
    snapshot_id: str,
    *,
    profile: str = "fulltext",
) -> dict[str, Any]:
    if profile not in ALLOWED_PROFILES:
        raise ValueError(f"unsupported national publish profile: {profile}")
    snapshot, metadata_rows, metadata_hash = _load_frozen_snapshot_metadata(
        store,
        snapshot_id,
    )
    metadata_graph = _metadata_graph_from_rows(snapshot_id, metadata_rows)
    revisions = list(metadata_graph["revisions"])
    provisions: dict[str, dict[str, Any]] = {}
    passages: dict[str, dict[str, Any]] = {}
    unresolved: dict[str, dict[str, Any]] = {}
    edges: dict[str, list[dict[str, Any]]] = {
        name: list(metadata_graph["edges"].get(name, []))
        for name in EDGE_NAMES
    }

    for revision_row in revisions:
        revision_id = str(revision_row["revision_id"])
        parsed_rev = store.get_parsed_revision(revision_id)
        if parsed_rev is None:
            raise ReleaseManifestError(f"missing persisted revision: {revision_id}")
        legal_revision_id = str(
            parsed_rev.get("legal_revision_id") or revision_id
        )
        legal_rev = store.get_legal_revision(legal_revision_id)
        if legal_rev is None:
            raise ReleaseManifestError(f"missing persisted revision: {revision_id}")
        spans = store.list_spans(revision_id)
        span_ids = {str(span["span_id"]) for span in spans}
        for span in spans:
            span_id = str(span["span_id"])
            provision_row = {
                "provision_id": span_id,
                "revision_id": revision_id,
                "document_id": revision_row["document_id"],
                "source": revision_row["source"],
                "source_id": revision_row["source_id"],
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
                "document_id": revision_row["document_id"],
                "source": revision_row["source"],
                "source_id": revision_row["source_id"],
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
                "legal_content_hash": revision_row["legal_content_hash"],
                "parsed_hash": revision_row["parsed_hash"],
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
                "model_name": str(chunk["model_name"]),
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
        "documents": metadata_graph["documents"],
        "source_documents": metadata_graph["source_documents"],
        "snapshot_documents": metadata_graph["snapshot_documents"],
        "revisions": revisions,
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
        "organizations": metadata_graph["organizations"],
        "fields": metadata_graph["fields"],
        "regions": metadata_graph["regions"],
        "edges": _finalize_edges(edges),
        "unresolved_references": [unresolved[key] for key in sorted(unresolved)],
    }
    if profile == "hybrid":
        graph["passage_chunks"] = chunk_rows
    coverage_path = snapshot.get("coverage_path")
    coverage_sha256 = snapshot.get("coverage_sha256")
    if coverage_path and not coverage_sha256:
        raise ReleaseManifestError(
            f"snapshot coverage hash missing for snapshot: {snapshot_id}"
        )
    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "snapshot_id": snapshot_id,
        "created_at": snapshot.get("created_at"),
        "profile": profile,
        "metadata_hash": metadata_hash,
        "coverage_path": coverage_path,
        "coverage_sha256": coverage_sha256,
        "revisions": revisions,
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
    manifest_version = int(manifest.get("manifest_version") or 1)
    if manifest_version not in {1, 2}:
        raise ReleaseManifestError(
            f"unsupported manifest version: {manifest_version}"
        )
    if manifest_version == 2:
        profile_value = str(manifest.get("profile") or "")
        if profile_value not in ALLOWED_PROFILES:
            raise ReleaseManifestError("manifest has an invalid profile")
        _, metadata_rows, metadata_hash = _load_frozen_snapshot_metadata(
            store,
            snapshot_id,
        )
        if str(manifest.get("metadata_hash") or "") != metadata_hash:
            raise ReleaseManifestError(
                "manifest metadata hash does not match frozen snapshot metadata"
            )
        expected_metadata_graph = _metadata_graph_from_rows(
            snapshot_id,
            metadata_rows,
        )
        for key in (
            "documents",
            "source_documents",
            "snapshot_documents",
            "revisions",
            "organizations",
            "fields",
            "regions",
        ):
            if graph.get(key) != expected_metadata_graph.get(key):
                raise ReleaseManifestError(
                    f"manifest graph metadata differs from frozen metadata: {key}"
                )
        manifest_edges = graph.get("edges")
        if not isinstance(manifest_edges, Mapping):
            raise ReleaseManifestError("manifest graph edges are invalid")
        for edge_name in METADATA_EDGE_NAMES:
            if manifest_edges.get(edge_name) != expected_metadata_graph["edges"].get(
                edge_name
            ):
                raise ReleaseManifestError(
                    f"manifest metadata edges differ from frozen metadata: {edge_name}"
                )
        coverage_path = manifest.get("coverage_path")
        coverage_sha256 = manifest.get("coverage_sha256")
        if coverage_path:
            if not coverage_sha256:
                raise ReleaseManifestError(
                    "manifest coverage path lacks a coverage hash"
                )
            coverage_file = Path(str(coverage_path))
            if not coverage_file.is_absolute():
                coverage_file = store.data_dir / coverage_file
            try:
                actual_coverage_hash = _sha256_file(coverage_file)
            except OSError as exc:
                raise ReleaseManifestError(
                    f"manifest coverage file is missing: {coverage_path}"
                ) from exc
            if actual_coverage_hash != str(coverage_sha256):
                raise ReleaseManifestError("manifest coverage hash mismatch")
            if snapshot.get("coverage_sha256") and str(
                snapshot.get("coverage_sha256")
            ) != str(coverage_sha256):
                raise ReleaseManifestError(
                    "manifest coverage hash does not match snapshot coverage"
                )
        elif coverage_sha256:
            raise ReleaseManifestError(
                "manifest coverage hash requires a coverage path"
            )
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


def _manifest_v1_metadata_rows(
    payload: Mapping[str, Any],
) -> list[dict[str, Any]]:
    if int(payload.get("manifest_version") or 1) != 1:
        raise ReleaseManifestError(
            "migrate-snapshots requires a manifest v1 artifact"
        )
    graph = payload.get("graph")
    if not isinstance(graph, Mapping):
        raise ReleaseManifestError("manifest v1 is missing graph data")
    edges = graph.get("edges")
    if not isinstance(edges, Mapping):
        raise ReleaseManifestError("manifest v1 is missing edges")

    def _index_rows(
        rows: Any,
        key_field: str,
        label: str,
    ) -> dict[str, dict[str, Any]]:
        if not isinstance(rows, list):
            raise ReleaseManifestError(f"manifest v1 {label} must be a list")
        indexed: dict[str, dict[str, Any]] = {}
        for row in rows:
            if not isinstance(row, Mapping):
                raise ReleaseManifestError(f"manifest v1 {label} entry is invalid")
            key = str(row.get(key_field) or "")
            if not key:
                raise ReleaseManifestError(
                    f"manifest v1 {label} entry lacks {key_field}"
                )
            if key in indexed:
                raise ReleaseManifestError(
                    f"manifest v1 has duplicate {label} mapping: {key}"
                )
            indexed[key] = dict(row)
        return indexed

    documents = _index_rows(graph.get("documents", []), "document_id", "documents")
    revisions = _index_rows(graph.get("revisions", []), "revision_id", "revisions")
    source_documents = _index_rows(
        graph.get("source_documents", []),
        "source_key",
        "source_documents",
    )
    organizations = _index_rows(
        graph.get("organizations", []),
        "organ_key",
        "organizations",
    )
    fields = _index_rows(graph.get("fields", []), "field_key", "fields")
    regions = _index_rows(graph.get("regions", []), "region_key", "regions")

    source_to_documents: dict[str, set[str]] = {}
    source_map_edges: list[dict[str, Any]] = []
    for raw_edge in edges.get("source_document_map", []):
        if not isinstance(raw_edge, Mapping):
            raise ReleaseManifestError("manifest v1 source mapping edge is invalid")
        source_key = str(raw_edge.get("source_key") or "")
        document_id = str(raw_edge.get("document_id") or "")
        if source_key not in source_documents or document_id not in documents:
            raise ReleaseManifestError(
                "manifest v1 source mapping references an unknown identifier"
            )
        source_to_documents.setdefault(source_key, set()).add(document_id)
        source_map_edges.append(dict(raw_edge))
    if any(len(values) > 1 for values in source_to_documents.values()):
        raise ReleaseManifestError(
            "manifest v1 source identifier maps to multiple documents"
        )

    def _edges_by(
        name: str,
        field_name: str,
    ) -> dict[str, list[dict[str, Any]]]:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for raw_edge in edges.get(name, []):
            if not isinstance(raw_edge, Mapping):
                raise ReleaseManifestError(
                    f"manifest v1 {name} edge is invalid"
                )
            key = str(raw_edge.get(field_name) or "")
            grouped.setdefault(key, []).append(dict(raw_edge))
        return grouped

    document_organ_edges = _edges_by("document_organization", "document_id")
    document_field_edges = _edges_by("document_field", "document_id")
    document_region_edges = _edges_by("document_region", "document_id")
    revision_organ_edges = _edges_by("revision_organization", "revision_id")
    revision_field_edges = _edges_by("revision_field", "revision_id")
    revision_region_edges = _edges_by("revision_region", "revision_id")
    source_revision_edges = _edges_by(
        "source_document_revision",
        "revision_id",
    )

    entries: list[dict[str, Any]] = []
    for revision_id in sorted(revisions):
        revision = revisions[revision_id]
        document_id = str(revision.get("document_id") or "")
        if document_id not in documents:
            raise ReleaseManifestError(
                f"manifest v1 revision {revision_id} maps to an unknown document"
            )
        document = documents[document_id]
        revision_organs: list[str] = []
        for edge in revision_organ_edges.get(revision_id, []):
            organ_key = str(edge.get("organ_key") or "")
            if organ_key not in organizations:
                raise ReleaseManifestError(
                    f"manifest v1 revision {revision_id} maps to an unknown organization"
                )
            revision_organs.append(str(organizations[organ_key].get("name") or organ_key))
        revision_fields: list[str] = []
        for edge in revision_field_edges.get(revision_id, []):
            field_key = str(edge.get("field_key") or "")
            if field_key not in fields:
                raise ReleaseManifestError(
                    f"manifest v1 revision {revision_id} maps to an unknown field"
                )
            revision_fields.append(str(fields[field_key].get("name") or field_key))
        revision_regions: list[str] = []
        for edge in revision_region_edges.get(revision_id, []):
            region_key = str(edge.get("region_key") or "")
            if region_key not in regions:
                raise ReleaseManifestError(
                    f"manifest v1 revision {revision_id} maps to an unknown region"
                )
            revision_regions.append(
                str(regions[region_key].get("region_code") or "")
            )
        document_organs: list[str] = []
        for edge in document_organ_edges.get(document_id, []):
            organ_key = str(edge.get("organ_key") or "")
            if organ_key not in organizations:
                raise ReleaseManifestError(
                    f"manifest v1 document {document_id} maps to an unknown organization"
                )
            document_organs.append(
                str(organizations[organ_key].get("name") or organ_key)
            )
        document_fields: list[str] = []
        for edge in document_field_edges.get(document_id, []):
            field_key = str(edge.get("field_key") or "")
            if field_key not in fields:
                raise ReleaseManifestError(
                    f"manifest v1 document {document_id} maps to an unknown field"
                )
            document_fields.append(str(fields[field_key].get("name") or field_key))
        document_regions: list[dict[str, Any]] = []
        for edge in document_region_edges.get(document_id, []):
            region_key = str(edge.get("region_key") or "")
            if region_key not in regions:
                raise ReleaseManifestError(
                    f"manifest v1 document {document_id} maps to an unknown region"
                )
            region = regions[region_key]
            document_regions.append(
                {
                    "region_code": str(region.get("region_code") or ""),
                    "valid_from": str(region.get("valid_from") or ""),
                    "valid_to": region.get("valid_to"),
                }
            )

        source_mappings: list[dict[str, Any]] = []
        seen_source_keys: set[str] = set()
        for edge in source_map_edges:
            if str(edge.get("document_id") or "") != document_id:
                continue
            source_key = str(edge.get("source_key") or "")
            source_row = source_documents[source_key]
            source_mappings.append(
                {
                    "source": str(source_row.get("source") or ""),
                    "source_id": str(source_row.get("source_id") or ""),
                    "match_basis": str(edge.get("match_basis") or "recorded"),
                    "confidence": float(edge.get("confidence") or 1.0),
                    "link_status": str(edge.get("link_status") or "linked"),
                }
            )
            seen_source_keys.add(source_key)
        revision_source = str(revision.get("source") or "")
        revision_source_id = str(revision.get("source_id") or "")
        revision_source_key = f"{revision_source}:{revision_source_id}"
        source_revision_keys = {
            str(edge.get("source_key") or "")
            for edge in source_revision_edges.get(revision_id, [])
        }
        if source_revision_keys and source_revision_keys != {revision_source_key}:
            raise ReleaseManifestError(
                f"manifest v1 revision {revision_id} source mapping is ambiguous"
            )
        if revision_source_key not in seen_source_keys:
            if revision_source_key not in source_documents:
                source_documents[revision_source_key] = {
                    "source_key": revision_source_key,
                    "source": revision_source,
                    "source_id": revision_source_id,
                }
            source_mappings.append(
                {
                    "source": revision_source,
                    "source_id": revision_source_id,
                    "match_basis": "revision_source",
                    "confidence": 1.0,
                    "link_status": "linked",
                }
            )
        source_mappings.sort(key=lambda item: (item["source"], item["source_id"]))
        document_fields.sort()
        document_organs.sort()
        document_regions.sort(
            key=lambda item: (
                item["region_code"],
                item["valid_from"],
                str(item["valid_to"] or ""),
            )
        )
        revision_fields.sort()
        revision_organs.sort()
        revision_regions.sort()
        fields_json = str(revision.get("fields_json") or "[]")
        organs_json = str(revision.get("organs_json") or "[]")
        regions_json = str(revision.get("regions_json") or "[]")
        if not revision_fields and fields_json:
            revision_fields = _parse_json_list(
                fields_json,
                field_name="fields_json",
            )
        if not revision_organs and organs_json:
            revision_organs = _parse_json_list(
                organs_json,
                field_name="organs_json",
            )
        if not revision_regions and regions_json:
            revision_regions = _parse_json_list(
                regions_json,
                field_name="regions_json",
            )
        metadata = {
            "document_id": document_id,
            "revision_id": revision_id,
            "legal_revision_id": str(
                revision.get("legal_revision_id") or revision_id
            ),
            "source": revision_source,
            "source_id": revision_source_id,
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
                "current_revision_id": document.get("current_revision_id"),
                "missing_fields_json": document.get("missing_fields_json") or "[]",
            },
            "revision": {
                "revision_id": revision_id,
                "document_id": document_id,
                "source": revision_source,
                "source_id": revision_source_id,
                "legal_content_hash": revision.get("legal_content_hash"),
                "parsed_hash": revision.get("parsed_hash"),
                "parser_version": revision.get("parser_version"),
                "document_number": revision.get("document_number"),
                "title": revision.get("title") or "",
                "issue_date": revision.get("issue_date"),
                "effect_date": revision.get("effect_date"),
                "expire_date": revision.get("expire_date"),
                "doc_group": revision.get("doc_group"),
                "doc_type": revision.get("doc_type"),
                "effect_status": revision.get("effect_status"),
                "fields": revision_fields,
                "organs": revision_organs,
                "regions": revision_regions,
                "jurisdiction": revision.get("jurisdiction"),
                "level": revision.get("level"),
                "object_path": revision.get("object_path"),
                "parsed_object_path": revision.get("parsed_object_path"),
                "legal_revision_id": str(
                    revision.get("legal_revision_id") or revision_id
                ),
                "response_hash": revision.get("response_hash"),
                "is_current": bool(revision.get("is_current")),
            },
            "collections": {
                "organs": document_organs,
                "fields": document_fields,
                "regions": document_regions,
            },
            "source_mappings": source_mappings,
            "provenance": {
                "parser_version": revision.get("parser_version"),
                "legal_content_hash": revision.get("legal_content_hash"),
                "parsed_hash": revision.get("parsed_hash"),
                "response_hash": revision.get("response_hash"),
                "legal_object_path": revision.get("object_path"),
                "parsed_object_path": revision.get("parsed_object_path"),
            },
            "selected_revision": {
                "revision_id": revision_id,
                "legal_revision_id": str(
                    revision.get("legal_revision_id") or revision_id
                ),
                "document_current_revision_id": document.get(
                    "current_revision_id"
                ),
                "active_parsed_revision_id": document.get(
                    "current_revision_id"
                ),
            },
        }
        metadata_hash = _sha256_bytes(_canonical_json_bytes(metadata))
        entries.append(
            {
                "revision_id": revision_id,
                "document_id": document_id,
                "metadata": metadata,
                "metadata_hash": metadata_hash,
            }
        )
    if not entries:
        raise ReleaseManifestError("manifest v1 has no revisions to migrate")
    return entries


def _read_manifest_artifact_files(
    data_dir: Path,
    snapshot_id: str,
) -> tuple[dict[str, Any], str]:
    release_dir = data_dir / "releases" / snapshot_id
    manifest_path = release_dir / "manifest.json"
    sha_path = release_dir / "manifest.sha256"
    try:
        manifest_bytes = manifest_path.read_bytes()
        recorded_hash = sha_path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise ReleaseManifestError(
            f"manifest files missing for {snapshot_id}"
        ) from exc
    actual_hash = _sha256_bytes(manifest_bytes)
    if actual_hash != recorded_hash:
        raise ReleaseManifestError(f"manifest hash mismatch for {snapshot_id}")
    try:
        payload = json.loads(manifest_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ReleaseManifestError(f"manifest JSON invalid for {snapshot_id}") from exc
    if not isinstance(payload, dict):
        raise ReleaseManifestError("manifest payload must be an object")
    return payload, actual_hash


def migrate_snapshots_check(data_dir: str | Path) -> dict[str, Any]:
    base = Path(data_dir).expanduser().resolve()
    catalog = base / "catalog.sqlite3"
    if not catalog.is_file():
        raise ReleaseManifestError(f"catalog database is missing: {catalog}")
    uri = f"file:{catalog.as_posix()}?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    connection.row_factory = sqlite3.Row
    results: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    try:
        tables = {
            str(row["name"])
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        if "snapshots" not in tables:
            raise ReleaseManifestError("catalog has no snapshots table")
        snapshot_columns = {
            str(row["name"])
            for row in connection.execute("PRAGMA table_info(snapshots)").fetchall()
        }
        metadata_table = "snapshot_revision_metadata" in tables
        snapshots = connection.execute(
            "SELECT * FROM snapshots ORDER BY created_at, snapshot_id"
        ).fetchall()
        for snapshot_row in snapshots:
            snapshot = dict(snapshot_row)
            snapshot_id = str(snapshot["snapshot_id"])
            try:
                existing_rows: list[dict[str, Any]] = []
                if metadata_table:
                    existing_rows = [
                        dict(row)
                        for row in connection.execute(
                            """
                            SELECT revision_id, metadata_json, metadata_hash
                            FROM snapshot_revision_metadata
                            WHERE snapshot_id = ?
                            ORDER BY revision_id
                            """,
                            (snapshot_id,),
                        ).fetchall()
                    ]
                metadata_hash = (
                    snapshot.get("metadata_hash")
                    if "metadata_hash" in snapshot_columns
                    else None
                )
                if existing_rows and metadata_hash:
                    for row in existing_rows:
                        metadata = json.loads(str(row["metadata_json"]))
                        computed = _sha256_bytes(_canonical_json_bytes(metadata))
                        if computed != str(row["metadata_hash"]):
                            raise ReleaseManifestError(
                                f"frozen metadata hash mismatch for {row['revision_id']}"
                            )
                    entry_hash = _sha256_bytes(
                        _canonical_json_bytes(
                            [
                                {
                                    "revision_id": str(row["revision_id"]),
                                    "metadata_hash": str(row["metadata_hash"]),
                                }
                                for row in sorted(
                                    existing_rows,
                                    key=lambda item: str(item["revision_id"]),
                                )
                            ]
                        )
                    )
                    if entry_hash != str(metadata_hash):
                        raise ReleaseManifestError(
                            f"snapshot metadata hash mismatch for {snapshot_id}"
                        )
                    results.append(
                        {
                            "snapshot_id": snapshot_id,
                            "status": "already_migrated",
                            "metadata_rows": len(existing_rows),
                            "metadata_hash": str(metadata_hash),
                        }
                    )
                    continue
                payload, manifest_hash = _read_manifest_artifact_files(
                    base,
                    snapshot_id,
                )
                entries = _manifest_v1_metadata_rows(payload)
                revision_ids = {
                    str(row["revision_id"])
                    for row in connection.execute(
                        "SELECT revision_id FROM snapshot_revisions WHERE snapshot_id = ?",
                        (snapshot_id,),
                    ).fetchall()
                }
                if revision_ids != {item["revision_id"] for item in entries}:
                    raise ReleaseManifestError(
                        "manifest v1 revisions do not match snapshot revisions"
                    )
                snapshot_hash = _sha256_bytes(
                    _canonical_json_bytes(
                        [
                            {
                                "revision_id": item["revision_id"],
                                "metadata_hash": item["metadata_hash"],
                            }
                            for item in sorted(
                                entries,
                                key=lambda row: row["revision_id"],
                            )
                        ]
                    )
                )
                results.append(
                    {
                        "snapshot_id": snapshot_id,
                        "status": "would_migrate",
                        "manifest_hash": manifest_hash,
                        "metadata_rows": len(entries),
                        "metadata_hash": snapshot_hash,
                    }
                )
            except Exception as exc:
                errors.append(
                    {
                        "snapshot_id": snapshot_id,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
    finally:
        connection.close()
    return {
        "mode": "check",
        "data_dir": str(base),
        "snapshot_count": len(results) + len(errors),
        "would_migrate": sum(
            1 for item in results if item["status"] == "would_migrate"
        ),
        "already_migrated": sum(
            1 for item in results if item["status"] == "already_migrated"
        ),
        "snapshots": results,
        "errors": errors,
        "read_only": True,
    }


def migrate_snapshots(
    store: NationalStore,
    *,
    driver: Any = None,
    store_id: str | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    publisher: GraphPublisher | None = None
    if driver is not None:
        effective_store_id = str(store_id or "").strip()
        if not effective_store_id:
            raise GraphConfigError(
                "store_id is required when driver is supplied"
            )
        publisher = GraphPublisher(driver, effective_store_id)
        publisher.verify_store_identity()
    results: list[dict[str, Any]] = []
    snapshots = store.list_snapshots()
    for snapshot in snapshots:
        snapshot_id = str(snapshot["snapshot_id"])
        existing_rows = store.list_snapshot_revision_metadata(snapshot_id)
        payload: Mapping[str, Any] | None = None
        manifest_hash: str | None = None
        try:
            if existing_rows and snapshot.get("metadata_hash"):
                for row in existing_rows:
                    computed = _sha256_bytes(
                        _canonical_json_bytes(row["metadata"])
                    )
                    if computed != str(row["metadata_hash"]):
                        raise ReleaseManifestError(
                            f"frozen metadata hash mismatch for {row['revision_id']}"
                        )
                entry_hash = _sha256_bytes(
                    _canonical_json_bytes(
                        [
                            {
                                "revision_id": str(row["revision_id"]),
                                "metadata_hash": str(row["metadata_hash"]),
                            }
                            for row in sorted(
                                existing_rows,
                                key=lambda item: str(item["revision_id"]),
                            )
                        ]
                    )
                )
                if entry_hash != str(snapshot.get("metadata_hash")):
                    raise ReleaseManifestError(
                        f"snapshot metadata hash mismatch for {snapshot_id}"
                    )
                entry = {
                    "snapshot_id": snapshot_id,
                    "status": "already_migrated",
                    "metadata_rows": len(existing_rows),
                    "metadata_hash": entry_hash,
                }
            else:
                payload, manifest_hash = _read_manifest_artifact_files(
                    store.data_dir,
                    snapshot_id,
                )
                entries = _manifest_v1_metadata_rows(payload)
                revision_ids = set(store.list_snapshot_revisions(snapshot_id))
                if revision_ids != {item["revision_id"] for item in entries}:
                    raise ReleaseManifestError(
                        "manifest v1 revisions do not match snapshot revisions"
                    )
                snapshot_hash = store.save_snapshot_metadata_rows(
                    snapshot_id,
                    entries,
                    now=now,
                )
                profile = str(payload.get("profile") or "fulltext")
                vector_index = (
                    dict(payload.get("vector_index") or {})
                    if profile == "hybrid"
                    else {}
                )
                if vector_index:
                    store.pin_snapshot_vector_config(
                        snapshot_id,
                        profile=profile,
                        index_name=str(vector_index.get("index_name") or ""),
                        model_name=str(vector_index.get("model_name") or ""),
                        model_version=str(vector_index.get("model_version") or ""),
                        preprocessing=str(vector_index.get("preprocessing") or ""),
                        dimensions=int(vector_index.get("dimensions") or 0),
                        chunking_version=str(
                            vector_index.get("chunking_version") or ""
                        ),
                    )
                else:
                    store.pin_snapshot_vector_config(
                        snapshot_id,
                        profile=profile,
                        index_name=None,
                        model_name=None,
                        model_version=None,
                        preprocessing=None,
                        dimensions=None,
                        chunking_version=None,
                    )
                entry = {
                    "snapshot_id": snapshot_id,
                    "status": "migrated",
                    "manifest_hash": manifest_hash,
                    "metadata_rows": len(entries),
                    "metadata_hash": snapshot_hash,
                }
            if publisher is not None:
                if payload is None or manifest_hash is None:
                    payload, manifest_hash = _read_manifest_artifact_files(
                        store.data_dir,
                        snapshot_id,
                    )
                if str(payload.get("snapshot_id") or "") != snapshot_id:
                    raise ReleaseManifestError(
                        "manifest snapshot id does not match snapshot"
                    )
                profile = str(payload.get("profile") or "fulltext")
                graph_report = publisher.publish_manifest(
                    payload,
                    manifest_hash,
                    profile=profile,
                    now=now,
                )
                if isinstance(graph_report, Mapping):
                    graph_summary = dict(graph_report)
                else:
                    graph_summary = {
                        "status": getattr(graph_report, "status", None),
                        "profile": getattr(graph_report, "profile", None),
                        "manifest_hash": getattr(
                            graph_report,
                            "manifest_hash",
                            None,
                        ),
                        "counts_actual": getattr(
                            graph_report,
                            "counts_actual",
                            None,
                        ),
                        "relationships_actual": getattr(
                            graph_report,
                            "relationships_actual",
                            None,
                        ),
                        "indexes": getattr(graph_report, "indexes", None),
                    }
                entry["graph"] = graph_summary
            results.append(entry)
        except Exception as exc:
            raise ReleaseManifestError(
                f"migrate snapshot {snapshot_id} failed: {exc}"
            ) from exc
    return {
        "migrated": sum(1 for item in results if item["status"] == "migrated"),
        "already_migrated": sum(
            1 for item in results if item["status"] == "already_migrated"
        ),
        "graph_migrated": sum(
            1 for item in results if isinstance(item.get("graph"), Mapping)
        ),
        "snapshots": results,
    }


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
        status = str(snapshot.get("status") or "")
        if status not in {"pending", "publishing", "ready"}:
            raise ReleaseManifestError(
                f"snapshot is not publishable in status {status}: {snapshot_id}"
            )
        manifest_path_on_disk = store.releases_dir / snapshot_id / "manifest.json"
        sha_path_on_disk = store.releases_dir / snapshot_id / "manifest.sha256"
        artifact_present = (
            manifest_path_on_disk.exists() or sha_path_on_disk.exists()
        )
        artifact: ManifestArtifact | None = None
        if status == "ready" or artifact_present:
            artifact = load_manifest(store, snapshot_id)
        if artifact is not None:
            payload = artifact.payload
            if str(payload.get("snapshot_id") or "") != snapshot_id:
                raise ReleaseManifestError(
                    "published manifest snapshot id does not match snapshot"
                )
            manifest_profile = str(payload.get("profile") or "fulltext")
            if manifest_profile != profile:
                raise ReleaseManifestError(
                    "published snapshot manifest profile differs from requested profile"
                )
            manifest_revision_ids = {
                str(row["revision_id"]) for row in payload.get("revisions", [])
            }
            if manifest_revision_ids != set(store.list_snapshot_revisions(snapshot_id)):
                raise ReleaseManifestError(
                    "published manifest revisions do not match snapshot revisions"
                )
            verify_manifest(store, payload)
            if status == "ready":
                report = publisher.publish_manifest(
                    payload,
                    artifact.manifest_hash,
                    profile=profile,
                    interrupt_after=interrupt_after,
                    now=now,
                )
                return dataclasses.replace(report, manifest_path=str(artifact.path))
            manifest = payload
        else:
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
        if profile == "hybrid":
            vector_index = dict(manifest.get("vector_index") or {})
            store.pin_snapshot_vector_config(
                snapshot_id,
                profile="hybrid",
                index_name=str(vector_index.get("index_name") or ""),
                model_name=str(vector_index.get("model_name") or ""),
                model_version=str(vector_index.get("model_version") or ""),
                preprocessing=str(vector_index.get("preprocessing") or ""),
                dimensions=int(vector_index.get("dimensions") or 0),
                chunking_version=str(vector_index.get("chunking_version") or ""),
            )
        else:
            store.pin_snapshot_vector_config(
                snapshot_id,
                profile="fulltext",
                index_name=None,
                model_name=None,
                model_version=None,
                preprocessing=None,
                dimensions=None,
                chunking_version=None,
            )
        return dataclasses.replace(report, manifest_path=str(artifact.path))
    finally:
        if owned_driver:
            driver.close()


def activate_snapshot(
    store: NationalStore,
    snapshot_id: str,
    *,
    driver: Any = None,
    store_id: str | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    snapshot = store.get_snapshot(snapshot_id)
    if snapshot is None:
        raise ReleaseManifestError(f"unknown snapshot: {snapshot_id}")
    if str(snapshot.get("status") or "") != "ready":
        raise ReleaseManifestError(
            f"snapshot is not ready for activation: {snapshot_id}"
        )
    artifact = load_manifest(store, snapshot_id)
    manifest = artifact.payload
    if str(manifest.get("snapshot_id") or "") != snapshot_id:
        raise ReleaseManifestError(
            "manifest snapshot id does not match activation target"
        )
    manifest_revision_ids = {
        str(row.get("revision_id") or "") for row in manifest.get("revisions", [])
    }
    if manifest_revision_ids != set(store.list_snapshot_revisions(snapshot_id)):
        raise ReleaseManifestError(
            "manifest revisions do not match activation target revisions"
        )
    verify_manifest(store, manifest)
    coverage_path = snapshot.get("coverage_path")
    if not coverage_path:
        raise ReleaseManifestError(
            f"snapshot coverage is missing for activation: {snapshot_id}"
        )
    coverage_file = Path(str(coverage_path))
    if not coverage_file.is_absolute():
        coverage_file = store.data_dir / coverage_file
    try:
        coverage_hash = _sha256_file(coverage_file)
    except OSError as exc:
        raise ReleaseManifestError(
            f"snapshot coverage file is missing: {coverage_path}"
        ) from exc
    expected_coverage_hash = snapshot.get("coverage_sha256") or manifest.get(
        "coverage_sha256"
    )
    if expected_coverage_hash and coverage_hash != str(expected_coverage_hash):
        raise ReleaseManifestError("snapshot coverage hash mismatch before activation")

    owned_driver = False
    if driver is None:
        config = load_national_config()
        if store_id is not None and store_id != config.store_id:
            raise GraphConfigError("store_id does not match NATIONAL_STORE_ID")
        effective_store_id = config.store_id
        driver = config.create_driver()
        owned_driver = True
    else:
        effective_store_id = str(
            store_id or os.environ.get("NATIONAL_STORE_ID", "")
        ).strip()
        if not effective_store_id:
            raise GraphConfigError("store_id is required when driver is supplied")
    try:
        publisher = GraphPublisher(driver, effective_store_id)
        publisher.verify_store_identity()
        from legal_scraper.national.graph import assert_snapshot_ready

        state = assert_snapshot_ready(driver, snapshot_id)
        if str(state.get("manifest_hash") or "") != artifact.manifest_hash:
            raise ReleaseManifestError(
                "published graph manifest hash does not match activation target"
            )
        profile = str(manifest.get("profile") or "fulltext")
        if str(state.get("profile") or "") != profile:
            raise ReleaseManifestError(
                "published graph profile does not match activation target"
            )
        vector_index = (
            dict(manifest.get("vector_index") or {})
            if profile == "hybrid"
            else None
        )
        with publisher._session() as session:
            publisher._verify_snapshot_counts(
                session,
                snapshot_id,
                dict(manifest.get("expected_counts") or {}),
            )
            indexes = publisher._ensure_and_verify_indexes(
                session,
                profile,
                vector_index,
            )
        publisher.verify_store_identity()
    finally:
        if owned_driver:
            driver.close()
    result = store.set_active_snapshot(
        snapshot_id,
        manifest_hash=artifact.manifest_hash,
        now=now,
    )
    result.update(
        {
            "status": "ready",
            "manifest_hash": artifact.manifest_hash,
            "coverage_sha256": coverage_hash,
            "indexes": indexes,
        }
    )
    return result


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
