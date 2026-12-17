"""Safe live snapshot identity digests over an existing embedded Neo4j driver."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

SNAPSHOT_IDENTITY_KEYS = (
    "documents_loaded",
    "empty_reference_documents",
    "document_identity_digest",
    "empty_reference_document_identities_digest",
    "provision_identity_digest",
    "amendment_relation_digest",
)


class SnapshotIdentityError(RuntimeError):
    """Live snapshot identity could not be read or validated safely."""

    code = "snapshot_identity_unavailable"

    def __init__(self) -> None:
        super().__init__("Live snapshot identity is unavailable.")


def canonical_json_sha256(value: Any) -> str:
    canonical = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def text_sha256(value: Any) -> str:
    text = "" if value is None else str(value)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _field(row: Any, key: str) -> Any:
    try:
        if isinstance(row, Mapping):
            return row[key]
        return row[key]
    except Exception:
        raise SnapshotIdentityError() from None


def build_snapshot_identity(
    *,
    all_documents: Any,
    loaded_documents: Any,
    provisions: Any,
    amendments: Any,
    canonicalize_manifest: bool = False,
) -> dict[str, Any]:
    """Build the digest payload.

    The default live mode is strict: duplicate provisions/edges, unexpected
    endpoints, and duplicate loaded documents fail loudly. Manifest mode
    mirrors importer MERGE semantics for the frozen parsed files.
    """

    try:
        loaded_list = [
            (
                str(_field(row, "guid") or "").strip(),
                str(_field(row, "identity") or "").strip(),
            )
            for row in loaded_documents
        ]
        if not canonicalize_manifest:
            if len(set(loaded_list)) != len(loaded_list):
                raise SnapshotIdentityError()
            loaded_guids = [guid for guid, _identity in loaded_list if guid]
            if len(set(loaded_guids)) != len(loaded_guids):
                raise SnapshotIdentityError()
            loaded_identities_list = [
                identity for _guid, identity in loaded_list if identity
            ]
            if len(set(loaded_identities_list)) != len(loaded_identities_list):
                raise SnapshotIdentityError()
            loaded_pairs = [[guid, identity] for guid, identity in sorted(loaded_list)]
        else:
            loaded_pairs = [
                [guid, identity] for guid, identity in sorted(set(loaded_list))
            ]
        loaded_identities = {identity for _, identity in loaded_pairs if identity}
        all_identity_values = [
            str(_field(row, "identity") or "").strip()
            for row in all_documents
            if _field(row, "identity") is not None
            and str(_field(row, "identity") or "").strip()
        ]
        if canonicalize_manifest:
            empty_identities = sorted(set(all_identity_values) - loaded_identities)
        else:
            if len(set(all_identity_values)) != len(all_identity_values):
                raise SnapshotIdentityError()
            empty_identities = sorted(set(all_identity_values) - loaded_identities)
        provision_by_key: dict[tuple[str, str], list[str]] = {}
        for row in provisions:
            label = str(_field(row, "label") or "").strip()
            uid = str(_field(row, "uid") or "").strip()
            if not label or not uid:
                raise SnapshotIdentityError()
            key = (label, uid)
            if key in provision_by_key and not canonicalize_manifest:
                raise SnapshotIdentityError()
            provision_by_key[key] = [
                label,
                uid,
                text_sha256(_field(row, "content")),
            ]
        provision_records = sorted(provision_by_key.values())
        provision_uids = {record[1] for record in provision_records}
        amendment_set: set[tuple[str, str, str]] = set()
        for row in amendments:
            source_uid = str(_field(row, "source_uid") or "").strip()
            target_uid = str(_field(row, "target_uid") or "").strip()
            amend_type = str(_field(row, "amend_type") or "").strip()
            if source_uid not in provision_uids or target_uid not in provision_uids:
                if canonicalize_manifest:
                    continue
                raise SnapshotIdentityError()
            source_labels = None
            target_labels = None
            if isinstance(row, Mapping):
                if "source_labels" in row:
                    source_labels = row["source_labels"]
                if "target_labels" in row:
                    target_labels = row["target_labels"]
            provision_labels = {"Article", "Clause", "Point"}
            if source_labels is not None and not (
                set(source_labels) & provision_labels
            ):
                raise SnapshotIdentityError()
            if target_labels is not None and not (
                set(target_labels) & provision_labels
            ):
                raise SnapshotIdentityError()
            record = (source_uid, target_uid, amend_type)
            if record in amendment_set and not canonicalize_manifest:
                raise SnapshotIdentityError()
            amendment_set.add(record)
        amendment_records = [list(record) for record in sorted(amendment_set)]
    except SnapshotIdentityError:
        raise
    except (KeyError, TypeError, ValueError):
        raise SnapshotIdentityError() from None
    return {
        "documents_loaded": len(loaded_pairs),
        "empty_reference_documents": len(empty_identities),
        "document_identity_digest": canonical_json_sha256(loaded_pairs),
        "empty_reference_document_identities_digest": canonical_json_sha256(
            empty_identities
        ),
        "provision_identity_digest": canonical_json_sha256(provision_records),
        "amendment_relation_digest": canonical_json_sha256(amendment_records),
    }


def query_live_snapshot_identity(embedder: Any) -> dict[str, Any]:
    """Read live snapshot identity using the embedder's existing Neo4j driver."""

    try:
        from neo4j import READ_ACCESS

        driver = embedder._get_driver()
        with driver.session(
            database=embedder.database,
            default_access_mode=READ_ACCESS,
        ) as session:
            all_documents = list(
                session.run(
                    "MATCH (d:Document) "
                    "RETURN d.doc_identity AS identity, d.doc_guid AS guid"
                )
            )
            loaded_documents = list(
                session.run(
                    "MATCH (d:Document) "
                    "WHERE EXISTS { (d)-[:HAS_ARTICLE|HAS_CHAPTER|HAS_PART|"
                    "HAS_SECTION|HAS_CLAUSE|HAS_POINT]->() } "
                    "RETURN DISTINCT d.doc_identity AS identity, d.doc_guid AS guid"
                )
            )
            provisions = list(
                session.run(
                    "MATCH (n) WHERE n:Article OR n:Clause OR n:Point "
                    "RETURN CASE WHEN n:Article THEN 'Article' "
                    "WHEN n:Clause THEN 'Clause' ELSE 'Point' END AS label, "
                    "n.uid AS uid, n.content AS content"
                )
            )
            amendments = list(
                session.run(
                    "MATCH (s)-[r:AMENDS]->(t) "
                    "RETURN s.uid AS source_uid, t.uid AS target_uid, "
                    "r.type AS amend_type, labels(s) AS source_labels, "
                    "labels(t) AS target_labels"
                )
            )
        return build_snapshot_identity(
            all_documents=all_documents,
            loaded_documents=loaded_documents,
            provisions=provisions,
            amendments=amendments,
        )
    except SnapshotIdentityError:
        raise
    except Exception:
        raise SnapshotIdentityError() from None


__all__ = [
    "SNAPSHOT_IDENTITY_KEYS",
    "SnapshotIdentityError",
    "build_snapshot_identity",
    "canonical_json_sha256",
    "query_live_snapshot_identity",
    "text_sha256",
]
