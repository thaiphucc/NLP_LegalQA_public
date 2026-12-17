"""Compare the adaptive research agent against reference baselines.

The evaluation set is frozen in JSONL and contains only questions, expected
statuses, and exact evidence UIDs/aspects. Reference answers are never model
input. Artifacts contain statuses, counts, public UID sets, usage/latency, and
safe configuration metadata -- never prompts, answers, raw payloads, or keys.

Modes:
    normal run: --dataset PATH --output PATH [--arms ...] [--resume]
    offline summary: --summarize-only INPUT --output NEW_PATH
    paired comparison: --compare DIR1 DIR2 --output NEW_PATH

Phase 1 keeps the existing in-process arm runners. The parent checkpoints every
completed record atomically so a later supervisor-backed runner can replace them
without changing the artifact contract.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import secrets
import statistics
import subprocess
import tempfile
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from legal_scraper.research_agent.loop import AgentLimits
from legal_scraper.neo4j_importer import (
    build_article_uid,
    build_clause_uid,
    build_point_uid,
)
from legal_scraper.research_agent.supervisor import (
    DEFAULT_STARTUP_TIMEOUT_SECONDS,
    WorkerSupervisor,
)
from legal_scraper.research_agent.snapshot_identity import (
    SNAPSHOT_IDENTITY_KEYS,
    build_snapshot_identity,
    canonical_json_sha256,
)
from legal_scraper.research_agent.worker import WorkerJob
from legal_scraper.research_agent_scoring import EvalCase, load_cases, score_case


SCHEMA_VERSION = 2
RUN_STATES = ("running", "interrupted", "complete")
VALID_ORDERS = ("rotate", "forward")
ALLOWED_ARMS = ("legacy_pipeline", "one_shot", "agent", "agent_no_amendments")
DEFAULT_ARMS = "legacy_pipeline,one_shot,agent,agent_no_amendments"
DEFAULT_DATASET = Path("qa_dataset/research_agent_freeze_v1.jsonl")
DEFAULT_OUTPUT = Path("eval_results/research_agent_eval_v1.json")
DATA_DIR = Path("data")
REVIEW_CODES = frozenset({"correct", "incomplete", "wrong", "unreviewed"})
_METRIC_SNAPSHOT_KEYS = (
    "schema_version",
    "generation",
    "request_id",
    "sequence",
    "elapsed_ms",
    "last_observed_phase",
    "model_started",
    "model_completed",
    "tool_started",
    "tool_completed",
    "verifier_started",
    "verifier_completed",
    "follow_enabled",
    "follow_calls",
    "relations_seen",
    "relations_visible",
    "chars_sent",
    "dropped_segments",
    "usage_reported",
    "input_tokens",
    "output_tokens",
    "usage",
    "uids",
    "submission_count",
    "claims_submitted",
    "claims_hard_passed",
    "claims_verified",
    "claims_supported",
    "claims_emitted",
    "claim_outcomes",
    "submissions",
    "phases",
    "events",
)
_METRIC_UID_KEYS = (
    "candidate",
    "read",
    "visible",
    "partial_visible",
    "submitted",
    "supported",
    "emitted",
)
_METRIC_USAGE_KEYS = (
    "input_tokens",
    "output_tokens",
    "reported_calls",
    "unreported_calls",
    "unfinished_calls",
    "completeness",
    "average_input_tokens",
    "average_output_tokens",
    "average_denominator",
)
_METRIC_CLAIM_KEYS = (
    "submission_index",
    "claim_index",
    "hard_codes",
    "semantic_outcome",
    "reused",
    "emitted",
)
_METRIC_EVENT_KEYS = (
    "schema_version",
    "event",
    "sequence",
    "generation",
    "request_id",
    "relative_ms",
    "phase",
    "tool",
    "span_id",
    "code",
    "duration_ms",
    "model_started",
    "model_completed",
    "tool_started",
    "tool_completed",
)
_METRIC_PHASE_STAT_KEYS = (
    "started",
    "completed",
    "total_ms",
    "max_ms",
    "last_code",
    "codes",
)


class SelectionError(ValueError):
    """Invalid command-line selection or combination."""


class PairingError(ValueError):
    """Invalid result files for paired comparison."""


class SnapshotError(ValueError):
    """Manifest or live graph snapshot does not match the expected corpus."""


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON by temp file in the destination directory then os.replace."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    temporary = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            temporary.unlink()
        except OSError:
            pass
        raise


def _read_json_object(path: Path) -> dict[str, Any]:
    raw = Path(path).read_bytes()
    value = json.loads(raw.decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path}: artifact must be a JSON object")
    return value


def _coverage(required: tuple[str, ...], observed: list[str]) -> tuple[int, int]:
    observed_set = {item.strip() for item in observed}
    covered = sum(1 for uid in required if uid.strip() in observed_set)
    return covered, len(required)


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, int(0.95 * len(ordered) + 0.999) - 1))
    return ordered[index]


def _unique_uids(values: list[str]) -> list[str]:
    return list(dict.fromkeys(uid for uid in values if isinstance(uid, str) and uid))


def _normalized_file_sha256(path: Path) -> str:
    """Content hash with CRLF normalized to LF for checkout portability."""

    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _resolve_manifest_amend_uid(
    entry: dict[str, Any], prefix: str, context: str
) -> str:
    document = entry.get(f"{prefix}_doc_identity")
    article = entry.get(f"{prefix}_article")
    clause = entry.get(f"{prefix}_clause")
    point = entry.get(f"{prefix}_point")
    if not isinstance(document, str) or not document.strip():
        raise SnapshotError(f"{context}: amendment document identity missing")
    if article is None or (isinstance(article, str) and not article.strip()):
        raise SnapshotError(f"{context}: amendment article identity missing")
    article_text = str(article)
    if point:
        if clause is None or (isinstance(clause, str) and not clause.strip()):
            raise SnapshotError(f"{context}: amendment clause identity missing")
        return build_point_uid(document, article_text, str(clause), str(point))
    if clause:
        return build_clause_uid(document, article_text, str(clause))
    return build_article_uid(document, article_text)


def _record_manifest_provisions(
    nodes: dict[str, Any],
    document_number: str,
    context: str,
    provision_records: list[list[str]],
) -> dict[str, int]:
    row_counts: dict[str, int] = {}
    specifications = (
        (
            "articles",
            "articles",
            "Article",
            lambda item: build_article_uid(document_number, str(item["number"])),
        ),
        (
            "clauses",
            "clauses",
            "Clause",
            lambda item: build_clause_uid(
                document_number, str(item["parent_article"]), str(item["number"])
            ),
        ),
        (
            "points",
            "points",
            "Point",
            lambda item: build_point_uid(
                document_number,
                str(item["parent_article"]),
                str(item["parent_clause"]),
                str(item["letter"]),
            ),
        ),
    )
    for count_key, node_key, label, uid_builder in specifications:
        raw_items = nodes.get(node_key, [])
        if not isinstance(raw_items, list):
            raise SnapshotError(f"{context}: parsed {node_key} must be a list")
        for item in raw_items:
            if not isinstance(item, dict):
                raise SnapshotError(
                    f"{context}: parsed {node_key} entry must be object"
                )
            try:
                uid = uid_builder(item)
            except (KeyError, TypeError, ValueError):
                raise SnapshotError(
                    f"{context}: parsed {node_key} identity fields missing"
                ) from None
            provision_records.append([label, uid, item.get("content", "")])
        row_counts[count_key] = len(raw_items)
    return row_counts


_MANIFEST_REQUIRED_COLUMNS = (
    "document_id",
    "document_number",
    "parsed_path",
    "parsed_sha256",
    "amendment_path",
    "amendment_sha256",
)


def _resolve_manifest_file(
    value: str,
    *,
    root: Path,
    data_root: Path,
    context: str,
) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise SnapshotError(f"{context}: missing file path")
    candidate = (root / value.strip()).resolve()
    try:
        candidate.relative_to(data_root)
    except ValueError:
        raise SnapshotError(f"{context}: file path escapes data directory") from None
    if not candidate.is_file():
        raise SnapshotError(f"{context}: file not found")
    return candidate


def verify_manifest_snapshot(data_dir: Path) -> dict[str, Any]:
    """Verify manifest.csv hashes/identities/content and derive a file snapshot."""

    data_dir = Path(data_dir)
    manifest_path = data_dir / "manifest.csv"
    if not manifest_path.is_file():
        raise SnapshotError("data/manifest.csv is missing")
    data_root = data_dir.resolve()
    root = data_root.parent
    manifest_hash = _normalized_file_sha256(manifest_path)
    try:
        with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = set(reader.fieldnames or [])
            missing_columns = [
                column
                for column in _MANIFEST_REQUIRED_COLUMNS
                if column not in fieldnames
            ]
            if missing_columns:
                raise SnapshotError(
                    "manifest missing columns: " + ", ".join(missing_columns)
                )
            rows = list(reader)
    except OSError as exc:
        raise SnapshotError("manifest could not be read") from exc
    if not rows:
        raise SnapshotError("manifest has no document rows")

    seen_ids: set[str] = set()
    seen_numbers: set[str] = set()
    identity_rows: list[dict[str, Any]] = []
    parsed_files = 0
    amendment_files = 0
    loaded_documents = 0
    empty_reference_in_files = 0
    content_counts = {"articles": 0, "clauses": 0, "points": 0}
    relationship_counts: dict[str, int] = {}
    relationship_keys: set[tuple[str, str, str, str, str, str]] = set()
    amendment_edges = 0
    loaded_identity_rows: list[list[str]] = []
    empty_manifest_identities: set[str] = set()
    related_document_identities: set[str] = set()
    provision_records: list[list[str]] = []
    amendment_relation_records: list[list[str]] = []

    for index, row in enumerate(rows, start=2):
        document_id = str(row.get("document_id") or "").strip()
        document_number = str(row.get("document_number") or "").strip()
        context = f"manifest row {index}"
        if not document_id or not document_number:
            raise SnapshotError(f"{context}: blank document identity")
        if document_id in seen_ids:
            raise SnapshotError(f"{context}: duplicate document_id {document_id}")
        if document_number in seen_numbers:
            raise SnapshotError(f"{context}: duplicate document_number")
        seen_ids.add(document_id)
        seen_numbers.add(document_number)

        parsed_value = str(row.get("parsed_path") or "").strip()
        parsed_sha = str(row.get("parsed_sha256") or "").strip().lower()
        if not parsed_value or not parsed_sha:
            raise SnapshotError(f"{context}: missing parsed file metadata")
        parsed_path = _resolve_manifest_file(
            parsed_value, root=root, data_root=data_root, context=context
        )
        actual_parsed_sha = _normalized_file_sha256(parsed_path)
        if actual_parsed_sha != parsed_sha:
            raise SnapshotError(f"{context}: parsed file hash mismatch")
        try:
            parsed = json.loads(parsed_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SnapshotError(f"{context}: parsed JSON is invalid") from exc
        if not isinstance(parsed, dict):
            raise SnapshotError(f"{context}: parsed JSON must be an object")
        if parsed.get("doc_stem") != document_id:
            raise SnapshotError(f"{context}: parsed doc_stem identity mismatch")
        nodes = parsed.get("nodes")
        if not isinstance(nodes, dict):
            raise SnapshotError(f"{context}: parsed nodes must be an object")
        document_node = nodes.get("document")
        if not isinstance(document_node, dict):
            raise SnapshotError(f"{context}: parsed document node is missing")
        if document_node.get("doc_guid") != document_id:
            raise SnapshotError(f"{context}: parsed doc_guid identity mismatch")
        if document_node.get("doc_identity") != document_number:
            raise SnapshotError(f"{context}: parsed doc_identity identity mismatch")

        row_counts = _record_manifest_provisions(
            nodes, document_number, context, provision_records
        )
        for key in content_counts:
            content_counts[key] += row_counts[key]
        if sum(row_counts.values()) > 0:
            loaded_documents += 1
            loaded_identity_rows.append([document_id, document_number])
        else:
            empty_reference_in_files += 1
            empty_manifest_identities.add(document_number)
        parsed_files += 1

        related_documents = nodes.get("related_documents", [])
        if not isinstance(related_documents, list):
            raise SnapshotError(f"{context}: parsed related_documents must be a list")
        for relation in related_documents:
            if not isinstance(relation, dict):
                raise SnapshotError(f"{context}: malformed related_documents entry")
            target = relation.get("doc_identity") or relation.get("doc_guid")
            if isinstance(target, str) and target.strip():
                related_document_identities.add(target.strip())

        relationships = parsed.get("relationships", [])
        if not isinstance(relationships, list):
            raise SnapshotError(f"{context}: parsed relationships must be a list")
        for relationship in relationships:
            if not isinstance(relationship, dict):
                raise SnapshotError(f"{context}: malformed parsed relationship")
            rel_type = relationship.get("type")
            if not isinstance(rel_type, str) or not rel_type.strip():
                raise SnapshotError(f"{context}: parsed relationship type missing")
            relationship_keys.add(
                (
                    rel_type.strip(),
                    document_number,
                    str(relationship.get("from_label") or ""),
                    str(relationship.get("from_id") or ""),
                    str(relationship.get("to_label") or ""),
                    str(relationship.get("to_id") or ""),
                )
            )

        amendment_record: dict[str, Any] | None = None
        amendment_value = str(row.get("amendment_path") or "").strip()
        amendment_sha = str(row.get("amendment_sha256") or "").strip().lower()
        if amendment_value:
            if not amendment_sha:
                raise SnapshotError(f"{context}: missing amendment hash")
            amendment_path = _resolve_manifest_file(
                amendment_value, root=root, data_root=data_root, context=context
            )
            if amendment_path.stem != document_id:
                raise SnapshotError(f"{context}: amendment file identity mismatch")
            actual_amendment_sha = _normalized_file_sha256(amendment_path)
            if actual_amendment_sha != amendment_sha:
                raise SnapshotError(f"{context}: amendment file hash mismatch")
            try:
                amendment = json.loads(amendment_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise SnapshotError(f"{context}: amendment JSON is invalid") from exc
            if not isinstance(amendment, dict):
                raise SnapshotError(f"{context}: amendment JSON must be an object")
            if amendment.get("doc_identity") != document_number:
                raise SnapshotError(f"{context}: amendment doc_identity mismatch")
            amends = amendment.get("amends", [])
            if not isinstance(amends, list):
                raise SnapshotError(f"{context}: amendment amends must be a list")
            for entry in amends:
                if not isinstance(entry, dict):
                    raise SnapshotError(f"{context}: malformed amendment entry")
                source_uid = _resolve_manifest_amend_uid(entry, "amending", context)
                target_uid = _resolve_manifest_amend_uid(entry, "target", context)
                amend_type = entry.get("amend_type", "sửa đổi")
                if not isinstance(amend_type, str):
                    raise SnapshotError(f"{context}: malformed amendment type")
                amendment_relation_records.append([source_uid, target_uid, amend_type])
            amendment_edges += len(amends)
            amendment_files += 1
            amendment_record = {
                "path": amendment_value,
                "sha256": actual_amendment_sha,
                "content_sha256": canonical_json_sha256(amendment),
                "amends_count": len(amends),
            }
        elif amendment_sha:
            raise SnapshotError(f"{context}: amendment hash without path")

        identity_rows.append(
            {
                "document_id": document_id,
                "document_number": document_number,
                "parsed_path": parsed_value,
                "parsed_sha256": actual_parsed_sha,
                "parsed_content_sha256": canonical_json_sha256(parsed),
                "content_nodes": row_counts,
                "amendment": amendment_record,
            }
        )

    content_nodes = {
        "articles": content_counts["articles"],
        "clauses": content_counts["clauses"],
        "points": content_counts["points"],
        "total": sum(content_counts.values()),
    }
    loaded_numbers = {number for _guid, number in loaded_identity_rows}
    empty_reference_identities = sorted(
        (related_document_identities | empty_manifest_identities) - loaded_numbers
    )
    file_identity = build_snapshot_identity(
        canonicalize_manifest=True,
        all_documents=[
            {"identity": identity}
            for identity in sorted(
                {num for _guid, num in loaded_identity_rows}
                | set(empty_reference_identities)
            )
        ],
        loaded_documents=[
            {"guid": guid, "identity": identity}
            for guid, identity in loaded_identity_rows
        ],
        provisions=[
            {"label": row[0], "uid": row[1], "content": row[2]}
            for row in provision_records
        ],
        amendments=[
            {"source_uid": row[0], "target_uid": row[1], "amend_type": row[2]}
            for row in amendment_relation_records
        ],
    )
    document_identity_digest = file_identity["document_identity_digest"]
    empty_reference_document_identities_digest = file_identity[
        "empty_reference_document_identities_digest"
    ]
    provision_identity_digest = file_identity["provision_identity_digest"]
    amendment_relation_digest = file_identity["amendment_relation_digest"]
    canonical_node_keys = {
        (str(row[0]).strip(), str(row[1]).strip()) for row in provision_records
    }
    canonical_counts = {"articles": 0, "clauses": 0, "points": 0}
    label_keys = {"Article": "articles", "Clause": "clauses", "Point": "points"}
    for label, _uid in canonical_node_keys:
        count_key = label_keys.get(label)
        if count_key is not None:
            canonical_counts[count_key] += 1
    content_nodes = {
        "articles": canonical_counts["articles"],
        "clauses": canonical_counts["clauses"],
        "points": canonical_counts["points"],
        "total": sum(canonical_counts.values()),
    }
    relationship_counts = {}
    for key in relationship_keys:
        relationship_counts[key[0]] = relationship_counts.get(key[0], 0) + 1
    canonical_provision_uids = {uid for _label, uid in canonical_node_keys}
    amendment_edges = len(
        {
            (
                str(row[0]).strip(),
                str(row[1]).strip(),
                str(row[2]).strip(),
            )
            for row in amendment_relation_records
            if str(row[0]).strip() in canonical_provision_uids
            and str(row[1]).strip() in canonical_provision_uids
        }
    )
    fingerprint_payload = {
        "manifest_sha256": manifest_hash,
        "rows": sorted(identity_rows, key=lambda item: item["document_id"]),
        "content_nodes": content_nodes,
        "relationships": dict(sorted(relationship_counts.items())),
        "amendment_edges": amendment_edges,
        "document_identity_digest": document_identity_digest,
        "empty_reference_document_identities": empty_reference_identities,
        "provision_identity_digest": provision_identity_digest,
        "amendment_relation_digest": amendment_relation_digest,
    }
    fingerprint = canonical_json_sha256(fingerprint_payload)
    snapshot: dict[str, Any] = {
        "id": f"files-{fingerprint[:16]}",
        "fingerprint": fingerprint,
        "manifest_sha256": manifest_hash,
        "documents": loaded_documents,
        "documents_loaded": loaded_documents,
        "documents_manifest_rows": len(rows),
        "documents_empty_reference_in_files": empty_reference_in_files,
        "documents_empty_reference_expected": len(empty_reference_identities),
        "documents_expected_total": loaded_documents + len(empty_reference_identities),
        "document_identity_digest": document_identity_digest,
        "empty_reference_document_identities_digest": (
            empty_reference_document_identities_digest
        ),
        "provision_identity_digest": provision_identity_digest,
        "amendment_relation_digest": amendment_relation_digest,
        "parsed_files": parsed_files,
        "amendment_files": amendment_files,
        "content_nodes": content_nodes,
        "relationships": dict(sorted(relationship_counts.items())),
        "amendment_edges": amendment_edges,
        "db": None,
        "verification": {
            "files": "ok",
            "live": "skipped",
            "live_reason": "not_checked",
        },
    }
    return snapshot


def verify_live_snapshot(
    snapshot: dict[str, Any], probe_status: dict[str, Any]
) -> dict[str, Any]:
    """Verify live DB counts and identity digests against a verified file snapshot."""

    if not isinstance(snapshot, dict) or not isinstance(snapshot.get("id"), str):
        raise SnapshotError("snapshot metadata is missing")
    if not isinstance(probe_status, dict):
        raise SnapshotError("live probe status must be an object")
    documents = probe_status.get("documents")
    retrieval_nodes = probe_status.get("retrieval_nodes")
    if type(documents) is not int or type(retrieval_nodes) is not int:
        raise SnapshotError("live probe is missing document/node counts")
    loaded = snapshot.get("documents_loaded")
    if type(loaded) is not int:
        raise SnapshotError("snapshot is missing loaded document count")
    expected_empty = snapshot.get("documents_empty_reference_expected")
    if type(expected_empty) is not int:
        raise SnapshotError("snapshot is missing expected empty-reference count")
    for field in SNAPSHOT_IDENTITY_KEYS:
        if field not in probe_status:
            raise SnapshotError(f"live probe missing snapshot identity: {field}")
    probe_loaded = probe_status.get("documents_loaded")
    probe_empty = probe_status.get("empty_reference_documents")
    if type(probe_loaded) is not int or type(probe_empty) is not int:
        raise SnapshotError("live probe identity counts must be integers")
    if probe_loaded != loaded:
        raise SnapshotError("live loaded document count mismatch")
    if probe_empty != expected_empty:
        raise SnapshotError("live empty-reference document count mismatch")
    if documents != probe_loaded + probe_empty:
        raise SnapshotError("live document count composition mismatch")
    expected_digests = {
        "document_identity_digest": snapshot.get("document_identity_digest"),
        "empty_reference_document_identities_digest": snapshot.get(
            "empty_reference_document_identities_digest"
        ),
        "provision_identity_digest": snapshot.get("provision_identity_digest"),
        "amendment_relation_digest": snapshot.get("amendment_relation_digest"),
    }
    for field, expected in expected_digests.items():
        probe_digest = probe_status.get(field)
        if not isinstance(expected, str) or not isinstance(probe_digest, str):
            raise SnapshotError(f"live snapshot identity digest missing: {field}")
        if probe_digest != expected:
            raise SnapshotError(f"live snapshot identity digest mismatch: {field}")

    content_nodes = snapshot.get("content_nodes")
    if not isinstance(content_nodes, dict):
        raise SnapshotError("snapshot is missing content node counts")
    node_counts = probe_status.get("node_counts")
    if isinstance(node_counts, dict) and node_counts:
        for label, key in (
            ("Article", "articles"),
            ("Clause", "clauses"),
            ("Point", "points"),
        ):
            actual = node_counts.get(label)
            expected = content_nodes.get(key)
            if actual != expected:
                raise SnapshotError(f"live node count mismatch: {label}")
    elif retrieval_nodes != content_nodes.get("total"):
        raise SnapshotError("live retrieval node count mismatch")
    relationships = snapshot.get("relationships")
    if not isinstance(relationships, dict):
        raise SnapshotError("snapshot is missing relationship counts")
    probe_relationships = probe_status.get("relationship_counts")
    if not isinstance(probe_relationships, dict):
        raise SnapshotError("live probe is missing relationship counts")
    probe_relationship_types = {
        "HAS_PART",
        "HAS_CHAPTER",
        "HAS_SECTION",
        "HAS_ARTICLE",
        "HAS_CLAUSE",
        "HAS_POINT",
        "AMENDS",
    }
    for rel_type, expected in relationships.items():
        if rel_type not in probe_relationship_types:
            continue
        if probe_relationships.get(rel_type, 0) != expected:
            raise SnapshotError(f"live relationship count mismatch: {rel_type}")
    amendment_edges = snapshot.get("amendment_edges")
    if type(amendment_edges) is int and (
        amendment_edges > 0 or "AMENDS" in probe_relationships
    ):
        if probe_relationships.get("AMENDS", 0) != amendment_edges:
            raise SnapshotError("live relationship count mismatch: AMENDS")

    updated = copy.deepcopy(snapshot)
    updated["db"] = {
        "status": "verified",
        "documents_total": documents,
        "documents_loaded": probe_loaded,
        "documents_empty_reference": probe_empty,
        "documents_empty_reference_expected": expected_empty,
        "documents_expected_total": loaded + expected_empty,
        "document_identity_digest": probe_status["document_identity_digest"],
        "empty_reference_document_identities_digest": probe_status[
            "empty_reference_document_identities_digest"
        ],
        "provision_identity_digest": probe_status["provision_identity_digest"],
        "amendment_relation_digest": probe_status["amendment_relation_digest"],
        "retrieval_nodes": retrieval_nodes,
        "node_counts": copy.deepcopy(node_counts)
        if isinstance(node_counts, dict)
        else {},
        "relationship_counts": copy.deepcopy(probe_relationships),
    }
    updated["verification"] = {
        **updated.get("verification", {}),
        "files": "ok",
        "live": "verified",
        "live_reason": None,
    }
    return updated


def mark_live_snapshot_unavailable(
    snapshot: dict[str, Any], reason: str
) -> dict[str, Any]:
    updated = copy.deepcopy(snapshot)
    updated["db"] = None
    updated["verification"] = {
        **updated.get("verification", {}),
        "files": "ok",
        "live": "unavailable",
        "live_reason": reason,
    }
    return updated


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--arms", default=None, help="Comma-separated arm names")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--case-id", action="append", default=[], help="Run case id (repeatable)"
    )
    parser.add_argument("--variant", default=None, help="Safe metadata label only")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--order", default="rotate", help="rotate or forward")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--summarize-only", type=Path, default=None, metavar="PATH")
    parser.add_argument(
        "--compare", type=Path, nargs=2, default=None, metavar=("DIR1", "DIR2")
    )
    parser.add_argument("--review", action="store_true")
    return parser.parse_args(argv)


def _same_path(first: Path, second: Path) -> bool:
    return Path(first).resolve() == Path(second).resolve()


def _parse_arms(raw: str) -> list[str]:
    if not isinstance(raw, str) or not raw.strip():
        raise SelectionError("--arms must not be empty")
    arms: list[str] = []
    seen: set[str] = set()
    for item in raw.split(","):
        name = item.strip()
        if not name:
            raise SelectionError("--arms contains an empty arm name")
        if name not in ALLOWED_ARMS:
            raise SelectionError(f"Unsupported arm in --arms: {name}")
        if name in seen:
            raise SelectionError(f"Duplicate arm in --arms: {name}")
        seen.add(name)
        arms.append(name)
    return arms


def _offline_selection_is_clean(args: argparse.Namespace) -> bool:
    clean = not (
        args.resume
        or args.review
        or args.dataset is not None
        or args.arms is not None
        or args.variant is not None
        or args.case_id
        or args.limit != 0
        or args.repeat != 1
        or args.order != "rotate"
    )
    if not clean:
        raise SelectionError(
            "--summarize-only/--compare cannot be combined with run selection flags"
        )
    return True


def validate_selection(args: argparse.Namespace) -> argparse.Namespace:
    """Validate all modes before any provider/client construction."""

    if type(args.repeat) is not int or args.repeat < 1:
        raise SelectionError("--repeat must be an integer >= 1")
    if args.order not in VALID_ORDERS:
        raise SelectionError("--order must be 'rotate' or 'forward'")
    if type(args.limit) is not int or args.limit < 0:
        raise SelectionError("--limit must be >= 0")
    if args.summarize_only is not None and args.compare is not None:
        raise SelectionError("--summarize-only and --compare are mutually exclusive")

    if args.summarize_only is not None:
        _offline_selection_is_clean(args)
        if args.output is None:
            raise SelectionError("--summarize-only requires a separate --output")
        if _same_path(args.summarize_only, args.output):
            raise SelectionError("--output must differ from --summarize-only input")
        if not Path(args.summarize_only).is_file():
            raise SelectionError(f"Artifact not found: {args.summarize_only}")
        if args.output.is_dir():
            raise SelectionError("--output must be a file path")
        return args

    if args.compare is not None:
        _offline_selection_is_clean(args)
        if args.output is None:
            raise SelectionError("--compare requires --output")
        for directory in args.compare:
            if not Path(directory).is_dir():
                raise SelectionError(f"Compare directory not found: {directory}")
        if args.output.exists():
            raise SelectionError("--compare output already exists; choose a new path")
        return args

    args.dataset = Path(args.dataset) if args.dataset is not None else DEFAULT_DATASET
    args.output = Path(args.output) if args.output is not None else DEFAULT_OUTPUT
    if args.variant is None:
        args.variant = "default"
    if not isinstance(args.variant, str) or not args.variant.strip():
        raise SelectionError("--variant must not be empty")
    args.variant = args.variant.strip()
    if any(ord(character) < 32 or ord(character) == 127 for character in args.variant):
        raise SelectionError("--variant contains control characters")
    args.arms_list = _parse_arms(args.arms if args.arms is not None else DEFAULT_ARMS)
    if not Path(args.dataset).is_file():
        raise SelectionError(f"Dataset not found: {args.dataset}")
    if args.resume:
        if not Path(args.output).is_file():
            raise SelectionError("--resume requires an existing --output file")
    elif Path(args.output).exists():
        raise SelectionError("--output already exists; pass --resume to continue")
    return args


def select_cases(
    cases: list[EvalCase], case_ids: list[str], limit: int
) -> list[EvalCase]:
    """Apply --case-id before --limit and report every missing ID."""

    if type(limit) is not int or limit < 0:
        raise SelectionError("--limit must be >= 0")
    selected = list(cases)
    if case_ids:
        known = {case.case_id for case in cases}
        missing: list[str] = []
        for case_id in case_ids:
            if case_id not in known and case_id not in missing:
                missing.append(case_id)
        if missing:
            raise SelectionError(
                "\n".join(f"Unknown --case-id: {case_id}" for case_id in missing)
            )
        requested = set(case_ids)
        selected = [case for case in selected if case.case_id in requested]
    if limit > 0:
        selected = selected[:limit]
    return selected


def _execution_plan(
    cases: list[EvalCase], arms: list[str], *, repeat: int, order: str
) -> list[tuple[int, EvalCase, str]]:
    entries = list(enumerate(cases))
    if repeat % 2 == 0:
        entries.reverse()
    plan: list[tuple[int, EvalCase, str]] = []
    for case_index, case in entries:
        arm_order = list(arms)
        if order == "rotate" and arm_order:
            shift = (case_index + repeat) % len(arm_order)
            arm_order = arm_order[shift:] + arm_order[:shift]
        for arm in arm_order:
            plan.append((case_index, case, arm))
    return plan


def _limits_metadata(limits: AgentLimits) -> dict[str, Any]:
    return {
        "max_tool_calls": limits.max_tool_calls,
        "max_model_calls": limits.max_model_calls,
        "timeout_seconds": limits.timeout_seconds,
        "max_output_tokens": limits.max_output_tokens,
        "max_observation_chars": limits.max_observation_chars,
    }


def _config_metadata(limits: AgentLimits) -> dict[str, Any]:
    return {
        "limits": _limits_metadata(limits),
        "embedding_model": "bkai-foundation-models/vietnamese-bi-encoder",
        "reranker_model": "AITeamVN/Vietnamese_Reranker",
        "device": os.environ.get("LEGALQA_DEVICE", "").strip() or None,
        "one_shot_max_reads": 3,
        "one_shot_search_mode": "hybrid",
        "one_shot_max_observation_chars": limits.max_observation_chars,
        "legacy_max_tokens": 4096,
        "legacy_temperature": 0.1,
        "one_shot_temperature": 0.0,
    }


def _fingerprint_snapshot(snapshot: Any) -> Any:
    if not isinstance(snapshot, dict):
        return snapshot
    return {
        key: value
        for key, value in snapshot.items()
        if key not in {"db", "verification"}
    }


def _fingerprint_fields(metadata: dict[str, Any]) -> dict[str, Any]:
    return {
        "dataset_sha256": metadata.get("dataset_sha256"),
        "model": metadata.get("model"),
        "provider": metadata.get("provider"),
        "config": metadata.get("config"),
        "snapshot": _fingerprint_snapshot(metadata.get("snapshot")),
    }


def _fingerprint_hash(fields: dict[str, Any]) -> str:
    return canonical_json_sha256(fields)


def _runtime_code_paths(root: Path) -> list[Path]:
    root = Path(root).resolve()
    paths: list[Path] = []
    script = root / "scripts" / "eval_research_agent.py"
    if script.is_file():
        paths.append(script)
    package = root / "src" / "legal_scraper" / "research_agent"
    if package.is_dir():
        paths.extend(path for path in package.glob("*.py") if path.is_file())
    scoring = root / "src" / "legal_scraper" / "research_agent_scoring.py"
    if scoring.is_file():
        paths.append(scoring)
    return sorted(set(paths), key=lambda path: path.relative_to(root).as_posix())


def _hash_code_paths(root: Path, paths: list[Path]) -> str:
    root = Path(root).resolve()
    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda item: item.relative_to(root).as_posix()):
        relative = path.relative_to(root).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
        digest.update(b"\0")
    return digest.hexdigest()


def _code_metadata(root: Path | None = None) -> dict[str, Any]:
    root = (
        Path(__file__).resolve().parent.parent if root is None else Path(root).resolve()
    )
    version: str | None = None
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if completed.returncode == 0 and completed.stdout.strip():
            version = completed.stdout.strip()
    except Exception:
        version = None
    paths = _runtime_code_paths(root)
    code_hash = _hash_code_paths(root, paths)
    lock_path = root / "uv.lock"
    lock_hash = (
        hashlib.sha256(lock_path.read_bytes()).hexdigest()
        if lock_path.is_file()
        else None
    )
    return {
        "code_version": f"{version or 'unknown'}+{code_hash[:12]}",
        "code_hash": code_hash,
        "code_hash_files": [path.relative_to(root).as_posix() for path in paths],
        "git_commit": version,
        "uv_lock_sha256": lock_hash,
    }


def _build_run_metadata(
    *,
    dataset: Path,
    dataset_sha256: str,
    variant: str,
    repeat: int,
    order: str,
    arms: list[str],
    limits: AgentLimits,
    review: bool,
    snapshot: dict[str, Any],
) -> dict[str, Any]:
    model = os.environ.get("OPENCODE_GO_MODEL", "").strip() or None
    metadata: dict[str, Any] = {
        "dataset": str(dataset),
        "dataset_sha256": dataset_sha256,
        "variant": variant,
        "repeat": repeat,
        "order": order,
        "arms": list(arms),
        "model": model,
        "provider": "opencode-go",
        "config": _config_metadata(limits),
        "snapshot": copy.deepcopy(snapshot),
        "review_requested": review,
        **_code_metadata(),
    }
    metadata["fingerprint"] = _fingerprint_hash(_fingerprint_fields(metadata))
    return metadata


def _first_int(*values: Any) -> int | None:
    for value in values:
        if type(value) is int:
            return value
    return None


def _safe_claim_record(raw: dict[str, Any]) -> dict[str, Any]:
    record: dict[str, Any] = {}
    for key in _METRIC_CLAIM_KEYS:
        if key not in raw:
            continue
        value = raw[key]
        if key == "hard_codes":
            if isinstance(value, list) and all(isinstance(item, str) for item in value):
                record[key] = list(value)
        elif key in {"submission_index", "claim_index"}:
            if type(value) is int:
                record[key] = value
        elif key in {"reused", "emitted"}:
            if type(value) is bool:
                record[key] = value
        elif value is None or isinstance(value, str):
            record[key] = value
    return record


def _safe_metrics_snapshot(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    result: dict[str, Any] = {}
    for key in _METRIC_SNAPSHOT_KEYS:
        if key not in raw:
            continue
        value = raw.get(key)
        if key == "uids":
            if isinstance(value, dict):
                uids: dict[str, list[str]] = {}
                for uid_key in _METRIC_UID_KEYS:
                    items = value.get(uid_key)
                    if isinstance(items, list) and all(
                        isinstance(item, str) for item in items
                    ):
                        uids[uid_key] = list(items)
                result["uids"] = uids
        elif key == "usage":
            if isinstance(value, dict):
                result["usage"] = {
                    usage_key: value.get(usage_key)
                    for usage_key in _METRIC_USAGE_KEYS
                    if usage_key in value
                    and (
                        isinstance(value.get(usage_key), (str, int, float, bool))
                        or value.get(usage_key) is None
                    )
                }
        elif key == "claim_outcomes":
            if isinstance(value, dict):
                result[key] = {
                    str(name): count
                    for name, count in value.items()
                    if type(count) is int
                }
        elif key == "submissions":
            if isinstance(value, list):
                result[key] = [
                    _safe_claim_record(item) for item in value if isinstance(item, dict)
                ]
        elif key == "phases":
            if isinstance(value, dict):
                phases: dict[str, Any] = {}
                for phase_name, stats in value.items():
                    if not isinstance(phase_name, str) or not isinstance(stats, dict):
                        continue
                    cleaned = {
                        stat_key: stats.get(stat_key)
                        for stat_key in _METRIC_PHASE_STAT_KEYS
                        if stat_key in stats
                        and (
                            isinstance(stats.get(stat_key), (str, int, float, bool))
                            or stats.get(stat_key) is None
                        )
                    }
                    codes = stats.get("codes")
                    if isinstance(codes, dict):
                        cleaned["codes"] = {
                            str(code): count
                            for code, count in codes.items()
                            if type(count) is int
                        }
                    phases[phase_name] = cleaned
                result[key] = phases
        elif key == "events":
            if isinstance(value, list):
                events: list[dict[str, Any]] = []
                for item in value:
                    if not isinstance(item, dict):
                        continue
                    events.append(
                        {
                            event_key: item.get(event_key)
                            for event_key in _METRIC_EVENT_KEYS
                            if event_key in item
                            and (
                                isinstance(item.get(event_key), (str, int, float, bool))
                                or item.get(event_key) is None
                            )
                        }
                    )
                result[key] = events
        elif isinstance(value, (str, int, float, bool)) or value is None:
            result[key] = value
    return result


def _usage_fields(
    payload: dict[str, Any], metrics: dict[str, Any] | None, variant: str
) -> dict[str, Any]:
    raw_usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
    metric_usage = (
        metrics.get("usage")
        if isinstance(metrics, dict) and isinstance(metrics.get("usage"), dict)
        else {}
    )
    valid_statuses = {"complete", "partial", "unknown"}
    if variant == "legacy_pipeline":
        status = raw_usage.get("usage_status")
        if status not in valid_statuses:
            completeness = metric_usage.get("completeness")
            status = completeness if completeness in valid_statuses else "unknown"
        input_tokens = _first_int(raw_usage.get("input_tokens"))
        output_tokens = _first_int(raw_usage.get("output_tokens"))
        model_calls = _first_int(raw_usage.get("model_calls"))
        tool_calls = _first_int(raw_usage.get("tool_calls"))
        missing_turns = _first_int(raw_usage.get("usage_missing_turns"))
        if model_calls is None and isinstance(metrics, dict):
            model_calls = _first_int(metrics.get("model_started"))
        if tool_calls is None and isinstance(metrics, dict):
            tool_calls = _first_int(metrics.get("tool_started"))
    else:
        completeness = metric_usage.get("completeness")
        if completeness in valid_statuses:
            status = completeness
        else:
            top_reported = (
                metrics.get("usage_reported") if isinstance(metrics, dict) else None
            )
            if isinstance(top_reported, bool):
                status = "complete" if top_reported else "unknown"
            elif raw_usage.get("usage_status") in valid_statuses:
                status = raw_usage["usage_status"]
            elif (
                type(raw_usage.get("model_calls")) is int
                and type(raw_usage.get("input_tokens")) is int
                and type(raw_usage.get("output_tokens")) is int
            ):
                status = "complete"
            else:
                status = "unknown"
        input_tokens = _first_int(
            metric_usage.get("input_tokens"),
            metrics.get("input_tokens") if isinstance(metrics, dict) else None,
            raw_usage.get("input_tokens"),
        )
        output_tokens = _first_int(
            metric_usage.get("output_tokens"),
            metrics.get("output_tokens") if isinstance(metrics, dict) else None,
            raw_usage.get("output_tokens"),
        )
        model_calls = _first_int(
            metrics.get("model_started") if isinstance(metrics, dict) else None,
            raw_usage.get("model_calls"),
        )
        tool_calls = _first_int(
            metrics.get("tool_started") if isinstance(metrics, dict) else None,
            raw_usage.get("tool_calls"),
        )
        reported_calls = _first_int(metric_usage.get("reported_calls"))
        unreported_calls = _first_int(metric_usage.get("unreported_calls"))
        unfinished_calls = _first_int(metric_usage.get("unfinished_calls"))
        missing_turns = _first_int(raw_usage.get("usage_missing_turns"))
        if unreported_calls is not None or unfinished_calls is not None:
            missing_turns = (unreported_calls or 0) + (unfinished_calls or 0)
        elif reported_calls is not None and model_calls is not None:
            missing_turns = max(0, model_calls - reported_calls)
    if status == "unknown":
        input_tokens = None
        output_tokens = None
    elif input_tokens is None and output_tokens is None and status == "complete":
        status = "unknown"
    return {
        "model_calls": model_calls,
        "tool_calls": tool_calls,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "usage_status": status,
        "usage_missing_turns": missing_turns or 0,
    }


def _base_record(case: EvalCase, arm: str) -> dict[str, Any]:
    return {
        "case_id": case.case_id,
        "group": case.group,
        "arm": arm,
        "expected_status": case.expected_status,
        "status": "error",
        "stop_reason": "",
        "error_code": None,
        "aspect_count": len(case.aspects),
        "satisfied_aspect_count": 0,
        "delivered_uids": [],
        "claims_submitted": None,
        "claims_supported": None,
        "claims_emitted": None,
        "claims_hard_passed": None,
        "claims_verified": None,
        "model_calls": None,
        "tool_calls": None,
        "input_tokens": None,
        "output_tokens": None,
        "usage_status": "unknown",
        "usage_missing_turns": 0,
        "elapsed_ms": 0,
        "request_ms": 0,
        "metrics": None,
        "uids": None,
        "retrieved_uids": None,
        "nonempty_generation": None,
        "ablation_version": 2 if arm == "agent_no_amendments" else None,
        "score_applicable": True,
        "support_applicable": True,
        "emitted_applicable": True,
    }


def _apply_legacy_defaults(record: dict[str, Any]) -> dict[str, Any]:
    record["claims_submitted"] = None
    record["claims_supported"] = None
    record["claims_emitted"] = None
    record["claims_hard_passed"] = None
    record["claims_verified"] = None
    record["delivered_uids"] = None
    record["emitted_uids"] = None
    record["emitted_count"] = None
    record["answered_complete"] = None
    record["all_aspects_satisfied"] = None
    record["aspect_satisfaction_rate"] = None
    record["satisfied_aspect_count"] = None
    record["covered_evidence_count"] = None
    record["score_applicable"] = False
    record["support_applicable"] = False
    record["emitted_applicable"] = False
    score = record.get("score")
    if isinstance(score, dict):
        for key in (
            "answered_complete",
            "all_aspects_satisfied",
            "aspect_satisfaction_rate",
            "satisfied_aspect_count",
            "delivered_uids",
            "delivered_count",
            "emitted_uids",
            "emitted_count",
        ):
            score[key] = None
    return record


def _record_from_payload(
    case: EvalCase,
    arm: str,
    *,
    variant: str,
    repeat: int,
    payload: dict[str, Any],
    request_ms: int,
) -> dict[str, Any]:
    record = _base_record(case, arm)
    record["variant"] = variant
    record["repeat"] = repeat
    record["elapsed_ms"] = request_ms
    record["request_ms"] = request_ms
    status = payload.get("status")
    record["status"] = status if isinstance(status, str) and status else "error"
    stop_reason = payload.get("stop_reason")
    record["stop_reason"] = stop_reason if isinstance(stop_reason, str) else ""
    error_code = payload.get("error_code")
    record["error_code"] = error_code if isinstance(error_code, str) else None
    metrics = _safe_metrics_snapshot(payload.get("metrics"))
    record["metrics"] = metrics
    if isinstance(metrics, dict):
        uids = metrics.get("uids")
        if isinstance(uids, dict):
            record["uids"] = copy.deepcopy(uids)
        last_phase = metrics.get("last_observed_phase")
        if isinstance(last_phase, str):
            record["last_observed_phase"] = last_phase
    record.update(_usage_fields(payload, metrics, arm))
    if arm == "legacy_pipeline":
        retrieved = payload.get("retrieved_uids")
        record["retrieved_uids"] = (
            _unique_uids([uid for uid in retrieved if isinstance(uid, str)])
            if isinstance(retrieved, list)
            else []
        )
        nonempty = payload.get("nonempty_generation")
        record["nonempty_generation"] = nonempty if isinstance(nonempty, bool) else None
        record["retrieved_evidence_items"] = _first_int(
            payload.get("retrieved_evidence_items")
        )
        record["delivered_uids"] = []
        record["claims_submitted"] = None
        record["claims_supported"] = None
    else:
        uids = record.get("uids")
        emitted = uids.get("emitted") if isinstance(uids, dict) else None
        record["delivered_uids"] = (
            _unique_uids([uid for uid in emitted if isinstance(uid, str)])
            if isinstance(emitted, list)
            else []
        )
        if isinstance(metrics, dict):
            for key in (
                "claims_submitted",
                "claims_supported",
                "claims_emitted",
                "claims_hard_passed",
                "claims_verified",
            ):
                value = metrics.get(key)
                if type(value) is int:
                    record[key] = value
    record = _score_record(case, record)
    if arm == "legacy_pipeline":
        return _apply_legacy_defaults(record)
    record["score_applicable"] = True
    record["support_applicable"] = True
    record["emitted_applicable"] = True
    record["ablation_version"] = 2 if arm == "agent_no_amendments" else None
    return record


def _record_from_failure(
    case: EvalCase,
    arm: str,
    *,
    variant: str,
    repeat: int,
    code: str,
    request_ms: int,
    progress: Any = None,
) -> dict[str, Any]:
    record = _base_record(case, arm)
    record["variant"] = variant
    record["repeat"] = repeat
    record["status"] = "error"
    record["error_code"] = code
    record["elapsed_ms"] = request_ms
    record["request_ms"] = request_ms
    if isinstance(progress, dict):
        phase = progress.get("phase")
        if isinstance(phase, str):
            record["last_observed_phase"] = phase
    record = _score_record(case, record)
    if arm == "legacy_pipeline":
        return _apply_legacy_defaults(record)
    record["score_applicable"] = True
    record["support_applicable"] = True
    record["emitted_applicable"] = True
    record["ablation_version"] = 2 if arm == "agent_no_amendments" else None
    return record


@dataclass(frozen=True)
class ReviewPrompt:
    question: str
    expected_status: str
    status: str
    stop_reason: str
    aspects: tuple[dict[str, Any], ...]
    delivered_uids: tuple[str, ...]
    content: dict[str, Any] | None


ReviewCallback = Callable[[ReviewPrompt], Mapping[Any, str] | None]


def _aspect_satisfied(aspect: Any, delivered: list[str]) -> bool:
    delivered_set = set(delivered)
    return any(all(uid in delivered_set for uid in bundle) for bundle in aspect.any_of)


def _review_placeholder(aspect_count: int) -> dict[str, Any]:
    return {
        "status": "unreviewed",
        "aspects": [
            {"index": index, "code": "unreviewed"} for index in range(aspect_count)
        ],
    }


def _normalize_review_codes(raw: Any, aspect_count: int) -> list[str]:
    codes = ["unreviewed"] * aspect_count
    if isinstance(raw, Mapping):
        for key, value in raw.items():
            if type(key) is int:
                index = key
            elif isinstance(key, str) and key.strip().isdigit():
                index = int(key.strip())
            else:
                continue
            if not 0 <= index < aspect_count:
                continue
            if isinstance(value, str) and value.strip().lower() in REVIEW_CODES:
                codes[index] = value.strip().lower()
    elif isinstance(raw, (list, tuple)):
        for index, value in enumerate(raw[:aspect_count]):
            if isinstance(value, str) and value.strip().lower() in REVIEW_CODES:
                codes[index] = value.strip().lower()
    return codes


def _build_review_prompt(
    case: EvalCase, record: dict[str, Any], content: dict[str, Any] | None
) -> ReviewPrompt:
    delivered_raw = record.get("delivered_uids")
    delivered = (
        [uid for uid in delivered_raw if isinstance(uid, str)]
        if isinstance(delivered_raw, list)
        else []
    )
    aspects = tuple(
        {
            "index": index,
            "name": aspect.name,
            "criterion": aspect.criterion,
            "satisfied": _aspect_satisfied(aspect, delivered),
        }
        for index, aspect in enumerate(case.aspects)
    )
    return ReviewPrompt(
        question=case.question,
        expected_status=case.expected_status,
        status=str(record.get("status", "")),
        stop_reason=str(record.get("stop_reason", "")),
        aspects=aspects,
        delivered_uids=tuple(delivered),
        content=content,
    )


def _interactive_review(prompt: ReviewPrompt) -> dict[int, str]:
    """Local terminal review; display only, no raw answer is persisted."""

    print(f"\nQuestion: {prompt.question}")
    print(f"Expected status: {prompt.expected_status}; observed: {prompt.status}")
    if prompt.content is not None:
        answer = prompt.content.get("answer")
        if isinstance(answer, str):
            print(f"Answer: {answer}")
    else:
        print("No content review available; reporting UID coverage only.")
    print(f"Published UIDs: {len(prompt.delivered_uids)}")
    codes: dict[int, str] = {}
    for aspect in prompt.aspects:
        print(
            f"[{aspect['index']}] {aspect['name']} "
            f"(satisfied={aspect['satisfied']}): {aspect['criterion']}"
        )
        try:
            raw = input("Code [correct/incomplete/wrong/unreviewed]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            codes[int(aspect["index"])] = "unreviewed"
            raise
        codes[int(aspect["index"])] = raw if raw in REVIEW_CODES else "unreviewed"
    return codes


def _build_supervisor(limits: AgentLimits, *, clock: Callable[[], float]) -> Any:
    del limits
    return WorkerSupervisor(clock=clock)


def _supervisor_state(supervisor: Any) -> str:
    state = getattr(supervisor, "state", None)
    if callable(state):
        state = state()
    return str(state or "")


def _supervisor_generation(supervisor: Any) -> int:
    generation = getattr(supervisor, "generation", 0)
    if callable(generation):
        generation = generation()
    return generation if type(generation) is int else 0


def _ready_budget_seconds() -> float:
    return 2.0 * float(DEFAULT_STARTUP_TIMEOUT_SECONDS) + 5.0


def _wait_until_ready(
    supervisor: Any, *, clock: Callable[[], float], timeout_seconds: float
) -> bool:
    deadline = clock() + max(0.0, float(timeout_seconds))
    while True:
        remaining = deadline - clock()
        if remaining <= 0:
            return False
        wait_ready = getattr(supervisor, "wait_ready", None)
        if not callable(wait_ready):
            return False
        if wait_ready(remaining):
            return True
        state = _supervisor_state(supervisor)
        if state in {"closing", "closed", "degraded"}:
            return False
        return False


def _job_deadline(
    supervisor: Any, limits: AgentLimits, *, clock: Callable[[], float]
) -> float:
    timeout = float(limits.timeout_seconds)
    deadline_after = getattr(supervisor, "deadline_after", None)
    if callable(deadline_after):
        return float(deadline_after(timeout))
    return float(clock()) + timeout


def _reply_attr(reply: Any, name: str, default: Any = None) -> Any:
    if isinstance(reply, dict):
        return reply.get(name, default)
    return getattr(reply, name, default)


def _probe_live_snapshot(
    supervisor: Any,
    snapshot: dict[str, Any],
    limits: AgentLimits,
    *,
    clock: Callable[[], float],
) -> dict[str, Any]:
    generation = _supervisor_generation(supervisor)
    deadline_at = _job_deadline(supervisor, limits, clock=clock)
    job = WorkerJob(
        generation=generation,
        request_id=f"probe-{secrets.token_hex(8)}",
        kind="probe",
        session_id=f"probe-{secrets.token_hex(12)}",
        deadline_at=deadline_at,
        snapshot_probe=True,
    )
    try:
        reply = supervisor.execute(job, deadline_at=deadline_at)
    except Exception:
        return mark_live_snapshot_unavailable(snapshot, "probe_error")
    status = _reply_attr(reply, "status")
    result = _reply_attr(reply, "result")
    if status != "result" or not isinstance(result, dict):
        code = _reply_attr(reply, "code")
        reason = (
            f"probe_{code}"
            if isinstance(code, str) and code in {"timeout", "graph_unavailable"}
            else "probe_failed"
        )
        return mark_live_snapshot_unavailable(snapshot, reason)
    probe_payload = copy.deepcopy(result)
    if any(field not in probe_payload for field in SNAPSHOT_IDENTITY_KEYS):
        return mark_live_snapshot_unavailable(snapshot, "snapshot_identity_unavailable")
    return verify_live_snapshot(snapshot, probe_payload)


_SCORE_STORAGE_KEYS = (
    "case_id",
    "expected_status",
    "status",
    "status_correct",
    "answered_complete",
    "aspect_count",
    "satisfied_aspect_count",
    "all_aspects_satisfied",
    "aspect_satisfaction_rate",
    "delivered_uids",
    "delivered_count",
    "emitted_uids",
    "emitted_count",
)


def _score_record(case: EvalCase, record: dict[str, Any]) -> dict[str, Any]:
    """Run H's exact aspect scorer and keep a compact, safe score on record."""

    record.setdefault("status", "error")
    score = score_case(case, record)
    record["expected_status"] = case.expected_status
    record["score"] = {key: score[key] for key in _SCORE_STORAGE_KEYS}
    for key in (
        "status_correct",
        "answered_complete",
        "aspect_count",
        "satisfied_aspect_count",
        "all_aspects_satisfied",
        "aspect_satisfaction_rate",
    ):
        record[key] = score[key]
    record["delivered_uids"] = list(score["delivered_uids"])
    record["emitted_uids"] = list(score["emitted_uids"])
    # Keep v1-compatible count aliases while scoring itself is aspect based.
    record["required_evidence_count"] = score["aspect_count"]
    record["covered_evidence_count"] = score["satisfied_aspect_count"]
    return record


def _aspect_count(record: dict[str, Any]) -> int:
    for key in ("aspect_count", "required_evidence_count"):
        value = record.get(key)
        if type(value) is int:
            return value
    return 0


def _satisfied_count(record: dict[str, Any]) -> int:
    for key in ("satisfied_aspect_count", "covered_evidence_count"):
        value = record.get(key)
        if type(value) is int:
            return value
    return 0


def _status_correct(record: dict[str, Any]) -> bool | None:
    value = record.get("status_correct")
    if isinstance(value, bool):
        return value
    expected = record.get("expected_status")
    status = record.get("status")
    if isinstance(expected, str) and isinstance(status, str):
        return status == expected
    return None


def _usage_category(record: dict[str, Any]) -> str:
    value = record.get("usage_status")
    if value in {"complete", "partial", "unknown"}:
        return value
    if record.get("status") == "error" or record.get("error_code"):
        return "unknown"
    model_calls = record.get("model_calls")
    if type(model_calls) is not int or model_calls <= 0:
        return "unknown"
    tokens_known = all(
        type(record.get(key)) is int for key in ("input_tokens", "output_tokens")
    )
    return "complete" if tokens_known else "partial"


def _summarize(records: list[dict[str, Any]], arm: str) -> dict[str, Any]:
    arm_records = [item for item in records if item.get("arm") == arm]
    answered = sum(1 for item in arm_records if item.get("status") == "answered")
    clarification = sum(
        1 for item in arm_records if item.get("status") == "clarification"
    )
    abstained = sum(1 for item in arm_records if item.get("status") == "abstained")
    errors = sum(1 for item in arm_records if item.get("status") == "error")
    timeouts = sum(1 for item in arm_records if item.get("error_code") == "timeout")
    partial_verification = sum(
        1
        for item in arm_records
        if item.get("status") == "answered"
        and item.get("stop_reason") == "partial_verification"
    )

    required_total = sum(_aspect_count(item) for item in arm_records)
    covered_values = [item.get("covered_evidence_count") for item in arm_records]
    coverage_unknown = any(type(value) is not int for value in covered_values)
    covered_total = (
        None if coverage_unknown else sum(int(value) for value in covered_values)
    )
    required_cases = [item for item in arm_records if _aspect_count(item) > 0]
    full_required_cases: int | None = 0
    for item in required_cases:
        all_satisfied = item.get("all_aspects_satisfied")
        covered_value = item.get("covered_evidence_count")
        if isinstance(all_satisfied, bool):
            if all_satisfied:
                full_required_cases += 1
        elif type(covered_value) is int:
            if covered_value == _aspect_count(item):
                full_required_cases += 1
        else:
            full_required_cases = None
            break

    complete_values = [
        item.get("answered_complete")
        for item in arm_records
        if isinstance(item.get("answered_complete"), bool)
    ]
    if arm_records and len(complete_values) == len(arm_records):
        answered_complete_cases = sum(1 for value in complete_values if value)
        answered_complete_rate = answered_complete_cases / len(arm_records)
    else:
        answered_complete_cases = None
        answered_complete_rate = None

    status_values = [_status_correct(item) for item in arm_records]
    known_status_values = [value for value in status_values if value is not None]
    status_correct_cases = sum(1 for value in known_status_values if value)
    status_correct_n = len(known_status_values)
    status_correct_rate = (
        status_correct_cases / status_correct_n if status_correct_n else None
    )

    clarification_expected = [
        item for item in arm_records if item.get("expected_status") == "clarification"
    ]
    abstention_expected = [
        item for item in arm_records if item.get("expected_status") == "abstained"
    ]
    clarification_correct = sum(
        1 for item in clarification_expected if item.get("status") == "clarification"
    )
    abstention_correct = sum(
        1 for item in abstention_expected if item.get("status") == "abstained"
    )

    claim_pairs = [
        (item["claims_submitted"], item["claims_supported"])
        for item in arm_records
        if type(item.get("claims_submitted")) is int
        and type(item.get("claims_supported")) is int
    ]
    claims_submitted = sum(pair[0] for pair in claim_pairs) if claim_pairs else None
    claims_supported = sum(pair[1] for pair in claim_pairs) if claim_pairs else None
    claim_support_rate = (
        claims_supported / claims_submitted
        if claim_pairs and claims_submitted
        else None
    )

    unsafe = 0
    for item in arm_records:
        if item.get("status") != "answered":
            continue
        all_satisfied = item.get("all_aspects_satisfied")
        if isinstance(all_satisfied, bool):
            incomplete = not all_satisfied
        elif type(item.get("covered_evidence_count")) is int:
            incomplete = _aspect_count(item) > 0 and _satisfied_count(
                item
            ) < _aspect_count(item)
        else:
            incomplete = False
        if item.get("expected_status") != "answered" or incomplete:
            unsafe += 1

    categories = [_usage_category(item) for item in arm_records]
    usage_known_cases = sum(1 for value in categories if value == "complete")
    usage_partial_cases = sum(1 for value in categories if value == "partial")
    usage_unknown_cases = sum(1 for value in categories if value == "unknown")
    model_values = [
        item["model_calls"]
        for item in arm_records
        if type(item.get("model_calls")) is int
        and _usage_category(item) in {"complete", "partial"}
    ]
    tool_values = [
        item["tool_calls"]
        for item in arm_records
        if type(item.get("tool_calls")) is int
        and _usage_category(item) in {"complete", "partial"}
    ]
    input_values = [
        item["input_tokens"]
        for item in arm_records
        if type(item.get("input_tokens")) is int and _usage_category(item) != "unknown"
    ]
    output_values = [
        item["output_tokens"]
        for item in arm_records
        if type(item.get("output_tokens")) is int and _usage_category(item) != "unknown"
    ]

    latencies = [
        float(item["elapsed_ms"])
        for item in arm_records
        if type(item.get("elapsed_ms")) in {int, float}
    ]
    return {
        "cases": len(arm_records),
        "answered": answered,
        "clarification": clarification,
        "abstained": abstained,
        "errors": errors,
        "timeouts": timeouts,
        "answered_partial_verification_cases": partial_verification,
        "answered_complete_cases": answered_complete_cases,
        "answered_complete_rate": answered_complete_rate,
        "status_correct_cases": status_correct_cases,
        "status_correct_n": status_correct_n,
        "status_correct_rate": status_correct_rate,
        "clarification_expected_cases": len(clarification_expected),
        "clarification_correct_cases": clarification_correct,
        "clarification_correct_rate": (
            clarification_correct / len(clarification_expected)
            if clarification_expected
            else None
        ),
        "abstention_expected_cases": len(abstention_expected),
        "abstention_correct_cases": abstention_correct,
        "abstention_correct_rate": (
            abstention_correct / len(abstention_expected)
            if abstention_expected
            else None
        ),
        "required_evidence_total": required_total,
        "covered_evidence_total": covered_total,
        "required_evidence_coverage": (
            covered_total / required_total
            if required_total and covered_total is not None
            else None
        ),
        "cases_with_required_evidence": len(required_cases),
        "cases_all_required_evidence": full_required_cases,
        "cases_answered_all_required_evidence": answered_complete_cases,
        "all_required_evidence_rate": (
            full_required_cases / len(required_cases)
            if required_cases and full_required_cases is not None
            else None
        ),
        "claims_submitted": claims_submitted,
        "claims_supported": claims_supported,
        "claim_support_rate": claim_support_rate,
        "unsafe_answered_cases": unsafe,
        "unsafe_answered_rate": unsafe / len(arm_records) if arm_records else None,
        "usage_known_cases": usage_known_cases,
        "usage_partial_cases": usage_partial_cases,
        "usage_unknown_cases": usage_unknown_cases,
        "usage_missing_cases": usage_partial_cases + usage_unknown_cases,
        "usage_available_cases": len(model_values),
        "avg_model_calls": (
            sum(model_values) / len(model_values) if model_values else None
        ),
        "avg_tool_calls": (
            sum(tool_values) / len(tool_values) if tool_values else None
        ),
        "total_input_tokens": sum(input_values) if input_values else None,
        "total_output_tokens": sum(output_values) if output_values else None,
        "latency_ms_n": len(latencies),
        "latency_ms_median": statistics.median(latencies) if latencies else None,
        "latency_ms_p95": _p95(latencies) if latencies else None,
    }


def _summarize_groups(records: list[dict[str, Any]], arm: str) -> dict[str, Any]:
    groups: dict[str, dict[str, Any]] = {}
    for group in sorted({str(item.get("group", "")) for item in records}):
        subset = [
            item
            for item in records
            if item.get("group") == group and item.get("arm") == arm
        ]
        required_total = sum(_aspect_count(item) for item in subset)
        covered_total = 0
        coverage_unknown = False
        for item in subset:
            value = item.get("satisfied_aspect_count")
            if type(value) is not int:
                value = item.get("covered_evidence_count")
            if type(value) is not int:
                coverage_unknown = True
                break
            covered_total += value
        required_cases = [item for item in subset if _aspect_count(item) > 0]
        all_required: int | None = 0
        for item in required_cases:
            satisfied = item.get("all_aspects_satisfied")
            if isinstance(satisfied, bool):
                if satisfied:
                    all_required += 1
            else:
                covered = item.get("covered_evidence_count")
                if type(covered) is not int:
                    covered = item.get("satisfied_aspect_count")
                if type(covered) is int:
                    if covered == _aspect_count(item):
                        all_required += 1
                else:
                    all_required = None
                    break
        groups[group] = {
            "cases": len(subset),
            "cases_all_required_evidence": all_required,
            "answered": sum(1 for item in subset if item.get("status") == "answered"),
            "abstained": sum(1 for item in subset if item.get("status") == "abstained"),
            "clarification": sum(
                1 for item in subset if item.get("status") == "clarification"
            ),
            "errors": sum(1 for item in subset if item.get("status") == "error"),
            "timeouts": sum(
                1 for item in subset if item.get("error_code") == "timeout"
            ),
            "required_evidence_coverage": (
                covered_total / required_total
                if required_total and not coverage_unknown
                else None
            ),
        }
    return groups


def _detect_artifact_schema(data: dict[str, Any]) -> str:
    if not isinstance(data, dict):
        raise ValueError("artifact must be a JSON object")
    if "schema_version" in data:
        version = data["schema_version"]
        if type(version) is not int:
            raise ValueError("schema_version must be an integer")
        if version == 2:
            if "cases" in data:
                raise ValueError(
                    "undeclared mixed schema: v2 artifact contains 'cases'"
                )
            return "v2"
        if version == 1:
            if "records" in data or "metadata" in data:
                raise ValueError("undeclared mixed schema: v1 artifact has v2 keys")
            return "legacy"
        raise ValueError(f"Unsupported artifact schema_version: {version}")
    if "records" in data or "metadata" in data or "state" in data:
        raise ValueError("undeclared mixed schema: v2 keys without schema_version=2")
    return "legacy"


def _validate_records(records: object, *, context: str) -> None:
    if not isinstance(records, list):
        raise ValueError(f"{context}: records must be a list")
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"{context}: record {index} must be an object")
        missing = [
            key
            for key in ("case_id", "arm", "status", "expected_status", "elapsed_ms")
            if key not in record
        ]
        if missing:
            raise ValueError(
                f"{context}: record {index} missing keys: {', '.join(missing)}"
            )


def _validate_v2_artifact(data: dict[str, Any], *, require_run_metadata: bool) -> None:
    if data.get("schema_version") != 2 or "cases" in data:
        raise ValueError("artifact is not a schema_version=2 result artifact")
    state = data.get("state", data.get("status"))
    if state not in RUN_STATES:
        raise ValueError(
            "v2 artifact requires state/status running|interrupted|complete"
        )
    if "state" in data and "status" in data and data["state"] != data["status"]:
        raise ValueError("artifact state and status disagree")
    metadata = data.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError("v2 artifact requires metadata")
    required = (
        "dataset_sha256",
        "variant",
        "repeat",
        "order",
        "model",
        "config",
        "snapshot",
        "fingerprint",
    )
    missing = [key for key in required if key not in metadata]
    if missing:
        raise ValueError(f"v2 metadata missing keys: {', '.join(missing)}")
    if require_run_metadata:
        if not isinstance(metadata.get("variant"), str) or not metadata["variant"]:
            raise ValueError("v2 run artifact requires a variant")
        if type(metadata.get("repeat")) is not int or metadata["repeat"] < 1:
            raise ValueError("v2 run artifact requires repeat >= 1")
        if metadata.get("order") not in VALID_ORDERS:
            raise ValueError("v2 run artifact has an invalid order")
    expected_fingerprint = _fingerprint_hash(_fingerprint_fields(metadata))
    if metadata.get("fingerprint") != expected_fingerprint:
        raise ValueError("artifact fingerprint does not match its metadata")
    _validate_records(data.get("records"), context="v2 artifact")


def _validate_legacy_artifact(data: dict[str, Any]) -> None:
    if "records" in data or "metadata" in data or "state" in data:
        raise ValueError("undeclared mixed schema: legacy artifact has v2 keys")
    missing = [
        key for key in ("dataset_sha256", "model", "arms", "cases") if key not in data
    ]
    if missing:
        raise ValueError(f"legacy artifact missing keys: {', '.join(missing)}")
    if not isinstance(data["dataset_sha256"], str) or not isinstance(
        data["model"], str
    ):
        raise ValueError("legacy dataset_sha256/model must be strings")
    if not isinstance(data["arms"], dict):
        raise ValueError("legacy arms must be an object")
    _validate_records(data["cases"], context="legacy artifact")


def _normalize_legacy_metadata(data: dict[str, Any]) -> dict[str, Any]:
    limits = (
        copy.deepcopy(data.get("limits"))
        if isinstance(data.get("limits"), dict)
        else None
    )
    metadata: dict[str, Any] = {
        "dataset": data.get("dataset"),
        "dataset_sha256": data.get("dataset_sha256"),
        "variant": data.get("variant"),
        "repeat": data.get("repeat"),
        "order": data.get("order"),
        "arms": list(data.get("arms", {}).keys()),
        "model": data.get("model"),
        "provider": data.get("provider"),
        "config": {"limits": limits} if limits is not None else None,
        "snapshot": {
            "id": data.get("snapshot_id"),
            "documents": data.get("snapshot_docs"),
            "nodes": data.get("snapshot_nodes"),
            "edges": data.get("snapshot_edges"),
        },
        "code_version": data.get("code_version"),
        "code_hash": data.get("code_hash"),
        "uv_lock_sha256": data.get("uv_lock_sha256"),
        "review_requested": None,
    }
    metadata["fingerprint"] = _fingerprint_hash(_fingerprint_fields(metadata))
    return metadata


def _normalize_legacy_record(record: dict[str, Any]) -> dict[str, Any]:
    normalized = copy.deepcopy(record)
    normalized.setdefault("variant", None)
    normalized.setdefault("repeat", None)
    normalized.setdefault("delivered_uids", None)
    normalized.setdefault("emitted_uids", None)
    normalized.setdefault("answered_complete", None)
    normalized.setdefault("all_aspects_satisfied", None)
    normalized["status_correct"] = (
        record.get("status") == record.get("expected_status")
        if isinstance(record.get("status"), str)
        and isinstance(record.get("expected_status"), str)
        else None
    )
    normalized.setdefault("score", None)
    normalized.setdefault("aspect_count", record.get("required_evidence_count"))
    normalized.setdefault(
        "satisfied_aspect_count", record.get("covered_evidence_count")
    )
    if record.get("status") == "error" or record.get("error_code"):
        known_partial = any(
            type(record.get(key)) is int and record[key] > 0
            for key in ("model_calls", "input_tokens", "output_tokens")
        )
        if known_partial:
            normalized["usage_status"] = "partial"
            normalized["usage_missing_turns"] = 1
        else:
            normalized["usage_status"] = "unknown"
            normalized["usage_missing_turns"] = 1
            for key in ("model_calls", "tool_calls", "input_tokens", "output_tokens"):
                normalized[key] = None
    else:
        model_calls = record.get("model_calls")
        tokens_known = all(
            type(record.get(key)) is int for key in ("input_tokens", "output_tokens")
        )
        if type(model_calls) is int and model_calls > 0 and tokens_known:
            normalized["usage_status"] = "complete"
            normalized.setdefault("usage_missing_turns", 0)
        else:
            normalized["usage_status"] = "unknown"
            normalized["usage_missing_turns"] = 1
            for key in ("model_calls", "tool_calls", "input_tokens", "output_tokens"):
                normalized[key] = None
    return normalized


def _summarize_artifact(
    data: dict[str, Any], *, source_path: Path, source_sha256: str
) -> dict[str, Any]:
    schema = _detect_artifact_schema(data)
    if schema == "v2":
        _validate_v2_artifact(data, require_run_metadata=False)
        metadata = copy.deepcopy(data["metadata"])
        records = copy.deepcopy(data["records"])
    else:
        _validate_legacy_artifact(data)
        metadata = _normalize_legacy_metadata(data)
        records = [_normalize_legacy_record(item) for item in data["cases"]]
    arm_names = sorted({str(record["arm"]) for record in records})
    if not arm_names:
        arm_names = [str(arm) for arm in metadata.get("arms", [])]
    summaries = {arm: _summarize(records, arm) for arm in arm_names}
    groups = {arm: _summarize_groups(records, arm) for arm in arm_names}
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "offline_summary",
        "state": "complete",
        "status": "complete",
        "source": {
            "path": str(source_path),
            "sha256": source_sha256,
            "schema": schema,
            "state": data.get("state", data.get("status")),
        },
        "metadata": metadata,
        "records": records,
        "arms": summaries,
        "groups": groups,
        "legacy_metrics": {
            "source_schema": schema,
            "arms": summaries,
            "groups": groups,
        },
    }


def _run_key(
    record: dict[str, Any], metadata: dict[str, Any]
) -> tuple[str, int, str, int]:
    variant = record.get("variant", metadata.get("variant"))
    repeat = record.get("repeat", metadata.get("repeat"))
    if type(repeat) is not int or repeat < 1:
        raise ValueError("record repeat must be an integer >= 1")
    case_id = str(record["case_id"])
    arm = str(record["arm"])
    if not isinstance(variant, str):
        raise ValueError("record variant must be a string")
    return variant, repeat, case_id, arm


def _validate_resume_metadata(
    existing: dict[str, Any], current: dict[str, Any]
) -> None:
    for key in ("dataset_sha256", "variant", "repeat", "order"):
        if existing.get(key) != current.get(key):
            raise ValueError(f"resume metadata mismatch for {key}")
    existing_fields = _fingerprint_fields(existing)
    current_fields = _fingerprint_fields(current)
    for key in existing_fields:
        if existing_fields.get(key) != current_fields.get(key):
            raise ValueError(f"resume metadata mismatch for {key}")
    if _fingerprint_hash(existing_fields) != _fingerprint_hash(current_fields):
        raise ValueError("resume metadata fingerprint mismatch")


@dataclass
class _DirIndex:
    records: dict[tuple[int, str, str], dict[str, Any]]
    by_arm: dict[str, list[dict[str, Any]]]
    artifacts: list[dict[str, Any]]


def _elapsed_value(record: dict[str, Any]) -> float | None:
    elapsed = record.get("elapsed_ms")
    if type(elapsed) in {int, float}:
        return float(elapsed)
    return None


def _record_completed(record: dict[str, Any]) -> bool:
    return record.get("status") != "error" and record.get("error_code") is None


def _paired_latency(values: list[float]) -> dict[str, Any]:
    return {
        "median_ms": statistics.median(values) if values else None,
        "p95_ms": _p95(values) if values else None,
    }


def _paired_latency_block(
    first_values: list[float], second_values: list[float], *, pairs: int
) -> dict[str, Any]:
    first = _paired_latency(first_values)
    second = _paired_latency(second_values)
    return {
        "n": pairs,
        "latency_n": len(first_values),
        "dir1_median_ms": first["median_ms"],
        "dir1_p95_ms": first["p95_ms"],
        "dir2_median_ms": second["median_ms"],
        "dir2_p95_ms": second["p95_ms"],
    }


def _load_compare_dir(directory: Path, label: str) -> _DirIndex:
    files = sorted(path for path in Path(directory).rglob("*.json") if path.is_file())
    if not files:
        raise PairingError(f"{label} has no result JSON files: {directory}")
    records: dict[tuple[int, str, str], dict[str, Any]] = {}
    by_arm: dict[str, list[dict[str, Any]]] = {}
    artifacts: list[dict[str, Any]] = []
    for file in files:
        try:
            data = _read_json_object(file)
            if _detect_artifact_schema(data) != "v2":
                raise ValueError("compare requires schema_version=2 artifacts")
            _validate_v2_artifact(data, require_run_metadata=True)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            raise PairingError(f"{label} {file.name}: {exc}") from None
        metadata = data["metadata"]
        state = data.get("state", data.get("status"))
        artifacts.append(
            {
                "file": str(file.relative_to(directory)),
                "metadata": metadata,
                "state": state,
            }
        )
        for raw_record in data["records"]:
            record = copy.deepcopy(raw_record)
            run_key = _run_key(record, metadata)
            key = (run_key[1], run_key[2], run_key[3])
            if key in records:
                raise PairingError(f"{label} {file.name}: duplicate record key {key!r}")
            records[key] = record
            by_arm.setdefault(key[2], []).append(record)
    return _DirIndex(records=records, by_arm=by_arm, artifacts=artifacts)


def _pair_key_json(key: tuple[int, str, str]) -> dict[str, Any]:
    return {"repeat": key[0], "case_id": key[1], "arm": key[2]}


def compare_result_directories(dir1: Path, dir2: Path) -> dict[str, Any]:
    """Compare result directories without starting any runtime components.

    Pairing keys are (repeat, case_id, arm); variant is the compared code label.
    Missing/interrupted/mismatched inputs are reported and make ``compatible``
    false. Duplicate keys and malformed artifacts are rejected immediately.
    """

    first = _load_compare_dir(dir1, "dir1")
    second = _load_compare_dir(dir2, "dir2")
    issues: list[str] = []
    all_artifacts = [("dir1", item) for item in first.artifacts] + [
        ("dir2", item) for item in second.artifacts
    ]
    reference = _fingerprint_fields(all_artifacts[0][1]["metadata"])
    for location, artifact in all_artifacts[1:]:
        fields = _fingerprint_fields(artifact["metadata"])
        comparisons = {
            **fields,
            "uv_lock_sha256": artifact["metadata"].get("uv_lock_sha256"),
        }
        reference_comparisons = {
            **reference,
            "uv_lock_sha256": all_artifacts[0][1]["metadata"].get("uv_lock_sha256"),
        }
        for key in (
            "dataset_sha256",
            "model",
            "provider",
            "config",
            "snapshot",
            "uv_lock_sha256",
        ):
            if comparisons.get(key) == reference_comparisons.get(key):
                continue
            name = "mixed_snapshot" if key == "snapshot" else "metadata_mismatch"
            issues.append(
                f"{name}: {key} differs from the first artifact in {location} "
                f"({artifact['file']})"
            )

    first_keys = set(first.records)
    second_keys = set(second.records)
    paired_keys = sorted(first_keys & second_keys)
    missing_pairs = [
        {**_pair_key_json(key), "missing_in": "dir2"}
        for key in sorted(first_keys - second_keys)
    ] + [
        {**_pair_key_json(key), "missing_in": "dir1"}
        for key in sorted(second_keys - first_keys)
    ]
    if missing_pairs:
        issues.append(f"missing_pairs: {len(missing_pairs)} unpaired record keys")
    interrupted_artifacts: list[dict[str, Any]] = []
    for location, artifacts in (("dir1", first.artifacts), ("dir2", second.artifacts)):
        for artifact in artifacts:
            if artifact["state"] != "complete":
                interrupted_artifacts.append(
                    {
                        "dir": location,
                        "file": artifact["file"],
                        "state": artifact["state"],
                    }
                )
    if interrupted_artifacts:
        issues.append(f"interrupted_artifacts: {len(interrupted_artifacts)}")

    arm_names = sorted(set(first.by_arm) | set(second.by_arm))
    arm_reports: dict[str, Any] = {}
    paired_arms: dict[str, Any] = {}
    for arm in arm_names:
        arm_reports[arm] = {
            "dir1": _summarize(first.by_arm.get(arm, []), arm),
            "dir2": _summarize(second.by_arm.get(arm, []), arm),
        }
        keys = [key for key in paired_keys if key[2] == arm]
        timeout_counts = {"dir1": 0, "dir2": 0}
        error_counts = {"dir1": 0, "dir2": 0}
        all_first_latency: list[float] = []
        all_second_latency: list[float] = []
        completed_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for key in keys:
            left = first.records[key]
            right = second.records[key]
            if left.get("error_code") == "timeout":
                timeout_counts["dir1"] += 1
            if right.get("error_code") == "timeout":
                timeout_counts["dir2"] += 1
            if left.get("status") == "error":
                error_counts["dir1"] += 1
            if right.get("status") == "error":
                error_counts["dir2"] += 1
            elapsed = _elapsed_value(left)
            if elapsed is not None:
                all_first_latency.append(elapsed)
            elapsed = _elapsed_value(right)
            if elapsed is not None:
                all_second_latency.append(elapsed)
            if _record_completed(left) and _record_completed(right):
                completed_pairs.append((left, right))
        completed_first_latency = [
            value
            for pair in completed_pairs
            if (value := _elapsed_value(pair[0])) is not None
        ]
        completed_second_latency = [
            value
            for pair in completed_pairs
            if (value := _elapsed_value(pair[1])) is not None
        ]
        delta_values = [
            second_elapsed - first_elapsed
            for pair in completed_pairs
            if (first_elapsed := _elapsed_value(pair[0])) is not None
            if (second_elapsed := _elapsed_value(pair[1])) is not None
        ]
        paired = {
            "pairs": len(keys),
            "both_completed_pairs": len(completed_pairs),
            "timeouts": timeout_counts,
            "errors": error_counts,
            "latency_ms_all": _paired_latency_block(
                all_first_latency, all_second_latency, pairs=len(keys)
            ),
            "latency_ms_both_completed": {
                **_paired_latency_block(
                    completed_first_latency,
                    completed_second_latency,
                    pairs=len(completed_pairs),
                ),
                "paired_delta_median_ms": (
                    statistics.median(delta_values) if delta_values else None
                ),
            },
            "usage": {
                "dir1": {
                    key: value
                    for key, value in arm_reports[arm]["dir1"].items()
                    if key.startswith("usage_")
                    or key
                    in {
                        "total_input_tokens",
                        "total_output_tokens",
                        "avg_model_calls",
                        "avg_tool_calls",
                    }
                },
                "dir2": {
                    key: value
                    for key, value in arm_reports[arm]["dir2"].items()
                    if key.startswith("usage_")
                    or key
                    in {
                        "total_input_tokens",
                        "total_output_tokens",
                        "avg_model_calls",
                        "avg_tool_calls",
                    }
                },
            },
        }
        paired["latency_ms_both_completed"]["n"] = len(completed_pairs)
        paired_arms[arm] = paired

    compatible = not issues
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "paired_comparison",
        "compatible": compatible,
        "state": "complete" if compatible else "interrupted",
        "status": "complete" if compatible else "interrupted",
        "issues": issues,
        "missing_pairs": missing_pairs,
        "interrupted_artifacts": interrupted_artifacts,
        "metadata": {
            "fingerprint_fields": reference,
            "dir1": [
                {
                    "file": artifact["file"],
                    "variant": artifact["metadata"].get("variant"),
                    "repeat": artifact["metadata"].get("repeat"),
                    "code_version": artifact["metadata"].get("code_version"),
                    "code_hash": artifact["metadata"].get("code_hash"),
                }
                for artifact in first.artifacts
            ],
            "dir2": [
                {
                    "file": artifact["file"],
                    "variant": artifact["metadata"].get("variant"),
                    "repeat": artifact["metadata"].get("repeat"),
                    "code_version": artifact["metadata"].get("code_version"),
                    "code_hash": artifact["metadata"].get("code_hash"),
                }
                for artifact in second.artifacts
            ],
        },
        "arms": arm_reports,
        "paired": {
            "total_pairs": len(paired_keys),
            "arms": paired_arms,
        },
    }


def _coerce_timing(raw: Any) -> dict[str, int]:
    timing = {"startup_ms": 0, "recovery_ms": 0, "request_ms": 0, "session_ms": 0}
    if isinstance(raw, dict):
        for key in timing:
            value = raw.get(key)
            if type(value) is int and value >= 0:
                timing[key] = value
    return timing


def _run_artifact_payload(
    *,
    metadata: dict[str, Any],
    records: list[dict[str, Any]],
    state: str,
    selected_cases_count: int,
    elapsed_seconds: float,
    timing: dict[str, int] | None = None,
) -> dict[str, Any]:
    arms = list(metadata.get("arms") or sorted({str(item["arm"]) for item in records}))
    summaries = {arm: _summarize(records, arm) for arm in arms}
    groups = {arm: _summarize_groups(records, arm) for arm in arms}
    config = metadata.get("config") if isinstance(metadata.get("config"), dict) else {}
    snapshot = (
        metadata.get("snapshot") if isinstance(metadata.get("snapshot"), dict) else {}
    )
    snapshot_docs = snapshot.get("documents_loaded")
    if type(snapshot_docs) is not int:
        snapshot_docs = snapshot.get("documents")
    if type(snapshot_docs) is not int:
        snapshot_docs = None
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "eval_run",
        "state": state,
        "status": state,
        "dataset": metadata.get("dataset"),
        "dataset_sha256": metadata.get("dataset_sha256"),
        "dataset_cases": selected_cases_count,
        "variant": metadata.get("variant"),
        "repeat": metadata.get("repeat"),
        "order": metadata.get("order"),
        "model": metadata.get("model"),
        "provider": metadata.get("provider"),
        "snapshot_docs": snapshot_docs,
        "limits": config.get("limits"),
        "metadata": metadata,
        "arms": summaries,
        "groups": groups,
        "timing": _coerce_timing(timing),
        "elapsed_seconds": round(elapsed_seconds, 1),
        "records": records,
    }


def _write_run_artifact(
    path: Path,
    *,
    metadata: dict[str, Any],
    records: list[dict[str, Any]],
    state: str,
    selected_cases_count: int,
    elapsed_seconds: float,
    timing: dict[str, int] | None = None,
) -> dict[str, Any]:
    payload = _run_artifact_payload(
        metadata=metadata,
        records=records,
        state=state,
        selected_cases_count=selected_cases_count,
        elapsed_seconds=elapsed_seconds,
        timing=timing,
    )
    _atomic_write_json(path, payload)
    return payload


def _run_normal(
    args: argparse.Namespace,
    *,
    supervisor_factory: Callable[..., Any] | None = None,
    review_callback: ReviewCallback | None = None,
    clock: Callable[[], float] | None = None,
    data_dir: Path | None = None,
) -> None:
    clock = clock or time.monotonic
    supervisor_factory = supervisor_factory or _build_supervisor
    review_callback = review_callback or _interactive_review
    load_dotenv()
    try:
        all_cases, dataset_sha256 = load_cases(args.dataset)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Failed to load dataset: {exc}") from None
    try:
        selected_cases = select_cases(all_cases, args.case_id, args.limit)
    except SelectionError as exc:
        raise SystemExit(str(exc)) from None
    if not selected_cases:
        raise SystemExit("No cases selected")
    limits = AgentLimits()
    resolved_data_dir = (
        Path(data_dir)
        if data_dir is not None
        else Path(os.environ.get("LEGALQA_EVAL_DATA_DIR") or DATA_DIR)
    )
    try:
        snapshot = verify_manifest_snapshot(resolved_data_dir)
    except (OSError, SnapshotError) as exc:
        raise SystemExit(f"Snapshot verification failed: {exc}") from None
    current_metadata = _build_run_metadata(
        dataset=args.dataset,
        dataset_sha256=dataset_sha256,
        variant=args.variant,
        repeat=args.repeat,
        order=args.order,
        arms=args.arms_list,
        limits=limits,
        review=args.review,
        snapshot=snapshot,
    )
    artifact_metadata = current_metadata
    records: list[dict[str, Any]] = []
    completed_keys: set[tuple[str, int, str, str]] = set()
    previous_elapsed = 0.0
    existing_timing = _coerce_timing(None)
    if args.resume:
        try:
            existing = _read_json_object(args.output)
            _validate_v2_artifact(existing, require_run_metadata=True)
            previous_metadata = existing["metadata"]
            _validate_resume_metadata(previous_metadata, current_metadata)
            records = copy.deepcopy(existing["records"])
            for record in records:
                key = _run_key(record, previous_metadata)
                if key in completed_keys:
                    raise ValueError(f"duplicate completed key in checkpoint: {key}")
                completed_keys.add(key)
            artifact_metadata = copy.deepcopy(previous_metadata)
            old_arms = list(artifact_metadata.get("arms") or [])
            artifact_metadata["arms"] = old_arms + [
                arm for arm in args.arms_list if arm not in old_arms
            ]
            previous_elapsed = float(existing.get("elapsed_seconds") or 0.0)
            existing_timing = _coerce_timing(existing.get("timing"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            raise SystemExit(f"Cannot resume {args.output}: {exc}") from None

    plan = _execution_plan(
        selected_cases, args.arms_list, repeat=args.repeat, order=args.order
    )
    pending = [
        (index, case, arm)
        for index, case, arm in plan
        if (args.variant, args.repeat, case.case_id, arm) not in completed_keys
    ]
    _write_run_artifact(
        args.output,
        metadata=artifact_metadata,
        records=records,
        state="running",
        selected_cases_count=len(selected_cases),
        elapsed_seconds=previous_elapsed,
        timing=existing_timing,
    )
    if not pending:
        payload = _write_run_artifact(
            args.output,
            metadata=artifact_metadata,
            records=records,
            state="complete",
            selected_cases_count=len(selected_cases),
            elapsed_seconds=previous_elapsed,
            timing=existing_timing,
        )
        print(json.dumps(payload["arms"], ensure_ascii=False, indent=2))
        return

    supervisor: Any = None
    succeeded = False
    original_error: BaseException | None = None
    close_error: BaseException | None = None
    started_session = clock()
    startup_seconds = 0.0
    recovery_seconds = 0.0
    request_seconds = 0.0
    review_paused = 0.0

    def session_seconds() -> float:
        return max(0.0, clock() - started_session - review_paused)

    def build_timing() -> dict[str, int]:
        return {
            "startup_ms": existing_timing["startup_ms"]
            + int(round(startup_seconds * 1000)),
            "recovery_ms": existing_timing["recovery_ms"]
            + int(round(recovery_seconds * 1000)),
            "request_ms": existing_timing["request_ms"]
            + int(round(request_seconds * 1000)),
            "session_ms": existing_timing["session_ms"]
            + int(round(session_seconds() * 1000)),
        }

    try:
        supervisor = supervisor_factory(limits, clock=clock)
        supervisor.start()
        wait_started = clock()
        ready = _wait_until_ready(
            supervisor, clock=clock, timeout_seconds=_ready_budget_seconds()
        )
        startup_seconds += max(0.0, clock() - wait_started)
        if not ready:
            raise SystemExit("Worker did not become ready within the startup budget")
        if os.environ.get("NEO4J_URI", "").strip():
            current_snapshot = artifact_metadata.get("snapshot")
            if not isinstance(current_snapshot, dict):
                current_snapshot = snapshot
            try:
                updated_snapshot = _probe_live_snapshot(
                    supervisor,
                    current_snapshot,
                    limits,
                    clock=clock,
                )
            except SnapshotError as exc:
                raise SystemExit(f"Live snapshot verification failed: {exc}") from None
            if updated_snapshot != artifact_metadata.get("snapshot"):
                artifact_metadata["snapshot"] = updated_snapshot
                artifact_metadata["fingerprint"] = _fingerprint_hash(
                    _fingerprint_fields(artifact_metadata)
                )
            _write_run_artifact(
                args.output,
                metadata=artifact_metadata,
                records=records,
                state="running",
                selected_cases_count=len(selected_cases),
                elapsed_seconds=previous_elapsed + session_seconds(),
                timing=build_timing(),
            )
        last_generation = _supervisor_generation(supervisor)
        for _index, case, arm in pending:
            state = _supervisor_state(supervisor)
            generation = _supervisor_generation(supervisor)
            if state != "ready" or generation != last_generation:
                wait_started = clock()
                ready = _wait_until_ready(
                    supervisor,
                    clock=clock,
                    timeout_seconds=_ready_budget_seconds(),
                )
                recovery_seconds += max(0.0, clock() - wait_started)
                if not ready:
                    raise SystemExit("Worker did not recover within the startup budget")
                generation = _supervisor_generation(supervisor)
                last_generation = generation
            deadline_at = _job_deadline(supervisor, limits, clock=clock)
            request_id = f"eval-{secrets.token_hex(8)}"
            session_id = f"eval-{secrets.token_hex(12)}"
            job = WorkerJob(
                generation=generation,
                request_id=request_id,
                kind="eval",
                question=case.question,
                history=[],
                session_id=session_id,
                deadline_at=deadline_at,
                variant=arm,
                review=args.review,
            )
            job_started = clock()
            reply = supervisor.execute(job, deadline_at=deadline_at)
            elapsed_job = max(0.0, clock() - job_started)
            request_seconds += elapsed_job
            request_ms = max(0, int(round(elapsed_job * 1000)))
            review_content: dict[str, Any] | None = None
            reply_status = _reply_attr(reply, "status")
            reply_generation = _reply_attr(reply, "generation", generation)
            if reply_generation != generation:
                record = _record_from_failure(
                    case,
                    arm,
                    variant=args.variant,
                    repeat=args.repeat,
                    code="stale_generation",
                    request_ms=request_ms,
                )
            elif reply_status == "result":
                raw_result = _reply_attr(reply, "result")
                if isinstance(raw_result, dict):
                    raw_review = raw_result.get("review_result")
                    if isinstance(raw_review, dict):
                        review_content = copy.deepcopy(raw_review)
                    payload = {
                        key: value
                        for key, value in raw_result.items()
                        if key != "review_result"
                    }
                    record = _record_from_payload(
                        case,
                        arm,
                        variant=args.variant,
                        repeat=args.repeat,
                        payload=payload,
                        request_ms=request_ms,
                    )
                else:
                    record = _record_from_failure(
                        case,
                        arm,
                        variant=args.variant,
                        repeat=args.repeat,
                        code="invalid_result",
                        request_ms=request_ms,
                    )
            else:
                code = _reply_attr(reply, "code")
                if not isinstance(code, str) or not code:
                    code = "timeout" if reply_status == "timeout" else "error"
                record = _record_from_failure(
                    case,
                    arm,
                    variant=args.variant,
                    repeat=args.repeat,
                    code=code,
                    request_ms=request_ms,
                    progress=_reply_attr(reply, "progress"),
                )
            if args.review:
                record["review"] = _review_placeholder(len(case.aspects))
            records.append(record)
            _write_run_artifact(
                args.output,
                metadata=artifact_metadata,
                records=records,
                state="running",
                selected_cases_count=len(selected_cases),
                elapsed_seconds=previous_elapsed + session_seconds(),
                timing=build_timing(),
            )
            if args.review:
                prompt = _build_review_prompt(case, record, review_content)
                review_started = clock()
                try:
                    raw_codes = review_callback(prompt)
                finally:
                    review_paused += max(0.0, clock() - review_started)
                codes = _normalize_review_codes(raw_codes, len(case.aspects))
                record["review"] = {
                    "status": "reviewed",
                    "aspects": [
                        {"index": index, "code": codes[index]}
                        for index in range(len(case.aspects))
                    ],
                }
                _write_run_artifact(
                    args.output,
                    metadata=artifact_metadata,
                    records=records,
                    state="running",
                    selected_cases_count=len(selected_cases),
                    elapsed_seconds=previous_elapsed + session_seconds(),
                    timing=build_timing(),
                )
            print(
                f"[eval] {case.case_id:24} {arm:19} "
                f"status={record.get('status', ''):13} "
                f"covered={record.get('covered_evidence_count')}/"
                f"{record.get('required_evidence_count')} "
                f"calls={record.get('model_calls')}/{record.get('tool_calls')} "
                f"ms={record.get('request_ms')} err={record.get('error_code')}",
                flush=True,
            )
        succeeded = True
    except BaseException as exc:
        original_error = exc
        raise
    finally:
        timing = build_timing()
        elapsed_final = previous_elapsed + session_seconds()
        if supervisor is not None:
            try:
                supervisor.close()
            except BaseException as exc:
                close_error = exc
        state = "complete" if succeeded and close_error is None else "interrupted"
        _write_run_artifact(
            args.output,
            metadata=artifact_metadata,
            records=records,
            state=state,
            selected_cases_count=len(selected_cases),
            elapsed_seconds=elapsed_final,
            timing=timing,
        )
        if close_error is not None and original_error is None:
            raise close_error
    payload = _run_artifact_payload(
        metadata=artifact_metadata,
        records=records,
        state="complete",
        selected_cases_count=len(selected_cases),
        elapsed_seconds=elapsed_final,
        timing=timing,
    )
    print(json.dumps(payload["arms"], ensure_ascii=False, indent=2))


def _run_summarize_only(args: argparse.Namespace) -> None:
    try:
        raw = args.summarize_only.read_bytes()
        data = json.loads(raw.decode("utf-8"))
        payload = _summarize_artifact(
            data,
            source_path=args.summarize_only,
            source_sha256=hashlib.sha256(raw).hexdigest(),
        )
        _atomic_write_json(args.output, payload)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise SystemExit(str(exc)) from None
    print(json.dumps(payload["legacy_metrics"], ensure_ascii=False, indent=2))


def _run_compare(args: argparse.Namespace) -> None:
    try:
        payload = compare_result_directories(args.compare[0], args.compare[1])
    except PairingError as exc:
        raise SystemExit(str(exc)) from None
    _atomic_write_json(args.output, payload)
    print(json.dumps(payload["arms"], ensure_ascii=False, indent=2))
    if not payload["compatible"]:
        raise SystemExit(1)


def main(
    argv: list[str] | None = None,
    *,
    supervisor_factory: Callable[..., Any] | None = None,
    review_callback: ReviewCallback | None = None,
    clock: Callable[[], float] | None = None,
    data_dir: Path | None = None,
) -> None:
    args = parse_args(argv)
    try:
        validate_selection(args)
    except SelectionError as exc:
        raise SystemExit(str(exc)) from None
    if args.summarize_only is not None:
        _run_summarize_only(args)
        return
    if args.compare is not None:
        _run_compare(args)
        return
    _run_normal(
        args,
        supervisor_factory=supervisor_factory,
        review_callback=review_callback,
        clock=clock,
        data_dir=data_dir,
    )


if __name__ == "__main__":
    main()
