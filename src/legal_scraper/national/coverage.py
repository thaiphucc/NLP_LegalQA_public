"""Coverage reporting derived from the SQLite catalog ledger."""

from __future__ import annotations

import json
import logging
import os
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from legal_scraper.national.reconciliation import (
    build_reconciliation_report,
    load_reference_inventory,
)
from legal_scraper.national.source import (
    classify_date_bucket,
    classify_field_bucket,
    classify_group_bucket,
)
from legal_scraper.national.store import NationalStore


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class InventoryCoverage:
    unique_source_ids: int
    rows_seen: int
    pages: int
    partitions_total: int
    partitions_complete: int
    partitions_incomplete: int
    partitions_unresolved: int
    partitions_split: int
    partitions_blocked: int


@dataclass(frozen=True)
class CorpusCoverage:
    source_ids: int
    resolved_documents: int
    documents_with_fulltext: int
    documents_with_searchable_passages: int
    documents_with_reviewed_applicability: int
    approved_rules: int
    total_rules: int
    searchable_passages: int
    total_spans: int
    embedding_vectors: int
    vector_bytes: int
    documents_with_vectors: int


@dataclass(frozen=True)
class CoverageBuckets:
    in_range: int
    undated: int
    outside_range: int
    unclassified: int
    unknown_group: int


@dataclass(frozen=True)
class Coverage:
    run_id: str
    source: str
    start_date: str
    end_date: str
    status: str
    reason: str | None
    generated_at: str
    national_completeness: str
    inventory: InventoryCoverage
    buckets: CoverageBuckets
    discoveries: dict[str, int]
    stages: dict[str, dict[str, int]]
    partitions: list[dict[str, Any]]
    breakdowns: dict[str, Any]
    errors: list[dict[str, Any]]
    last_successful_sync: str | None = None
    corpus: CorpusCoverage | None = None
    sync_rounds: list[dict[str, Any]] = field(default_factory=list)
    ratios: dict[str, Any] = field(default_factory=dict)
    national_ratios: dict[str, Any] | None = None
    reference_inventory: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _parse_iso_date(value: str | None) -> date | None:
    if value is None or not str(value).strip():
        return None
    try:
        return date.fromisoformat(str(value))
    except ValueError:
        return None


def _loads_list(value: str | None) -> list[str]:
    if not value:
        return []
    try:
        raw = json.loads(value)
    except json.JSONDecodeError:
        return []
    if not isinstance(raw, list):
        return []
    return [str(item) for item in raw if str(item).strip()]


def _empty_stage_counts(extra: tuple[str, ...] = ()) -> dict[str, int]:
    counts = {"pending": 0, "processed": 0, "no_result": 0, "failed": 0}
    for key in extra:
        counts[key] = 0
    return counts


def _stage_counts(
    records: list[dict[str, Any]],
    *,
    column: str,
    mapping: dict[str, str],
    extra: tuple[str, ...] = (),
) -> dict[str, int]:
    counts = _empty_stage_counts(extra)
    for record in records:
        raw_status = str(record.get(column) or "pending")
        bucket = mapping.get(raw_status, "other")
        if bucket in counts:
            counts[bucket] += 1
        else:
            counts[bucket] = counts.get(bucket, 0) + 1
    return counts


def _increment(mapping: dict[str, int], key: str) -> None:
    mapping[key] = mapping.get(key, 0) + 1


def _classify_record_level(record: dict[str, Any]) -> str:
    regions = _loads_list(record.get("regions_json"))
    if regions:
        return "local"
    organs = " ".join(_loads_list(record.get("organs_json"))).casefold()
    markers = (
        "ubnd",
        "ủy ban nhân dân",
        "uy ban nhan dan",
        "hội đồng nhân dân",
        "hoi dong nhan dan",
        "tỉnh",
        "tinh",
        "thành phố",
        "thanh pho",
        "quận",
        "huyện",
        "xã",
        "phường",
    )
    if any(marker in organs for marker in markers):
        return "local"
    if organs:
        return "central"
    return "unknown"


def _ratio_entry(numerator: int, denominator: int, method: str) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "scope": "whole_store",
        "method": method,
        "numerator": int(numerator),
        "denominator": int(denominator),
    }
    if denominator > 0:
        entry["status"] = "available"
        entry["value"] = round(numerator / denominator, 6)
    else:
        entry["status"] = "unavailable"
        entry["reason"] = "denominator_zero"
    return entry


def build_coverage(
    run_id: str,
    store: NationalStore | None = None,
    *,
    reference_inventory: Any = None,
    snapshot_id: str | None = None,
    snapshot_revision_ids: Any = None,
) -> Coverage:
    store = store or NationalStore()
    run = store.get_run(run_id)
    if run is None:
        raise KeyError(f"unknown run_id: {run_id}")
    loaded_inventory = (
        load_reference_inventory(reference_inventory)
        if reference_inventory is not None
        else None
    )
    partitions = store.list_partitions(run_id)
    records = store.run_source_records(run_id)
    start = date.fromisoformat(run["start_date"])
    end = date.fromisoformat(run["end_date"])

    buckets = {"in_range": 0, "undated": 0, "outside_range": 0}
    unclassified = 0
    unknown_group = 0
    by_source: dict[str, int] = {}
    by_year: dict[str, int] = {}
    by_doc_type: dict[str, int] = {}
    by_effect_status: dict[str, int] = {}
    by_field: dict[str, int] = {}
    by_level: dict[str, int] = {}
    by_round: dict[str, int] = {}

    for record in records:
        issue_date = _parse_iso_date(record.get("issue_date"))
        date_bucket = classify_date_bucket(issue_date, start, end)
        buckets[date_bucket] += 1
        fields = _loads_list(record.get("fields_json"))
        group_bucket = record.get("group_bucket") or classify_group_bucket(record.get("doc_group"))
        field_bucket = record.get("field_bucket") or classify_field_bucket(fields)
        if group_bucket == "unknown_group":
            unknown_group += 1
        if field_bucket == "unclassified":
            unclassified += 1
        _increment(by_source, str(record.get("source") or "unknown"))
        _increment(by_year, str(issue_date.year) if issue_date else "unknown")
        _increment(by_doc_type, str(record.get("doc_type") or "unknown"))
        _increment(by_effect_status, str(record.get("effect_status") or "unknown"))
        known_fields = [
            field
            for field in fields
            if field.casefold() not in {"chưa phân loại", "khong phan loai", "unknown"}
        ]
        if not known_fields:
            _increment(by_field, "unclassified")
        else:
            for field_name in known_fields:
                _increment(by_field, field_name)
        _increment(by_level, _classify_record_level(record))
        _increment(by_round, str(record.get("first_run_id") or run_id))

    partition_true_counts = {
        "complete": sum(1 for p in partitions if p["status"] == "complete"),
        "incomplete": sum(1 for p in partitions if p["status"] == "incomplete"),
        "unresolved": sum(1 for p in partitions if p["status"] == "unresolved_partition"),
        "split": sum(1 for p in partitions if p["status"] == "split"),
        "blocked": sum(1 for p in partitions if p["status"] == "blocked"),
    }
    inventory = InventoryCoverage(
        unique_source_ids=len(records),
        rows_seen=sum(int(p.get("row_count") or 0) for p in partitions),
        pages=sum(int(p.get("page_count") or 0) for p in partitions),
        partitions_total=len(partitions),
        partitions_complete=partition_true_counts["complete"],
        partitions_incomplete=partition_true_counts["incomplete"],
        partitions_unresolved=partition_true_counts["unresolved"],
        partitions_split=partition_true_counts["split"],
        partitions_blocked=partition_true_counts["blocked"],
    )

    discoveries = {"search": 0, "sitemap": 0, "ids_file": 0, "reference": 0}
    discoveries.update(store.run_discovery_counts(run_id))

    stages = {
        "fetch": _stage_counts(
            records,
            column="fetch_status",
            mapping={
                "pending": "pending",
                "fetched": "processed",
                "no_content": "no_result",
                "failed": "failed",
            },
            extra=("metadata_only", "attachment_blocked"),
        ),
        "parse": _stage_counts(
            records,
            column="parse_status",
            mapping={
                "pending": "pending",
                "parsed": "processed",
                "empty": "no_result",
                "failed": "failed",
            },
        ),
        "publish": _stage_counts(
            records,
            column="publish_status",
            mapping={
                "pending": "pending",
                "published": "processed",
                "skipped": "no_result",
                "failed": "failed",
            },
        ),
        "review": _stage_counts(
            records,
            column="review_status",
            mapping={
                "pending": "pending",
                "reviewed": "processed",
                "not_applicable": "no_result",
                "failed": "failed",
            },
        ),
    }
    for record in records:
        if record.get("fetch_status") == "metadata_only":
            stages["fetch"]["metadata_only"] += 1
        elif record.get("fetch_status") == "attachment_blocked":
            stages["fetch"]["attachment_blocked"] += 1

    errors: list[dict[str, Any]] = []
    if run.get("reason"):
        errors.append({"scope": "run", "reason": run["reason"]})
    for partition in partitions:
        if partition["status"] in {"incomplete", "unresolved_partition", "blocked"}:
            errors.append(
                {
                    "scope": "partition",
                    "partition_id": partition["partition_id"],
                    "status": partition["status"],
                    "reason": partition.get("reason"),
                }
            )

    corpus_counts = store.corpus_coverage_counts()
    corpus_breakdowns = store.corpus_breakdown_counts()
    corpus_quality = store.corpus_quality_counts()
    corpus = CorpusCoverage(
        source_ids=int(corpus_counts["source_ids"]),
        resolved_documents=int(corpus_counts["resolved_documents"]),
        documents_with_fulltext=int(corpus_counts["documents_with_fulltext"]),
        documents_with_searchable_passages=int(
            corpus_counts["documents_with_searchable_passages"]
        ),
        documents_with_reviewed_applicability=int(
            corpus_counts["documents_with_reviewed_applicability"]
        ),
        approved_rules=int(corpus_counts["approved_rules"]),
        total_rules=int(corpus_counts["total_rules"]),
        searchable_passages=int(corpus_counts["searchable_passages"]),
        total_spans=int(corpus_counts["total_spans"]),
        embedding_vectors=int(corpus_counts["embedding_vectors"]),
        vector_bytes=int(corpus_counts["vector_bytes"]),
        documents_with_vectors=int(corpus_counts["documents_with_vectors"]),
    )
    breakdowns = {
        "by_source": by_source,
        "by_year": by_year,
        "by_level": by_level,
        "by_doc_type": by_doc_type,
        "by_effect_status": by_effect_status,
        "by_round": by_round,
        "by_field": {
            "counts": by_field,
            "multi_label": True,
            "unique_source_ids": len(records),
            "unique_resolved_documents": corpus.resolved_documents,
            "note": "field counts overlap; do not sum as a document total",
        },
        "corpus": {
            "by_source": corpus_breakdowns["by_source"],
            "by_year": corpus_breakdowns["by_year"],
            "by_level": corpus_breakdowns["by_level"],
            "by_doc_type": corpus_breakdowns["by_doc_type"],
            "by_effect_status": corpus_breakdowns["by_effect_status"],
             "by_field": {
                 "counts": corpus_breakdowns["by_field"],
                 "multi_label": True,
                 "unique_resolved_documents": corpus.resolved_documents,
                 "note": "field counts overlap; do not sum as a document total",
             },
             "quality": corpus_quality,
         },
     }
    ratios = {
        "fulltext_over_resolved": _ratio_entry(
            corpus.documents_with_fulltext,
            corpus.resolved_documents,
            "documents_with_fulltext / resolved_documents",
        ),
        "searchable_over_resolved": _ratio_entry(
            corpus.documents_with_searchable_passages,
            corpus.resolved_documents,
            "documents_with_searchable_passages / resolved_documents",
        ),
        "reviewed_applicability_over_resolved": _ratio_entry(
            corpus.documents_with_reviewed_applicability,
            corpus.resolved_documents,
            "documents_with_reviewed_applicability / resolved_documents",
        ),
    }
    reference_report: dict[str, Any] | None = None
    national_completeness = "unknown"
    national_ratios: dict[str, Any] | None = None
    if loaded_inventory is not None:
        reference_report = build_reconciliation_report(
            store,
            loaded_inventory,
            run_id=run_id,
            snapshot_id=snapshot_id,
            snapshot_revision_ids=snapshot_revision_ids,
        )
        national_completeness = str(
            reference_report.get("national_completeness") or "unknown"
        )
        national_ratios = reference_report.get("national_ratios")
    last_successful_sync = store.latest_successful_sync()
    sync_rounds = [
        {
            key: value
            for key, value in run.items()
            if key != "plan"
        }
        for run in store.list_sync_runs(limit=20)
    ]

    return Coverage(
        run_id=run_id,
        source=run["source"],
        start_date=run["start_date"],
        end_date=run["end_date"],
        status=run["status"],
        reason=run.get("reason"),
        generated_at=datetime.now(timezone.utc).isoformat(),
        national_completeness=national_completeness,
        inventory=inventory,
        buckets=CoverageBuckets(
            in_range=buckets["in_range"],
            undated=buckets["undated"],
            outside_range=buckets["outside_range"],
            unclassified=unclassified,
            unknown_group=unknown_group,
        ),
        discoveries=discoveries,
        stages=stages,
        partitions=partitions,
        breakdowns=breakdowns,
        errors=errors,
        last_successful_sync=last_successful_sync,
        corpus=corpus,
        sync_rounds=sync_rounds,
        ratios=ratios,
        national_ratios=national_ratios,
        reference_inventory=reference_report,
    )


def write_coverage(
    run_id: str,
    *,
    store: NationalStore | None = None,
    output_path: str | Path | None = None,
    reference_inventory: Any = None,
    snapshot_id: str | None = None,
    snapshot_revision_ids: Any = None,
) -> Path:
    store = store or NationalStore()
    coverage = build_coverage(
        run_id,
        store,
        reference_inventory=reference_inventory,
        snapshot_id=snapshot_id,
        snapshot_revision_ids=snapshot_revision_ids,
    )
    path = (
        Path(output_path)
        if output_path is not None
        else store.runs_dir / run_id / "coverage.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(coverage.to_dict(), ensure_ascii=False, indent=2, sort_keys=False) + "\n"
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
        temp_path = None
    finally:
        if temp_path is not None:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                logger.warning("failed to remove temporary coverage file: %s", temp_path, exc_info=True)
    return path
