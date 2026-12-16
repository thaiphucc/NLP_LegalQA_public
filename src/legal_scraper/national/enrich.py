"""Evidence-based metadata/content enrichment from stored or portal responses."""

from __future__ import annotations

import base64
import json
import os
import uuid
from dataclasses import replace
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from legal_scraper.national.documents import (
    AttachmentRef,
    ObjectIntegrityError,
    SourceDocument,
    _write_object_atomic,
    load_legal_payload,
    load_stored_source_document,
    source_document_from_payload,
)
from legal_scraper.national.priority import source_record_priority
from legal_scraper.national.source import (
    MetadataEvidence,
    NationalError,
    OfflineTransport,
    Portal,
    SchemaMismatchError,
    SourceBlockedError,
    SourceConfig,
    SourceRequestError,
    TaxonomyCatalog,
    classify_field_bucket,
    classify_group_bucket,
    normalize_source_metadata,
    parse_issue_date,
)
from legal_scraper.national.store import NationalStore
from legal_scraper.national.sync import sync_document


DEFAULT_SOURCE = "phapluat.gov.vn"
ENRICH_FIELDS = (
    "content_text",
    "document_number",
    "title",
    "issue_date",
    "effect_date",
    "expire_date",
    "doc_group",
    "doc_type",
    "effect_status",
    "organs",
    "fields",
    "regions",
    "attachments",
)
FIELD_STATUSES = (
    "resolved",
    "unchanged",
    "unavailable",
    "blocked",
    "conflict",
)


def _utc_now(now: datetime | None = None) -> datetime:
    value = now or datetime.now(timezone.utc)
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _jsonable(value: Any) -> Any:
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    return value


def _evidence_attr(item: Any, key: str) -> Any:
    if isinstance(item, Mapping):
        return item.get(key)
    return getattr(item, key, None)


def _ensure_taxonomy_object(
    store: NationalStore,
    taxonomy: TaxonomyCatalog | None,
    *,
    now: datetime,
) -> str | None:
    if taxonomy is None or not taxonomy.raw_body:
        return None
    relative = f"objects/taxonomy/{taxonomy.taxonomy_hash}.json"
    _write_object_atomic(
        store.data_dir / relative,
        taxonomy.raw_body,
        taxonomy.taxonomy_hash,
    )
    store.register_object(
        kind="taxonomy",
        content_hash=taxonomy.taxonomy_hash,
        object_path=relative,
        byte_size=len(taxonomy.raw_body),
        now=now,
    )
    return relative


def _field_value(document: SourceDocument, field: str) -> Any:
    if field == "content_text":
        return document.content_text or ""
    if field in {"issue_date", "effect_date", "expire_date"}:
        value = getattr(document, field)
        return value.isoformat() if value else None
    if field in {"organs", "fields", "regions"}:
        return list(getattr(document, field))
    if field == "attachments":
        return [
            {
                "attachment_id": item.attachment_id,
                "url": item.url,
                "file_type": item.file_type,
                "data_source_id": item.data_source_id,
                "allowed": bool(item.allowed),
                "scanned": bool(item.scanned),
            }
            for item in document.attachments
        ]
    return getattr(document, field)


def _old_field_value(payload: Mapping[str, Any], field: str) -> Any:
    if field == "content_text":
        return payload.get("content_text") or ""
    if field in {"organs", "fields", "regions"}:
        return list(payload.get(field) or [])
    return payload.get(field)


def _meaningful(field: str, value: Any) -> bool:
    if field == "fields":
        return classify_field_bucket(value or []) == "classified"
    if field == "doc_group":
        return classify_group_bucket(value) == "classified_group"
    if field == "content_text":
        return bool(str(value or "").strip())
    if field in {"organs", "regions"}:
        return bool(value)
    if field == "attachments":
        return bool(value)
    return value is not None and str(value).strip() != ""


def _same_value(left: Any, right: Any) -> bool:
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return [str(item) for item in left] == [str(item) for item in right]
    return left == right


def _parse_iso_date(value: Any) -> date | None:
    if value is None or value == "":
        return None
    if isinstance(value, date):
        return value
    return parse_issue_date(str(value))


def _old_evidence_rows(
    store: NationalStore,
    legal_revision_id: str,
) -> list[dict[str, Any]]:
    return store.get_metadata_evidence(legal_revision_id)


def _old_attachments_payload(
    store: NationalStore,
    source: str,
    source_id: str,
) -> list[dict[str, Any]]:
    return [
        {
            "attachment_id": row.get("attachment_id"),
            "url": row.get("url"),
            "file_type": row.get("file_type"),
            "data_source_id": row.get("data_source_id"),
            "allowed": bool(row.get("allowed")),
            "scanned": bool(row.get("scanned")),
            "status": row.get("status"),
        }
        for row in store.get_attachments(source, source_id)
    ]


def _attachment_refs_from_rows(
    rows: Iterable[Mapping[str, Any]],
) -> tuple[AttachmentRef, ...]:
    refs: list[AttachmentRef] = []
    for row in rows:
        refs.append(
            AttachmentRef(
                attachment_id=str(row.get("attachment_id") or ""),
                url=row.get("url"),
                file_type=row.get("file_type"),
                data_source_id=(
                    str(row["data_source_id"])
                    if row.get("data_source_id") is not None
                    else None
                ),
                allowed=bool(row.get("allowed")),
                scanned=bool(row.get("scanned")),
            )
        )
    return tuple(refs)


def _inferred_fields_from_evidence(evidence: Iterable[Any]) -> tuple[str, ...]:
    values: list[str] = []
    for item in evidence:
        if (
            str(_evidence_attr(item, "field_name") or "") == "fields"
            and str(_evidence_attr(item, "evidence_type") or "") == "inferred"
        ):
            value = str(_evidence_attr(item, "value") or "").strip()
            if value and value not in values:
                values.append(value)
    return tuple(values)


def _build_adjusted_document(
    store: NationalStore,
    source: str,
    source_id: str,
    document: SourceDocument,
    *,
    old_payload: Mapping[str, Any] | None,
    old_revision_id: str | None,
    old_evidence: list[dict[str, Any]],
) -> tuple[SourceDocument, dict[str, dict[str, Any]]]:
    old_payload = old_payload or {}
    old_attachments_payload = _old_attachments_payload(store, source, source_id)
    conflicts_by_field = {
        str(item.get("field_name")): dict(item)
        for item in document.metadata_conflicts
    }
    reports: dict[str, dict[str, Any]] = {}
    final_values: dict[str, Any] = {}
    preserve_fields: set[str] = set()

    for field in ENRICH_FIELDS:
        if field == "attachments":
            new_value = _field_value(document, "attachments")
            old_value = old_attachments_payload
            if any(not item["allowed"] for item in new_value) and new_value:
                status = "blocked"
            elif new_value and not _same_value(new_value, old_value):
                status = "resolved"
            elif new_value or old_value:
                status = "unchanged"
            else:
                status = "unavailable"
            reports[field] = {
                "status": status,
                "before": old_value,
                "after": new_value,
            }
            if not new_value and old_value:
                final_values[field] = old_value
                preserve_fields.add(field)
            else:
                final_values[field] = new_value
            continue

        new_value = _field_value(document, field)
        old_value = _old_field_value(old_payload, field)
        conflict = conflicts_by_field.get(field)
        new_ok = _meaningful(field, new_value)
        old_ok = _meaningful(field, old_value)
        detail: dict[str, Any] = {}
        if conflict is not None:
            status = "conflict"
            detail["conflict"] = conflict
            if old_ok:
                final_values[field] = old_value
                preserve_fields.add(field)
            else:
                final_values[field] = new_value
        elif new_ok:
            if old_ok and _same_value(old_value, new_value):
                status = "unchanged"
                final_values[field] = old_value
            else:
                status = "resolved"
                final_values[field] = new_value
        else:
            if old_ok:
                status = "unchanged"
                final_values[field] = old_value
                preserve_fields.add(field)
            else:
                if field == "content_text" and any(
                    not item.allowed for item in document.attachments
                ):
                    status = "blocked"
                elif old_value:
                    status = "unchanged"
                    final_values[field] = old_value
                    preserve_fields.add(field)
                else:
                    status = "unavailable"
                    final_values[field] = new_value
                if field == "fields" and final_values.get(field) is None:
                    final_values[field] = []
        reports[field] = {
            "status": status,
            "before": _jsonable(old_value),
            "after": _jsonable(new_value),
            **detail,
        }

    inferred_fields = _inferred_fields_from_evidence(document.metadata_evidence)
    old_inferred = _inferred_fields_from_evidence(old_evidence)
    if inferred_fields:
        majors_status = (
            "unchanged"
            if set(inferred_fields) == set(old_inferred)
            else "resolved"
        )
    elif old_inferred:
        majors_status = "unchanged"
        inferred_fields = old_inferred
    else:
        majors_status = "unavailable"
    reports["majors"] = {
        "status": majors_status,
        "before": list(old_inferred),
        "after": list(inferred_fields),
        "evidence_type": "inferred",
    }

    content_text = final_values.get("content_text")
    if content_text is None:
        content_text = document.content_text
    candidate_content_changed = content_text != (document.content_text or "")
    attachments = document.attachments
    if not attachments and final_values.get("attachments"):
        attachments = _attachment_refs_from_rows(final_values["attachments"])
    adjusted_evidence = list(document.metadata_evidence)
    if preserve_fields and old_evidence:
        existing_keys = {
            (
                str(_evidence_attr(item, "field_name")),
                str(_evidence_attr(item, "value")),
                str(_evidence_attr(item, "evidence_type")),
                str(_evidence_attr(item, "field_path")),
                str(_evidence_attr(item, "source_hash")),
                str(_evidence_attr(item, "source_tab")),
                str(_evidence_attr(item, "taxonomy_hash")),
            )
            for item in adjusted_evidence
        }
        for row in old_evidence:
            if str(row.get("field_name")) not in preserve_fields:
                continue
            evidence = MetadataEvidence(
                field_name=str(row.get("field_name")),
                value=str(row.get("value")),
                evidence_type=str(row.get("evidence_type")),
                field_path=str(row.get("field_path")),
                source_hash=row.get("source_hash"),
                source_tab=row.get("source_tab"),
                taxonomy_hash=row.get("taxonomy_hash"),
            )
            key = (
                evidence.field_name,
                evidence.value,
                evidence.evidence_type,
                evidence.field_path,
                str(evidence.source_hash),
                str(evidence.source_tab),
                str(evidence.taxonomy_hash),
            )
            if key not in existing_keys:
                existing_keys.add(key)
                adjusted_evidence.append(evidence)

    adjusted = replace(
        document,
        document_number=final_values.get("document_number", document.document_number),
        title=final_values.get("title", document.title),
        issue_date=_parse_iso_date(final_values.get("issue_date", document.issue_date)),
        effect_date=_parse_iso_date(final_values.get("effect_date", document.effect_date)),
        expire_date=_parse_iso_date(final_values.get("expire_date", document.expire_date)),
        doc_group=final_values.get("doc_group", document.doc_group),
        doc_type=final_values.get("doc_type", document.doc_type),
        effect_status=final_values.get("effect_status", document.effect_status),
        organs=tuple(final_values.get("organs", document.organs)),
        fields=tuple(final_values.get("fields", document.fields)),
        regions=tuple(final_values.get("regions", document.regions)),
        content_text=content_text,
        content_html=None if candidate_content_changed else document.content_html,
        attachments=attachments,
        metadata_evidence=tuple(adjusted_evidence),
    )
    return adjusted, reports


def _blocked_result(source_id: str, error: str) -> dict[str, Any]:
    return {
        "source_id": source_id,
        "changed": False,
        "reason": "blocked",
        "error": error,
        "fields": {
            field: {"status": "blocked", "error": error}
            for field in (*ENRICH_FIELDS, "majors")
        },
    }


def _apply_document(
    store: NationalStore,
    source: str,
    source_id: str,
    document: SourceDocument,
    *,
    now: datetime,
) -> dict[str, Any]:
    link = store.get_source_document(source, source_id)
    old_revision_id: str | None = None
    old_payload: Mapping[str, Any] | None = None
    if link is not None:
        current = store.get_document(str(link["document_id"]))
        if current is not None and current.get("current_revision_id"):
            old_revision_id = str(current["current_revision_id"])
            try:
                old_payload = load_legal_payload(store, old_revision_id)
            except (
                ObjectIntegrityError,
                KeyError,
                OSError,
                json.JSONDecodeError,
                UnicodeDecodeError,
            ) as exc:
                return _blocked_result(source_id, f"{type(exc).__name__}: {exc}")
    old_evidence = (
        _old_evidence_rows(store, old_revision_id) if old_revision_id else []
    )
    adjusted, reports = _build_adjusted_document(
        store,
        source,
        source_id,
        document,
        old_payload=old_payload,
        old_revision_id=old_revision_id,
        old_evidence=old_evidence,
    )
    sync_result = sync_document(store, adjusted, now=now)
    return {
        "source_id": source_id,
        "source": source,
        "document_id": sync_result.document_id,
        "previous_revision_id": old_revision_id,
        "revision_id": sync_result.revision_id,
        "changed": sync_result.changed,
        "reason": sync_result.reason,
        "legal_content_hash": sync_result.legal_content_hash,
        "fields": reports,
        "conflicts": [
            dict(item) for item in adjusted.metadata_conflicts
        ],
        "inferred_fields": list(
            _inferred_fields_from_evidence(adjusted.metadata_evidence)
        ),
    }


def _priority_for_id(
    store: NationalStore,
    source: str,
    source_id: str,
) -> int:
    record = store.get_source_record(source, source_id)
    return source_record_priority(record)


def _export_payload(
    source: str,
    log_entries: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    responses: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for entry in log_entries:
        if entry.get("kind") != "detail":
            continue
        source_id = str(entry.get("source_id") or "").strip()
        tab = str(entry.get("tab") or "noidung").strip()
        body = bytes(entry.get("body") or b"")
        response_hash = str(entry.get("response_hash") or "")
        key = (source_id, tab, response_hash)
        if not source_id or not response_hash or key in seen:
            continue
        seen.add(key)
        headers = {}
        content_type = (entry.get("headers") or {}).get("content-type")
        if content_type:
            headers["content-type"] = str(content_type)
        responses.append(
            {
                "kind": "detail",
                "source_id": source_id,
                "tab": tab,
                "status": int(entry.get("status") or 200),
                "headers": headers,
                "source_url": str(entry.get("source_url") or ""),
                "readable_url": entry.get("readable_url"),
                "fetched_at": str(entry.get("fetched_at") or ""),
                "response_hash": response_hash,
                "byte_size": len(body),
                "body_base64": base64.b64encode(body).decode("ascii"),
            }
        )
    return {
        "export_version": 1,
        "source": source,
        "responses": responses,
    }


def write_offline_export(
    path: str | Path,
    payload: Mapping[str, Any],
) -> str:
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    temp = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temp.open("wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, target)
    finally:
        try:
            temp.unlink(missing_ok=True)
        except OSError:
            pass
    return str(target)


def enrich_documents(
    store: NationalStore,
    source_ids: Iterable[str],
    *,
    mode: str,
    portal: Portal | None = None,
    taxonomy: TaxonomyCatalog | None = None,
    save_export: str | Path | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    if mode not in {"from_store", "portal"}:
        raise ValueError(f"unknown enrich mode: {mode}")
    timestamp = _utc_now(now)
    source = portal.config.name if portal is not None else DEFAULT_SOURCE
    taxonomy_object = _ensure_taxonomy_object(store, taxonomy, now=timestamp)
    cleaned_ids = [str(item).strip() for item in source_ids if str(item).strip()]
    unique_ids = list(dict.fromkeys(cleaned_ids))
    priority_by_id = {
        source_id: _priority_for_id(store, source, source_id)
        for source_id in unique_ids
    }
    ordered_ids = sorted(
        unique_ids,
        key=lambda item: (priority_by_id[item], item),
    )
    results: list[dict[str, Any]] = []
    blocked_globally: str | None = None
    log_start = len(getattr(portal, "response_log", [])) if portal is not None else 0
    for source_id in ordered_ids:
        if blocked_globally is not None:
            results.append(_blocked_result(source_id, blocked_globally))
            continue
        try:
            if mode == "from_store":
                document = load_stored_source_document(
                    store,
                    source,
                    source_id,
                    taxonomy=taxonomy,
                )
            else:
                if portal is None:
                    raise ValueError("portal mode requires a Portal")
                document = portal.detail(source_id)
        except SourceBlockedError as exc:
            blocked_globally = str(exc)
            results.append(_blocked_result(source_id, blocked_globally))
            continue
        except (
            NationalError,
            ObjectIntegrityError,
            SchemaMismatchError,
            SourceRequestError,
            KeyError,
            ValueError,
            OSError,
            json.JSONDecodeError,
        ) as exc:
            results.append(_blocked_result(source_id, f"{type(exc).__name__}: {exc}"))
            continue
        try:
            results.append(
                _apply_document(
                    store,
                    source,
                    source_id,
                    document,
                    now=timestamp,
                )
            )
        except Exception as exc:
            results.append(_blocked_result(source_id, f"{type(exc).__name__}: {exc}"))
            continue

    export_path = None
    export_count = 0
    if save_export is not None:
        if portal is None:
            raise ValueError("save_export requires portal mode")
        log_entries = list(portal.response_log[log_start:])
        payload = _export_payload(source, log_entries)
        export_path = write_offline_export(save_export, payload)
        export_count = len(payload["responses"])

    status_counts = {status: 0 for status in FIELD_STATUSES}
    field_status_counts: dict[str, dict[str, int]] = {
        field: {status: 0 for status in FIELD_STATUSES}
        for field in (*ENRICH_FIELDS, "majors")
    }
    for result in results:
        for field, report in result.get("fields", {}).items():
            status = str(report.get("status") or "unavailable")
            if status in status_counts:
                status_counts[status] += 1
            if field in field_status_counts and status in field_status_counts[field]:
                field_status_counts[field][status] += 1
    diagnostics = _store_diagnostics(store)
    return {
        "status": "completed",
        "mode": mode,
        "source": source,
        "taxonomy_hash": taxonomy.taxonomy_hash if taxonomy else None,
        "taxonomy_object_path": taxonomy_object,
        "export_path": export_path,
        "export_response_count": export_count,
        "ids": ordered_ids,
        "results": results,
        "summary": {
            "counts": status_counts,
            "by_field": field_status_counts,
            "changed": sum(1 for item in results if item.get("changed")),
            "unchanged": sum(1 for item in results if not item.get("changed")),
        },
        "diagnostics": diagnostics,
    }


def _store_diagnostics(store: NationalStore) -> dict[str, Any]:
    with store._connect() as connection:
        responses = connection.execute(
            "SELECT source_id, tab, metadata_json FROM source_responses"
        ).fetchall()
        missing_group = 0
        missing_majors_ids: set[str] = set()
        for row in responses:
            try:
                metadata = json.loads(str(row["metadata_json"] or "{}"))
            except json.JSONDecodeError:
                metadata = {}
            if not isinstance(metadata, dict):
                metadata = {}
            if "docGroup" not in metadata and "docGroupName" not in metadata:
                missing_group += 1
            if not metadata.get("majors"):
                missing_majors_ids.add(str(row["source_id"]))
        source_records = connection.execute(
            "SELECT fields_json FROM source_records"
        ).fetchall()
        field_buckets = {"classified": 0, "unclassified": 0}
        empty_fields = 0
        placeholder_fields = 0
        for row in source_records:
            try:
                values = json.loads(str(row["fields_json"] or "[]"))
            except json.JSONDecodeError:
                values = []
            bucket = classify_field_bucket(values)
            field_buckets[bucket] = field_buckets.get(bucket, 0) + 1
            if isinstance(values, list):
                if not values:
                    empty_fields += 1
                elif any(
                    str(item).strip().casefold() == "chưa phân loại"
                    for item in values
                ):
                    placeholder_fields += 1
        evidence_counts = {
            str(row["evidence_type"]): int(row["total"])
            for row in connection.execute(
                """
                SELECT evidence_type, COUNT(*) AS total
                FROM source_metadata_evidence
                GROUP BY evidence_type
                """
            ).fetchall()
        }
    return {
        "source_responses_missing_group_key": missing_group,
        "source_responses_missing_majors_ids": sorted(missing_majors_ids),
        "fields_bucket_counts": field_buckets,
        "fields_empty_count": empty_fields,
        "fields_unclassified_placeholder_count": placeholder_fields,
        "metadata_evidence_counts": evidence_counts,
    }
