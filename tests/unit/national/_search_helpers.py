"""Local SQLite-backed search backend and builders for unit tests."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from datetime import date, datetime, timezone
from typing import Sequence

from legal_scraper.national.documents import SourceDocument, store_document
from legal_scraper.national.graph import SnapshotNotReadyError
from legal_scraper.national.identity import normalize_document_number
from legal_scraper.national.parse import ParsedDocument, parse_document, store_parsed_document
from legal_scraper.national.search import (
    DocumentSummary,
    PassageRecord,
    SearchBackendError,
)
from legal_scraper.national.store import NationalStore


def _json_list(value: str | None) -> list[str]:
    if not value:
        return []
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, list):
        return []
    return [str(item) for item in parsed]


def make_source_document(
    content_html: str,
    *,
    source_id: str,
    document_number: str | None,
    title: str = "Văn bản mẫu",
    organs: tuple[str, ...] = ("Quốc hội",),
    fields: tuple[str, ...] = ("Giao thông",),
    regions: tuple[str, ...] = (),
    doc_type: str = "Luật",
    effect_status: str = "Còn hiệu lực",
) -> SourceDocument:
    return SourceDocument(
        source="phapluat.gov.vn",
        source_id=source_id,
        document_number=document_number,
        title=title,
        issue_date=date(2024, 1, 1),
        effect_date=date(2025, 1, 1),
        doc_group="Văn bản pháp quy",
        doc_type=doc_type,
        effect_status=effect_status,
        organs=organs,
        fields=fields,
        regions=regions,
        content_html=content_html,
        raw_metadata={"docGUId": source_id},
        source_url=f"https://phapluat.gov.vn/api/legal-documents/detail?docGUId={source_id}&tabName=noidung",
        readable_url=f"https://phapluat.gov.vn/legal-documents/{source_id}",
        fetched_at=datetime(2026, 12, 15, tzinfo=timezone.utc),
    )


def persist_document(
    store: NationalStore,
    document: SourceDocument,
) -> tuple[str, str, ParsedDocument]:
    stored = store_document(store, document)
    parsed = parse_document(
        document,
        document_id=stored.document_id,
        revision_id=stored.revision_id,
    )
    store_parsed_document(store, parsed)
    return stored.document_id, stored.revision_id, parsed


def _path_has(path: str, kind: str, label: str) -> bool:
    pattern = rf"(?:^|/){re.escape(kind)}:{re.escape(label)}(?:/|#|$)"
    return bool(re.search(pattern, path))


class LocalSearchBackend:
    def __init__(self, store: NationalStore, *, unavailable: bool = False) -> None:
        self.store = store
        self.unavailable = unavailable
        self.fulltext_queries: list[str] = []
        self._records: dict[str, list[PassageRecord]] = {}
        self._documents: dict[str, dict[str, DocumentSummary]] = {}
        self._build()

    def _build(self) -> None:
        for snapshot in self.store.list_snapshots():
            snapshot_id = snapshot["snapshot_id"]
            records: list[PassageRecord] = []
            documents: dict[str, DocumentSummary] = {}
            metadata_rows = self.store.list_snapshot_revision_metadata(snapshot_id)
            if not metadata_rows:
                raise SearchBackendError(
                    f"snapshot {snapshot_id} has no frozen metadata; run migrate-snapshots"
                )
            for row in metadata_rows:
                revision_id = str(row["revision_id"])
                metadata = row["metadata"]
                document = metadata.get("document") or {}
                revision = metadata.get("revision") or {}
                collections = metadata.get("collections") or {}
                document_id = str(
                    metadata.get("document_id")
                    or document.get("document_id")
                    or ""
                )
                if not document_id:
                    continue
                canonical_number = (
                    document.get("canonical_number")
                    or revision.get("document_number")
                )
                normalized_number = (
                    document.get("normalized_number")
                    or normalize_document_number(canonical_number)
                )
                fields = tuple(
                    str(item) for item in (revision.get("fields") or [])
                )
                issuers = tuple(
                    str(item) for item in (revision.get("organs") or [])
                )
                regions = tuple(
                    str(item) for item in (revision.get("regions") or [])
                ) or tuple(
                    str(region.get("region_code"))
                    for region in (collections.get("regions") or [])
                    if region.get("region_code")
                )
                title = str(
                    revision.get("title") or document.get("title") or ""
                )
                jurisdiction = revision.get("jurisdiction") or document.get(
                    "jurisdiction"
                )
                documents[document_id] = DocumentSummary(
                    document_id=document_id,
                    canonical_number=canonical_number,
                    normalized_number=normalized_number,
                    title=title,
                    jurisdiction=jurisdiction,
                )
                for span in self.store.list_spans(revision_id):
                    records.append(
                        PassageRecord(
                            passage_id=str(span["span_id"]),
                            span_id=str(span["span_id"]),
                            revision_id=revision_id,
                            document_id=document_id,
                            snapshot_id=snapshot_id,
                            source=str(
                                metadata.get("source")
                                or revision.get("source")
                                or ""
                            ),
                            source_id=str(
                                metadata.get("source_id")
                                or revision.get("source_id")
                                or ""
                            ),
                            document_number=revision.get("document_number"),
                            title=title,
                            issuers=issuers,
                            fields=fields,
                            regions=regions,
                            jurisdiction=jurisdiction,
                            section_id=str(span["section_id"]),
                            structural_path=str(span["structural_path"]),
                            kind=str(span["kind"]),
                            label=span.get("label"),
                            text=str(span["text"]),
                            start_offset=int(span["start_offset"]),
                            end_offset=int(span["end_offset"]),
                            parent_span_id=span.get("parent_span_id"),
                            table_title=span.get("table_title"),
                            table_units=tuple(_json_list(span.get("table_units_json"))),
                            review_required=bool(span.get("review_required")),
                            legal_content_hash=revision.get("legal_content_hash"),
                            score=0.0,
                        )
                    )
            self._records[snapshot_id] = records
            self._documents[snapshot_id] = documents

    def ensure_ready(self, snapshot_id: str) -> None:
        if self.unavailable:
            raise SearchBackendError("simulated graph connection loss")
        snapshot = self.store.get_snapshot(snapshot_id)
        if snapshot is None or snapshot.get("status") != "ready":
            raise SnapshotNotReadyError(f"snapshot not ready: {snapshot_id}")

    def find_documents_by_number(
        self,
        snapshot_id: str,
        normalized_numbers: Sequence[str],
    ) -> list[DocumentSummary]:
        self.ensure_ready(snapshot_id)
        wanted = {item for item in normalized_numbers if item}
        if not wanted:
            return []
        docs = [
            document
            for document in self._documents.get(snapshot_id, {}).values()
            if (document.normalized_number or normalize_document_number(document.canonical_number))
            in wanted
        ]
        docs.sort(key=lambda item: item.document_id)
        return docs

    def passages_for_documents(
        self,
        snapshot_id: str,
        document_ids: Sequence[str],
        *,
        article: str | None = None,
        clause: str | None = None,
        point: str | None = None,
        section_prefix: str | None = None,
        limit: int = 100,
    ) -> list[PassageRecord]:
        self.ensure_ready(snapshot_id)
        wanted_docs = {str(item) for item in document_ids}
        matches: list[PassageRecord] = []
        for record in self._records.get(snapshot_id, []):
            if record.document_id not in wanted_docs:
                continue
            if article and not _path_has(record.structural_path, "article", article):
                continue
            if clause and not _path_has(record.structural_path, "clause", clause):
                continue
            if point and not _path_has(record.structural_path, "point", point):
                continue
            if section_prefix and not record.section_id.startswith(section_prefix):
                continue
            matches.append(record)
        matches.sort(key=lambda item: (item.document_id, item.start_offset, item.passage_id))
        return matches[:limit]

    def fulltext_search(
        self,
        snapshot_id: str,
        escaped_query: str,
        *,
        limit: int = 20,
        document_ids: Sequence[str] | None = None,
    ) -> list[PassageRecord]:
        self.ensure_ready(snapshot_id)
        self.fulltext_queries.append(escaped_query)
        terms = [match.casefold() for match in re.findall(r'"([^"]+)"', escaped_query)]
        if not terms:
            return []
        allowed_docs = {str(item) for item in document_ids} if document_ids is not None else None
        scored: list[PassageRecord] = []
        for record in self._records.get(snapshot_id, []):
            if allowed_docs is not None and record.document_id not in allowed_docs:
                continue
            text = record.text.casefold()
            score = sum(1 for term in terms if term in text)
            if score > 0:
                scored.append(replace(record, score=float(score)))
        scored.sort(key=lambda item: (-item.score, item.passage_id))
        return scored[:limit]

    def fetch_passages(
        self,
        snapshot_id: str,
        passage_ids: Sequence[str],
    ) -> list[PassageRecord]:
        self.ensure_ready(snapshot_id)
        by_id = {record.passage_id: record for record in self._records.get(snapshot_id, [])}
        return [by_id[item] for item in passage_ids if item in by_id]

    def related_passages(
        self,
        snapshot_id: str,
        revision_ids: Sequence[str],
        terms: Sequence[str],
        *,
        limit: int = 10,
    ) -> list[PassageRecord]:
        self.ensure_ready(snapshot_id)
        wanted_revisions = {str(item) for item in revision_ids}
        lowered_terms = [term.casefold() for term in terms if term.strip()]
        markers = (
            "được hiểu là",
            "trừ trường hợp",
            "ngoại lệ",
            "định nghĩa",
            "bao gồm",
        )
        matches: list[PassageRecord] = []
        for record in self._records.get(snapshot_id, []):
            if record.revision_id not in wanted_revisions:
                continue
            lowered = record.text.casefold()
            if not any(marker in lowered for marker in markers):
                continue
            if (
                lowered_terms
                and not any(term in lowered for term in lowered_terms)
                and "ngoại lệ" not in lowered
            ):
                continue
            matches.append(record)
        matches.sort(key=lambda item: item.passage_id)
        return matches[:limit]
