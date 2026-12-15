"""Offline synthetic acceptance suite for national retrieval and applicability.

The fixture is hand-authored for functional verification only. It is not official
legal data and does not measure real-world legal accuracy or national completeness.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import tempfile
import unicodedata
import uuid
from dataclasses import replace
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence
from unittest import mock

from legal_scraper.national.answers import Answer, Question, answer
from legal_scraper.national.applicability import approve_rule, register_rule
from legal_scraper.national.documents import SourceDocument, store_document
from legal_scraper.national.identity import normalize_document_number
from legal_scraper.national.parse import parse_document, store_parsed_document
from legal_scraper.national.search import (
    DocumentSummary,
    PassageRecord,
    SearchBackendError,
)
from legal_scraper.national.source import NationalError
from legal_scraper.national.store import NationalStore
from legal_scraper.national.vectors import (
    EmbeddingSpec,
    VectorIndexNotReadyError,
    build_vector_index,
)


logger = logging.getLogger(__name__)

FIXTURE_NOW = datetime(2026, 12, 15, tzinfo=timezone.utc)
ACCEPTANCE_SNAPSHOT = "acceptance-snapshot"
ACCEPTANCE_SPEC = EmbeddingSpec(
    model_name="acceptance/lexical-hash",
    model_version="acceptance-lexical-v1",
    preprocessing="acceptance-lowerword-hash-v1",
    dimensions=32,
    index_name="national_passage_embedding",
    max_chunk_chars=1200,
    chunking_version="structural-line-sentence-v1",
)
EXPECTED_CATEGORIES = {
    "retrieval": 20,
    "applicability": 20,
    "hard_negative_history": 20,
}
_TOKEN_RE = re.compile(r"\w+", re.UNICODE)
_PATH_HAS_TEMPLATE = r"(?:^|/){kind}:{label}(?:/|#|$)"


class AcceptanceFixtureError(NationalError):
    """The acceptance fixture is malformed or inconsistent."""


class LexicalEmbeddingProvider:
    """Deterministic local bag-of-words provider for repeatable hybrid comparison."""

    def __init__(self, spec: EmbeddingSpec = ACCEPTANCE_SPEC) -> None:
        self.spec = spec

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.spec.dimensions
        tokens = [
            token.casefold()
            for token in _TOKEN_RE.findall(unicodedata.normalize("NFC", text or ""))
            if len(token) >= 2
        ]
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "big") % self.spec.dimensions
            vector[bucket] += 1.0
        norm = math.sqrt(sum(item * item for item in vector))
        if norm == 0:
            vector[0] = 1.0
            return vector
        return [item / norm for item in vector]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


def _json_list(value: Any) -> tuple[str, ...]:
    if not value:
        return ()
    if isinstance(value, (list, tuple)):
        return tuple(str(item) for item in value)
    try:
        parsed = json.loads(str(value))
    except json.JSONDecodeError:
        return ()
    if not isinstance(parsed, list):
        return ()
    return tuple(str(item) for item in parsed)


def _path_has(path: str, kind: str, label: str | None) -> bool:
    if not label:
        return True
    pattern = _PATH_HAS_TEMPLATE.format(kind=re.escape(kind), label=re.escape(label))
    return bool(re.search(pattern, path or ""))


class AcceptanceSearchBackend:
    """Offline SQLite-backed SearchBackend using stored vector chunks."""

    def __init__(self, store: NationalStore) -> None:
        self.store = store
        self._records: dict[str, list[PassageRecord]] = {}
        self._documents: dict[str, dict[str, DocumentSummary]] = {}
        self._build()

    def _build(self) -> None:
        for snapshot in self.store.list_snapshots():
            snapshot_id = str(snapshot["snapshot_id"])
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
                document_id = str(metadata.get("document_id") or document.get("document_id") or "")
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
                fields = tuple(str(item) for item in (revision.get("fields") or []))
                issuers = tuple(str(item) for item in (revision.get("organs") or []))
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
                            source=str(metadata.get("source") or revision.get("source") or ""),
                            source_id=str(metadata.get("source_id") or revision.get("source_id") or ""),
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
        snapshot = self.store.get_snapshot(snapshot_id)
        if snapshot is None or snapshot.get("status") != "ready":
            raise SearchBackendError(f"snapshot not ready: {snapshot_id}")

    def find_documents_by_number(
        self,
        snapshot_id: str,
        normalized_numbers: Sequence[str],
    ) -> list[DocumentSummary]:
        self.ensure_ready(snapshot_id)
        wanted = {item for item in normalized_numbers if item}
        if not wanted:
            return []
        matches = [
            document
            for document in self._documents.get(snapshot_id, {}).values()
            if (document.normalized_number or normalize_document_number(document.canonical_number))
            in wanted
        ]
        matches.sort(key=lambda item: item.document_id)
        return matches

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
        by_id = {
            record.passage_id: record
            for record in self._records.get(snapshot_id, [])
        }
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
        markers = ("được hiểu là", "trừ trường hợp", "ngoại lệ", "định nghĩa", "bao gồm")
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

    def assert_hybrid_ready(
        self,
        snapshot_id: str,
        spec: EmbeddingSpec | None = None,
    ) -> None:
        self.ensure_ready(snapshot_id)
        record = self.store.get_pinned_snapshot_vector_index(snapshot_id)
        if record is None:
            raise VectorIndexNotReadyError(
                f"hybrid index is not ready for snapshot {snapshot_id}"
            )
        if spec is not None and (
            str(record["model_name"]) != spec.model_name
            or str(record["model_version"]) != spec.model_version
            or str(record["preprocessing"]) != spec.preprocessing
            or int(record["dimensions"]) != int(spec.dimensions)
            or str(record["index_name"]) != spec.index_name
            or str(record["chunking_version"]) != spec.chunking_signature
        ):
            raise VectorIndexNotReadyError("hybrid spec does not match the stored index")

    def vector_search(
        self,
        snapshot_id: str,
        query_vector: Sequence[float],
        *,
        limit: int = 20,
        document_ids: Sequence[str] | None = None,
        index_name: str = "national_passage_embedding",
        model_version: str | None = None,
        preprocessing: str | None = None,
        dimensions: int | None = None,
    ) -> list[PassageRecord]:
        self.ensure_ready(snapshot_id)
        if dimensions is not None and len(query_vector) != int(dimensions):
            raise SearchBackendError("query vector dimensions do not match the index")
        record = self.store.get_pinned_snapshot_vector_index(snapshot_id)
        if record is None:
            raise VectorIndexNotReadyError(
                f"hybrid index is not ready for snapshot {snapshot_id}"
            )
        if index_name != str(record["index_name"]):
            raise VectorIndexNotReadyError(
                "hybrid spec does not match the stored index"
            )
        if (
            model_version is not None
            and str(model_version) != str(record["model_version"])
        ) or (
            preprocessing is not None
            and str(preprocessing) != str(record["preprocessing"])
        ) or (
            dimensions is not None
            and int(dimensions) != int(record["dimensions"])
        ):
            raise VectorIndexNotReadyError(
                "hybrid spec does not match the stored index"
            )
        pinned_model_name = str(record["model_name"])
        chunks = self.store.list_vector_chunks_for_snapshot(
            snapshot_id,
            model_name=pinned_model_name,
            model_version=str(record["model_version"]),
            preprocessing=str(record["preprocessing"]),
            dimensions=int(record["dimensions"]),
            chunking_version=str(record["chunking_version"]),
        )
        allowed_docs = {str(item) for item in document_ids} if document_ids is not None else None
        records_by_id = {
            record.passage_id: record
            for record in self._records.get(snapshot_id, [])
        }
        best: dict[str, float] = {}
        for chunk in chunks:
            record = records_by_id.get(str(chunk["passage_id"]))
            if record is None:
                continue
            if allowed_docs is not None and record.document_id not in allowed_docs:
                continue
            vector = chunk["vector"]
            score = sum(
                float(left) * float(right)
                for left, right in zip(query_vector, vector)
            )
            passage_id = record.passage_id
            if passage_id not in best or score > best[passage_id]:
                best[passage_id] = score
        scored = [
            replace(records_by_id[passage_id], score=score)
            for passage_id, score in best.items()
        ]
        scored.sort(key=lambda item: (-item.score, item.passage_id))
        return scored[:limit]


def _load_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AcceptanceFixtureError(f"cannot load fixture JSON: {path}") from exc
    if not isinstance(payload, dict):
        raise AcceptanceFixtureError(f"fixture root must be an object: {path}")
    return payload


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_fixtures(
    corpus: Mapping[str, Any],
    cases_payload: Mapping[str, Any],
) -> list[dict[str, Any]]:
    documents = corpus.get("documents")
    cases = cases_payload.get("cases")
    if not isinstance(documents, list) or not documents:
        raise AcceptanceFixtureError("corpus must contain a non-empty documents list")
    if not isinstance(cases, list):
        raise AcceptanceFixtureError("cases payload must contain a cases list")
    if bool(corpus.get("synthetic_fixture")) is not True or bool(
        cases_payload.get("synthetic_fixture")
    ) is not True:
        raise AcceptanceFixtureError("acceptance fixtures must be marked synthetic_fixture=true")
    doc_map: dict[str, dict[str, Any]] = {}
    for document in documents:
        if not isinstance(document, dict):
            raise AcceptanceFixtureError("each corpus document must be an object")
        source_id = str(document.get("source_id") or "")
        if not source_id or source_id in doc_map:
            raise AcceptanceFixtureError(f"duplicate or missing source_id: {source_id}")
        for field in ("source", "document_number", "title", "content_html"):
            if not str(document.get(field) or "").strip():
                raise AcceptanceFixtureError(
                    f"document {source_id} missing required field {field}"
                )
        doc_map[source_id] = dict(document)
    if len(cases) != 60:
        raise AcceptanceFixtureError(f"expected 60 cases, got {len(cases)}")
    category_counts: dict[str, int] = {}
    subcategory_counts: dict[str, int] = {}
    case_ids: set[str] = set()
    for case in cases:
        if not isinstance(case, dict):
            raise AcceptanceFixtureError("each case must be an object")
        case_id = str(case.get("case_id") or "")
        if not case_id or case_id in case_ids:
            raise AcceptanceFixtureError(f"duplicate or missing case_id: {case_id}")
        case_ids.add(case_id)
        category = str(case.get("category") or "")
        category_counts[category] = category_counts.get(category, 0) + 1
        subcategory = str(case.get("subcategory") or "")
        subcategory_counts[subcategory] = subcategory_counts.get(subcategory, 0) + 1
        if not str(case.get("query") or "").strip():
            raise AcceptanceFixtureError(f"case {case_id} missing query")
        if str(case.get("mode") or "") not in {"lookup", "applicability"}:
            raise AcceptanceFixtureError(f"case {case_id} has invalid mode")
        if not str(case.get("expected_status") or "").strip():
            raise AcceptanceFixtureError(f"case {case_id} missing expected_status")
        facts = case.get("expected_facts")
        if not isinstance(facts, list) or not facts:
            raise AcceptanceFixtureError(f"case {case_id} missing expected_facts")
        citations = case.get("expected_citations")
        if not isinstance(citations, list):
            raise AcceptanceFixtureError(f"case {case_id} missing expected_citations list")
        for expected in citations:
            if not isinstance(expected, dict):
                raise AcceptanceFixtureError(f"case {case_id} citation must be object")
            source_id = str(expected.get("source_id") or "")
            if source_id not in doc_map:
                raise AcceptanceFixtureError(
                    f"case {case_id} expected citation references unknown source_id {source_id}"
                )
            quote = str(expected.get("quote") or "")
            if len(quote) < 50:
                raise AcceptanceFixtureError(
                    f"case {case_id} expected citation quote is not long verbatim text"
                )
            for field in ("document_number", "structural_path"):
                if not str(expected.get(field) or "").strip():
                    raise AcceptanceFixtureError(
                        f"case {case_id} expected citation missing {field}"
                    )
        if case.get("rules") is not None and not isinstance(case.get("rules"), list):
            raise AcceptanceFixtureError(f"case {case_id} rules must be a list")
    if category_counts != EXPECTED_CATEGORIES:
        raise AcceptanceFixtureError(
            f"category counts {category_counts} do not match {EXPECTED_CATEGORIES}"
        )
    expected_subcategories = {
        "retrieval_active": 10,
        "retrieval_expired": 10,
        "applicability_yes": 10,
        "applicability_no_certain_answer": 10,
        "history": 10,
        "hard_negative": 10,
    }
    for name, expected_count in expected_subcategories.items():
        if subcategory_counts.get(name, 0) != expected_count:
            raise AcceptanceFixtureError(
                f"subcategory {name} expected {expected_count}, got {subcategory_counts.get(name, 0)}"
            )
    return list(cases)


def _source_document(document: Mapping[str, Any]) -> SourceDocument:
    fetched_raw = document.get("fetched_at")
    fetched_at = (
        datetime.fromisoformat(str(fetched_raw))
        if fetched_raw
        else FIXTURE_NOW
    )
    return SourceDocument(
        source=str(document["source"]),
        source_id=str(document["source_id"]),
        document_number=document.get("document_number"),
        title=str(document.get("title") or ""),
        issue_date=date.fromisoformat(document["issue_date"])
        if document.get("issue_date")
        else None,
        effect_date=date.fromisoformat(document["effect_date"])
        if document.get("effect_date")
        else None,
        expire_date=date.fromisoformat(document["expire_date"])
        if document.get("expire_date")
        else None,
        doc_group=document.get("doc_group"),
        doc_type=document.get("doc_type"),
        effect_status=document.get("effect_status"),
        organs=tuple(document.get("organs") or ()),
        fields=tuple(document.get("fields") or ()),
        regions=tuple(document.get("regions") or ()),
        content_html=document.get("content_html"),
        raw_metadata={"docGUId": document["source_id"], "syntheticFixture": True},
        source_url=(
            f"https://phapluat.gov.vn/api/legal-documents/detail"
            f"?docGUId={document['source_id']}&tabName=noidung"
        ),
        readable_url=f"https://phapluat.gov.vn/legal-documents/{document['source_id']}",
        fetched_at=fetched_at,
        jurisdiction=document.get("jurisdiction"),
        level=document.get("level"),
    )


def _populate_store(
    store: NationalStore,
    corpus: Mapping[str, Any],
) -> tuple[str, dict[str, Any]]:
    source_map: dict[str, Any] = {}
    revision_ids: list[str] = []
    deterministic_ids = iter(range(1, 100000))

    def _next_uuid() -> uuid.UUID:
        return uuid.UUID(int=next(deterministic_ids))

    # Stable document IDs make tie-breaking and repeat demonstrations deterministic.
    with mock.patch("uuid.uuid4", side_effect=_next_uuid):
        for entry in corpus["documents"]:
            document = _source_document(entry)
            stored = store_document(store, document, now=FIXTURE_NOW)
            parsed = parse_document(
                document,
                document_id=stored.document_id,
                revision_id=stored.revision_id,
            )
            store_parsed_document(store, parsed, now=FIXTURE_NOW)
            source_map[document.source_id] = stored
            revision_ids.append(stored.revision_id)
        store.create_snapshot(
            ACCEPTANCE_SNAPSHOT,
            revision_ids,
            status="ready",
            now=FIXTURE_NOW,
        )
    return ACCEPTANCE_SNAPSHOT, source_map


def _find_span(store: NationalStore, stored: Any, selector: Mapping[str, Any]) -> dict[str, Any]:
    kind = str(selector.get("kind") or "article")
    label = selector.get("label")
    spans = store.list_spans(stored.revision_id)
    for span in spans:
        if str(span.get("kind")) != kind:
            continue
        if label is not None and str(span.get("label")) != str(label):
            continue
        return span
    raise AcceptanceFixtureError(
        f"cannot find span {selector} in revision {stored.revision_id}"
    )


def _register_case_rules(
    store: NationalStore,
    cases: Sequence[Mapping[str, Any]],
    source_map: Mapping[str, Any],
) -> None:
    for case in cases:
        for rule in case.get("rules") or []:
            source_id = str(rule.get("source_id") or case.get("target_source_id") or "")
            if source_id not in source_map:
                raise AcceptanceFixtureError(
                    f"case {case['case_id']} rule references unknown source_id {source_id}"
                )
            stored = source_map[source_id]
            span = _find_span(
                store,
                stored,
                rule.get("span") or {"kind": "article", "label": "1"},
            )
            rule_id = register_rule(
                store,
                document_id=stored.document_id,
                revision_id=stored.revision_id,
                span_id=str(span["span_id"]),
                rule_kind=str(rule.get("rule_kind") or "base"),
                target_scope=str(rule.get("target_scope") or "document"),
                target_document_number=rule.get("target_document_number"),
                target_article=rule.get("target_article"),
                target_clause=rule.get("target_clause"),
                target_point=rule.get("target_point"),
                valid_from=date.fromisoformat(rule["valid_from"])
                if rule.get("valid_from")
                else None,
                valid_to=date.fromisoformat(rule["valid_to"])
                if rule.get("valid_to")
                else None,
                verified_until=date.fromisoformat(rule["verified_until"])
                if rule.get("verified_until")
                else None,
                region_codes=tuple(rule.get("region_codes") or ()),
                central=bool(rule.get("central", True)),
                object_scope=rule.get("object_scope"),
                exceptions=tuple(rule.get("exceptions") or ()),
                applies=bool(rule.get("applies", True)),
                effective_date_basis=rule.get("effective_date_basis"),
                review_status="pending_review",
                now=FIXTURE_NOW,
            )
            if str(rule.get("review") or "pending") == "approved":
                approve_rule(store, rule_id, now=FIXTURE_NOW)


def _question_for(case: Mapping[str, Any], mode: str) -> Question:
    return Question(
        query=str(case["query"]),
        mode=str(case["mode"]),
        as_of=date.fromisoformat(case["as_of"]) if case.get("as_of") else None,
        jurisdiction=case.get("jurisdiction"),
        document_id=case.get("document_id"),
        retrieval_mode=mode,
    )


def _matches_citation(actual: Any, expected: Mapping[str, Any]) -> bool:
    if str(getattr(actual, "status", "")) != "valid":
        return False
    return (
        str(getattr(actual, "source_id", "") or "")
        == str(expected.get("source_id") or "")
        and str(getattr(actual, "document_number", "") or "")
        == str(expected.get("document_number") or "")
        and str(getattr(actual, "structural_path", "") or "")
        == str(expected.get("structural_path") or "")
        and str(getattr(actual, "quote", "") or "") == str(expected.get("quote") or "")
    )


def _evaluate_case(case: Mapping[str, Any], result: Answer) -> dict[str, Any]:
    expected_status = str(case["expected_status"])
    expected_reason = case.get("expected_reason")
    answer_pass = result.status == expected_status
    if expected_reason is not None:
        answer_pass = answer_pass and result.reason == str(expected_reason)
    expected_applicable = case.get("expected_applicable")
    if expected_applicable is not None:
        text = result.answer or ""
        if bool(expected_applicable):
            answer_pass = answer_pass and "Có áp dụng" in text
        else:
            answer_pass = answer_pass and "Không áp dụng" in text
    citations = list(result.citations)
    combined_text = "\n".join(
        [
            result.status,
            result.reason or "",
            result.answer or "",
            *[citation.quote or "" for citation in citations],
            *list(result.missing_fields),
        ]
    )
    fact_pass = all(str(fact) in combined_text for fact in case["expected_facts"])
    expected_citations = list(case["expected_citations"])
    used_actual: set[int] = set()
    matched_expected = 0
    for expected in expected_citations:
        for index, citation in enumerate(citations):
            if index in used_actual:
                continue
            if _matches_citation(citation, expected):
                used_actual.add(index)
                matched_expected += 1
                break
    correct_actual = sum(
        1
        for citation in citations
        if any(_matches_citation(citation, expected) for expected in expected_citations)
    )
    unexpected_actual = len(citations) - correct_actual
    citation_pass = (
        matched_expected == len(expected_citations)
        and (len(expected_citations) > 0 or len(citations) == 0)
    )
    passed = answer_pass and fact_pass and citation_pass
    miss_category: str | None = None
    if not passed:
        if str(case["category"]) == "applicability":
            if result.status == "out_of_coverage" or result.reason == "no_evidence_in_snapshot":
                miss_category = "retrieval_miss"
            elif answer_pass and not citation_pass:
                miss_category = "retrieval_miss"
            else:
                miss_category = "resolver_unknown"
        else:
            miss_category = "retrieval_miss"
    return {
        "case_id": str(case["case_id"]),
        "category": str(case["category"]),
        "subcategory": str(case["subcategory"]),
        "passed": passed,
        "answer_pass": answer_pass,
        "fact_pass": fact_pass,
        "citation_pass": citation_pass,
        "expected_status": expected_status,
        "actual_status": result.status,
        "expected_reason": expected_reason,
        "actual_reason": result.reason,
        "expected_applicable": expected_applicable,
        "expected_citation_count": len(expected_citations),
        "actual_citation_count": len(citations),
        "matched_expected_citations": matched_expected,
        "correct_actual_citations": correct_actual,
        "unexpected_actual_citations": unexpected_actual,
        "actual_answer": (result.answer or "")[:500],
        "actual_citation_keys": [
            f"{citation.source_id}:{citation.document_number}:{citation.structural_path}"
            for citation in citations
        ],
        "miss_category": miss_category,
    }


def _aggregate(case_results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    total = len(case_results)
    answer_passed = sum(1 for item in case_results if item["answer_pass"])
    fact_passed = sum(1 for item in case_results if item["fact_pass"])
    citation_passed = sum(1 for item in case_results if item["citation_pass"])
    overall_passed = sum(1 for item in case_results if item["passed"])
    expected_total = sum(int(item["expected_citation_count"]) for item in case_results)
    actual_total = sum(int(item["actual_citation_count"]) for item in case_results)
    matched_total = sum(int(item["matched_expected_citations"]) for item in case_results)
    correct_actual_total = sum(int(item["correct_actual_citations"]) for item in case_results)
    unexpected_total = sum(int(item["unexpected_actual_citations"]) for item in case_results)
    by_category: dict[str, dict[str, Any]] = {}
    for category in (*EXPECTED_CATEGORIES,):
        subset = [item for item in case_results if item["category"] == category]
        by_category[category] = {
            "cases": len(subset),
            "overall_passed": sum(1 for item in subset if item["passed"]),
            "answer_accuracy": round(
                sum(1 for item in subset if item["answer_pass"]) / len(subset), 6
            )
            if subset
            else None,
            "fact_accuracy": round(
                sum(1 for item in subset if item["fact_pass"]) / len(subset), 6
            )
            if subset
            else None,
            "citation_accuracy": round(
                sum(1 for item in subset if item["citation_pass"]) / len(subset), 6
            )
            if subset
            else None,
        }
    misses = [
        {
            "case_id": item["case_id"],
            "category": item["category"],
            "subcategory": item["subcategory"],
            "miss_category": item["miss_category"],
            "expected_status": item["expected_status"],
            "actual_status": item["actual_status"],
            "expected_reason": item["expected_reason"],
            "actual_reason": item["actual_reason"],
            "answer_pass": item["answer_pass"],
            "fact_pass": item["fact_pass"],
            "citation_pass": item["citation_pass"],
        }
        for item in case_results
        if not item["passed"]
    ]
    miss_summary = {
        "retrieval_miss": sum(
            1 for item in misses if item["miss_category"] == "retrieval_miss"
        ),
        "resolver_unknown": sum(
            1 for item in misses if item["miss_category"] == "resolver_unknown"
        ),
    }
    return {
        "cases": total,
        "overall_passed": overall_passed,
        "overall_pass_rate": round(overall_passed / total, 6) if total else None,
        "answer_accuracy": round(answer_passed / total, 6) if total else None,
        "fact_accuracy": round(fact_passed / total, 6) if total else None,
        "citation_accuracy": round(citation_passed / total, 6) if total else None,
        "citation_precision": round(correct_actual_total / actual_total, 6)
        if actual_total
        else None,
        "citation_recall": round(matched_total / expected_total, 6)
        if expected_total
        else None,
        "counts": {
            "expected_citations": expected_total,
            "actual_citations": actual_total,
            "matched_expected_citations": matched_total,
            "correct_actual_citations": correct_actual_total,
            "unexpected_actual_citations": unexpected_total,
        },
        "by_category": by_category,
        "miss_summary": miss_summary,
        "misses": misses,
        "cases_detail": list(case_results),
    }


def _run_mode(
    cases: Sequence[Mapping[str, Any]],
    *,
    store: NationalStore,
    backend: AcceptanceSearchBackend,
    snapshot_id: str,
    mode: str,
    provider: LexicalEmbeddingProvider | None,
) -> dict[str, Any]:
    case_results: list[dict[str, Any]] = []
    for case in cases:
        question = _question_for(case, mode)
        try:
            result = answer(
                question,
                store=store,
                backend=backend,
                snapshot_id=snapshot_id,
                embedding_provider=provider if mode == "hybrid" else None,
            )
        except Exception as exc:
            logger.warning(
                "national_acceptance_case_error",
                extra={"case_id": case["case_id"], "error_type": type(exc).__name__},
            )
            case_results.append(
                {
                    "case_id": str(case["case_id"]),
                    "category": str(case["category"]),
                    "subcategory": str(case["subcategory"]),
                    "passed": False,
                    "answer_pass": False,
                    "fact_pass": False,
                    "citation_pass": False,
                    "expected_status": str(case["expected_status"]),
                    "actual_status": "error",
                    "expected_reason": case.get("expected_reason"),
                    "actual_reason": type(exc).__name__,
                    "expected_applicable": case.get("expected_applicable"),
                    "expected_citation_count": len(case["expected_citations"]),
                    "actual_citation_count": 0,
                    "matched_expected_citations": 0,
                    "correct_actual_citations": 0,
                    "unexpected_actual_citations": 0,
                    "actual_answer": "",
                    "actual_citation_keys": [],
                    "miss_category": "retrieval_miss",
                }
            )
            continue
        case_results.append(_evaluate_case(case, result))
    return _aggregate(case_results)


def _discrepancies(
    fulltext_cases: Sequence[Mapping[str, Any]],
    hybrid_cases: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    fulltext_by_id = {str(item["case_id"]): item for item in fulltext_cases}
    hybrid_by_id = {str(item["case_id"]): item for item in hybrid_cases}
    differences: list[dict[str, Any]] = []
    for case_id in sorted(fulltext_by_id):
        left = fulltext_by_id[case_id]
        right = hybrid_by_id.get(case_id)
        if right is None:
            continue
        left_key = (
            left["passed"],
            left["actual_status"],
            left["actual_reason"],
            tuple(left.get("actual_citation_keys") or ()),
            left.get("actual_answer"),
        )
        right_key = (
            right["passed"],
            right["actual_status"],
            right["actual_reason"],
            tuple(right.get("actual_citation_keys") or ()),
            right.get("actual_answer"),
        )
        if left_key != right_key:
            differences.append(
                {
                    "case_id": case_id,
                    "passed_changed": left["passed"] != right["passed"],
                    "answer_changed": left.get("actual_answer") != right.get("actual_answer"),
                    "citation_order_changed": list(
                        left.get("actual_citation_keys") or ()
                    )
                    != list(right.get("actual_citation_keys") or ()),
                    "fulltext": {
                        "passed": left["passed"],
                        "status": left["actual_status"],
                        "reason": left["actual_reason"],
                        "citation_keys": left.get("actual_citation_keys"),
                        "answer": left.get("actual_answer"),
                    },
                    "hybrid": {
                        "passed": right["passed"],
                        "status": right["actual_status"],
                        "reason": right["actual_reason"],
                        "citation_keys": right.get("actual_citation_keys"),
                        "answer": right.get("actual_answer"),
                    },
                }
            )
    return differences


def run_acceptance(
    *,
    corpus_path: str | Path,
    cases_path: str | Path,
    repeat: int = 2,
) -> dict[str, Any]:
    if repeat < 1:
        raise ValueError("repeat must be >= 1")
    corpus_file = Path(corpus_path).expanduser().resolve()
    cases_file = Path(cases_path).expanduser().resolve()
    corpus = _load_json(corpus_file)
    cases_payload = _load_json(cases_file)
    cases = validate_fixtures(corpus, cases_payload)
    runs: list[dict[str, Any]] = []
    for run_number in range(1, repeat + 1):
        with tempfile.TemporaryDirectory(prefix="legalqa-national-acceptance-") as temp_dir:
            store = NationalStore(Path(temp_dir))
            snapshot_id, source_map = _populate_store(store, corpus)
            _register_case_rules(store, cases, source_map)
            backend = AcceptanceSearchBackend(store)
            fulltext = _run_mode(
                cases,
                store=store,
                backend=backend,
                snapshot_id=snapshot_id,
                mode="fulltext",
                provider=None,
            )
            provider = LexicalEmbeddingProvider(ACCEPTANCE_SPEC)
            vector_report = build_vector_index(
                store,
                snapshot_id,
                mode="hybrid",
                spec=ACCEPTANCE_SPEC,
                provider=provider,
                now=FIXTURE_NOW,
            )
            hybrid = _run_mode(
                cases,
                store=store,
                backend=backend,
                snapshot_id=snapshot_id,
                mode="hybrid",
                provider=provider,
            )
            differences = _discrepancies(
                fulltext["cases_detail"],
                hybrid["cases_detail"],
            )
            runs.append(
                {
                    "run": run_number,
                    "fulltext": fulltext,
                    "hybrid": hybrid,
                    "vector_index": vector_report.to_dict(),
                    "discrepancies": differences,
                }
            )
    first = runs[0]
    deterministic = all(
        json.dumps(
            {
                "fulltext": run["fulltext"]["cases_detail"],
                "hybrid": run["hybrid"]["cases_detail"],
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        == json.dumps(
            {
                "fulltext": first["fulltext"]["cases_detail"],
                "hybrid": first["hybrid"]["cases_detail"],
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        for run in runs[1:]
    )
    return {
        "report_version": 1,
        "synthetic_fixture": True,
        "disclaimer": (
            "Self-authored synthetic functional acceptance set; not official legal data, "
            "not a national completeness sample, and not a claim of legal accuracy."
        ),
        "fixture": {
            "corpus_path": str(corpus_path),
            "cases_path": str(cases_path),
            "corpus_sha256": _sha256_file(corpus_file),
            "cases_sha256": _sha256_file(cases_file),
            "documents": len(corpus["documents"]),
        },
        "case_count": len(cases),
        "category_counts": {
            category: sum(1 for case in cases if case["category"] == category)
            for category in EXPECTED_CATEGORIES
        },
        "modes": ["fulltext", "hybrid"],
        "runs": runs,
        "deterministic_repeat_equal": deterministic,
    }


def write_acceptance_report(
    report: Mapping[str, Any],
    output_path: str | Path,
) -> Path:
    path = Path(output_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=False) + "\n"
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
                logger.warning(
                    "failed to remove temporary acceptance report file: %s",
                    temp_path,
                    exc_info=True,
                )
    return path
