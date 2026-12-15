"""Evidence search over published national snapshots."""

from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass, replace
from datetime import date
from typing import Any, Protocol, Sequence

from neo4j.exceptions import Neo4jError, ServiceUnavailable

from legal_scraper.national.graph import (
    SnapshotNotReadyError,
    assert_snapshot_ready,
    load_national_config,
    read_with_guard,
)
from legal_scraper.national.identity import normalize_document_number
from legal_scraper.national.retrieval_calibration import (
    discriminative_tokens,
    threshold_for,
)
from legal_scraper.national.source import NationalError
from legal_scraper.national.vectors import (
    EmbeddingProvider,
    EmbeddingSpec,
    VectorIndexError,
    VectorIndexNotReadyError,
    create_local_embedding_provider,
    embedding_spec_from_env,
    embedding_spec_from_index_record,
    rrf_fuse_rankings,
)


logger = logging.getLogger(__name__)

_DOC_NUMBER_RE = re.compile(
    r"(?<!\w)(\d+[A-Za-zĐđ]?\s*/\s*\d{4}\s*/\s*[A-Za-zĐđ][A-Za-zĐđ0-9]*"
    r"(?:\s*-\s*[A-Za-zĐđ][A-Za-zĐđ0-9]*)*)",
    re.UNICODE,
)
_LUCENE_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


class SearchBackendError(NationalError):
    """Required search backend is unavailable or failed."""


@dataclass(frozen=True)
class DocumentSummary:
    document_id: str
    canonical_number: str | None
    normalized_number: str | None
    title: str
    jurisdiction: str | None = None


@dataclass(frozen=True)
class PassageRecord:
    passage_id: str
    span_id: str
    revision_id: str
    document_id: str
    snapshot_id: str
    source: str
    source_id: str
    document_number: str | None
    title: str
    issuers: tuple[str, ...]
    fields: tuple[str, ...]
    regions: tuple[str, ...]
    jurisdiction: str | None
    section_id: str
    structural_path: str
    kind: str
    label: str | None
    text: str
    start_offset: int
    end_offset: int
    parent_span_id: str | None = None
    table_title: str | None = None
    table_units: tuple[str, ...] = ()
    review_required: bool = False
    legal_content_hash: str | None = None
    score: float = 0.0


@dataclass(frozen=True)
class Evidence:
    snapshot_id: str
    passage_id: str
    span_id: str
    revision_id: str
    document_id: str
    source: str
    source_id: str
    document_number: str | None
    title: str
    issuers: tuple[str, ...]
    fields: tuple[str, ...]
    regions: tuple[str, ...]
    jurisdiction: str | None
    section_id: str
    structural_path: str
    kind: str
    label: str | None
    text: str
    start_offset: int
    end_offset: int
    parent_span_id: str | None
    table_title: str | None
    table_units: tuple[str, ...]
    review_required: bool
    legal_content_hash: str | None
    score: float
    match_reason: str


@dataclass(frozen=True)
class Coordinate:
    article: str | None = None
    clause: str | None = None
    point: str | None = None


class SearchBackend(Protocol):
    def ensure_ready(self, snapshot_id: str) -> None: ...

    def find_documents_by_number(
        self,
        snapshot_id: str,
        normalized_numbers: Sequence[str],
    ) -> list[DocumentSummary]: ...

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
    ) -> list[PassageRecord]: ...

    def fulltext_search(
        self,
        snapshot_id: str,
        escaped_query: str,
        *,
        limit: int = 20,
        document_ids: Sequence[str] | None = None,
    ) -> list[PassageRecord]: ...

    def fetch_passages(
        self,
        snapshot_id: str,
        passage_ids: Sequence[str],
    ) -> list[PassageRecord]: ...

    def related_passages(
        self,
        snapshot_id: str,
        revision_ids: Sequence[str],
        terms: Sequence[str],
        *,
        limit: int = 10,
    ) -> list[PassageRecord]: ...

    def assert_hybrid_ready(
        self,
        snapshot_id: str,
        spec: EmbeddingSpec | None = None,
    ) -> None: ...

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
    ) -> list[PassageRecord]: ...


def escape_lucene_query(text: str) -> str:
    """Tokenize into safe quoted terms; never pass raw Lucene syntax through."""
    tokens: list[str] = []
    seen: set[str] = set()
    for token in _LUCENE_TOKEN_RE.findall(text or ""):
        if token not in seen:
            seen.add(token)
            tokens.append(token)
        if len(tokens) >= 32:
            break
    if not tokens:
        return ""
    return " OR ".join(f'"{token}"' for token in tokens)


def extract_document_numbers(text: str) -> list[str]:
    numbers: list[str] = []
    for match in _DOC_NUMBER_RE.finditer(text or ""):
        cleaned = re.sub(r"\s+", "", match.group(1))
        if cleaned and cleaned not in numbers:
            numbers.append(cleaned)
    return numbers


def parse_coordinate(text: str) -> Coordinate | None:
    value = text or ""
    article: str | None = None
    clause: str | None = None
    point: str | None = None
    clause_article = re.search(
        r"\b(?:khoản|khoan)\s+(\d+[a-zđ]?)(?:\s+(?:của|thuộc))?\s+"
        r"(?:điều|dieu)\s+(\d+[a-zđ]?)\b",
        value,
        re.IGNORECASE,
    )
    if clause_article:
        clause = clause_article.group(1).casefold()
        article = clause_article.group(2).casefold()
    else:
        article_match = re.search(r"\b(?:điều|dieu)\s+(\d+[a-zđ]?)\b", value, re.IGNORECASE)
        clause_match = re.search(r"\b(?:khoản|khoan)\s+(\d+[a-zđ]?)\b", value, re.IGNORECASE)
        if article_match:
            article = article_match.group(1).casefold()
        if clause_match:
            clause = clause_match.group(1).casefold()
    point_match = re.search(r"\b(?:điểm|diem)\s+([a-zđ])\b", value, re.IGNORECASE)
    if point_match:
        point = point_match.group(1).casefold()
    if article is None and clause is None and point is None:
        return None
    return Coordinate(article=article, clause=clause, point=point)


def _tokens(text: str) -> set[str]:
    return {token.casefold() for token in _LUCENE_TOKEN_RE.findall(text or "") if len(token) >= 2}


def _section_preference(query: str) -> str | None:
    lowered = (query or "").casefold()
    if "quy chế" in lowered or "quy che" in lowered:
        return "attached:"
    if "phụ lục" in lowered or "phu luc" in lowered:
        return "annex:"
    return None


def _segments(path: str) -> set[str]:
    result: set[str] = set()
    for part in (path or "").split("/"):
        result.add(part.split("#", 1)[0])
    return result


def _path_has(path: str, kind: str, label: str | None) -> bool:
    if not label:
        return True
    return f"{kind}:{label}" in _segments(path)


def _passage_matches_coordinate(record: PassageRecord, coordinate: Coordinate) -> bool:
    if coordinate.article and not _path_has(record.structural_path, "article", coordinate.article):
        return False
    if coordinate.clause and not _path_has(record.structural_path, "clause", coordinate.clause):
        return False
    if coordinate.point and not _path_has(record.structural_path, "point", coordinate.point):
        return False
    if coordinate.point:
        return record.kind == "point" and record.label == coordinate.point
    if coordinate.clause:
        return record.kind == "clause" and record.label == coordinate.clause
    if coordinate.article:
        return record.kind == "article" and record.label == coordinate.article
    return False


def _record_supports_query(
    record: PassageRecord,
    *,
    query_tokens: set[str],
    normalized_numbers: set[str],
    coordinate: Coordinate | None,
) -> bool:
    """Keep hits only when they have query-specific lexical or ID support."""
    if coordinate is not None and _passage_matches_coordinate(record, coordinate):
        return True
    record_content_tokens = _tokens(record.title) | _tokens(record.text)
    document_tokens = _tokens(record.document_number or "")
    if (
        normalized_numbers
        and record.document_number
        and normalize_document_number(record.document_number) in normalized_numbers
    ):
        content_query_tokens = query_tokens - document_tokens
        if not content_query_tokens:
            return True
        return bool(record_content_tokens & content_query_tokens)
    if not query_tokens:
        return False
    return bool((record_content_tokens | document_tokens) & query_tokens)


def _document_only_query(query_text: str) -> bool:
    tokens = discriminative_tokens(query_text)
    for number in extract_document_numbers(query_text):
        tokens -= _tokens(number)
    return not tokens


def _json_list(value: Any) -> tuple[str, ...]:
    if isinstance(value, (list, tuple)):
        return tuple(str(item) for item in value)
    if not value:
        return ()
    try:
        parsed = json.loads(str(value))
    except json.JSONDecodeError:
        return ()
    if not isinstance(parsed, list):
        return ()
    return tuple(str(item) for item in parsed)


def _passage_from_row(row: dict[str, Any], snapshot_id: str) -> PassageRecord:
    return PassageRecord(
        passage_id=str(row.get("passage_id") or ""),
        span_id=str(row.get("span_id") or row.get("passage_id") or ""),
        revision_id=str(row.get("revision_id") or ""),
        document_id=str(row.get("document_id") or ""),
        snapshot_id=snapshot_id,
        source=str(row.get("source") or ""),
        source_id=str(row.get("source_id") or ""),
        document_number=row.get("document_number"),
        title=str(row.get("title") or ""),
        issuers=_json_list(row.get("organs_json")),
        fields=_json_list(row.get("fields_json")),
        regions=_json_list(row.get("regions_json")),
        jurisdiction=row.get("jurisdiction"),
        section_id=str(row.get("section_id") or ""),
        structural_path=str(row.get("structural_path") or ""),
        kind=str(row.get("kind") or ""),
        label=row.get("label"),
        text=str(row.get("text") or ""),
        start_offset=int(row.get("start_offset") or 0),
        end_offset=int(row.get("end_offset") or 0),
        parent_span_id=row.get("parent_span_id"),
        table_title=row.get("table_title"),
        table_units=_json_list(row.get("table_units_json")),
        review_required=bool(row.get("review_required")),
        legal_content_hash=row.get("legal_content_hash"),
        score=float(row.get("score") or 0.0),
    )


class Neo4jSearchBackend:
    """Snapshot-scoped Neo4j backend using the passage full-text index."""

    def __init__(self, driver: Any) -> None:
        self.driver = driver

    def _run(self, snapshot_id: str, work: Any) -> Any:
        try:
            return read_with_guard(self.driver, snapshot_id, work)
        except SnapshotNotReadyError:
            raise
        except SearchBackendError:
            raise
        except (ServiceUnavailable, Neo4jError, OSError, TimeoutError) as exc:
            logger.warning(
                "national_search_backend_error",
                extra={"error_type": type(exc).__name__},
            )
            raise SearchBackendError("national search backend unavailable") from exc

    def ensure_ready(self, snapshot_id: str) -> None:
        try:
            assert_snapshot_ready(self.driver, snapshot_id)
        except SnapshotNotReadyError:
            raise
        except (ServiceUnavailable, Neo4jError, OSError, TimeoutError) as exc:
            logger.warning(
                "national_search_backend_error",
                extra={"error_type": type(exc).__name__},
            )
            raise SearchBackendError("national search backend unavailable") from exc

    def _query(self, snapshot_id: str, cypher: str, **params: Any) -> list[dict[str, Any]]:
        params.setdefault("snapshot_id", snapshot_id)
        return self._run(
            snapshot_id,
            lambda transaction: transaction.run(cypher, params).data(),
        )

    def find_documents_by_number(
        self,
        snapshot_id: str,
        normalized_numbers: Sequence[str],
    ) -> list[DocumentSummary]:
        if not normalized_numbers:
            return []
        rows = self._query(
            snapshot_id,
            """
            MATCH (s:Snapshot {snapshot_id: $snapshot_id})
                  -[:HAS_SNAPSHOT_DOCUMENT]->(sd:SnapshotDocument)
            WHERE sd.normalized_number IN $numbers
            RETURN DISTINCT sd.document_id AS document_id,
                   coalesce(sd.canonical_number, sd.document_number) AS canonical_number,
                   sd.normalized_number AS normalized_number,
                   coalesce(sd.title, '') AS title,
                   sd.jurisdiction AS jurisdiction
            ORDER BY document_id
            """,
            numbers=list(normalized_numbers),
        )
        return [
            DocumentSummary(
                document_id=str(row["document_id"]),
                canonical_number=row.get("canonical_number"),
                normalized_number=row.get("normalized_number"),
                title=str(row.get("title") or ""),
                jurisdiction=row.get("jurisdiction"),
            )
            for row in rows
        ]

    _PASSAGE_RETURN = """
        RETURN p.passage_id AS passage_id,
               p.span_id AS span_id,
               p.revision_id AS revision_id,
               p.document_id AS document_id,
               coalesce(p.source, sd.source) AS source,
               coalesce(p.source_id, sd.source_id) AS source_id,
               coalesce(sd.document_number, sd.canonical_number) AS document_number,
               coalesce(sd.title, '') AS title,
               coalesce(sd.organs_json, '[]') AS organs_json,
               coalesce(sd.fields_json, '[]') AS fields_json,
               coalesce(sd.regions_json, '[]') AS regions_json,
               sd.jurisdiction AS jurisdiction,
               coalesce(p.section_id, '') AS section_id,
               coalesce(p.structural_path, '') AS structural_path,
               coalesce(p.kind, '') AS kind,
               p.label AS label,
               coalesce(p.text, '') AS text,
               coalesce(p.start_offset, 0) AS start_offset,
               coalesce(p.end_offset, 0) AS end_offset,
               pr.parent_span_id AS parent_span_id,
               p.table_title AS table_title,
               coalesce(p.table_units_json, '[]') AS table_units_json,
               coalesce(p.review_required, false) AS review_required,
               coalesce(p.legal_content_hash, sd.legal_content_hash) AS legal_content_hash
    """

    _PASSAGE_MATCH = """
        MATCH (s:Snapshot {snapshot_id: $snapshot_id})-[:CONTAINS]->(r:Revision)
        MATCH (s)-[:HAS_SNAPSHOT_DOCUMENT]->(sd:SnapshotDocument {revision_id: r.revision_id})
        MATCH (r)-[:HAS_PROVISION]->(pr:Provision)-[:HAS_PASSAGE]->(p:Passage)
    """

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
        if not document_ids:
            return []
        query = self._PASSAGE_MATCH + """
            WHERE sd.document_id IN $document_ids
              AND ($article IS NULL OR p.structural_path CONTAINS ('/article:' + $article + '/')
                   OR p.structural_path ENDS WITH ('/article:' + $article)
                   OR p.structural_path CONTAINS ('/article:' + $article + '#'))
              AND ($clause IS NULL OR p.structural_path CONTAINS ('/clause:' + $clause + '/')
                   OR p.structural_path ENDS WITH ('/clause:' + $clause)
                   OR p.structural_path CONTAINS ('/clause:' + $clause + '#'))
              AND ($point IS NULL OR p.structural_path ENDS WITH ('/point:' + $point))
              AND ($section_prefix IS NULL OR p.section_id STARTS WITH $section_prefix)
        """ + self._PASSAGE_RETURN + """
            ORDER BY p.document_id, p.start_offset, p.passage_id
            LIMIT $limit
        """
        rows = self._query(
            snapshot_id,
            query,
            document_ids=list(document_ids),
            article=article,
            clause=clause,
            point=point,
            section_prefix=section_prefix,
            limit=int(limit),
        )
        return [_passage_from_row(row, snapshot_id) for row in rows]

    def fulltext_search(
        self,
        snapshot_id: str,
        escaped_query: str,
        *,
        limit: int = 20,
        document_ids: Sequence[str] | None = None,
    ) -> list[PassageRecord]:
        if not escaped_query:
            return []
        query = """
            CALL db.index.fulltext.queryNodes('national_passage_fulltext', $query, {limit: 1000})
            YIELD node AS p, score
        """ + self._PASSAGE_MATCH + """
            WHERE ($document_ids IS NULL OR sd.document_id IN $document_ids)
        """ + self._PASSAGE_RETURN + """,
                   score AS score
            ORDER BY score DESC, p.passage_id
            LIMIT $limit
        """
        rows = self._query(
            snapshot_id,
            query,
            query=escaped_query,
            document_ids=list(document_ids) if document_ids is not None else None,
            limit=int(limit),
        )
        return [_passage_from_row(row, snapshot_id) for row in rows]

    def fetch_passages(
        self,
        snapshot_id: str,
        passage_ids: Sequence[str],
    ) -> list[PassageRecord]:
        if not passage_ids:
            return []
        query = self._PASSAGE_MATCH + """
            WHERE p.passage_id IN $passage_ids
        """ + self._PASSAGE_RETURN
        rows = self._query(
            snapshot_id,
            query,
            passage_ids=list(passage_ids),
        )
        by_id = {
            str(row["passage_id"]): _passage_from_row(row, snapshot_id)
            for row in rows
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
        if not revision_ids:
            return []
        query = self._PASSAGE_MATCH + """
            WHERE p.revision_id IN $revision_ids
              AND (
                toLower(coalesce(p.text, '')) CONTAINS 'được hiểu là'
                OR toLower(coalesce(p.text, '')) CONTAINS 'trừ trường hợp'
                OR toLower(coalesce(p.text, '')) CONTAINS 'ngoại lệ'
                OR toLower(coalesce(p.text, '')) CONTAINS 'định nghĩa'
                OR toLower(coalesce(p.text, '')) CONTAINS 'bao gồm'
              )
              AND (
                size($terms) = 0
                OR ANY(term IN $terms WHERE toLower(coalesce(p.text, '')) CONTAINS toLower(term))
                OR toLower(coalesce(p.text, '')) CONTAINS 'ngoại lệ'
              )
        """ + self._PASSAGE_RETURN + """
            ORDER BY p.passage_id
            LIMIT $limit
        """
        rows = self._query(
            snapshot_id,
            query,
            revision_ids=list(revision_ids),
            terms=[str(term) for term in terms],
            limit=int(limit),
        )
        return [_passage_from_row(row, snapshot_id) for row in rows]

    def assert_hybrid_ready(
        self,
        snapshot_id: str,
        spec: EmbeddingSpec | None = None,
    ) -> None:
        rows = self._query(
            snapshot_id,
            """
            MATCH (s:Snapshot {snapshot_id: $snapshot_id})
            RETURN s.profile AS profile,
                   s.vector_index_name AS index_name,
                   s.vector_model_name AS model_name,
                   s.vector_model_version AS model_version,
                   s.vector_preprocessing AS preprocessing,
                   s.vector_dimensions AS dimensions,
                   s.vector_chunking_version AS chunking_version
            """,
        )
        if not rows:
            raise VectorIndexNotReadyError(f"snapshot is not ready: {snapshot_id}")
        state = rows[0]
        if state.get("profile") != "hybrid":
            raise VectorIndexNotReadyError(
                f"snapshot {snapshot_id} was not published with the hybrid profile"
            )
        expected = {
            "index_name": state.get("index_name"),
            "model_name": state.get("model_name"),
            "model_version": state.get("model_version"),
            "preprocessing": state.get("preprocessing"),
            "dimensions": state.get("dimensions"),
            "chunking_version": state.get("chunking_version"),
        }
        if any(value in (None, "") for value in expected.values()):
            raise VectorIndexNotReadyError(
                f"snapshot {snapshot_id} lacks hybrid vector index metadata"
            )
        if spec is not None:
            if (
                str(expected["index_name"]) != spec.index_name
                or str(expected["model_name"]) != spec.model_name
                or str(expected["model_version"]) != spec.model_version
                or str(expected["preprocessing"]) != spec.preprocessing
                or int(expected["dimensions"]) != int(spec.dimensions)
                or str(expected["chunking_version"]) != spec.chunking_signature
            ):
                raise VectorIndexNotReadyError(
                    "hybrid embedding spec does not match the published snapshot"
                )
        index_rows = self._run(
            snapshot_id,
            lambda transaction: transaction.run(
                "SHOW INDEXES YIELD name, state"
            ).data(),
        )
        states = {str(row["name"]): str(row["state"]) for row in index_rows}
        index_name = str(expected["index_name"])
        if states.get(index_name) != "ONLINE":
            raise VectorIndexNotReadyError(
                f"hybrid vector index {index_name} is not ONLINE"
            )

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
        if not query_vector or limit < 1:
            return []
        query = (
            """
            CALL db.index.vector.queryNodes($index_name, $k, $vector)
            YIELD node AS c, score
            MATCH (c)<-[:HAS_CHUNK]-(p:Passage)
            MATCH (s:Snapshot {snapshot_id: $snapshot_id})-[:CONTAINS]->(r:Revision)
            MATCH (s)-[:HAS_SNAPSHOT_DOCUMENT]->(sd:SnapshotDocument {revision_id: r.revision_id})
            MATCH (r)-[:HAS_PROVISION]->(pr:Provision)-[:HAS_PASSAGE]->(p)
            WHERE p.revision_id = c.revision_id
              AND s.profile = 'hybrid'
              AND s.vector_index_name = $index_name
              AND c.model_name = s.vector_model_name
              AND c.model_version = s.vector_model_version
              AND c.preprocessing = s.vector_preprocessing
              AND c.dimensions = s.vector_dimensions
              AND c.chunking_version = s.vector_chunking_version
              AND (
                $model_version IS NULL
                OR (
                  s.vector_model_version = $model_version
                  AND s.vector_preprocessing = $preprocessing
                  AND s.vector_dimensions = $dimensions
                )
              )
              AND ($document_ids IS NULL OR sd.document_id IN $document_ids)
            """
            + self._PASSAGE_RETURN
            + """,
                   score AS score
            ORDER BY score DESC, p.passage_id
            LIMIT $limit
            """
        )
        rows = self._query(
            snapshot_id,
            query,
            index_name=index_name,
            k=max(int(limit) * 3, int(limit)),
            vector=[float(item) for item in query_vector],
            model_version=model_version,
            preprocessing=preprocessing,
            dimensions=dimensions,
            document_ids=list(document_ids) if document_ids is not None else None,
            limit=int(limit),
        )
        return [_passage_from_row(row, snapshot_id) for row in rows]


def _specificity_bonus(record: PassageRecord) -> float:
    return {
        "point": 6.0,
        "clause": 5.0,
        "table": 4.0,
        "text": 2.0,
        "quoted_amendment": 1.0,
    }.get(record.kind, 0.0)


def _score_passage(
    record: PassageRecord,
    *,
    base: float,
    query_tokens: set[str],
    jurisdiction: str | None,
    section_pref: str | None,
    normalized_numbers: set[str],
) -> float:
    score = base
    if (
        normalized_numbers
        and record.document_number
        and normalize_document_number(record.document_number) in normalized_numbers
    ):
        score += 50.0
    if jurisdiction:
        wanted = jurisdiction.strip().casefold()
        if wanted:
            if record.jurisdiction and (wanted in record.jurisdiction.casefold() or record.jurisdiction.casefold() in wanted):
                score += 15.0
            elif any(
                wanted in region.casefold() or region.casefold() in wanted
                for region in record.regions
            ):
                score += 15.0
    if section_pref and record.section_id.startswith(section_pref):
        score += 30.0
    field_tokens: set[str] = set()
    for field in record.fields:
        if field.strip().casefold() in {"chưa phân loại", "khong phan loai", "unknown"}:
            continue
        field_tokens.update(_tokens(field))
    if query_tokens and field_tokens and query_tokens & field_tokens:
        score += 2.0
    if record.review_required:
        score -= 1000.0
    return score


def _to_evidence(record: PassageRecord, *, score: float, match_reason: str) -> Evidence:
    return Evidence(
        snapshot_id=record.snapshot_id,
        passage_id=record.passage_id,
        span_id=record.span_id,
        revision_id=record.revision_id,
        document_id=record.document_id,
        source=record.source,
        source_id=record.source_id,
        document_number=record.document_number,
        title=record.title,
        issuers=record.issuers,
        fields=record.fields,
        regions=record.regions,
        jurisdiction=record.jurisdiction,
        section_id=record.section_id,
        structural_path=record.structural_path,
        kind=record.kind,
        label=record.label,
        text=record.text,
        start_offset=record.start_offset,
        end_offset=record.end_offset,
        parent_span_id=record.parent_span_id,
        table_title=record.table_title,
        table_units=record.table_units,
        review_required=record.review_required,
        legal_content_hash=record.legal_content_hash,
        score=score,
        match_reason=match_reason,
    )


def _validate_hybrid_records(
    snapshot_id: str,
    records: Sequence[PassageRecord],
    backend: SearchBackend,
) -> list[PassageRecord]:
    if not records:
        return []
    best_score: dict[str, float] = {}
    originals: dict[str, PassageRecord] = {}
    for record in records:
        if record.snapshot_id != snapshot_id or not record.passage_id:
            continue
        if record.passage_id not in originals or record.score > best_score[record.passage_id]:
            originals[record.passage_id] = record
            best_score[record.passage_id] = record.score
    if not originals:
        return []
    fetched = backend.fetch_passages(snapshot_id, list(originals.keys()))
    authoritative = {
        record.passage_id: record
        for record in fetched
        if record.snapshot_id == snapshot_id
    }
    validated: list[PassageRecord] = []
    for passage_id, original in originals.items():
        current = authoritative.get(passage_id)
        if current is None:
            continue
        if original.revision_id and current.revision_id != original.revision_id:
            continue
        if (
            original.legal_content_hash
            and current.legal_content_hash
            and original.legal_content_hash != current.legal_content_hash
        ):
            continue
        validated.append(replace(current, score=original.score))
    return validated


def _calibrate_hybrid_records(
    snapshot_id: str,
    records: Sequence[PassageRecord],
    backend: SearchBackend,
    *,
    min_score: float,
    query_tokens: set[str],
    normalized_numbers: set[str],
    coordinate: Coordinate | None,
) -> list[PassageRecord]:
    eligible = [
        record
        for record in records
        if math.isfinite(float(record.score)) and float(record.score) >= min_score
    ]
    validated = _validate_hybrid_records(snapshot_id, eligible, backend)
    return [
        record
        for record in validated
        if math.isfinite(float(record.score))
        and float(record.score) >= min_score
        and _record_supports_query(
            record,
            query_tokens=query_tokens,
            normalized_numbers=normalized_numbers,
            coordinate=coordinate,
        )
    ]


def _hybrid_candidates(
    query_text: str,
    *,
    snapshot_id: str,
    backend: SearchBackend,
    limit: int,
    document_ids: Sequence[str],
    provider: EmbeddingProvider,
    spec: EmbeddingSpec,
) -> list[tuple[PassageRecord, float, str]]:
    escaped = escape_lucene_query(query_text)
    fulltext_hits = backend.fulltext_search(
        snapshot_id,
        escaped,
        limit=max(limit * 3, 20),
        document_ids=list(document_ids) if document_ids else None,
    )
    query_vector = provider.embed_query(query_text)
    if len(query_vector) != int(spec.dimensions) or any(
        not math.isfinite(float(item)) for item in query_vector
    ):
        raise VectorIndexError("query embedding does not match the indexed vector dimensions")
    vector_hits = backend.vector_search(
        snapshot_id,
        query_vector,
        limit=max(limit * 3, 20),
        document_ids=list(document_ids) if document_ids else None,
        index_name=spec.index_name,
        model_version=spec.model_version,
        preprocessing=spec.preprocessing,
        dimensions=int(spec.dimensions),
    )
    query_discriminative_tokens = discriminative_tokens(query_text)
    normalized_numbers = {
        normalized
        for number in extract_document_numbers(query_text)
        if (normalized := normalize_document_number(number))
    }
    coordinate = parse_coordinate(query_text)
    fulltext_valid = _calibrate_hybrid_records(
        snapshot_id,
        fulltext_hits,
        backend,
        min_score=threshold_for(
            "fulltext",
            model_name=spec.model_name,
            model_version=spec.model_version,
            preprocessing=spec.preprocessing,
        ),
        query_tokens=query_discriminative_tokens,
        normalized_numbers=normalized_numbers,
        coordinate=coordinate,
    )
    vector_valid = _calibrate_hybrid_records(
        snapshot_id,
        vector_hits,
        backend,
        min_score=threshold_for(
            "vector",
            model_name=spec.model_name,
            model_version=spec.model_version,
            preprocessing=spec.preprocessing,
        ),
        query_tokens=query_discriminative_tokens,
        normalized_numbers=normalized_numbers,
        coordinate=coordinate,
    )
    records_by_id: dict[str, PassageRecord] = {}
    for record in [*fulltext_valid, *vector_valid]:
        records_by_id.setdefault(record.passage_id, record)
    fused = rrf_fuse_rankings(
        fulltext_valid,
        vector_valid,
        top_k=max(limit * 2, 20),
    )
    results: list[tuple[PassageRecord, float, str]] = []
    for item in fused:
        record = records_by_id.get(str(item.uid))
        if record is None:
            continue
        record_tokens = _tokens(record.title) | _tokens(record.text)
        content_query_tokens = query_discriminative_tokens - _tokens(
            record.document_number or ""
        )
        keyword_coverage = len(record_tokens & content_query_tokens)
        results.append(
            (
                record,
                20.0
                + float(item.score) * 1000.0
                + keyword_coverage * 12.0
                + _specificity_bonus(record),
                "hybrid",
            )
        )
    return results


def _resolve_hybrid_runtime(
    *,
    snapshot_id: str,
    backend: SearchBackend,
    store: Any,
    provider: EmbeddingProvider | None,
    spec: EmbeddingSpec | None,
) -> tuple[EmbeddingProvider, EmbeddingSpec]:
    if not hasattr(backend, "vector_search"):
        raise VectorIndexNotReadyError(
            f"hybrid search is not ready for snapshot {snapshot_id}: backend lacks vector search"
        )
    record = None
    if store is not None:
        pinned_getter = getattr(store, "get_pinned_snapshot_vector_index", None)
        if callable(pinned_getter):
            record = pinned_getter(snapshot_id)
        elif hasattr(store, "get_snapshot_vector_index"):
            record = store.get_snapshot_vector_index(snapshot_id, mode="hybrid")
    provider_spec = getattr(provider, "spec", None) if provider is not None else None
    effective_spec = spec or provider_spec
    if effective_spec is None and record is not None:
        effective_spec = embedding_spec_from_index_record(record)
    if effective_spec is None:
        effective_spec = embedding_spec_from_env()
    if store is not None and record is None:
        raise VectorIndexNotReadyError(
            f"hybrid index is not ready for snapshot {snapshot_id}: missing vector metadata"
        )
    if record is not None:
        recorded = embedding_spec_from_index_record(record)
        if (
            recorded.model_name != effective_spec.model_name
            or recorded.model_version != effective_spec.model_version
            or recorded.preprocessing != effective_spec.preprocessing
            or int(recorded.dimensions) != int(effective_spec.dimensions)
            or recorded.index_name != effective_spec.index_name
            or recorded.chunking_signature != effective_spec.chunking_signature
        ):
            raise VectorIndexNotReadyError(
                "hybrid embedding spec does not match the snapshot vector index"
            )
    assert_ready = getattr(backend, "assert_hybrid_ready", None)
    if callable(assert_ready):
        assert_ready(snapshot_id, spec=effective_spec)
    if provider is None:
        provider = create_local_embedding_provider(effective_spec)
    return provider, effective_spec


def _search_impl(
    query: str,
    *,
    snapshot_id: str,
    jurisdiction: str | None,
    as_of: date | None,
    backend: SearchBackend,
    limit: int,
    document_id: str | None,
    search_mode: str = "fulltext",
    embedding_provider: EmbeddingProvider | None = None,
    embedding_spec: EmbeddingSpec | None = None,
    store: Any = None,
) -> list[Evidence]:
    del as_of  # Lookup search returns content evidence without legal-effect conclusions.
    if search_mode not in {"fulltext", "hybrid"}:
        raise ValueError("search_mode must be fulltext or hybrid")
    query_text = (query or "").strip()
    if not query_text:
        return []
    backend.ensure_ready(snapshot_id)
    hybrid_provider: EmbeddingProvider | None = None
    hybrid_spec: EmbeddingSpec | None = None
    if search_mode == "hybrid":
        hybrid_provider, hybrid_spec = _resolve_hybrid_runtime(
            snapshot_id=snapshot_id,
            backend=backend,
            store=store,
            provider=embedding_provider,
            spec=embedding_spec,
        )
    query_tokens = _tokens(query_text)
    query_discriminative_tokens = discriminative_tokens(query_text)
    numbers = extract_document_numbers(query_text)
    normalized_numbers = {
        normalized
        for number in numbers
        if (normalized := normalize_document_number(number))
    }
    coordinate = parse_coordinate(query_text)
    section_pref = _section_preference(query_text)

    matched_documents: list[DocumentSummary] = []
    if document_id:
        document_ids = [document_id]
        if normalized_numbers:
            matched_documents = [
                doc
                for doc in backend.find_documents_by_number(snapshot_id, sorted(normalized_numbers))
                if doc.document_id == document_id
            ]
            if not matched_documents:
                return []
    elif normalized_numbers:
        matched_documents = backend.find_documents_by_number(
            snapshot_id,
            sorted(normalized_numbers),
        )
        if not matched_documents:
            return []
        document_ids = [doc.document_id for doc in matched_documents]
    else:
        document_ids = []

    candidates: dict[str, tuple[PassageRecord, float, str]] = {}

    def add(record: PassageRecord, base: float, reason: str) -> None:
        if record.snapshot_id != snapshot_id or not record.text.strip():
            return
        if coordinate is not None and not _passage_matches_coordinate(record, coordinate):
            return
        score = _score_passage(
            record,
            base=base,
            query_tokens=query_tokens,
            jurisdiction=jurisdiction,
            section_pref=section_pref,
            normalized_numbers=normalized_numbers,
        )
        existing = candidates.get(record.passage_id)
        if existing is None or score > existing[1]:
            candidates[record.passage_id] = (record, score, reason)

    coordinate_hits: list[PassageRecord] = []
    if document_ids and coordinate is not None:
        coordinate_hits = backend.passages_for_documents(
            snapshot_id,
            document_ids,
            article=coordinate.article,
            clause=coordinate.clause,
            point=coordinate.point,
            section_prefix=section_pref,
            limit=max(limit * 2, 20),
        )
        coordinate_hits = [
            record
            for record in coordinate_hits
            if _passage_matches_coordinate(record, coordinate)
            and (not section_pref or record.section_id.startswith(section_pref))
        ]
        for record in coordinate_hits[:limit]:
            add(record, 100.0 + record.score, "coordinate")

    fulltext_hits: list[PassageRecord] = []
    if not coordinate_hits:
        if search_mode == "hybrid":
            assert hybrid_provider is not None and hybrid_spec is not None
            for record, base, reason in _hybrid_candidates(
                query_text,
                snapshot_id=snapshot_id,
                backend=backend,
                limit=limit,
                document_ids=document_ids,
                provider=hybrid_provider,
                spec=hybrid_spec,
            ):
                add(record, base, reason)
            if (
                not candidates
                and document_ids
                and coordinate is None
                and _document_only_query(query_text)
            ):
                for target_doc_id in document_ids:
                    per_doc = backend.passages_for_documents(
                        snapshot_id,
                        [target_doc_id],
                        limit=max(2, min(limit, 5)),
                    )
                    for record in per_doc:
                        add(record, 10.0, "document_number")
        elif document_ids:
            escaped = escape_lucene_query(query_text)
            fulltext_hits = backend.fulltext_search(
                snapshot_id,
                escaped,
                limit=max(limit * 3, 20),
                document_ids=document_ids,
            )
            for record in fulltext_hits:
                if _record_supports_query(
                    record,
                    query_tokens=query_discriminative_tokens,
                    normalized_numbers=normalized_numbers,
                    coordinate=coordinate,
                ):
                    add(record, 5.0 + record.score + _specificity_bonus(record), "fulltext")
            if (
                document_ids
                and coordinate is None
                and _document_only_query(query_text)
            ):
                covered_docs = {
                    record.document_id
                    for record, _, _ in candidates.values()
                }
                for target_doc_id in document_ids:
                    if candidates and target_doc_id in covered_docs:
                        continue
                    per_doc = backend.passages_for_documents(
                        snapshot_id,
                        [target_doc_id],
                        limit=max(2, min(limit, 5)) if not candidates else 2,
                    )
                    for record in per_doc:
                        add(record, 10.0 if not candidates else 1.0, "document_number")
        else:
            escaped = escape_lucene_query(query_text)
            fulltext_hits = backend.fulltext_search(
                snapshot_id,
                escaped,
                limit=max(limit * 3, 20),
                document_ids=None,
            )
            for record in fulltext_hits:
                if _record_supports_query(
                    record,
                    query_tokens=query_discriminative_tokens,
                    normalized_numbers=normalized_numbers,
                    coordinate=coordinate,
                ):
                    add(record, 5.0 + record.score + _specificity_bonus(record), "fulltext")

    ranked = sorted(
        candidates.values(),
        key=lambda item: (-item[1], item[0].passage_id),
    )
    top_records = ranked[:limit]

    evidence: dict[str, Evidence] = {}

    def add_evidence(record: PassageRecord, score: float, reason: str) -> None:
        if record.snapshot_id != snapshot_id or not record.text.strip():
            return
        existing = evidence.get(record.passage_id)
        if existing is None or score > existing.score:
            evidence[record.passage_id] = _to_evidence(
                record,
                score=score,
                match_reason=reason,
            )

    for record, score, reason in top_records:
        add_evidence(record, score, reason)

    # A missing requested coordinate must not borrow evidence from nearby text.
    # Auxiliary context is allowed only after an exact coordinate survived.
    allow_auxiliary = coordinate is None or bool(top_records)
    parent_ids: list[str] = []
    for record, _, _ in top_records[: min(3, len(top_records))]:
        if record.parent_span_id and record.parent_span_id not in evidence:
            parent_ids.append(record.parent_span_id)
    if parent_ids and allow_auxiliary:
        parents = backend.fetch_passages(snapshot_id, parent_ids)
        parent_scores = {
            record.parent_span_id: score * 0.5
            for record, score, _ in top_records[: min(3, len(top_records))]
        }
        for parent in parents:
            base_score = parent_scores.get(parent.passage_id, 1.0)
            add_evidence(parent, max(0.5, base_score), "parent")

    top_revision_ids = [record.revision_id for record, _, _ in top_records[:3]]
    if top_revision_ids and allow_auxiliary:
        related = backend.related_passages(
            snapshot_id,
            top_revision_ids,
            sorted(query_tokens),
            limit=3,
        )
        related_base = max(0.5, (top_records[0][1] * 0.05) if top_records else 0.5)
        for record in related:
            if record.passage_id in evidence:
                continue
            add_evidence(record, related_base, "related")

    ordered = sorted(
        evidence.values(),
        key=lambda item: (-item.score, item.passage_id),
    )
    return ordered[: max(limit * 2, limit)]


def search(
    query: str,
    *,
    snapshot_id: str,
    jurisdiction: str | None = None,
    as_of: date | None = None,
    backend: SearchBackend | None = None,
    store: Any = None,
    document_id: str | None = None,
    limit: int = 10,
    search_mode: str | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    embedding_spec: EmbeddingSpec | None = None,
) -> list[Evidence]:
    if search_mode is None:
        hybrid_record = None
        if store is not None:
            pinned_getter = getattr(store, "get_pinned_snapshot_vector_index", None)
            if callable(pinned_getter):
                hybrid_record = pinned_getter(snapshot_id)
            elif hasattr(store, "get_snapshot_vector_index"):
                hybrid_record = store.get_snapshot_vector_index(
                    snapshot_id, mode="hybrid"
                )
        search_mode = "hybrid" if hybrid_record is not None else "fulltext"
    owns_driver = False
    if backend is None:
        config = load_national_config()
        driver = config.create_driver()
        owns_driver = True
        backend = Neo4jSearchBackend(driver)
    try:
        return _search_impl(
            query,
            snapshot_id=snapshot_id,
            jurisdiction=jurisdiction,
            as_of=as_of,
            backend=backend,
            limit=limit,
            document_id=document_id,
            search_mode=search_mode,
            embedding_provider=embedding_provider,
            embedding_spec=embedding_spec,
            store=store,
        )
    finally:
        if owns_driver:
            driver.close()
