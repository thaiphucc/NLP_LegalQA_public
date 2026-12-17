"""Read-only graph tools for evidence-based legal research."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from typing import Any, TypeVar

from neo4j import READ_ACCESS
from neo4j.exceptions import DriverError, Neo4jError, ServiceUnavailable, SessionExpired

from legal_scraper.embedder import (
    RETRIEVAL_LABELS,
    KeywordSearchError,
    Neo4jEmbedder,
)
from legal_scraper.neo4j_importer import (
    build_article_uid,
    build_clause_uid,
    build_point_uid,
)
from legal_scraper.research_agent.contracts import (
    AmendmentRelation,
    Candidate,
    Evidence,
    FollowAmendmentsAction,
    LocateProvisionAction,
    Observation,
    ReadProvisionAction,
    SearchProvisionsAction,
)
from legal_scraper.research_agent.metrics import RunMetrics
from legal_scraper.reranker import VietnameseReranker

_RUN_ID_PATTERN = re.compile(r"[0-9a-f]{8}")
_CANDIDATE_REF_PATTERN = re.compile(r"cand_[0-9a-f]{8}_[0-9]{1,4}")
_VIETNAMESE_POINT_ORDER = "aăâbcdđeêghiklmnoôơpqrstuưvxy"
_VIETNAMESE_POINT_RANK = {
    letter: index for index, letter in enumerate(_VIETNAMESE_POINT_ORDER)
}
_PARAGRAPH_SPLIT = re.compile(r"(?:\r?\n[\t ]*){2,}")
_PROVISION_LABELS = frozenset(RETRIEVAL_LABELS)
_HIERARCHY_RELATIONSHIPS = (
    "HAS_PART|HAS_CHAPTER|HAS_SECTION|HAS_ARTICLE|HAS_CLAUSE|HAS_POINT"
)
_MAX_DOCUMENT_DEPTH = 6
_MAX_ANCESTOR_DEPTH = 2
_EXCERPT_LENGTH = 600
_OPERATIONAL_ERRORS = (ServiceUnavailable, SessionExpired, OSError)
_GRAPH_ERRORS = (DriverError, Neo4jError, OSError)
_T = TypeVar("_T")
_ERROR_MESSAGES = {
    "graph_unavailable": "The legal graph is temporarily unavailable.",
    "fulltext_error": "The legal fulltext search index could not be queried.",
    "invalid_ref": "The provision reference is invalid for this research run.",
    "invalid_action": "The requested action is not a graph retrieval action.",
    "invalid_locator": "A point locator requires its enclosing clause.",
}
_READ_QUERY = f"""
MATCH path = (document:Document)-[:{_HIERARCHY_RELATIONSHIPS}*1..{_MAX_DOCUMENT_DEPTH}]->(root)
WHERE root.uid = $uid AND (root:Article OR root:Clause OR root:Point)
OPTIONAL MATCH (document)-[:HAS_STATUS]->(effect_status:EffectStatus)
RETURN root {{.*, node_labels: labels(root)}} AS root,
       [node IN nodes(path)[1..] |
           node {{.*, node_labels: labels(node)}}] AS hierarchy,
       properties(document) AS document,
       effect_status.name AS status
ORDER BY length(path) DESC
LIMIT 1
"""
_ARTICLE_DESCENDANTS_QUERY = """
MATCH descendant_path = (root:Article {uid: $uid})-[:HAS_CLAUSE|HAS_POINT*1..2]->(descendant)
WHERE descendant:Clause OR descendant:Point
RETURN descendant {.*, node_labels: labels(descendant)} AS node,
       [path_node IN nodes(descendant_path) |
           path_node {.*, node_labels: labels(path_node)}] AS relative_path
ORDER BY descendant.order, descendant.uid
"""
_CLAUSE_DESCENDANTS_QUERY = """
MATCH descendant_path = (root:Clause {uid: $uid})-[:HAS_POINT*1..1]->(descendant:Point)
RETURN descendant {.*, node_labels: labels(descendant)} AS node,
       [path_node IN nodes(descendant_path) |
           path_node {.*, node_labels: labels(path_node)}] AS relative_path
ORDER BY descendant.order, descendant.uid
"""
_INCOMING_AMENDMENTS_QUERY = """
MATCH (target)
WHERE target.uid = $uid AND (target:Article OR target:Clause OR target:Point)
MATCH (amending)-[relation:AMENDS]->(amended)
WHERE (amended.uid = target.uid
   OR ((amended:Article OR amended:Clause)
       AND (amended)-[:HAS_CLAUSE|HAS_POINT*1..2]->(target)))
  AND (amending:Article OR amending:Clause OR amending:Point)
  AND (amended:Article OR amended:Clause OR amended:Point)
OPTIONAL MATCH amendment_path = (document:Document)-[:HAS_PART|HAS_CHAPTER|HAS_SECTION|HAS_ARTICLE|HAS_CLAUSE|HAS_POINT*1..6]->(amending)
OPTIONAL MATCH (document)-[:HAS_STATUS]->(effect_status:EffectStatus)
RETURN amending {.*, node_labels: labels(amending)} AS amending,
       amended {.*, node_labels: labels(amended)} AS amended,
       target.uid AS start_uid,
       coalesce(relation.type, 'không xác định') AS relation_type,
       properties(document) AS document,
       effect_status.name AS status
ORDER BY relation_type, amending.uid, amended.uid
LIMIT $relation_limit
"""
_OUTGOING_AMENDMENTS_QUERY = """
MATCH (amending)
WHERE amending.uid = $uid AND (amending:Article OR amending:Clause OR amending:Point)
MATCH (amending)-[relation:AMENDS]->(amended)
WHERE amended:Article OR amended:Clause OR amended:Point
OPTIONAL MATCH amendment_path = (document:Document)-[:HAS_PART|HAS_CHAPTER|HAS_SECTION|HAS_ARTICLE|HAS_CLAUSE|HAS_POINT*1..6]->(amending)
OPTIONAL MATCH (document)-[:HAS_STATUS]->(effect_status:EffectStatus)
RETURN amending {.*, node_labels: labels(amending)} AS amending,
       amended {.*, node_labels: labels(amended)} AS amended,
       amending.uid AS start_uid,
       coalesce(relation.type, 'không xác định') AS relation_type,
       properties(document) AS document,
       effect_status.name AS status
ORDER BY relation_type, amending.uid, amended.uid
LIMIT $relation_limit
"""


class GraphToolError(RuntimeError):
    """A typed, safe graph-tool failure."""

    def __init__(self, code: str, *, retryable: bool) -> None:
        self.code = code
        self.retryable = retryable
        super().__init__(
            _ERROR_MESSAGES.get(code, "The graph tool could not complete the request.")
        )


class GraphUnavailableError(GraphToolError):
    """The graph cannot currently serve a read request."""

    def __init__(self) -> None:
        super().__init__("graph_unavailable", retryable=False)


class GraphToolbox:
    """Execute independent, bounded graph reads for one research run."""

    def __init__(
        self,
        embedder: Neo4jEmbedder,
        reranker: VietnameseReranker | None,
        *,
        run_id: str,
        metrics: RunMetrics | None = None,
        max_candidates: int = 8,
        fetch_k: int = 20,
        rerank_top: int = 16,
        max_read_nodes: int = 80,
        relation_limit: int = 50,
    ) -> None:
        if not isinstance(run_id, str) or not _RUN_ID_PATTERN.fullmatch(run_id):
            raise ValueError("run_id must contain exactly 8 lowercase hex characters")
        limits = {
            "max_candidates": max_candidates,
            "fetch_k": fetch_k,
            "rerank_top": rerank_top,
            "max_read_nodes": max_read_nodes,
            "relation_limit": relation_limit,
        }
        for name, value in limits.items():
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")

        self._embedder = embedder
        self._reranker = reranker
        self._run_id = run_id
        self._metrics = metrics
        self._max_candidates = max_candidates
        self._fetch_k = fetch_k
        self._rerank_top = rerank_top
        self._max_read_nodes = max_read_nodes
        self._relation_limit = relation_limit
        self._candidate_sequence = 0
        self._evidence_sequence = 0
        self._candidates_by_ref: dict[str, Candidate] = {}
        self._candidate_refs_by_uid: dict[str, str] = {}
        self._evidence_by_id: dict[str, Evidence] = {}
        self._evidence_key_to_id: dict[tuple[str, int, str], str] = {}
        self._observed_relations: list[AmendmentRelation] = []
        self._observed_relation_keys: set[tuple[str, ...]] = set()

    def _start_metrics_phase(self, phase: str) -> int | None:
        if self._metrics is None:
            return None
        return self._metrics.start(phase)

    def _end_metrics_phase(
        self,
        span_id: int | None,
        code: str,
        *,
        active_error: BaseException | None = None,
    ) -> None:
        if span_id is None or self._metrics is None:
            return
        try:
            self._metrics.end(span_id, code=code)
        except Exception as metrics_error:
            if active_error is None:
                raise
            active_error.add_note(
                "metrics recording failed during error handling: "
                f"{type(metrics_error).__name__}"
            )

    def _timed_subphase(self, phase: str, operation: Callable[[], _T]) -> _T:
        span_id = self._start_metrics_phase(phase)
        if span_id is None:
            return operation()
        try:
            result = operation()
        except BaseException as exc:
            self._end_metrics_phase(span_id, "error", active_error=exc)
            raise
        self._end_metrics_phase(span_id, "ok")
        return result

    @classmethod
    def _search_error_code(cls, error: BaseException) -> str:
        if isinstance(error, GraphToolError):
            return "graph_unavailable" if error.code == "graph_unavailable" else "error"
        if isinstance(error, KeywordSearchError):
            return "graph_unavailable" if cls._has_operational_cause(error) else "error"
        if isinstance(error, _GRAPH_ERRORS):
            return "graph_unavailable"
        return "error"

    @contextmanager
    def _translate_failures(self) -> Iterator[None]:
        try:
            yield
        except GraphToolError:
            raise
        except KeywordSearchError as exc:
            if self._has_operational_cause(exc):
                raise GraphUnavailableError() from exc
            raise GraphToolError("fulltext_error", retryable=True) from exc
        except _GRAPH_ERRORS as exc:
            raise GraphUnavailableError() from exc

    @staticmethod
    def _has_operational_cause(error: BaseException) -> bool:
        current: BaseException | None = error
        for _ in range(8):
            if current is None:
                return False
            if isinstance(current, _OPERATIONAL_ERRORS):
                return True
            current = current.__cause__ or current.__context__
        return False

    def _session(self):
        return self._embedder._get_driver().session(
            database=self._embedder.database,
            default_access_mode=READ_ACCESS,
        )

    @staticmethod
    def _label_from_value(value: object) -> str | None:
        if isinstance(value, str):
            labels = [value]
        elif isinstance(value, (list, tuple, frozenset)):
            labels = list(value)
        else:
            return None
        return next((label for label in RETRIEVAL_LABELS if label in labels), None)

    @classmethod
    def _node_label(cls, node: Mapping[str, Any]) -> str:
        label = cls._label_from_value(node.get("node_labels", node.get("labels")))
        if label is None:
            raise GraphUnavailableError()
        return label

    @staticmethod
    def _node_text(node: Mapping[str, Any] | None) -> tuple[str | None, str]:
        if not node:
            return None, ""
        title_value = node.get("title")
        title = str(title_value) if title_value else None
        content_value = node.get("content")
        content = str(content_value).strip() if content_value else ""
        excerpt = content or title or ""
        return title, excerpt[:_EXCERPT_LENGTH]

    def _register_candidate(
        self,
        uid: str,
        label: str,
        *,
        title: str | None,
        excerpt: str,
        score: float | None = None,
    ) -> Candidate:
        if label not in _PROVISION_LABELS:
            raise GraphUnavailableError()
        existing_ref = self._candidate_refs_by_uid.get(uid)
        if existing_ref is None:
            self._candidate_sequence += 1
            ref = f"cand_{self._run_id}_{self._candidate_sequence}"
        else:
            ref = existing_ref
        candidate = Candidate(
            candidate_id=ref,
            uid=uid,
            label=label,
            uid_formatted=Neo4jEmbedder.format_uid_vn(uid),
            title=title,
            excerpt=excerpt,
            score=score,
        )
        self._candidates_by_ref[ref] = candidate
        self._candidate_refs_by_uid[uid] = ref
        return candidate

    def _register_node_candidate(
        self, node: Mapping[str, Any], *, score: float | None = None
    ) -> Candidate:
        uid = node.get("uid")
        if not isinstance(uid, str) or not uid:
            raise GraphUnavailableError()
        title, excerpt = self._node_text(node)
        return self._register_candidate(
            uid,
            self._node_label(node),
            title=title,
            excerpt=excerpt,
            score=score,
        )

    def _resolve_ref(self, ref: str) -> Candidate:
        if not isinstance(ref, str) or not _CANDIDATE_REF_PATTERN.fullmatch(ref):
            raise GraphToolError("invalid_ref", retryable=True)
        if not ref.startswith(f"cand_{self._run_id}_"):
            raise GraphToolError("invalid_ref", retryable=True)
        candidate = self._candidates_by_ref.get(ref)
        if candidate is None:
            raise GraphToolError("invalid_ref", retryable=True)
        return candidate

    def search_provisions(
        self, query: str, mode: str = "hybrid", *, step: int = 0
    ) -> Observation:
        """Search provision previews without making their text citable."""
        action = SearchProvisionsAction(query=query, mode=mode)
        with self._translate_failures():
            search = (
                self._embedder.hybrid_search
                if action.mode == "hybrid"
                else self._embedder.keyword_search
            )
            search_span = self._start_metrics_phase(action.mode)
            try:
                results = search(list(RETRIEVAL_LABELS), action.query, k=self._fetch_k)
            except BaseException as exc:
                self._end_metrics_phase(
                    search_span, self._search_error_code(exc), active_error=exc
                )
                raise
            self._end_metrics_phase(search_span, "ok" if results else "no_results")
            if not results:
                return Observation(
                    step=step, action="search_provisions", code="no_results"
                )

            pool_size = (
                self._rerank_top if self._reranker is not None else self._max_candidates
            )
            pool = list(results[:pool_size])
            nodes, hierarchy, selected = self._rank_pool(action.query, pool)
            selected = selected[: self._max_candidates]

            candidates = []
            for index, score in selected:
                result = pool[index]
                node = nodes.get((result.uid, result.label))
                title, excerpt = self._node_text(node)
                if not excerpt:
                    excerpt = hierarchy.get(result.uid, "")[:_EXCERPT_LENGTH]
                candidates.append(
                    self._register_candidate(
                        result.uid,
                        result.label,
                        title=title,
                        excerpt=excerpt,
                        score=float(score),
                    )
                )
            return Observation(
                step=step,
                action="search_provisions",
                code="ok" if candidates else "no_results",
                candidates=candidates,
            )

    def _rank_pool(
        self, query: str, pool: list[Any]
    ) -> tuple[dict[Any, Any], dict[str, str], list[tuple[int, float]]]:
        uids = [result.uid for result in pool]
        labels = list(dict.fromkeys(result.label for result in pool))
        nodes = self._timed_subphase(
            "fetch_nodes", lambda: self._embedder.fetch_nodes(uids, labels)
        )
        hierarchy = self._timed_subphase(
            "hierarchy", lambda: self._embedder.fetch_node_hierarchy(uids)
        )
        reranker = self._reranker
        if reranker is None:
            selected = [
                (index, float(result.score)) for index, result in enumerate(pool)
            ]
            return nodes, hierarchy, selected

        documents = []
        for result in pool:
            node = nodes.get((result.uid, result.label))
            _, excerpt = self._node_text(node)
            documents.append(hierarchy.get(result.uid) or excerpt)
        selected = self._timed_subphase(
            "rerank", lambda: reranker.rerank(query, documents, top_k=len(pool))
        )
        return nodes, hierarchy, selected

    def locate_provision(
        self,
        document: str,
        article: str,
        clause: str | None = None,
        point: str | None = None,
        *,
        step: int = 0,
    ) -> Observation:
        """Locate an exact provision UID without invoking search."""
        if point is not None and clause is None:
            raise GraphToolError("invalid_locator", retryable=True)
        if point is not None:
            uid = build_point_uid(document, article, clause, point)  # type: ignore[arg-type]
            label = "Point"
        elif clause is not None:
            uid = build_clause_uid(document, article, clause)
            label = "Clause"
        else:
            uid = build_article_uid(document, article)
            label = "Article"
        if label not in _PROVISION_LABELS:
            raise GraphToolError("invalid_locator", retryable=True)

        with self._translate_failures(), self._session() as session:
            result = session.run(
                f"MATCH (node:{label} {{uid: $uid}}) "
                "RETURN node {.*, node_labels: labels(node)} AS node "
                "LIMIT 1",
                uid=uid,
            )
            record = next(iter(result), None)
        if record is None:
            return Observation(
                step=step,
                action="locate_provision",
                code="not_found",
                provision_uid=uid,
            )
        candidate = self._register_node_candidate(record["node"])
        return Observation(
            step=step,
            action="locate_provision",
            code="ok",
            candidates=[candidate],
            provision_uid=uid,
        )

    def read_provision(self, ref: str, *, step: int = 0) -> Observation:
        """Read verbatim, run-scoped evidence for a located provision."""
        root_candidate = self._resolve_ref(ref)
        uid = root_candidate.uid
        with self._translate_failures(), self._session() as session:
            root_record = next(
                iter(session.run(_READ_QUERY, uid=uid)),
                None,
            )
            if root_record is None:
                return Observation(
                    step=step,
                    action="read_provision",
                    code="not_found",
                    provision_uid=uid,
                )

            hierarchy = list(root_record["hierarchy"] or [])
            ancestors = [
                {"node": ancestor, "parents": hierarchy[:index]}
                for index, ancestor in enumerate(hierarchy[:-1])
                if self._label_from_value(
                    ancestor.get("node_labels", ancestor.get("labels"))
                )
                is not None
            ]
            ancestor_budget = self._max_read_nodes - 1
            selected_ancestors = ancestors[-ancestor_budget:] if ancestor_budget else []
            truncated = len(selected_ancestors) != len(ancestors)
            remaining = self._max_read_nodes - 1 - len(selected_ancestors)

            descendants: list[dict[str, Any]] = []
            if root_candidate.label == "Article":
                descendants, descendants_truncated = self._read_descendants(
                    session, _ARTICLE_DESCENDANTS_QUERY, uid, remaining
                )
                truncated = truncated or descendants_truncated
            elif root_candidate.label == "Clause":
                descendants, descendants_truncated = self._read_descendants(
                    session, _CLAUSE_DESCENDANTS_QUERY, uid, remaining
                )
                truncated = truncated or descendants_truncated

        document = root_record["document"] or {}
        metadata = self._document_metadata(document, root_record["status"])
        read_nodes = [
            *selected_ancestors,
            {
                "node": root_record["root"],
                "parents": hierarchy[:-1],
            },
        ]
        seen_uids = {str(item["node"]["uid"]) for item in read_nodes}
        for descendant in descendants:
            descendant_uid = str(descendant["node"]["uid"])
            if descendant_uid in seen_uids:
                continue
            seen_uids.add(descendant_uid)
            read_nodes.append(
                {
                    "node": descendant["node"],
                    "parents": [*hierarchy[:-1], *descendant["parents"]],
                }
            )

        candidates = []
        evidence = []
        for item in read_nodes:
            node = item["node"]
            candidates.append(self._register_node_candidate(node))
            evidence.extend(
                self._evidence_for_node(
                    node,
                    parents=item["parents"],
                    metadata=metadata,
                )
            )

        return Observation(
            step=step,
            action="read_provision",
            code="read_truncated" if truncated else "ok",
            candidates=candidates,
            evidence=evidence,
            provision_uid=uid,
        )

    @staticmethod
    def _order_value_key(value: object) -> tuple[int, int, str]:
        if isinstance(value, bool):
            return (1, 0, str(value).casefold())
        if isinstance(value, int):
            return (0, value, "")
        if isinstance(value, str):
            text = value.strip()
            if text.isdigit():
                return (0, int(text), text)
            return (1, 0, text.casefold())
        if value is None:
            return (2, 0, "")
        return (2, 0, str(value).casefold())

    @classmethod
    def _value_order_key(cls, label: str | None, value: object) -> tuple[int, int, str]:
        if label == "Point" and isinstance(value, str):
            text = value.strip().casefold()
            rank = _VIETNAMESE_POINT_RANK.get(text)
            if rank is not None:
                return (0, rank, text)
            return (1, 0, text)
        return cls._order_value_key(value)

    @classmethod
    def _path_node_order_key(
        cls, node: Mapping[str, Any]
    ) -> tuple[int, tuple[int, int, str]]:
        labels = node.get("node_labels", node.get("labels"))
        label = cls._label_from_value(labels)
        label_rank = {"Article": 0, "Clause": 1, "Point": 2}.get(label, 9)
        order_value = node.get("order")
        if order_value is not None and not isinstance(order_value, bool):
            natural = cls._value_order_key(label, order_value)
        else:
            value = node.get("letter") if label == "Point" else node.get("number")
            if value is None:
                uid = node.get("uid")
                value = (
                    uid.split("::")[-1] if isinstance(uid, str) and "::" in uid else uid
                )
            natural = cls._value_order_key(label, value)
        return (label_rank, natural)

    @classmethod
    def _descendant_sort_key(
        cls, record: Mapping[str, Any]
    ) -> tuple[tuple[tuple[int, tuple[int, int, str]], ...], str, str]:
        path = list(record.get("relative_path") or [])
        node = record.get("node")
        if not path and isinstance(node, Mapping):
            path = [node]
        path_key = tuple(
            cls._path_node_order_key(item) for item in path if isinstance(item, Mapping)
        )
        uid_value = node.get("uid") if isinstance(node, Mapping) else None
        uid_text = str(uid_value) if uid_value is not None else ""
        return (path_key, uid_text.casefold(), uid_text)

    def _read_descendants(
        self, session: Any, query: str, uid: str, remaining: int
    ) -> tuple[list[dict[str, Any]], bool]:
        records = list(session.run(query, uid=uid))
        ordered_records = sorted(records, key=self._descendant_sort_key)
        truncated = len(ordered_records) > remaining
        descendants = []
        for record in ordered_records[:remaining]:
            root_path = list(record["relative_path"] or [])
            descendants.append(
                {
                    "node": record["node"],
                    "parents": root_path[:-1],
                }
            )
        return descendants, truncated

    @staticmethod
    def _document_metadata(
        document: Mapping[str, Any], status: object
    ) -> dict[str, str | None]:
        effective_date = document.get("effect_date")
        expire_date = document.get("expire_date")
        return {
            "document_number": document.get("doc_identity"),
            "document_title": document.get("doc_name"),
            "source_url": Neo4jEmbedder._source_url(document.get("doc_guid")),
            "effective_date": str(effective_date)[:10] if effective_date else None,
            "expire_date": str(expire_date)[:10] if expire_date else None,
            "status": str(status) if status else None,
        }

    @classmethod
    def _context_reference(cls, node: Mapping[str, Any]) -> str:
        label_value = node.get("node_labels", node.get("labels"))
        labels = (
            [label_value] if isinstance(label_value, str) else list(label_value or [])
        )
        label = labels[0] if labels else ""
        title = node.get("title")
        number = node.get("number")
        prefix = {
            "Part": "Phần",
            "Chapter": "Chương",
            "Section": "Mục",
            "Article": "Điều",
            "Clause": "Khoản",
            "Point": "Điểm",
        }.get(label, label)
        value = node.get("letter") if label == "Point" else number
        reference = f"{prefix} {value}".strip()
        if title:
            reference = f"{reference}: {title}"
        if label in _PROVISION_LABELS and node.get("content"):
            reference = f"{reference}\n{node['content']}"
        return reference or str(node.get("uid") or "")

    def _evidence_for_node(
        self,
        node: Mapping[str, Any],
        *,
        parents: list[Mapping[str, Any]],
        metadata: Mapping[str, str | None],
    ) -> list[Evidence]:
        content_value = node.get("content")
        content = str(content_value).strip() if content_value else ""
        segments = (
            [
                segment.strip()
                for segment in _PARAGRAPH_SPLIT.split(content)
                if segment.strip()
            ]
            if content
            else []
        )
        if not segments and node.get("title"):
            segments = [str(node["title"])]
        context = " > ".join(self._context_reference(parent) for parent in parents)
        context = context or None
        uid = str(node["uid"])
        label = self._node_label(node)
        evidence = []
        for ordinal, quote in enumerate(segments):
            key = (uid, ordinal, quote)
            evidence_id = self._evidence_key_to_id.get(key)
            if evidence_id is None:
                self._evidence_sequence += 1
                evidence_id = f"ev_{self._run_id}_{self._evidence_sequence}"
                self._evidence_key_to_id[key] = evidence_id
            item = Evidence(
                evidence_id=evidence_id,
                uid=uid,
                label=label,
                uid_formatted=Neo4jEmbedder.format_uid_vn(uid),
                quote=quote,
                context=context,
                **metadata,
            )
            self._evidence_by_id[item.evidence_id] = item
            evidence.append(item)
        return evidence

    def follow_amendments(
        self, ref: str, direction: str, *, step: int = 0
    ) -> Observation:
        """Follow direct amendments and, for incoming reads, legal ancestors."""
        action = FollowAmendmentsAction(ref=ref, direction=direction)
        root = self._resolve_ref(action.ref)
        query = (
            _INCOMING_AMENDMENTS_QUERY
            if action.direction == "incoming"
            else _OUTGOING_AMENDMENTS_QUERY
        )
        with self._translate_failures(), self._session() as session:
            records = list(
                session.run(
                    query,
                    uid=root.uid,
                    relation_limit=self._relation_limit + 1,
                )
            )

        relations_truncated = len(records) > self._relation_limit
        records = records[: self._relation_limit]
        candidates_by_uid: dict[str, Candidate] = {}
        relations = []
        for record in records:
            amending = record["amending"]
            amended = record["amended"]
            amending_uid = str(amending["uid"])
            amended_uid = str(amended["uid"])
            for node in (amending, amended):
                candidate = self._register_node_candidate(node)
                candidates_by_uid[candidate.uid] = candidate

            scope = (
                "direct"
                if action.direction == "outgoing" or amended_uid == root.uid
                else "via_parent"
            )
            document = record["document"] or {}
            relation = AmendmentRelation(
                amending_uid=amending_uid,
                amending_label=self._node_label(amending),
                amended_uid=amended_uid,
                amended_label=self._node_label(amended),
                relation_type=str(record["relation_type"]),
                scope=scope,
                via_uid=amended_uid if scope == "via_parent" else None,
                amending_document_number=document.get("doc_identity"),
                amending_document_title=document.get("doc_name"),
                source_url=Neo4jEmbedder._source_url(document.get("doc_guid")),
                amending_ref=candidates_by_uid[amending_uid].candidate_id,
                amended_ref=candidates_by_uid[amended_uid].candidate_id,
            )
            relations.append(relation)
            self._append_observed_relation(relation)

        return Observation(
            step=step,
            action="follow_amendments",
            code="relations_truncated"
            if relations_truncated
            else "ok"
            if relations
            else "no_relations",
            candidates=list(candidates_by_uid.values()),
            relations=relations,
            start_uid=root.uid,
            direction=action.direction,
        )

    def _append_observed_relation(self, relation: AmendmentRelation) -> None:
        key = (
            relation.amending_uid,
            relation.amended_uid,
            relation.relation_type,
            relation.scope,
            relation.via_uid or "",
        )
        if key not in self._observed_relation_keys:
            self._observed_relation_keys.add(key)
            self._observed_relations.append(relation)

    def execute(
        self,
        action: SearchProvisionsAction
        | LocateProvisionAction
        | ReadProvisionAction
        | FollowAmendmentsAction,
        *,
        step: int = 0,
    ) -> Observation:
        """Dispatch one validated, non-terminal graph action."""
        if isinstance(action, SearchProvisionsAction):
            return self.search_provisions(action.query, action.mode, step=step)
        if isinstance(action, LocateProvisionAction):
            return self.locate_provision(
                action.document,
                action.article,
                action.clause,
                action.point,
                step=step,
            )
        if isinstance(action, ReadProvisionAction):
            return self.read_provision(action.ref, step=step)
        if isinstance(action, FollowAmendmentsAction):
            return self.follow_amendments(action.ref, action.direction, step=step)
        raise GraphToolError("invalid_action", retryable=False)

    def get_evidence(self, evidence_id: str) -> Evidence | None:
        """Return evidence only when it was read in this run."""
        return self._evidence_by_id.get(evidence_id)

    def observed_relations(self) -> list[AmendmentRelation]:
        """Return unique relations observed by this run, in discovery order."""
        return list(self._observed_relations)


__all__ = ["GraphToolError", "GraphToolbox", "GraphUnavailableError"]
