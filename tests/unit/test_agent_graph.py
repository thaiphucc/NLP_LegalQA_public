from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from neo4j import READ_ACCESS
from neo4j.exceptions import ServiceUnavailable

from legal_scraper.embedder import (
    KeywordSearchError,
    Neo4jEmbedder,
    SearchResult,
)
from legal_scraper.research_agent.contracts import (
    FollowAmendmentsAction,
    LocateProvisionAction,
    ReadProvisionAction,
    SearchProvisionsAction,
    SubmitAnswerAction,
)
from legal_scraper.research_agent.graph_tools import (
    GraphToolError,
    GraphToolbox,
    GraphUnavailableError,
)

RUN_ID = "deadbeef"
OTHER_RUN_ID = "cafebabe"
ARTICLE_UID = "100/2019/NĐ-CP::article::6"
CLAUSE_UID = f"{ARTICLE_UID}::clause::1"
POINT_UID = f"{CLAUSE_UID}::point::a"
AMENDING_UID = "168/2024/NĐ-CP::article::52::clause::8::point::d"


def node(
    uid: str,
    label: str,
    *,
    content: str = "Nội dung điều khoản.",
    title: str | None = None,
) -> dict[str, Any]:
    result = {
        "uid": uid,
        "node_labels": [label],
        "content": content,
        "title": title,
    }
    if label in {"Article", "Clause"}:
        result["number"] = uid.split("::")[-1]
    if label == "Point":
        result["letter"] = uid.split("::")[-1]
    return result


class FakeSession:
    def __init__(
        self,
        driver: FakeDriver,
        handler: Callable[[str, dict[str, Any]], list[dict[str, Any]]],
    ) -> None:
        self.driver = driver
        self.handler = handler

    def __enter__(self) -> FakeSession:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def run(self, query: str, **params: Any) -> list[dict[str, Any]]:
        self.driver.queries.append((query, params))
        return self.handler(query, params)


class FakeDriver:
    def __init__(
        self,
        handler: Callable[[str, dict[str, Any]], list[dict[str, Any]]] | None = None,
    ) -> None:
        self.handler = handler or (lambda query, params: [])
        self.queries: list[tuple[str, dict[str, Any]]] = []
        self.session_options: list[dict[str, Any]] = []

    def session(self, **options: Any) -> FakeSession:
        self.session_options.append(options)
        return FakeSession(self, self.handler)


class FakeEmbedder:
    def __init__(self, driver: FakeDriver | None = None) -> None:
        self.driver = driver or FakeDriver()
        self.database = "agent-test"
        self.search_results: list[SearchResult] = []
        self.search_calls: list[tuple[str, list[str], str, int]] = []
        self.nodes: dict[tuple[str, str], dict[str, Any]] = {}
        self.hierarchy: dict[str, str] = {}
        self.search_error: BaseException | None = None
        self.fetch_uids: list[list[str]] = []

    def _get_driver(self) -> FakeDriver:
        return self.driver

    def hybrid_search(
        self, labels: list[str], query: str, k: int
    ) -> list[SearchResult]:
        return self._search("hybrid", labels, query, k)

    def keyword_search(
        self, labels: list[str], query: str, k: int
    ) -> list[SearchResult]:
        return self._search("keyword", labels, query, k)

    def _search(
        self, mode: str, labels: list[str], query: str, k: int
    ) -> list[SearchResult]:
        self.search_calls.append((mode, labels, query, k))
        if self.search_error is not None:
            raise self.search_error
        return list(self.search_results)

    def fetch_nodes(
        self, uids: list[str], labels: list[str]
    ) -> dict[tuple[str, str], dict[str, Any]]:
        self.fetch_uids.append(list(uids))
        return dict(self.nodes)

    def fetch_node_hierarchy(self, uids: list[str]) -> dict[str, str]:
        return dict(self.hierarchy)

    def retrieve_and_build_context(self, *args: object, **kwargs: object) -> None:
        raise AssertionError("The legacy retrieval pipeline must not be called")


class FakeReranker:
    def __init__(self, ranking: list[tuple[int, float]]) -> None:
        self.ranking = ranking
        self.calls: list[tuple[str, list[str], int]] = []

    def rerank(
        self, query: str, documents: list[str], top_k: int
    ) -> list[tuple[int, float]]:
        self.calls.append((query, documents, top_k))
        return list(self.ranking)


def graph_tool(
    *,
    embedder: FakeEmbedder | None = None,
    reranker: FakeReranker | None = None,
    run_id: str = RUN_ID,
    **limits: int,
) -> tuple[GraphToolbox, FakeEmbedder, FakeDriver]:
    embedder = embedder or FakeEmbedder()
    toolbox = GraphToolbox(
        embedder,  # type: ignore[arg-type]
        reranker,  # type: ignore[arg-type]
        run_id=run_id,
        **limits,
    )
    return toolbox, embedder, embedder.driver


def read_record(
    root: dict[str, Any],
    *,
    parents: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "root": root,
        "hierarchy": [*(parents or []), root],
        "document": {
            "doc_identity": "100/2019/NĐ-CP",
            "doc_name": "Nghị định thử nghiệm",
            "doc_guid": "guid-100",
            "effect_date": "2020-01-01T00:00:00",
            "expire_date": None,
        },
        "status": "Còn hiệu lực",
    }


def amendment_record(
    *,
    amended: dict[str, Any] | None = None,
    amending: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "amending": amending or node(AMENDING_UID, "Point"),
        "amended": amended or node(ARTICLE_UID, "Article"),
        "start_uid": ARTICLE_UID,
        "relation_type": "bãi bỏ",
        "document": {
            "doc_identity": "168/2024/NĐ-CP",
            "doc_name": "Nghị định 168",
            "doc_guid": "guid-168",
        },
        "status": "Còn hiệu lực",
    }


def test_run_id_must_be_eight_lowercase_hex_characters() -> None:
    with pytest.raises(ValueError, match="run_id"):
        GraphToolbox(FakeEmbedder(), None, run_id="DEADBEEF")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "ref",
    [f"cand_{RUN_ID}_1", f"cand_{OTHER_RUN_ID}_99", "not-a-ref"],
)
def test_cross_run_and_unknown_candidate_refs_are_rejected_without_graph_reads(
    ref: str,
) -> None:
    toolbox, _, driver = graph_tool(run_id=OTHER_RUN_ID)

    with pytest.raises(GraphToolError) as caught:
        toolbox.read_provision(ref)

    assert caught.value.code == "invalid_ref"
    assert caught.value.retryable is True
    assert driver.queries == []


@pytest.mark.parametrize("mode", ["hybrid", "keyword"])
def test_search_uses_the_requested_independent_search_method(mode: str) -> None:
    toolbox, embedder, _ = graph_tool()
    embedder.search_results = [SearchResult(ARTICLE_UID, "Article", 0.75)]
    embedder.nodes = {
        (ARTICLE_UID, "Article"): {
            "content": "Nội dung Điều 6.",
            "title": "Điều 6. Phạm vi",
        }
    }

    observation = toolbox.search_provisions("Điều 6", mode, step=3)

    assert embedder.search_calls == [
        (mode, ["Article", "Clause", "Point"], "Điều 6", 20)
    ]
    assert observation.code == "ok"
    assert observation.step == 3
    assert observation.evidence == []
    assert observation.candidates[0].score == pytest.approx(0.75)


def test_search_reranks_real_hierarchy_text_and_returns_reranker_scores() -> None:
    other_uid = "100/2019/NĐ-CP::article::7"
    reranker = FakeReranker([(1, 8.5), (0, 2.25)])
    toolbox, embedder, _ = graph_tool(reranker=reranker)
    embedder.search_results = [
        SearchResult(ARTICLE_UID, "Article", 0.9),
        SearchResult(other_uid, "Article", 0.8),
    ]
    embedder.nodes = {
        (ARTICLE_UID, "Article"): {"content": "Nội dung 6", "title": None},
        (other_uid, "Article"): {"content": "Nội dung 7", "title": None},
    }
    embedder.hierarchy = {
        ARTICLE_UID: "Ngữ cảnh Điều 6",
        other_uid: "Ngữ cảnh Điều 7",
    }

    observation = toolbox.search_provisions("sửa đổi", "hybrid")

    assert [candidate.uid for candidate in observation.candidates] == [
        other_uid,
        ARTICLE_UID,
    ]
    assert [candidate.score for candidate in observation.candidates] == [8.5, 2.25]
    assert reranker.calls == [("sửa đổi", ["Ngữ cảnh Điều 6", "Ngữ cảnh Điều 7"], 2)]
    assert observation.evidence == []


def test_empty_search_is_not_an_error_and_does_not_fetch_or_rerank() -> None:
    reranker = FakeReranker([])
    toolbox, embedder, _ = graph_tool(reranker=reranker)

    observation = toolbox.search_provisions("không có kết quả")

    assert observation.code == "no_results"
    assert observation.candidates == []
    assert embedder.fetch_uids == []
    assert reranker.calls == []


def test_keyword_failure_becomes_typed_fulltext_error_not_empty_results() -> None:
    secret_message = "fulltext backend password=do-not-expose"
    failure = KeywordSearchError("Keyword search failed")
    failure.__cause__ = RuntimeError(secret_message)
    toolbox, embedder, _ = graph_tool()
    embedder.search_error = failure

    with pytest.raises(GraphToolError) as caught:
        toolbox.search_provisions("truy vấn", "keyword")

    assert caught.value.code == "fulltext_error"
    assert caught.value.retryable is True
    assert secret_message not in str(caught.value)


def test_connection_cause_inside_keyword_failure_marks_graph_unavailable() -> None:
    failure = KeywordSearchError("Keyword search failed")
    failure.__cause__ = ServiceUnavailable("secret host details")
    toolbox, embedder, _ = graph_tool()
    embedder.search_error = failure

    with pytest.raises(GraphUnavailableError) as caught:
        toolbox.search_provisions("truy vấn", "keyword")

    assert caught.value.code == "graph_unavailable"
    assert caught.value.retryable is False
    assert "secret host details" not in str(caught.value)


def test_embedder_keyword_search_preserves_failure_cause_without_printing(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cause = RuntimeError("sensitive backend response")

    def fail_query(query: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        raise cause

    driver = FakeDriver(fail_query)
    embedder = Neo4jEmbedder("bolt://test", "user", "password", "agent-test")
    embedder._driver = driver

    with pytest.raises(KeywordSearchError) as caught:
        embedder.keyword_search("Article", "Điều 6")

    assert caught.value.__cause__ is cause
    assert capsys.readouterr().out == ""
    assert driver.session_options == [
        {"database": "agent-test", "default_access_mode": READ_ACCESS}
    ]


def test_embedder_hierarchy_query_bounds_document_depth_to_six() -> None:
    driver = FakeDriver()
    embedder = Neo4jEmbedder("bolt://test", "user", "password", "agent-test")
    embedder._driver = driver

    result = embedder.fetch_node_hierarchy([POINT_UID])

    assert result == {}
    query = driver.queries[0][0]
    assert (
        "-[:HAS_PART|HAS_CHAPTER|HAS_SECTION|HAS_ARTICLE|HAS_CLAUSE|HAS_POINT *1..6]->"
        in query
    )
    assert driver.queries[0][1] == {"uids": [POINT_UID]}


def test_embedder_vector_search_uses_read_only_parameterized_queries() -> None:
    other_article_uid = "100/2019/NĐ-CP::article::7"

    class StubEmbeddingModel:
        def embed_query(self, query: str) -> list[float]:
            assert query == "Điều 6"
            return [0.125, 0.25]

    def handler(query: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        assert "db.index.vector.queryNodes($index_name, $k, $embedding)" in query
        return [
            {"uid": ARTICLE_UID, "score": 0.25},
            {"uid": other_article_uid, "score": 0.75},
        ]

    driver = FakeDriver(handler)
    embedder = Neo4jEmbedder("bolt://test", "user", "password", "agent-test")
    embedder._driver = driver
    embedder._embedding_model = StubEmbeddingModel()  # type: ignore[assignment]

    results = embedder.search("Article", "Điều 6", k=3)

    assert [result.uid for result in results] == [other_article_uid, ARTICLE_UID]
    assert [result.label for result in results] == ["Article", "Article"]
    assert driver.queries[0][1] == {
        "index_name": "Article_embedding_index",
        "k": 3,
        "embedding": [0.125, 0.25],
    }
    assert driver.session_options == [
        {"database": "agent-test", "default_access_mode": READ_ACCESS}
    ]


@pytest.mark.parametrize(
    ("clause", "point", "expected_uid", "expected_label"),
    [
        (None, None, ARTICLE_UID, "Article"),
        ("1", None, CLAUSE_UID, "Clause"),
        ("1", "a", POINT_UID, "Point"),
    ],
)
def test_locate_uses_exact_uid_builders_and_labels(
    clause: str | None,
    point: str | None,
    expected_uid: str,
    expected_label: str,
) -> None:
    def handler(query: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        return [{"node": node(expected_uid, expected_label)}]

    toolbox, embedder, driver = graph_tool(embedder=FakeEmbedder(FakeDriver(handler)))

    observation = toolbox.locate_provision("100/2019/NĐ-CP", "6", clause, point)

    assert observation.code == "ok"
    assert observation.provision_uid == expected_uid
    assert observation.candidates[0].candidate_id.startswith(f"cand_{RUN_ID}_")
    assert f"MATCH (node:{expected_label}" in driver.queries[0][0]
    assert driver.queries[0][1] == {"uid": expected_uid}
    assert embedder.search_calls == []
    assert observation.evidence == []


def test_locate_returns_not_found_for_an_absent_exact_provision() -> None:
    toolbox, _, _ = graph_tool()

    observation = toolbox.locate_provision("100/2019/NĐ-CP", "999")

    assert observation.code == "not_found"
    assert observation.candidates == []
    assert observation.provision_uid == "100/2019/NĐ-CP::article::999"


def test_point_locator_requires_clause_before_querying() -> None:
    toolbox, _, driver = graph_tool()

    with pytest.raises(GraphToolError) as caught:
        toolbox.locate_provision("100/2019/NĐ-CP", "6", point="a")

    assert caught.value.code == "invalid_locator"
    assert driver.queries == []


def test_read_creates_unique_verbatim_segments_with_parent_and_document_metadata() -> (
    None
):
    root = node(
        ARTICLE_UID,
        "Article",
        content="Đoạn thứ nhất.\n\nĐoạn thứ hai.",
        title="Điều 6. Nội dung thử nghiệm",
    )
    child = node(CLAUSE_UID, "Clause", content="Nội dung khoản 1.")
    chapter = {
        "node_labels": ["Chapter"],
        "number": "II",
        "title": "Chương thử nghiệm",
    }

    def handler(query: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        if "MATCH path = (document:Document)" in query:
            return [read_record(root, parents=[chapter])]
        if "descendant_path = (root:Article" in query:
            return [{"node": child, "relative_path": [root, child]}]
        return [{"node": root}]

    toolbox, _, _ = graph_tool(embedder=FakeEmbedder(FakeDriver(handler)))
    located = toolbox.locate_provision("100/2019/NĐ-CP", "6")
    assert toolbox.get_evidence(f"ev_{RUN_ID}_1") is None

    observation = toolbox.read_provision(located.candidates[0].candidate_id)

    assert observation.code == "ok"
    assert [item.evidence_id for item in observation.evidence] == [
        f"ev_{RUN_ID}_1",
        f"ev_{RUN_ID}_2",
        f"ev_{RUN_ID}_3",
    ]
    assert [item.quote for item in observation.evidence[:2]] == [
        "Đoạn thứ nhất.",
        "Đoạn thứ hai.",
    ]
    assert all(item.quote in root["content"] for item in observation.evidence[:2])
    assert observation.evidence[-1].quote == child["content"]
    assert observation.evidence[-1].context == (
        "Chương II: Chương thử nghiệm > "
        "Điều 6: Điều 6. Nội dung thử nghiệm\n"
        "Đoạn thứ nhất.\n\nĐoạn thứ hai."
    )
    assert observation.evidence[0].context == "Chương II: Chương thử nghiệm"
    assert observation.evidence[0].document_number == "100/2019/NĐ-CP"
    assert observation.evidence[0].document_title == "Nghị định thử nghiệm"
    assert observation.evidence[0].effective_date == "2020-01-01"
    assert observation.evidence[0].status == "Còn hiệu lực"
    assert "docGUId=guid-100" in str(observation.evidence[0].source_url)
    assert toolbox.get_evidence(f"ev_{RUN_ID}_2") == observation.evidence[1]
    assert toolbox.get_evidence(f"ev_{OTHER_RUN_ID}_2") is None
    assert all(
        candidate.candidate_id.startswith("cand_")
        for candidate in observation.candidates
    )


def test_direct_point_read_cites_parent_content_in_hierarchy_order() -> None:
    article = node(
        ARTICLE_UID,
        "Article",
        content="Điều kiện chung của điều.",
        title="Điều 6. Điều kiện áp dụng",
    )
    clause = node(
        CLAUSE_UID,
        "Clause",
        content="Điều kiện cụ thể của khoản cha.",
    )
    point = node(POINT_UID, "Point", content="Nội dung của điểm đang đọc.")

    def handler(query: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        if "MATCH path = (document:Document)" in query:
            return [read_record(point, parents=[article, clause])]
        if "MATCH (node:Point" in query:
            return [{"node": point}]
        return []

    toolbox, _, _ = graph_tool(embedder=FakeEmbedder(FakeDriver(handler)))
    located = toolbox.locate_provision("100/2019/NĐ-CP", "6", "1", "a")

    observation = toolbox.read_provision(located.candidates[0].candidate_id)

    assert observation.code == "ok"
    assert [item.uid for item in observation.evidence] == [
        ARTICLE_UID,
        CLAUSE_UID,
        POINT_UID,
    ]
    assert [item.evidence_id for item in observation.evidence] == [
        f"ev_{RUN_ID}_1",
        f"ev_{RUN_ID}_2",
        f"ev_{RUN_ID}_3",
    ]
    point_context = observation.evidence[-1].context
    assert article["content"] in point_context
    assert clause["content"] in point_context
    assert toolbox.get_evidence(f"ev_{RUN_ID}_1").quote == article["content"]
    assert toolbox.get_evidence(f"ev_{RUN_ID}_2").quote == clause["content"]
    assert [candidate.uid for candidate in observation.candidates] == [
        ARTICLE_UID,
        CLAUSE_UID,
        POINT_UID,
    ]


def test_point_read_counts_parent_provisions_toward_max_read_nodes() -> None:
    article = node(ARTICLE_UID, "Article", content="Nội dung điều bị giới hạn.")
    clause = node(CLAUSE_UID, "Clause", content="Nội dung khoản được giữ.")
    point = node(POINT_UID, "Point", content="Nội dung điểm gốc.")

    def handler(query: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        if "MATCH path = (document:Document)" in query:
            return [read_record(point, parents=[article, clause])]
        if "MATCH (node:Point" in query:
            return [{"node": point}]
        return []

    toolbox, _, _ = graph_tool(
        embedder=FakeEmbedder(FakeDriver(handler)), max_read_nodes=2
    )
    located = toolbox.locate_provision("100/2019/NĐ-CP", "6", "1", "a")

    observation = toolbox.read_provision(located.candidates[0].candidate_id)

    assert observation.code == "read_truncated"
    assert [item.uid for item in observation.evidence] == [CLAUSE_UID, POINT_UID]
    assert article["content"] in observation.evidence[-1].context


def test_article_read_bounds_descendants_and_reports_truncation() -> None:
    root = node(ARTICLE_UID, "Article", content="Nội dung điều.")
    first_child = node(CLAUSE_UID, "Clause", content="Khoản được đọc.")
    second_child = node(POINT_UID, "Point", content="Điểm vượt giới hạn.")

    def handler(query: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        if "MATCH path = (document:Document)" in query:
            return [read_record(root)]
        if "descendant_path = (root:Article" in query:
            assert params["query_limit"] == 2
            return [
                {"node": first_child, "relative_path": [root, first_child]},
                {
                    "node": second_child,
                    "relative_path": [root, first_child, second_child],
                },
            ]
        return [{"node": root}]

    toolbox, _, _ = graph_tool(
        embedder=FakeEmbedder(FakeDriver(handler)), max_read_nodes=2
    )
    located = toolbox.locate_provision("100/2019/NĐ-CP", "6")

    observation = toolbox.read_provision(located.candidates[0].candidate_id)

    assert observation.code == "read_truncated"
    assert [candidate.uid for candidate in observation.candidates] == [
        ARTICLE_UID,
        CLAUSE_UID,
    ]
    assert [item.quote for item in observation.evidence] == [
        "Nội dung điều.",
        "Khoản được đọc.",
    ]


def test_empty_content_uses_the_real_node_title_as_verbatim_evidence() -> None:
    root = node(
        ARTICLE_UID,
        "Article",
        content="",
        title="Điều 6. Tiêu đề dự phòng",
    )

    def handler(query: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        if "MATCH path = (document:Document)" in query:
            return [read_record(root)]
        if "MATCH (node:Article" in query:
            return [{"node": root}]
        return []

    toolbox, _, _ = graph_tool(embedder=FakeEmbedder(FakeDriver(handler)))
    located = toolbox.locate_provision("100/2019/NĐ-CP", "6")

    observation = toolbox.read_provision(located.candidates[0].candidate_id)

    assert [item.quote for item in observation.evidence] == [root["title"]]


def test_incoming_amendment_distinguishes_direct_target_from_parent_scope() -> None:
    amending = node(AMENDING_UID, "Point")
    parent = node(CLAUSE_UID, "Clause", title=None)
    target = node(POINT_UID, "Point")

    def handler(query: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        if "MATCH (node:Point" in query:
            return [{"node": target}]
        if "MATCH (amending)-[relation:AMENDS]->(amended)" in query:
            assert "(amended)-[:HAS_CLAUSE|HAS_POINT*1..2]->(target)" in query
            assert params == {"uid": POINT_UID, "relation_limit": 51}
            return [amendment_record(amended=parent, amending=amending)]
        return []

    toolbox, _, _ = graph_tool(embedder=FakeEmbedder(FakeDriver(handler)))
    located = toolbox.locate_provision("100/2019/NĐ-CP", "6", "1", "a")

    observation = toolbox.follow_amendments(
        located.candidates[0].candidate_id, "incoming"
    )

    assert observation.code == "ok"
    assert observation.start_uid == POINT_UID
    assert observation.direction == "incoming"
    assert observation.evidence == []
    assert len(observation.relations) == 1
    relation = observation.relations[0]
    assert relation.scope == "via_parent"
    assert relation.via_uid == CLAUSE_UID
    assert relation.amending_uid == AMENDING_UID
    assert relation.amended_uid == CLAUSE_UID
    assert relation.amending_ref.startswith(f"cand_{RUN_ID}_")
    assert relation.amended_ref.startswith(f"cand_{RUN_ID}_")
    assert relation.amending_document_number == "168/2024/NĐ-CP"
    assert "docGUId=guid-168" in str(relation.source_url)
    assert toolbox.observed_relations() == [relation]


def test_direct_amendment_has_no_via_parent_and_observations_are_deduplicated() -> None:
    target = node(ARTICLE_UID, "Article")

    def handler(query: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        if "MATCH (node:Article" in query:
            return [{"node": target}]
        if "MATCH (amending)-[relation:AMENDS]->(amended)" in query:
            return [amendment_record(amended=target)]
        return []

    toolbox, _, _ = graph_tool(embedder=FakeEmbedder(FakeDriver(handler)))
    ref = toolbox.locate_provision("100/2019/NĐ-CP", "6").candidates[0].candidate_id

    first = toolbox.follow_amendments(ref, "incoming")
    second = toolbox.follow_amendments(ref, "incoming")

    assert first.relations[0].scope == "direct"
    assert first.relations[0].via_uid is None
    assert second.relations == first.relations
    assert toolbox.observed_relations() == [first.relations[0]]


def test_outgoing_amendments_only_map_direct_edges() -> None:
    amending = node(AMENDING_UID, "Point")
    amended = node(ARTICLE_UID, "Article")

    def handler(query: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        if "MATCH (node:Point" in query:
            return [{"node": amending}]
        if "MATCH (amending)-[relation:AMENDS]->(amended)" in query:
            assert "HAS_CLAUSE|HAS_POINT*1..2" not in query
            return [amendment_record(amending=amending, amended=amended)]
        return []

    toolbox, _, driver = graph_tool(embedder=FakeEmbedder(FakeDriver(handler)))
    ref = (
        "168/2024/NĐ-CP",
        "52",
        "8",
        "d",
    )
    located = toolbox.locate_provision(*ref)

    observation = toolbox.follow_amendments(
        located.candidates[0].candidate_id, "outgoing"
    )

    assert observation.relations[0].scope == "direct"
    assert observation.relations[0].via_uid is None
    assert observation.relations[0].amending_uid == AMENDING_UID
    assert observation.relations[0].amended_uid == ARTICLE_UID
    assert driver.session_options[-1]["default_access_mode"] == READ_ACCESS


@pytest.mark.parametrize("direction", ["incoming", "outgoing"])
def test_amendment_queries_select_property_value_not_neo4j_type_name(
    direction: str,
) -> None:
    target = node(ARTICLE_UID, "Article")

    def handler(query: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        if "MATCH (node:Article" in query:
            return [{"node": target}]
        return []

    toolbox, _, driver = graph_tool(embedder=FakeEmbedder(FakeDriver(handler)))
    ref = toolbox.locate_provision("100/2019/NĐ-CP", "6").candidates[0].candidate_id

    toolbox.follow_amendments(ref, direction)

    query = driver.queries[-1][0]
    assert "coalesce(relation.type, 'không xác định') AS relation_type" in query
    assert "type(relation)" not in query


def test_follow_amendments_marks_and_bounds_truncated_relations() -> None:
    target = node(ARTICLE_UID, "Article")
    first_source = node("168/2024/NĐ-CP::article::52::clause::8::point::a", "Point")
    second_source = node("168/2024/NĐ-CP::article::52::clause::8::point::b", "Point")
    omitted_source = node("168/2024/NĐ-CP::article::52::clause::8::point::c", "Point")

    def handler(query: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        if "MATCH (node:Article" in query:
            return [{"node": target}]
        if "MATCH (amending)-[relation:AMENDS]->(amended)" in query:
            assert params["relation_limit"] == 3
            return [
                amendment_record(amended=target, amending=first_source),
                amendment_record(amended=target, amending=second_source),
                amendment_record(amended=target, amending=omitted_source),
            ]
        return []

    toolbox, _, _ = graph_tool(
        embedder=FakeEmbedder(FakeDriver(handler)), relation_limit=2
    )
    ref = toolbox.locate_provision("100/2019/NĐ-CP", "6").candidates[0].candidate_id

    observation = toolbox.follow_amendments(ref, "incoming")

    assert observation.code == "relations_truncated"
    assert len(observation.relations) == 2
    assert {relation.amending_uid for relation in observation.relations} == {
        first_source["uid"],
        second_source["uid"],
    }
    assert omitted_source["uid"] not in {
        relation.amending_uid for relation in toolbox.observed_relations()
    }
    assert len(toolbox.observed_relations()) == 2


def test_no_amendment_edge_is_not_evidence_of_remaining_in_force() -> None:
    target = node(ARTICLE_UID, "Article")

    def handler(query: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        if "MATCH (node:Article" in query:
            return [{"node": target}]
        return []

    toolbox, _, _ = graph_tool(embedder=FakeEmbedder(FakeDriver(handler)))
    ref = toolbox.locate_provision("100/2019/NĐ-CP", "6").candidates[0].candidate_id

    observation = toolbox.follow_amendments(ref, "incoming")

    assert observation.code == "no_relations"
    assert observation.relations == []
    assert observation.evidence == []
    assert toolbox.observed_relations() == []


@pytest.mark.parametrize(
    ("root", "locator", "parents", "child"),
    [
        (
            node(ARTICLE_UID, "Article"),
            ("100/2019/NĐ-CP", "6"),
            [],
            node(CLAUSE_UID, "Clause"),
        ),
        (
            node(CLAUSE_UID, "Clause"),
            ("100/2019/NĐ-CP", "6", "1"),
            [node(ARTICLE_UID, "Article")],
            node(POINT_UID, "Point"),
        ),
    ],
)
def test_recorded_cypher_uses_native_map_projection(
    root: dict[str, Any],
    locator: tuple[str, ...],
    parents: list[dict[str, Any]],
    child: dict[str, Any],
) -> None:
    def handler(query: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        if "MATCH path = (document:Document)" in query:
            return [read_record(root, parents=parents)]
        if "descendant_path =" in query:
            return [{"node": child, "relative_path": [root, child]}]
        if "MATCH (node:" in query:
            return [{"node": root}]
        return []

    toolbox, _, driver = graph_tool(embedder=FakeEmbedder(FakeDriver(handler)))
    ref = toolbox.locate_provision(*locator).candidates[0].candidate_id
    toolbox.read_provision(ref)
    toolbox.follow_amendments(ref, "incoming")
    toolbox.follow_amendments(ref, "outgoing")

    recorded_cypher = "\n".join(query for query, _ in driver.queries)
    assert all(
        projection in recorded_cypher
        for projection in (
            "root {.*, node_labels: labels(root)}",
            "node {.*, node_labels: labels(node)}",
            "descendant {.*, node_labels: labels(descendant)}",
            "path_node {.*, node_labels: labels(path_node)}",
            "amending {.*, node_labels: labels(amending)}",
            "amended {.*, node_labels: labels(amended)}",
        )
    )
    assert "+ {node_labels:" not in recorded_cypher
    assert "properties(" not in recorded_cypher.replace("properties(document)", "")


def test_all_tool_sessions_are_read_only_and_queries_have_no_write_clauses() -> None:
    target = node(ARTICLE_UID, "Article")

    def handler(query: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        if "MATCH path = (document:Document)" in query:
            return [read_record(target)]
        if "MATCH (node:Article" in query:
            return [{"node": target}]
        return []

    toolbox, _, driver = graph_tool(embedder=FakeEmbedder(FakeDriver(handler)))
    ref = toolbox.locate_provision("100/2019/NĐ-CP", "6").candidates[0].candidate_id
    toolbox.read_provision(ref)
    toolbox.follow_amendments(ref, "outgoing")

    assert driver.session_options
    assert all(
        options["default_access_mode"] == READ_ACCESS
        for options in driver.session_options
    )
    write_clauses = ("CREATE ", "MERGE ", "DELETE ", "SET ", "DROP ")
    assert all(
        not any(clause in query for clause in write_clauses)
        for query, _ in driver.queries
    )


def test_execute_dispatches_all_four_graph_actions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    toolbox, _, _ = graph_tool()
    calls = []

    def record(name: str, *args: object, **kwargs: object) -> str:
        calls.append((name, args, kwargs))
        return name

    monkeypatch.setattr(
        toolbox, "search_provisions", lambda *a, **kw: record("search", *a, **kw)
    )
    monkeypatch.setattr(
        toolbox, "locate_provision", lambda *a, **kw: record("locate", *a, **kw)
    )
    monkeypatch.setattr(
        toolbox, "read_provision", lambda *a, **kw: record("read", *a, **kw)
    )
    monkeypatch.setattr(
        toolbox, "follow_amendments", lambda *a, **kw: record("follow", *a, **kw)
    )

    assert toolbox.execute(SearchProvisionsAction(query="Điều 6"), step=1) == "search"
    assert (
        toolbox.execute(LocateProvisionAction(document="doc", article="6"), step=2)
        == "locate"
    )
    assert (
        toolbox.execute(ReadProvisionAction(ref=f"cand_{RUN_ID}_1"), step=3) == "read"
    )
    assert (
        toolbox.execute(
            FollowAmendmentsAction(ref=f"cand_{RUN_ID}_1", direction="incoming"),
            step=4,
        )
        == "follow"
    )

    assert [call[0] for call in calls] == ["search", "locate", "read", "follow"]
    assert [call[2]["step"] for call in calls] == [1, 2, 3, 4]


def test_execute_rejects_terminal_actions() -> None:
    toolbox, _, driver = graph_tool()
    action = SubmitAnswerAction(
        claims=[{"text": "Kết luận", "evidence_ids": [f"ev_{RUN_ID}_1"]}]
    )

    with pytest.raises(GraphToolError) as caught:
        toolbox.execute(action)  # type: ignore[arg-type]

    assert caught.value.code == "invalid_action"
    assert caught.value.retryable is False
    assert driver.queries == []
