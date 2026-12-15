from __future__ import annotations

import json
import os
from pathlib import Path
from uuid import uuid4

import pytest

from legal_scraper.embedder import Neo4jEmbedder
from legal_scraper.neo4j_importer import (
    Neo4jImporter,
    build_article_uid,
    build_clause_uid,
    build_point_uid,
)
from legal_scraper.research_agent.graph_tools import GraphToolbox

pytestmark = pytest.mark.integration

_ENVIRONMENT_NAMES = (
    "NEO4J_TEST_URI",
    "NEO4J_TEST_USER",
    "NEO4J_TEST_PASSWORD",
    "NEO4J_TEST_DATABASE",
)
_HIERARCHY_TYPES = "HAS_PART|HAS_CHAPTER|HAS_SECTION|HAS_ARTICLE|HAS_CLAUSE|HAS_POINT"


def _environment() -> dict[str, str]:
    values = {name: os.environ.get(name, "") for name in _ENVIRONMENT_NAMES}
    missing = [name for name, value in values.items() if not value]
    if missing:
        pytest.skip(
            "Isolated Neo4j graph test not run; missing environment variables: "
            + ", ".join(missing)
        )
    return values


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _parsed_document(
    *,
    doc_identity: str,
    doc_name: str,
    articles: list[dict],
    clauses: list[dict],
    points: list[dict],
) -> dict:
    relationships = []
    for article in articles:
        relationships.append(
            {
                "from_label": "Document",
                "from_id": doc_identity,
                "type": "HAS_ARTICLE",
                "to_label": "Article",
                "to_id": article["number"],
            }
        )
    for clause in clauses:
        relationships.append(
            {
                "from_label": "Article",
                "from_id": clause["parent_article"],
                "type": "HAS_CLAUSE",
                "to_label": "Clause",
                "to_id": clause["number"],
            }
        )
    for point in points:
        relationships.append(
            {
                "from_label": "Clause",
                "from_id": f"{point['parent_article']}.{point['parent_clause']}",
                "type": "HAS_POINT",
                "to_label": "Point",
                "to_id": point["letter"],
            }
        )

    return {
        "nodes": {
            "document": {
                "doc_identity": doc_identity,
                "doc_name": doc_name,
                "doc_guid": f"guid-{doc_identity}",
                "effect_date": "2025-01-01T00:00:00",
                "expire_date": None,
            },
            "articles": articles,
            "clauses": clauses,
            "points": points,
        },
        "relationships": relationships,
    }


def _cleanup_documents(importer: Neo4jImporter, doc_identities: list[str]) -> None:
    with importer.driver.session(database=importer.database) as session:
        count_record = session.run(
            f"""
            MATCH (document:Document)
            WHERE document.doc_identity IN $doc_identities
            OPTIONAL MATCH (document)-[:{_HIERARCHY_TYPES}*0..6]->(node)
            RETURN count(DISTINCT node) AS node_count
            """,
            doc_identities=doc_identities,
        ).single()
        assert count_record is not None
        session.run(
            f"""
            MATCH (document:Document)
            WHERE document.doc_identity IN $doc_identities
            OPTIONAL MATCH (document)-[:{_HIERARCHY_TYPES}*0..6]->(node)
            WITH collect(DISTINCT node) AS nodes
            UNWIND nodes AS node
            DETACH DELETE node
            """,
            doc_identities=doc_identities,
        ).consume()


@pytest.fixture(scope="module")
def imported_graph(tmp_path_factory: pytest.TempPathFactory):
    environment = _environment()
    run_token = uuid4().hex
    base_document = f"AGENT_TEST_{run_token}_BASE"
    amending_document = f"AGENT_TEST_{run_token}_AMENDING"
    doc_identities = [base_document, amending_document]
    importer = Neo4jImporter(
        environment["NEO4J_TEST_URI"],
        environment["NEO4J_TEST_USER"],
        environment["NEO4J_TEST_PASSWORD"],
        environment["NEO4J_TEST_DATABASE"],
    )
    embedder = Neo4jEmbedder(
        environment["NEO4J_TEST_URI"],
        environment["NEO4J_TEST_USER"],
        environment["NEO4J_TEST_PASSWORD"],
        environment["NEO4J_TEST_DATABASE"],
    )
    input_dir = tmp_path_factory.mktemp("agent-graph-input")

    base_articles = [
        {
            "number": "6",
            "title": "Điều 6. Quy định thử nghiệm",
            "content": "Đoạn thứ nhất của Điều 6.\n\nĐoạn thứ hai của Điều 6.",
            "order": 6,
        },
        {
            "number": "7",
            "title": "Điều 7. Phân nhóm thử nghiệm",
            "content": "Nội dung Điều 7.",
            "order": 7,
        },
    ]
    base_clauses = [
        {
            "number": "1",
            "parent_article": "6",
            "content": "Khoản 1 thuộc Điều 6.",
            "order": 1,
        },
        {
            "number": "1",
            "parent_article": "7",
            "content": "Khoản 1 thuộc Điều 7.",
            "order": 1,
        },
    ]
    base_points = [
        {
            "letter": letter,
            "parent_article": "6",
            "parent_clause": "1",
            "content": f"Điểm {letter} thuộc khoản 1 Điều 6.",
            "order": order,
        }
        for order, letter in enumerate(("a", "b"), start=1)
    ] + [
        {
            "letter": letter,
            "parent_article": "7",
            "parent_clause": "1",
            "content": f"Nội dung gốc của điểm {letter} khoản 1 Điều 7.",
            "order": order,
        }
        for order, letter in enumerate(("c", "d", "đ"), start=1)
    ]
    amending_articles = [
        {
            "number": number,
            "title": f"Điều {number}. Điều khoản sửa đổi thử nghiệm",
            "content": f"Nội dung Điều {number}.",
            "order": int(number),
        }
        for number in ("9", "10", "52")
    ]
    amending_clauses = [
        {
            "number": clause,
            "parent_article": article,
            "content": f"Khoản {clause} thuộc Điều {article}.",
            "order": int(clause),
        }
        for article, clause in (("9", "1"), ("10", "1"), ("52", "8"))
    ]
    amending_points = [
        {
            "letter": letter,
            "parent_article": article,
            "parent_clause": clause,
            "content": f"Nội dung sửa đổi từ điểm {letter} khoản {clause} Điều {article}.",
            "order": 1,
        }
        for article, clause, letter in (
            ("9", "1", "a"),
            ("10", "1", "a"),
            ("52", "8", "d"),
        )
    ]

    try:
        base_path = input_dir / "base.json"
        amending_path = input_dir / "amending.json"
        amends_path = input_dir / "amends.json"
        _write_json(
            base_path,
            _parsed_document(
                doc_identity=base_document,
                doc_name="Văn bản gốc thử nghiệm cho agent",
                articles=base_articles,
                clauses=base_clauses,
                points=base_points,
            ),
        )
        _write_json(
            amending_path,
            _parsed_document(
                doc_identity=amending_document,
                doc_name="Văn bản sửa đổi thử nghiệm cho agent",
                articles=amending_articles,
                clauses=amending_clauses,
                points=amending_points,
            ),
        )
        _write_json(
            amends_path,
            {
                "amends": [
                    {
                        "amending_doc_identity": amending_document,
                        "amending_article": "52",
                        "amending_clause": "8",
                        "amending_point": "d",
                        "target_doc_identity": base_document,
                        "target_article": "6",
                        "amend_type": "bãi bỏ",
                    },
                    {
                        "amending_doc_identity": amending_document,
                        "amending_article": "10",
                        "amending_clause": "1",
                        "amending_point": "a",
                        "target_doc_identity": base_document,
                        "target_article": "6",
                        "target_clause": "1",
                        "target_point": "a",
                        "amend_type": "sửa đổi",
                    },
                    {
                        "amending_doc_identity": amending_document,
                        "amending_article": "9",
                        "amending_clause": "1",
                        "amending_point": "a",
                        "target_doc_identity": base_document,
                        "target_article": "7",
                        "target_clause": "1",
                        "target_point": "c",
                        "amend_type": "sửa đổi, bổ sung",
                    },
                    {
                        "amending_doc_identity": amending_document,
                        "amending_article": "9",
                        "amending_clause": "1",
                        "amending_point": "a",
                        "target_doc_identity": base_document,
                        "target_article": "7",
                        "target_clause": "1",
                        "target_point": "d",
                        "amend_type": "sửa đổi, bổ sung",
                    },
                ]
            },
        )
        assert importer.import_parsed_file(base_path)["nodes"] == 10
        assert importer.import_parsed_file(amending_path)["nodes"] == 10
        assert importer.import_amends_file(amends_path)["rels"] == 4

        yield {
            "embedder": embedder,
            "base_document": base_document,
            "amending_document": amending_document,
            "article_6": build_article_uid(base_document, "6"),
            "clause_6_1": build_clause_uid(base_document, "6", "1"),
            "point_6_1_a": build_point_uid(base_document, "6", "1", "a"),
            "point_6_1_b": build_point_uid(base_document, "6", "1", "b"),
            "point_7_1_c": build_point_uid(base_document, "7", "1", "c"),
            "point_7_1_d": build_point_uid(base_document, "7", "1", "d"),
            "point_7_1_dd": build_point_uid(base_document, "7", "1", "đ"),
            "repeal_source": build_point_uid(amending_document, "52", "8", "d"),
            "multi_target_source": build_point_uid(amending_document, "9", "1", "a"),
            "sibling_source": build_point_uid(amending_document, "10", "1", "a"),
        }
    finally:
        embedder.close()
        _cleanup_documents(importer, doc_identities)
        importer.close()


def _toolbox(graph: dict) -> GraphToolbox:
    return GraphToolbox(graph["embedder"], None, run_id="1234abcd")


def test_article_repeal_is_direct_and_becomes_via_parent_for_its_clause(
    imported_graph: dict,
) -> None:
    toolbox = _toolbox(imported_graph)
    article_ref = (
        toolbox.locate_provision(imported_graph["base_document"], "6")
        .candidates[0]
        .candidate_id
    )
    clause_ref = (
        toolbox.locate_provision(imported_graph["base_document"], "6", "1")
        .candidates[0]
        .candidate_id
    )

    article_observation = toolbox.follow_amendments(article_ref, "incoming")
    clause_observation = toolbox.follow_amendments(clause_ref, "incoming")

    assert article_observation.code == "ok"
    assert (
        article_observation.relations[0].amending_uid == imported_graph["repeal_source"]
    )
    assert article_observation.relations[0].amended_uid == imported_graph["article_6"]
    assert article_observation.relations[0].relation_type == "bãi bỏ"
    assert article_observation.relations[0].scope == "direct"
    assert article_observation.relations[0].via_uid is None
    assert clause_observation.relations[0].scope == "via_parent"
    assert clause_observation.relations[0].via_uid == imported_graph["article_6"]
    assert clause_observation.relations[0].amended_uid == imported_graph["article_6"]


def test_sibling_point_amendment_is_not_applied_to_the_requested_point(
    imported_graph: dict,
) -> None:
    toolbox = _toolbox(imported_graph)
    point_ref = (
        toolbox.locate_provision(imported_graph["base_document"], "6", "1", "b")
        .candidates[0]
        .candidate_id
    )

    observation = toolbox.follow_amendments(point_ref, "incoming")

    amending_uids = {relation.amending_uid for relation in observation.relations}
    assert imported_graph["sibling_source"] not in amending_uids
    assert all(
        relation.amended_uid != imported_graph["point_6_1_a"]
        for relation in observation.relations
    )


def test_point_level_outgoing_amendment_hits_c_and_d_but_not_dd(
    imported_graph: dict,
) -> None:
    toolbox = _toolbox(imported_graph)
    source_ref = (
        toolbox.locate_provision(imported_graph["amending_document"], "9", "1", "a")
        .candidates[0]
        .candidate_id
    )

    observation = toolbox.follow_amendments(source_ref, "outgoing")

    assert observation.code == "ok"
    assert {relation.amended_uid for relation in observation.relations} == {
        imported_graph["point_7_1_c"],
        imported_graph["point_7_1_d"],
    }
    assert imported_graph["point_7_1_dd"] not in {
        relation.amended_uid for relation in observation.relations
    }
    assert all(relation.scope == "direct" for relation in observation.relations)
    assert {relation.relation_type for relation in observation.relations} == {
        "sửa đổi, bổ sung"
    }
    assert observation.evidence == []


def test_real_read_registers_distinct_verbatim_evidence_ids(
    imported_graph: dict,
) -> None:
    toolbox = _toolbox(imported_graph)
    located = toolbox.locate_provision(imported_graph["base_document"], "6")
    candidate_id = located.candidates[0].candidate_id

    assert located.evidence == []
    assert toolbox.get_evidence("ev_1234abcd_1") is None

    observation = toolbox.read_provision(candidate_id)

    assert observation.code == "ok"
    assert candidate_id.startswith("cand_1234abcd_")
    assert all(
        item.evidence_id.startswith("ev_1234abcd_") for item in observation.evidence
    )
    assert len({item.evidence_id for item in observation.evidence}) == len(
        observation.evidence
    )
    root_quotes = [
        item.quote
        for item in observation.evidence
        if item.uid == imported_graph["article_6"]
    ]
    assert root_quotes == [
        "Đoạn thứ nhất của Điều 6.",
        "Đoạn thứ hai của Điều 6.",
    ]
    assert observation.evidence[0].document_number == imported_graph["base_document"]
    assert observation.evidence[0].effective_date == "2025-01-01"
    assert observation.evidence[0].source_url is not None
    assert (
        toolbox.get_evidence(observation.evidence[0].evidence_id)
        == observation.evidence[0]
    )
    assert all(
        candidate.candidate_id.startswith("cand_1234abcd_")
        for candidate in observation.candidates
    )
