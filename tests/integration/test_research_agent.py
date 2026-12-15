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
from legal_scraper.research_agent.contracts import AbstainAction, tool_definitions
from legal_scraper.research_agent.graph_tools import GraphToolbox
from legal_scraper.research_agent.loop import AgentLimits, run_agent
from legal_scraper.research_agent.opencode_go import (
    OpenCodeGoConfig,
    OpenCodeGoProvider,
)

pytestmark = pytest.mark.integration

_ENVIRONMENT_NAMES = (
    "NEO4J_TEST_URI",
    "NEO4J_TEST_USER",
    "NEO4J_TEST_PASSWORD",
    "NEO4J_TEST_DATABASE",
    "OPENCODE_API_KEY",
    "OPENCODE_GO_MODEL",
    "LEGALQA_AGENT_LIVE",
)
_HIERARCHY_TYPES = "HAS_PART|HAS_CHAPTER|HAS_SECTION|HAS_ARTICLE|HAS_CLAUSE|HAS_POINT"
_PLANTED_PHRASE = "Nội dung thử nghiệm được trồng trong đồ thị cô lập."


def _require_live_environment() -> dict[str, str]:
    values = {name: os.environ.get(name, "") for name in _ENVIRONMENT_NAMES}
    missing = [name for name, value in values.items() if not value]
    if missing:
        pytest.skip(
            "Live research agent test not run; missing environment variables: "
            + ", ".join(missing)
        )
    if values["LEGALQA_AGENT_LIVE"] != "1":
        pytest.skip(
            "Live research agent test not run; set LEGALQA_AGENT_LIVE=1 to opt in"
        )
    return values


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _cleanup_documents(importer: Neo4jImporter, doc_identities: list[str]) -> None:
    with importer.driver.session(database=importer.database) as session:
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


def _parsed_document(
    *,
    doc_identity: str,
    doc_name: str,
    article_content: str,
) -> dict:
    relationships = [
        {
            "from_label": "Document",
            "from_id": doc_identity,
            "type": "HAS_ARTICLE",
            "to_label": "Article",
            "to_id": "6",
        },
        {
            "from_label": "Article",
            "from_id": "6",
            "type": "HAS_CLAUSE",
            "to_label": "Clause",
            "to_id": "1",
        },
        {
            "from_label": "Clause",
            "from_id": "6.1",
            "type": "HAS_POINT",
            "to_label": "Point",
            "to_id": "a",
        },
    ]
    return {
        "nodes": {
            "document": {
                "doc_identity": doc_identity,
                "doc_name": doc_name,
                "doc_guid": f"guid-{doc_identity}",
                "effect_date": "2025-01-01T00:00:00",
                "expire_date": None,
            },
            "articles": [
                {
                    "number": "6",
                    "title": "Điều 6. Quy định thử nghiệm cho agent",
                    "content": article_content,
                    "order": 6,
                }
            ],
            "clauses": [
                {
                    "number": "1",
                    "parent_article": "6",
                    "content": "Khoản 1 thuộc Điều 6.",
                    "order": 1,
                }
            ],
            "points": [
                {
                    "letter": "a",
                    "parent_article": "6",
                    "parent_clause": "1",
                    "content": _PLANTED_PHRASE,
                    "order": 1,
                }
            ],
        },
        "relationships": relationships,
    }


@pytest.fixture
def isolated_agent_graph(tmp_path: Path):
    environment = _require_live_environment()
    run_token = uuid4().hex
    doc_identity = f"AGENT_LIVE_{run_token}_BASE"
    input_path = tmp_path / "live_agent_graph.json"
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
    try:
        _write_json(
            input_path,
            _parsed_document(
                doc_identity=doc_identity,
                doc_name="Văn bản thử nghiệm cho agent",
                article_content=f"Điều 6. {_PLANTED_PHRASE}",
            ),
        )
        imported = importer.import_parsed_file(input_path)
        assert imported["nodes"] == 4
        yield {
            "embedder": embedder,
            "document": doc_identity,
            "article_uid": build_article_uid(doc_identity, "6"),
            "clause_uid": build_clause_uid(doc_identity, "6", "1"),
            "point_uid": build_point_uid(doc_identity, "6", "1", "a"),
            "run_token": run_token,
        }
    finally:
        embedder.close()
        _cleanup_documents(importer, [doc_identity])
        importer.close()


def test_live_opencode_go_native_tool_round_trip():
    _require_live_environment()
    config = OpenCodeGoConfig.from_env()
    provider = OpenCodeGoProvider(config)
    try:
        provider.verify_model()
        messages = [
            {
                "role": "system",
                "content": (
                    "You are running an internal native tool protocol check. "
                    "Call the requested tool exactly once and nothing else."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Call the abstain tool with missing containing exactly one "
                    "item: 'live probe'."
                ),
            },
        ]
        first_turn = provider.complete(
            messages,
            tool_definitions(),
            session_id="live_tool_probe",
            max_tokens=128,
            timeout_seconds=30,
        )
        assert isinstance(first_turn.action, AbstainAction)
        assert first_turn.tool_call_id is not None
        follow_up = [
            *messages,
            first_turn.assistant_message,
            {
                "role": "tool",
                "tool_call_id": first_turn.tool_call_id,
                "content": '{"recorded": true}',
            },
            {
                "role": "user",
                "content": "Reply with the single word OK.",
            },
        ]
        second_turn = provider.complete(
            follow_up,
            None,
            session_id="live_tool_probe",
            max_tokens=16,
            timeout_seconds=30,
        )
        assert second_turn.action is None
        assert isinstance(second_turn.content, str)
    finally:
        provider.close()


def test_live_agent_researches_isolated_graph(isolated_agent_graph: dict):
    _require_live_environment()
    config = OpenCodeGoConfig.from_env()
    provider = OpenCodeGoProvider(config)
    toolbox = GraphToolbox(
        isolated_agent_graph["embedder"],
        None,
        run_id=isolated_agent_graph["run_token"][:8],
    )
    question = (
        f"Trong văn bản có mã {isolated_agent_graph['document']}, "
        "Điều 6 khoản 1 điểm a quy định nội dung gì? "
        "Hãy tra cứu đồ thị và trả lời ngắn gọn bằng tiếng Việt."
    )
    try:
        result = run_agent(
            question,
            [],
            provider,
            toolbox,
            AgentLimits(timeout_seconds=90),
            session_id=f"live_{isolated_agent_graph['run_token']}",
        )
    finally:
        provider.close()

    assert result.strategy == "agent"
    assert result.status in {"answered", "clarification", "abstained"}
    assert result.usage.model_calls >= 1
    assert any(event.event == "model" for event in result.trace)
    if result.status == "answered":
        assert result.claims
        cited = {
            evidence_id for claim in result.claims for evidence_id in claim.evidence_ids
        }
        assert cited
        assert all(item.evidence_id in cited for item in result.evidence)
        assert result.evidence
        assert any(_PLANTED_PHRASE in item.quote for item in result.evidence)
