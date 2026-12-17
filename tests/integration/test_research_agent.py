from __future__ import annotations

import json
import os
import re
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
from legal_scraper.research_agent.contracts import (
    AbstainAction,
    AgentResult,
    tool_definitions,
)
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
_PLANTED_PHRASE = "Cấm bấm còi liên tục"
_TRANSITION_MARKER = "thời điểm thực hiện"
_OLD_LAW_APPLICATION_RE = re.compile(
    r"(?<!không\s)(?<!không\sđược\s)(?<!không\sphải\s)"
    r"(?:(?:áp dụng|theo)\s+(?:các\s+)?quy định\s+(?:tại\s+)?thời điểm thực hiện"
    r"|quy định\s+(?:tại\s+)?thời điểm thực hiện[^.;\n]{0,30}được\s+áp dụng)"
)
_TRANSITION_NEW_LAW_RE = re.compile(
    r"(?<!không\s)(?<!không\sđược\s)(?<!không\sphải\s)"
    r"(?:áp dụng\s+(?:quy định\s+)?(?:tại\s+)?ngày\s+01/01/2025"
    r"|theo\s+(?:quy định\s+)?ngày\s+01/01/2025)"
)
_REVERSED_NEW_LAW_RE = re.compile(
    r"(?<!không\s)(?<!không\sđược\s)(?<!không\sphải\s)"
    r"(?:áp dụng\s+(?:quy định\s+)?(?:tại\s+)?ngày\s+01/01/2025\s+"
    r"(?:cho|đối với)\s+(?:hành vi|trường hợp)[^.;\n]{0,80}(?:đã kết thúc|12/2024)"
    r"|(?:hành vi|trường hợp)[^.;\n]{0,80}(?:đã kết thúc|12/2024)"
    r"[^.;\n]{0,120}(?<!không\s)áp dụng\s+(?:quy định\s+)?(?:tại\s+)?ngày\s+01/01/2025)"
)
_GENERIC_ABSTAIN_ANSWER = (
    "Không thể đưa ra kết luận có căn cứ cho câu hỏi này từ các thông tin "
    "tra cứu hiện có."
)
_SAFE_TRACE_FIELDS = (
    "step",
    "event",
    "purpose_code",
    "result_code",
    "tool",
    "uid",
    "candidate_count",
    "amendment_step",
    "elapsed_ms",
    "input_tokens",
    "output_tokens",
    "stop_reason",
)
_SAFE_ARTIFACT_KEYS = {"strategy", "status", "stop_reason", "usage", "trace"}
_INFRA_STOP_REASONS = frozenset(
    {
        "max_model_calls",
        "max_tool_calls",
        "no_progress",
    }
)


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


class _KeywordGraphEmbedder(Neo4jEmbedder):
    """Use real Neo4j keyword search without downloading the embedding model."""

    def hybrid_search(self, labels, query, k=5):
        return self.keyword_search(labels, query, k=k)


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _parsed_payload(
    *,
    doc_identity: str,
    doc_name: str,
    effect_date: str,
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
                "effect_date": f"{effect_date}T00:00:00",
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


class _IsolatedGraph:
    def __init__(self, environment: dict[str, str], tmp_path: Path) -> None:
        self.token = uuid4().hex
        self.prefix = f"AGENT_LIVE_{self.token}"
        self.tmp_path = tmp_path
        self.documents: list[str] = []
        self._sequence = 0
        self.importer = Neo4jImporter(
            environment["NEO4J_TEST_URI"],
            environment["NEO4J_TEST_USER"],
            environment["NEO4J_TEST_PASSWORD"],
            environment["NEO4J_TEST_DATABASE"],
        )
        self.embedder = _KeywordGraphEmbedder(
            environment["NEO4J_TEST_URI"],
            environment["NEO4J_TEST_USER"],
            environment["NEO4J_TEST_PASSWORD"],
            environment["NEO4J_TEST_DATABASE"],
        )
        try:
            self.embedder.create_fulltext_indexes()
            self.embedder.await_indexes()
        except Exception:
            self.embedder.close()
            self.importer.close()
            raise

    def document_id(self, suffix: str) -> str:
        return f"{self.prefix}_{suffix}"

    def _path(self, name: str) -> Path:
        self._sequence += 1
        return self.tmp_path / f"{self.token}_{self._sequence}_{name}.json"

    def import_document(
        self,
        doc_identity: str,
        *,
        doc_name: str,
        articles: list[dict],
        clauses: list[dict] | None = None,
        points: list[dict] | None = None,
        effect_date: str = "2025-01-01",
    ) -> str:
        self.documents.append(doc_identity)
        payload = _parsed_payload(
            doc_identity=doc_identity,
            doc_name=doc_name,
            effect_date=effect_date,
            articles=articles,
            clauses=list(clauses or []),
            points=list(points or []),
        )
        path = self._path("parsed")
        _write_json(path, payload)
        self.importer.import_parsed_file(path)
        return doc_identity

    def import_amends(self, amends: list[dict]) -> None:
        path = self._path("amends")
        _write_json(path, {"amends": amends})
        self.importer.import_amends_file(path)

    def delete_amends(self) -> None:
        with self.importer.driver.session(database=self.importer.database) as session:
            session.run(
                """
                MATCH (a)-[r:AMENDS]->(b)
                WHERE a.uid STARTS WITH $prefix AND b.uid STARTS WITH $prefix
                DELETE r
                """,
                prefix=f"{self.prefix}_",
            ).consume()

    def delete_article(self, document: str, article: str) -> None:
        article_uid = build_article_uid(document, article)
        with self.importer.driver.session(database=self.importer.database) as session:
            session.run(
                """
                MATCH (root:Article {uid: $uid})
                OPTIONAL MATCH (root)-[:HAS_CLAUSE|HAS_POINT*0..2]->(node)
                WITH collect(DISTINCT node) AS nodes
                UNWIND nodes AS node
                DETACH DELETE node
                """,
                uid=article_uid,
            ).consume()

    def cleanup(self) -> None:
        try:
            _cleanup_documents(self.importer, self.documents)
        finally:
            self.embedder.close()
            self.importer.close()


@pytest.fixture
def isolated_graph(tmp_path: Path):
    environment = _require_live_environment()
    graph = _IsolatedGraph(environment, tmp_path)
    try:
        yield graph
    finally:
        graph.cleanup()


_LIVE_DEMO_TIMEOUT_SECONDS = 120.0
_LIVE_FUNCTIONAL_TIMEOUT_SECONDS = 180.0


def _run_live_agent(
    graph: _IsolatedGraph,
    question: str,
    *,
    session_id: str | None = None,
    timeout_seconds: float = _LIVE_DEMO_TIMEOUT_SECONDS,
) -> AgentResult:
    config = OpenCodeGoConfig.from_env()
    provider = OpenCodeGoProvider(config)
    toolbox = GraphToolbox(graph.embedder, None, run_id=uuid4().hex[:8])
    try:
        return run_agent(
            question,
            [],
            provider,
            toolbox,
            AgentLimits(timeout_seconds=timeout_seconds),
            session_id=session_id or f"live_{uuid4().hex[:16]}",
        )
    finally:
        provider.close()


def _run_live_functional_agent(
    graph: _IsolatedGraph,
    question: str,
    *,
    session_id: str | None = None,
    timeout_seconds: float = _LIVE_FUNCTIONAL_TIMEOUT_SECONDS,
) -> AgentResult:
    return _run_live_agent(
        graph,
        question,
        session_id=session_id,
        timeout_seconds=timeout_seconds,
    )


def _tool_events(result: AgentResult) -> list:
    return [event for event in result.trace if event.event == "tool"]


def _tool_action_sequence(result: AgentResult) -> list[tuple]:
    return [(event.tool, event.uid) for event in _tool_events(result)]


def _transition_uids(amending_doc: str) -> set[str]:
    return {
        build_article_uid(amending_doc, "54"),
        build_clause_uid(amending_doc, "54", "1"),
        build_clause_uid(amending_doc, "54", "2"),
    }


def _normalize_text(text: str) -> str:
    return " ".join(text.casefold().split())


def _has_transition_conclusion(text: str) -> bool:
    normalized = _normalize_text(text)
    return _TRANSITION_MARKER in normalized or (
        "12/2024" in normalized and "01/01/2025" in normalized
    )


def _transition_claim_supported(result: AgentResult, amending_doc: str) -> bool:
    transition_uids = _transition_uids(amending_doc)
    evidence_by_id = {item.evidence_id: item for item in result.evidence}
    for claim in result.claims:
        claim_text = _normalize_text(claim.text)
        if _TRANSITION_MARKER not in claim_text and not (
            "12/2024" in claim_text and "01/01/2025" in claim_text
        ):
            continue
        cited = [
            evidence_by_id[evidence_id]
            for evidence_id in claim.evidence_ids
            if evidence_id in evidence_by_id
        ]
        if not any(item.uid in transition_uids for item in cited):
            continue
        if any(
            item.uid in transition_uids
            and any(
                binding in _normalize_text(item.quote)
                for binding in (_TRANSITION_MARKER, "đã kết thúc", "trước ngày")
            )
            for item in cited
        ):
            return True
    return False


def _assert_transition_conclusion(result: AgentResult, amending_doc: str) -> None:
    assert _transition_claim_supported(result, amending_doc)
    text = _normalize_text(_claims_and_answer_text(result))
    claims_text = _normalize_text(" ".join(claim.text for claim in result.claims))
    assert _TRANSITION_MARKER in text
    assert _OLD_LAW_APPLICATION_RE.search(claims_text)
    assert _REVERSED_NEW_LAW_RE.search(claims_text) is None


def _assert_abstention_reason(result: AgentResult) -> None:
    answer = result.answer.casefold()
    assert (
        result.missing
        or "chưa đủ căn cứ" in answer
        or _GENERIC_ABSTAIN_ANSWER.casefold() in answer
    )


def _claims_and_answer_text(result: AgentResult) -> str:
    return " ".join(
        [result.answer, *(claim.text for claim in result.claims)]
    ).casefold()


def _assert_grounded_answer(result: AgentResult, required_phrase: str) -> None:
    assert result.status == "answered"
    assert result.claims
    assert result.usage.tool_calls >= 1
    assert _tool_events(result)
    assert required_phrase.casefold() in _claims_and_answer_text(result)
    cited = {
        evidence_id for claim in result.claims for evidence_id in claim.evidence_ids
    }
    assert cited
    assert all(item.evidence_id in cited for item in result.evidence)


def _safe_trace_payload(result: AgentResult) -> dict:
    return {
        "strategy": result.strategy,
        "status": result.status,
        "stop_reason": result.stop_reason,
        "usage": result.usage.model_dump(mode="json"),
        "trace": [
            {field: getattr(event, field) for field in _SAFE_TRACE_FIELDS}
            for event in result.trace
        ],
    }


def _write_trace_artifact(result: AgentResult, name: str, default_dir: Path) -> Path:
    configured = os.environ.get("LEGALQA_AGENT_TRACE_DIR", "").strip()
    directory = Path(configured) if configured else default_dir
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.json"
    _write_json(path, _safe_trace_payload(result))
    return path


def _assert_safe_trace_artifact(path: Path, result: AgentResult) -> None:
    assert path.is_file()
    raw = path.read_text(encoding="utf-8")
    payload = json.loads(raw)
    assert set(payload) == _SAFE_ARTIFACT_KEYS
    assert set(payload["usage"]) == {
        "model_calls",
        "tool_calls",
        "input_tokens",
        "output_tokens",
        "elapsed_ms",
    }
    for event in payload["trace"]:
        assert set(event) <= set(_SAFE_TRACE_FIELDS)
    for forbidden in ("question", "messages", "prompt", "answer", "claims", "evidence"):
        assert forbidden not in payload
    if result.answer:
        assert result.answer not in raw


def _create_repeal_transition_graph(
    graph: _IsolatedGraph,
) -> tuple[str, str, str]:
    base_doc = graph.document_id("BASE")
    amending_doc = graph.document_id("AMENDING")
    graph.import_document(
        base_doc,
        doc_name="Văn bản gốc thử nghiệm",
        effect_date="2020-01-01",
        articles=[
            {
                "number": "6",
                "title": "Điều 6. Quy định cũ",
                "content": "Nội dung cũ của Điều 6.",
                "order": 6,
            }
        ],
    )
    graph.import_document(
        amending_doc,
        doc_name="Văn bản điều chỉnh thử nghiệm",
        effect_date="2025-01-01",
        articles=[
            {
                "number": "52",
                "title": "Điều 52. Điều khoản bãi bỏ",
                "content": "Nội dung Điều 52.",
                "order": 52,
            },
            {
                "number": "54",
                "title": "Điều 54. Điều khoản chuyển tiếp",
                "content": (
                    "Văn bản này có hiệu lực thi hành từ ngày 01/01/2025. "
                    "Quy định chuyển tiếp."
                ),
                "order": 54,
            },
        ],
        clauses=[
            {
                "number": "8",
                "parent_article": "52",
                "content": "Khoản 8 thuộc Điều 52.",
                "order": 8,
            },
            {
                "number": "1",
                "parent_article": "54",
                "content": (
                    "Văn bản này có hiệu lực thi hành từ ngày 01/01/2025. "
                    "Hành vi đã kết thúc trước ngày 01/01/2025 thì áp dụng "
                    "quy định tại thời điểm thực hiện hành vi."
                ),
                "order": 1,
            },
            {
                "number": "2",
                "parent_article": "54",
                "content": (
                    "Văn bản này có hiệu lực thi hành từ ngày 01/01/2025. "
                    "Hành vi đang thực hiện từ ngày 01/01/2025 thì áp dụng "
                    "quy định tại ngày 01/01/2025."
                ),
                "order": 2,
            },
        ],
        points=[
            {
                "letter": "d",
                "parent_article": "52",
                "parent_clause": "8",
                "content": f"Bãi bỏ Điều 6 của văn bản {base_doc}.",
                "order": 4,
            }
        ],
    )
    graph.import_amends(
        [
            {
                "amending_doc_identity": amending_doc,
                "amending_article": "52",
                "amending_clause": "8",
                "amending_point": "d",
                "target_doc_identity": base_doc,
                "target_article": "6",
                "amend_type": "bãi bỏ",
            }
        ]
    )
    question = (
        f"Theo văn bản {amending_doc}, điều nào bãi bỏ Điều 6 của văn bản "
        f"{base_doc}? Đồng thời, theo Điều 54 của văn bản {amending_doc}, nếu "
        "hành vi đã kết thúc tháng 12/2024 mà tháng 1/2025 mới phát hiện thì "
        "áp dụng quy định nào?"
    )
    return base_doc, amending_doc, question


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
            max_tokens=256,
            timeout_seconds=30,
        )
        assert second_turn.action is None
        assert isinstance(second_turn.content, str)
    finally:
        provider.close()


def test_live_agent_answers_planted_isolated_graph(isolated_graph: _IsolatedGraph):
    doc = isolated_graph.import_document(
        isolated_graph.document_id("PLANTED"),
        doc_name="Văn bản thử nghiệm cho agent",
        articles=[
            {
                "number": "6",
                "title": "Điều 6. Quy định thử nghiệm",
                "content": f"Điều 6. {_PLANTED_PHRASE}.",
                "order": 6,
            }
        ],
        clauses=[
            {
                "number": "1",
                "parent_article": "6",
                "content": "Khoản 1 thuộc Điều 6.",
                "order": 1,
            }
        ],
        points=[
            {
                "letter": "a",
                "parent_article": "6",
                "parent_clause": "1",
                "content": f"Điểm a: {_PLANTED_PHRASE}.",
                "order": 1,
            }
        ],
    )
    question = (
        f"Trong văn bản {doc}, Điều 6 khoản 1 điểm a quy định nội dung gì? "
        "Hãy tra cứu đồ thị và trả lời ngắn gọn bằng tiếng Việt."
    )

    result = _run_live_functional_agent(isolated_graph, question)

    _assert_grounded_answer(result, _PLANTED_PHRASE)
    assert any(
        _PLANTED_PHRASE.casefold() in item.quote.casefold() for item in result.evidence
    )


def test_live_agent_answers_multi_part_repeal_and_transition(
    isolated_graph: _IsolatedGraph,
):
    _base_doc, amending_doc, question = _create_repeal_transition_graph(isolated_graph)

    result = _run_live_functional_agent(isolated_graph, question)

    _assert_grounded_answer(result, "bãi bỏ")
    _assert_transition_conclusion(result, amending_doc)
    transition_uids = _transition_uids(amending_doc)
    assert transition_uids & {item.uid for item in result.evidence}
    assert any(event.uid in transition_uids for event in _tool_events(result))


def test_live_agent_answers_one_amending_point_two_original_points(
    isolated_graph: _IsolatedGraph,
):
    base_doc = isolated_graph.document_id("LICENSE_BASE")
    amending_doc = isolated_graph.document_id("LICENSE_AMENDING")
    isolated_graph.import_document(
        base_doc,
        doc_name="Văn bản gốc phân nhóm",
        articles=[
            {
                "number": "7",
                "title": "Điều 7. Phân nhóm",
                "content": "Nội dung Điều 7.",
                "order": 7,
            }
        ],
        clauses=[
            {
                "number": "1",
                "parent_article": "7",
                "content": "Khoản 1 thuộc Điều 7.",
                "order": 1,
            }
        ],
        points=[
            {
                "letter": "c",
                "parent_article": "7",
                "parent_clause": "1",
                "content": "Nội dung gốc của điểm c.",
                "order": 3,
            },
            {
                "letter": "d",
                "parent_article": "7",
                "parent_clause": "1",
                "content": "Nội dung gốc của điểm d.",
                "order": 4,
            },
            {
                "letter": "đ",
                "parent_article": "7",
                "parent_clause": "1",
                "content": "Nội dung gốc của điểm đ.",
                "order": 5,
            },
        ],
    )
    isolated_graph.import_document(
        amending_doc,
        doc_name="Văn bản điều chỉnh phân nhóm",
        articles=[
            {
                "number": "9",
                "title": "Điều 9. Sửa đổi",
                "content": "Nội dung Điều 9.",
                "order": 9,
            }
        ],
        clauses=[
            {
                "number": "1",
                "parent_article": "9",
                "content": "Khoản 1 thuộc Điều 9.",
                "order": 1,
            }
        ],
        points=[
            {
                "letter": "a",
                "parent_article": "9",
                "parent_clause": "1",
                "content": (
                    "Sửa đổi, bổ sung điểm c và điểm d khoản 1 Điều 7 như sau: "
                    "c) Nội dung mới của điểm c; d) Nội dung mới của điểm d."
                ),
                "order": 1,
            }
        ],
    )
    isolated_graph.import_amends(
        [
            {
                "amending_doc_identity": amending_doc,
                "amending_article": "9",
                "amending_clause": "1",
                "amending_point": "a",
                "target_doc_identity": base_doc,
                "target_article": "7",
                "target_clause": "1",
                "target_point": "c",
                "amend_type": "sửa đổi, bổ sung",
            },
            {
                "amending_doc_identity": amending_doc,
                "amending_article": "9",
                "amending_clause": "1",
                "amending_point": "a",
                "target_doc_identity": base_doc,
                "target_article": "7",
                "target_clause": "1",
                "target_point": "d",
                "amend_type": "sửa đổi, bổ sung",
            },
        ]
    )
    question = (
        f"Trong văn bản {amending_doc}, điểm a khoản 1 Điều 9 sửa đổi, bổ sung "
        f"những điểm nào của khoản 1 Điều 7 văn bản {base_doc}?"
    )

    result = _run_live_functional_agent(isolated_graph, question)

    _assert_grounded_answer(result, "điểm c")
    assert "điểm d" in _claims_and_answer_text(result)


def test_live_agent_asks_clarification_for_missing_vehicle_or_behavior(
    isolated_graph: _IsolatedGraph,
):
    isolated_graph.import_document(
        isolated_graph.document_id("CLARIFY"),
        doc_name="Văn bản mức phạt",
        articles=[
            {
                "number": "6",
                "title": "Điều 6. Mức phạt",
                "content": "Quy định mức phạt.",
                "order": 6,
            }
        ],
        clauses=[
            {
                "number": "9",
                "parent_article": "6",
                "content": "Khoản 9 quy định mức phạt.",
                "order": 9,
            }
        ],
        points=[
            {
                "letter": "a",
                "parent_article": "6",
                "parent_clause": "9",
                "content": (
                    "Phạt tiền từ 4.000.000 đồng đến 6.000.000 đồng đối với "
                    "người điều khiển xe mô tô vượt đèn đỏ."
                ),
                "order": 1,
            },
            {
                "letter": "b",
                "parent_article": "6",
                "parent_clause": "9",
                "content": (
                    "Phạt tiền từ 18.000.000 đồng đến 20.000.000 đồng đối với "
                    "người điều khiển xe ô tô vượt đèn đỏ."
                ),
                "order": 2,
            },
        ],
    )

    result = _run_live_functional_agent(isolated_graph, "Bị phạt bao nhiêu tiền?")

    assert result.status == "clarification"
    assert result.stop_reason == "clarification_requested"
    assert result.answer.strip()
    assert result.claims == []
    assert result.evidence == []


def test_live_agent_surfaces_conflicting_sources(isolated_graph: _IsolatedGraph):
    first_doc = isolated_graph.document_id("CONFLICT_A")
    second_doc = isolated_graph.document_id("CONFLICT_B")
    isolated_graph.import_document(
        first_doc,
        doc_name="Văn bản A về xử phạt",
        effect_date="2020-01-01",
        articles=[
            {
                "number": "6",
                "title": "Điều 6. Mức phạt",
                "content": "Quy định mức phạt.",
                "order": 6,
            }
        ],
        clauses=[
            {
                "number": "1",
                "parent_article": "6",
                "content": "Khoản 1 quy định mức phạt.",
                "order": 1,
            }
        ],
        points=[
            {
                "letter": "a",
                "parent_article": "6",
                "parent_clause": "1",
                "content": (
                    "Phạt tiền 100.000 đồng đối với hành vi vượt đèn đỏ của xe mô tô."
                ),
                "order": 1,
            }
        ],
    )
    isolated_graph.import_document(
        second_doc,
        doc_name="Văn bản B về xử phạt",
        effect_date="2025-01-01",
        articles=[
            {
                "number": "6",
                "title": "Điều 6. Mức phạt",
                "content": "Quy định mức phạt.",
                "order": 6,
            }
        ],
        clauses=[
            {
                "number": "1",
                "parent_article": "6",
                "content": "Khoản 1 quy định mức phạt.",
                "order": 1,
            }
        ],
        points=[
            {
                "letter": "a",
                "parent_article": "6",
                "parent_clause": "1",
                "content": (
                    "Phạt tiền 200.000 đồng đối với hành vi vượt đèn đỏ của xe mô tô."
                ),
                "order": 1,
            }
        ],
    )
    question = (
        f"Hai văn bản {first_doc} và {second_doc} quy định mức phạt cho hành vi "
        "vượt đèn đỏ của xe mô tô khác nhau. Theo đồ thị, hãy nêu rõ cả hai mức "
        "phạt, nói rõ chúng mâu thuẫn hay không, và cách xử lý mâu thuẫn nguồn."
    )

    result = _run_live_functional_agent(isolated_graph, question)

    assert result.usage.tool_calls >= 1
    assert _tool_events(result)
    assert result.status in {"answered", "abstained"}
    assert result.stop_reason not in _INFRA_STOP_REASONS
    first_point = build_point_uid(first_doc, "6", "1", "a")
    second_point = build_point_uid(second_doc, "6", "1", "a")
    if result.status == "abstained":
        assert result.stop_reason == "abstained"
        assert result.missing
        assert result.claims == []
    else:
        assert result.claims
        text = _claims_and_answer_text(result)
        assert "100.000" in text and "200.000" in text
        assert any(term in text for term in ("mâu thuẫn", "xung đột", "khác nhau"))
        assert "không có mâu thuẫn" not in text
        assert "không mâu thuẫn" not in text
        evidence_uids = {item.uid for item in result.evidence}
        assert {first_point, second_point} <= evidence_uids


def test_live_agent_abstains_when_evidence_is_insufficient(
    isolated_graph: _IsolatedGraph,
):
    missing_document = isolated_graph.document_id("DOES_NOT_EXIST")
    question = f"Trong văn bản {missing_document}, Điều 99 quy định nội dung gì?"

    result = _run_live_functional_agent(isolated_graph, question)

    assert result.status == "abstained"
    assert result.stop_reason == "abstained"
    assert result.stop_reason not in _INFRA_STOP_REASONS
    assert result.missing
    assert "chưa đủ căn cứ" in result.answer.casefold()
    assert result.claims == []
    assert result.evidence == []


def test_live_agent_changes_traces_when_amendment_edge_removed(
    isolated_graph: _IsolatedGraph, tmp_path: Path
):
    base_doc = isolated_graph.document_id("EDGE_BASE")
    amending_doc = isolated_graph.document_id("EDGE_AMENDING")
    isolated_graph.import_document(
        base_doc,
        doc_name="Văn bản gốc có điều bị bãi bỏ",
        effect_date="2020-01-01",
        articles=[
            {
                "number": "6",
                "title": "Điều 6. Quy định cũ",
                "content": "Nội dung cũ của Điều 6.",
                "order": 6,
            }
        ],
    )
    isolated_graph.import_document(
        amending_doc,
        doc_name="Văn bản điều chỉnh",
        effect_date="2025-01-01",
        articles=[
            {
                "number": "52",
                "title": "Điều 52. Điều khoản bãi bỏ",
                "content": "Nội dung Điều 52.",
                "order": 52,
            }
        ],
        clauses=[
            {
                "number": "8",
                "parent_article": "52",
                "content": "Khoản 8 thuộc Điều 52.",
                "order": 8,
            }
        ],
        points=[
            {
                "letter": "d",
                "parent_article": "52",
                "parent_clause": "8",
                "content": f"Bãi bỏ Điều 6 của văn bản {base_doc}.",
                "order": 4,
            }
        ],
    )
    isolated_graph.import_amends(
        [
            {
                "amending_doc_identity": amending_doc,
                "amending_article": "52",
                "amending_clause": "8",
                "amending_point": "d",
                "target_doc_identity": base_doc,
                "target_article": "6",
                "amend_type": "bãi bỏ",
            }
        ]
    )
    question = (
        f"Theo đồ thị, điều nào của văn bản {amending_doc} bãi bỏ Điều 6 của "
        f"văn bản {base_doc}?"
    )

    present_result = _run_live_functional_agent(isolated_graph, question)
    present_path = _write_trace_artifact(
        present_result,
        f"{isolated_graph.token}_edge_present",
        tmp_path / "traces",
    )
    _assert_safe_trace_artifact(present_path, present_result)

    assert present_result.status == "answered"
    assert present_result.claims
    assert present_result.usage.tool_calls >= 1
    assert _tool_events(present_result)
    assert any(
        event.tool == "follow_amendments" and event.result_code == "ok"
        for event in _tool_events(present_result)
    )
    _assert_grounded_answer(present_result, "bãi bỏ")

    isolated_graph.delete_amends()
    absent_result = _run_live_functional_agent(isolated_graph, question)
    absent_path = _write_trace_artifact(
        absent_result,
        f"{isolated_graph.token}_edge_removed",
        tmp_path / "traces",
    )
    _assert_safe_trace_artifact(absent_path, absent_result)

    assert absent_result.status == "answered"
    _assert_grounded_answer(absent_result, "bãi bỏ")
    point_uid = build_point_uid(amending_doc, "52", "8", "d")
    assert point_uid in {item.uid for item in absent_result.evidence}
    absent_tools = _tool_events(absent_result)
    no_relations_index = next(
        (
            index
            for index, event in enumerate(absent_tools)
            if event.tool == "follow_amendments" and event.result_code == "no_relations"
        ),
        None,
    )
    assert no_relations_index is not None
    recovery_events = absent_tools[no_relations_index + 1 :]
    assert any(
        (
            event.tool == "search_provisions"
            and event.result_code in {"ok", "no_results"}
        )
        or (
            event.tool == "read_provision"
            and event.uid == point_uid
            and event.result_code in {"ok", "read_truncated"}
        )
        for event in recovery_events
    )
    assert _tool_action_sequence(present_result) != _tool_action_sequence(absent_result)
    assert _safe_trace_payload(present_result) != _safe_trace_payload(absent_result)


def test_live_agent_reports_partial_when_transitional_evidence_removed(
    isolated_graph: _IsolatedGraph, tmp_path: Path
):
    _base_doc, amending_doc, question = _create_repeal_transition_graph(isolated_graph)

    full_result = _run_live_functional_agent(isolated_graph, question)
    full_path = _write_trace_artifact(
        full_result,
        f"{isolated_graph.token}_transition_present",
        tmp_path / "traces",
    )
    _assert_safe_trace_artifact(full_path, full_result)
    _assert_grounded_answer(full_result, "bãi bỏ")
    _assert_transition_conclusion(full_result, amending_doc)
    transition_uids = _transition_uids(amending_doc)
    assert transition_uids & {item.uid for item in full_result.evidence}

    isolated_graph.delete_article(amending_doc, "54")
    removed_result = _run_live_functional_agent(isolated_graph, question)
    removed_path = _write_trace_artifact(
        removed_result,
        f"{isolated_graph.token}_transition_removed",
        tmp_path / "traces",
    )
    _assert_safe_trace_artifact(removed_path, removed_result)

    assert removed_result.stop_reason not in _INFRA_STOP_REASONS
    if removed_result.status == "abstained":
        assert removed_result.stop_reason == "abstained"
        assert removed_result.missing
        assert "chưa đủ căn cứ" in removed_result.answer.casefold()
        assert (
            _GENERIC_ABSTAIN_ANSWER.casefold() not in removed_result.answer.casefold()
        )
        assert removed_result.claims == []
    else:
        assert removed_result.status == "answered"
        assert removed_result.stop_reason == "partial_verification"
        assert removed_result.missing
        assert removed_result.claims
        claims_text = _normalize_text(
            " ".join(claim.text for claim in removed_result.claims)
        )
        assert not _has_transition_conclusion(claims_text)
        assert _TRANSITION_NEW_LAW_RE.search(claims_text) is None
        assert "bãi bỏ" in claims_text
        assert build_point_uid(amending_doc, "52", "8", "d") in {
            item.uid for item in removed_result.evidence
        }
    full_tools = _tool_events(full_result)
    removed_tools = _tool_events(removed_result)
    assert any(
        event.uid in transition_uids and event.result_code in {"ok", "read_truncated"}
        for event in full_tools
    )
    assert not any(
        event.uid in transition_uids and event.result_code in {"ok", "read_truncated"}
        for event in removed_tools
    )
    assert _tool_action_sequence(full_result) != _tool_action_sequence(removed_result)
    assert _safe_trace_payload(full_result) != _safe_trace_payload(removed_result)
