import os

import pytest
from dotenv import load_dotenv
from fastapi.testclient import TestClient

from legal_scraper.config import ConfigurationError, Neo4jConfig, RuntimeConfig


pytestmark = pytest.mark.integration


def test_repealed_traffic_article_also_marks_its_points():
    from legal_scraper.embedder import Neo4jEmbedder

    load_dotenv()
    try:
        config = Neo4jConfig.from_env()
    except ConfigurationError as exc:
        pytest.skip(str(exc))

    previous_rule = "100/2019/NĐ-CP::article::5::clause::5::point::a"
    current_rule = "168/2024/NĐ-CP::article::6::clause::9::point::b"
    embedder = Neo4jEmbedder(config.uri, config.user, config.password, config.database)
    try:
        repeals = embedder.fetch_abolished_uids([previous_rule, current_rule])
    finally:
        embedder.close()

    assert "bãi bỏ" in repeals[previous_rule]
    assert not repeals[current_rule]


def test_full_rag_api_returns_real_sources():
    load_dotenv()
    os.environ["LEGALQA_DEMO"] = "0"
    try:
        RuntimeConfig.from_env()
    except ConfigurationError as exc:
        pytest.skip(str(exc))

    from legal_scraper.api import app

    with TestClient(app) as client:
        ready = client.get("/ready", params={"check_llm": True})
        assert ready.status_code == 200, ready.text

        response = client.post(
            "/chat",
            json={
                "query": "Xe may di vao lan BRT bi phat bao nhieu?",
                "decompose": False,
                "top_k": 3,
                "rerank_top": 5,
                "fetch_k": 10,
            },
        )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["mode"] == "real"
    assert body["intent"] == "retrieve"
    assert body["sources"]
    assert body["answer"]
