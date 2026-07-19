import os

import pytest
from dotenv import load_dotenv
from fastapi.testclient import TestClient

from legal_scraper.config import ConfigurationError, RuntimeConfig


pytestmark = pytest.mark.integration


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
