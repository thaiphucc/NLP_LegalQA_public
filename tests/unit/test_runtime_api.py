from fastapi.testclient import TestClient


REAL_ENV_NAMES = (
    "NEO4J_URI",
    "NEO4J_USER",
    "NEO4J_PASSWORD",
    "LLM_PROVIDER",
    "LLM_BASE_URL",
    "LLM_MODEL",
    "OPENROUTER_API_KEY",
    "OPENROUTER_MODEL",
    "OPENAI_API_KEY",
    "OPENAI_MODEL",
)


def test_invalid_real_mode_is_degraded_instead_of_mocked(monkeypatch):
    from legal_scraper.api import app

    monkeypatch.setenv("LEGALQA_DEMO", "0")
    for name in REAL_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)

    with TestClient(app, raise_server_exceptions=False) as client:
        health = client.get("/health")
        ready = client.get("/ready")
        chat = client.post("/chat", json={"query": "Mức phạt vượt đèn đỏ?"})

    assert health.status_code == 200
    assert health.json()["status"] == "degraded"
    assert health.json()["demo_mode"] is False
    assert ready.status_code == 503
    assert chat.status_code == 503


def test_health_reports_initialized_real_mode_as_ready():
    from legal_scraper import api

    previous = dict(api._components)
    api._components.clear()
    api._components.update(
        {
            "demo_mode": False,
            "provider": "openrouter",
            "model_name": "example-model",
            "reranker_device": "cuda",
            "settings": object(),
        }
    )
    try:
        response = api.health()
    finally:
        api._components.clear()
        api._components.update(previous)

    assert response["status"] == "ok"
    assert response["ready"] is True
    assert response["demo_mode"] is False
    assert response["reranker_device"] == "cuda"
