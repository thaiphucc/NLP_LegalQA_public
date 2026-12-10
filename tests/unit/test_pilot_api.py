"""Focused tests for the standalone pilot API; no model or network is used."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from legal_scraper.pilot import PROFILE_FIELDS
from legal_scraper.pilot_aliases import corpus_sha256
from legal_scraper.pilot_api import make_app


REPO_ROOT = Path(__file__).resolve().parents[2]
CORPUS_PATH = REPO_ROOT / "data" / "pilot" / "corpus.json"

INFO_KEYS = {
    "snapshot_id",
    "reviewed_on",
    "coverage_from",
    "coverage_through",
    "default_mode",
    "aliases_enabled",
}
RESULT_KEYS = {
    "status",
    "reason",
    "answer",
    "missing_field",
    "suggested_offense",
    "version_id",
    "fine_min_vnd",
    "fine_max_vnd",
    "sources",
    "observed_version_ids",
    "tool_calls",
}


def _all_true_profile() -> dict[str, bool]:
    return {field: True for field in PROFILE_FIELDS}


def _payload(**overrides) -> dict:
    payload = {
        "query": "không chấp hành hiệu lệnh của đèn tín hiệu giao thông",
        "incident_date": "2025-01-01",
        "offense": "red_light",
        "profile": _all_true_profile(),
        "mode": "fixed",
    }
    payload.update(overrides)
    return payload


def _no_answer(body: dict) -> None:
    assert body["version_id"] is None
    assert body["fine_min_vnd"] is None
    assert body["fine_max_vnd"] is None
    assert body["sources"] == []


@pytest.fixture
def client_factory():
    clients = []

    def build(planner_factory, aliases_path=None):
        app = make_app(CORPUS_PATH, aliases_path, planner_factory)
        client = TestClient(app)
        clients.append(client)
        return client

    yield build
    for client in clients:
        client.close()


def test_info_has_exact_keys_coverage_and_disabled_aliases(client_factory) -> None:
    def forbidden_factory():
        raise AssertionError("planner factory must not be called during startup")

    with client_factory(forbidden_factory) as client:
        response = client.get("/pilot/info")

    assert response.status_code == 200
    body = response.json()
    assert set(body) == INFO_KEYS
    assert body == {
        "snapshot_id": "vn-motorcycle-pilot-2024-12-01_2025-01-31-v1",
        "reviewed_on": "2026-12-10",
        "coverage_from": "2024-12-01",
        "coverage_through": "2025-01-31",
        "default_mode": "fixed",
        "aliases_enabled": False,
    }


def test_fixed_direct_answer_never_calls_planner_factory(client_factory) -> None:
    calls = []

    def forbidden_factory():
        calls.append("called")
        raise AssertionError("fixed mode must not construct a planner")

    with client_factory(forbidden_factory) as client:
        response = client.post("/pilot/answers", json=_payload())

    assert response.status_code == 200
    body = response.json()
    assert set(body) == RESULT_KEYS
    assert body["status"] == "answered"
    assert body["reason"] == "verified"
    assert body["version_id"] == "red_light@2025-01-01"
    assert (body["fine_min_vnd"], body["fine_max_vnd"]) == (4000000, 6000000)
    assert {source["kind"] for source in body["sources"]} == {
        "conduct",
        "amount",
        "transition",
    }
    assert calls == []


@pytest.mark.parametrize(
    ("incident_date", "version_id", "fines", "conduct_locator"),
    [
        (
            "2024-12-31",
            "red_light@2024-12-01",
            (600000, 1000000),
            "Điều 6 khoản 4 điểm e",
        ),
        (
            "2025-01-01",
            "red_light@2025-01-01",
            (4000000, 6000000),
            "Điều 7 khoản 7 điểm c",
        ),
    ],
)
def test_red_light_switch_has_exact_version_fines_and_citation(
    client_factory, incident_date, version_id, fines, conduct_locator
) -> None:
    with client_factory(lambda: None) as client:
        response = client.post(
            "/pilot/answers",
            json=_payload(incident_date=incident_date),
        )

    assert response.status_code == 200
    body = response.json()
    assert body["version_id"] == version_id
    assert (body["fine_min_vnd"], body["fine_max_vnd"]) == fines
    conduct = next(source for source in body["sources"] if source["kind"] == "conduct")
    assert conduct["locator"].startswith(conduct_locator)
    assert conduct["document_number"]
    assert conduct["quote"]
    assert conduct["source_url"].startswith("https://")


@pytest.mark.parametrize(
    "offense",
    ["red_light", "rider_helmet", "wrong_lane"],
)
@pytest.mark.parametrize("incident_date", ["2024-12-31", "2025-01-01"])
def test_all_six_verified_lineages_answer(
    client_factory, offense, incident_date
) -> None:
    with client_factory(lambda: None) as client:
        response = client.post(
            "/pilot/answers",
            json=_payload(offense=offense, incident_date=incident_date),
        )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "answered"
    expected_epoch = "2025-01-01" if incident_date == "2025-01-01" else "2024-12-01"
    assert body["version_id"] == f"{offense}@{expected_epoch}"
    assert body["fine_min_vnd"] is not None
    assert body["fine_max_vnd"] is not None
    assert body["sources"]


def test_missing_date_is_domain_200_not_422_and_does_not_call_factory(
    client_factory,
) -> None:
    calls = []

    def forbidden_factory():
        calls.append("called")
        raise AssertionError("missing date must be caught before discovery")

    with client_factory(forbidden_factory) as client:
        response = client.post(
            "/pilot/answers",
            json=_payload(incident_date=None, mode="agent"),
        )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "needs_clarification"
    assert body["reason"] == "missing_date"
    assert body["missing_field"] == "incident_date"
    _no_answer(body)
    assert calls == []


@pytest.mark.parametrize(
    "payload",
    [
        _payload(query=""),
        _payload(query="   "),
        _payload(query="x" * 501),
        _payload(incident_date="2025-02-30"),
        _payload(incident_date="01/01/2025"),
        _payload(incident_date="2025-01-01T00:00:00"),
        _payload(offense="car_red_light"),
        _payload(unknown_field="x"),
    ],
)
def test_invalid_requests_are_422(client_factory, payload) -> None:
    with client_factory(lambda: None) as client:
        response = client.post("/pilot/answers", json=payload)

    assert response.status_code == 422


def test_false_profile_is_domain_200_without_fine(client_factory) -> None:
    profile = _all_true_profile()
    profile["no_collision"] = False
    with client_factory(lambda: None) as client:
        response = client.post("/pilot/answers", json=_payload(profile=profile))

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "insufficient_evidence"
    assert body["reason"] == "unsupported_profile"
    _no_answer(body)


def test_null_profile_returns_exact_missing_field_before_offense_discovery(
    client_factory,
) -> None:
    profile = _all_true_profile()
    profile["ordinary_conduct"] = None
    with client_factory(lambda: None) as client:
        response = client.post(
            "/pilot/answers",
            json=_payload(offense=None, profile=profile),
        )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "needs_clarification"
    assert body["reason"] == "missing_offense"
    assert body["missing_field"] == "offense"


def test_fixed_discovery_suggests_without_factory_and_never_answers(
    client_factory,
) -> None:
    calls = []

    def forbidden_factory():
        calls.append("called")
        raise AssertionError("fixed discovery must not construct a planner")

    profile = _all_true_profile()
    profile["ordinary_conduct"] = None
    with client_factory(forbidden_factory) as client:
        response = client.post(
            "/pilot/answers",
            json=_payload(
                query="không chấp hành hiệu lệnh của đèn tín hiệu giao thông",
                offense=None,
                profile=profile,
            ),
        )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "needs_clarification"
    assert body["missing_field"] == "offense"
    assert body["suggested_offense"] == "red_light"
    assert body["observed_version_ids"]
    assert body["tool_calls"] == [{"action": "search", "outcome": "candidates:3"}]
    assert body["observed_version_ids"][0] == "red_light@2025-01-01"
    _no_answer(body)
    assert calls == []


def test_agent_fake_planner_searches_then_suggests_after_discovery(
    client_factory,
) -> None:
    from legal_scraper.pilot_agent import SearchAction, SuggestAction

    calls = []

    def factory():
        calls.append("factory")

        def planner(observation):
            if not observation.tool_results:
                return SearchAction(query="không chấp hành hiệu lệnh đèn tín hiệu")
            return SuggestAction(offense="red_light")

        return planner

    profile = _all_true_profile()
    profile["ordinary_conduct"] = None
    with client_factory(factory) as client:
        first = client.post(
            "/pilot/answers",
            json=_payload(
                query="đèn đỏ",
                offense=None,
                profile=profile,
                mode="agent",
            ),
        )

    assert first.status_code == 200
    body = first.json()
    assert body["status"] == "needs_clarification"
    assert body["missing_field"] == "offense"
    assert body["suggested_offense"] == "red_light"
    assert body["tool_calls"][0]["action"] == "search"
    assert body["tool_calls"][-1] == {"action": "suggest", "outcome": "suggested"}
    _no_answer(body)
    assert calls == ["factory"]


def test_agent_confirmed_offense_answers_without_calling_factory(
    client_factory,
) -> None:
    calls = []

    def factory():
        calls.append("factory")
        raise AssertionError("confirmed facts must bypass the planner")

    with client_factory(factory) as client:
        response = client.post(
            "/pilot/answers",
            json=_payload(mode="agent"),
        )

    assert response.status_code == 200
    assert response.json()["status"] == "answered"
    assert calls == []


def test_agent_unavailable_is_503_exact_and_fixed_still_works(
    client_factory, caplog
) -> None:
    secret_question = "secret-query-marker"
    secret_error = "secret-provider-body"
    calls = []

    def failing_factory():
        calls.append("factory")
        raise RuntimeError(secret_error)

    profile = _all_true_profile()
    profile["ordinary_conduct"] = None
    with client_factory(failing_factory) as client:
        with caplog.at_level(logging.ERROR):
            unavailable = client.post(
                "/pilot/answers",
                json=_payload(
                    query=secret_question,
                    offense=None,
                    profile=profile,
                    mode="agent",
                ),
            )
        fixed = client.post("/pilot/answers", json=_payload())

    assert unavailable.status_code == 503
    assert unavailable.json() == {"detail": "Pilot agent unavailable"}
    assert secret_error not in unavailable.text
    assert secret_question not in caplog.text
    assert secret_error not in caplog.text
    assert "stage=agent_discovery" in caplog.text
    assert "error=RuntimeError" in caplog.text
    assert fixed.status_code == 200
    assert fixed.json()["status"] == "answered"
    assert calls == ["factory"]


def test_configured_aliases_load_in_lifespan_and_info_enables_them(
    client_factory, tmp_path
) -> None:
    aliases_path = tmp_path / "aliases.json"
    aliases_path.write_text(
        json.dumps(
            {
                "aliases": {
                    "red_light": [
                        "vuot den do",
                        "den tin hieu do",
                        "xe may vuot den",
                        "khong chap hanh den",
                    ],
                    "rider_helmet": [
                        "khong doi mu",
                        "mu bao hiem",
                        "quen doi mu",
                        "mu khong quai",
                    ],
                    "wrong_lane": [
                        "di sai lan",
                        "sai phan duong",
                        "lan duong sai",
                        "xe may sai lan",
                    ],
                },
                "corpus_sha256": corpus_sha256(CORPUS_PATH),
                "provider_model": "test-fixture",
                "prompt_version": "pilot-alias-v1",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    with client_factory(lambda: None, aliases_path) as client:
        info = client.get("/pilot/info")

    assert info.status_code == 200
    assert info.json()["aliases_enabled"] is True


def test_missing_alias_path_fails_startup_visibly(tmp_path) -> None:
    app = make_app(CORPUS_PATH, tmp_path / "missing.json", lambda: None)
    with pytest.raises(RuntimeError, match="Pilot data failed validation"):
        with TestClient(app):
            pass


def test_alias_corpus_hash_mismatch_fails_startup_visibly(
    client_factory, tmp_path
) -> None:
    aliases_path = tmp_path / "aliases.json"
    aliases_path.write_text(
        json.dumps(
            {
                "aliases": {
                    "red_light": ["a b", "c d", "e f", "g h"],
                    "rider_helmet": ["i j", "k l", "m n", "o p"],
                    "wrong_lane": ["q r", "s t", "u v", "w x"],
                },
                "corpus_sha256": "0" * 64,
                "provider_model": "test-fixture",
                "prompt_version": "pilot-alias-v1",
            }
        ),
        encoding="utf-8",
    )

    app = make_app(CORPUS_PATH, aliases_path, lambda: None)
    with pytest.raises(RuntimeError, match="Pilot data failed validation"):
        with TestClient(app):
            pass
