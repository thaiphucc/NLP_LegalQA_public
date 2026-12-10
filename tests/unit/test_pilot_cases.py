"""Focused checks for the deterministic synthetic pilot case builder.

The gold table is maintainer-pinned from the reviewed official corpus, so these
tests deliberately verify literals against ``corpus.json`` rather than against
engine output.  No engine module is imported by the builder or this test.
"""

from __future__ import annotations

import ast
import json
from collections import Counter
from pathlib import Path

import pytest

from legal_scraper.pilot_data import ReviewedCorpus, load_corpus

from scripts.build_pilot_cases import (
    ANSWER_CASES,
    EXPECTATIONS,
    OFFENSE_ORDER,
    OUT_OF_WINDOW_CASES,
    PROFILE_FIELDS,
    TRANSITION_CITATIONS,
    build_cases,
    write_cases,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CORPUS_PATH = REPO_ROOT / "data" / "pilot" / "corpus.json"
BUILDER_PATH = REPO_ROOT / "scripts" / "build_pilot_cases.py"
HOLDOUT_PATH = REPO_ROOT / "qa_dataset" / "pilot" / "holdout.jsonl"


@pytest.fixture(scope="module")
def corpus() -> ReviewedCorpus:
    return load_corpus(CORPUS_PATH)


@pytest.fixture(scope="module")
def cases(corpus: ReviewedCorpus) -> list[dict]:
    return build_cases(corpus)


def _by_id(cases: list[dict]) -> dict[str, dict]:
    return {case["id"]: case for case in cases}


def test_exactly_30_unique_synthetic_ids_ten_per_offense(cases: list[dict]) -> None:
    assert len(cases) == 30
    ids = [case["id"] for case in cases]
    assert len(set(ids)) == 30
    assert all(case_id.startswith("synthetic-") for case_id in ids)
    counts = Counter(case["request"]["offense"] for case in cases)
    assert counts == {offense: 10 for offense in OFFENSE_ORDER}


def test_offense_order_and_case_names(cases: list[dict]) -> None:
    expected_suffixes = (
        [suffix for suffix, _, _ in ANSWER_CASES]
        + [
            "missing-date",
            "wrong-vehicle",
            "collision-profile",
        ]
        + [suffix for suffix, _ in OUT_OF_WINDOW_CASES]
    )
    assert [case["id"] for case in cases] == [
        f"synthetic-{offense}-{suffix}"
        for offense in OFFENSE_ORDER
        for suffix in expected_suffixes
    ]


def test_request_contract_has_complete_profile_and_no_mode(cases: list[dict]) -> None:
    for case in cases:
        request = case["request"]
        assert set(request) == {"query", "incident_date", "offense", "profile"}
        assert "mode" not in request
        assert isinstance(request["query"], str) and request["query"].strip()
        assert request["offense"] in OFFENSE_ORDER
        assert list(request["profile"]) == list(PROFILE_FIELDS)
        assert set(request["profile"]) == set(PROFILE_FIELDS)
        assert all(
            value is None or isinstance(value, bool)
            for value in request["profile"].values()
        )


def test_answered_boundary_cases_equal_literal_expectations(
    cases: list[dict], corpus: ReviewedCorpus
) -> None:
    by_id = _by_id(cases)
    versions = {version.id: version for version in corpus.versions}
    transition_coords = [
        {
            "kind": str(item.kind),
            "document_number": item.document_number,
            "locator": item.locator,
        }
        for item in corpus.transition_evidence
    ]
    assert transition_coords == [dict(item) for item in TRANSITION_CITATIONS]
    assert len(transition_coords) == 3

    for offense in OFFENSE_ORDER:
        for suffix, epoch, incident_date in ANSWER_CASES:
            case = by_id[f"synthetic-{offense}-{suffix}"]
            expected = case["expected"]
            pinned = EXPECTATIONS[offense][epoch]

            assert case["request"]["incident_date"] == incident_date
            assert expected["status"] == "answered"
            assert expected["reason"] == "verified"
            assert expected["missing_field"] is None
            assert expected["suggested_offense"] is None
            assert expected["version_id"] == pinned["version_id"]
            assert expected["fine_min_vnd"] == pinned["fine_min_vnd"]
            assert expected["fine_max_vnd"] == pinned["fine_max_vnd"]
            assert expected["citations"] == [
                dict(item) for item in pinned["citations"]
            ]
            assert expected["transition_citations"] == [
                dict(item) for item in TRANSITION_CITATIONS
            ]
            assert expected["eligible_version_ids"] == [pinned["version_id"]]

            # The maintainer-pinned literals themselves must equal the reviewed
            # official snapshot, independent of any engine selection logic.
            version = versions[pinned["version_id"]]
            assert version.offense == offense
            assert (version.fine_min_vnd, version.fine_max_vnd) == (
                pinned["fine_min_vnd"],
                pinned["fine_max_vnd"],
            )
            corpus_coords = [
                {
                    "kind": str(item.kind),
                    "document_number": item.document_number,
                    "locator": item.locator,
                }
                for item in version.evidence
                if item.kind in {"conduct", "amount"}
            ]
            assert expected["citations"] == corpus_coords
            assert [item["kind"] for item in expected["citations"]] == [
                "amount",
                "conduct",
            ]


def test_transition_and_outer_window_dates(cases: list[dict]) -> None:
    by_id = _by_id(cases)
    for offense in OFFENSE_ORDER:
        pre = by_id[f"synthetic-{offense}-pre-transition"]
        on = by_id[f"synthetic-{offense}-on-transition"]
        post = by_id[f"synthetic-{offense}-post-transition"]
        lower = by_id[f"synthetic-{offense}-window-from"]
        upper = by_id[f"synthetic-{offense}-window-through"]

        assert pre["request"]["incident_date"] == "2024-12-31"
        assert on["request"]["incident_date"] == "2025-01-01"
        assert post["request"]["incident_date"] == "2025-01-02"
        assert lower["request"]["incident_date"] == "2024-12-01"
        assert upper["request"]["incident_date"] == "2025-01-31"

        assert pre["expected"]["version_id"] == f"{offense}@2024-12-01"
        assert lower["expected"]["version_id"] == f"{offense}@2024-12-01"
        for case in (on, post, upper):
            assert case["expected"]["version_id"] == f"{offense}@2025-01-01"
        assert pre["expected"]["version_id"] != on["expected"]["version_id"]


def test_missing_date_and_unsupported_profiles_have_no_answer(
    cases: list[dict],
) -> None:
    by_id = _by_id(cases)
    for offense in OFFENSE_ORDER:
        missing = by_id[f"synthetic-{offense}-missing-date"]
        assert missing["request"]["incident_date"] is None
        assert missing["request"]["offense"] == offense
        assert all(value is True for value in missing["request"]["profile"].values())
        assert missing["expected"] == {
            "status": "needs_clarification",
            "reason": "missing_date",
            "missing_field": "incident_date",
            "suggested_offense": None,
            "version_id": None,
            "fine_min_vnd": None,
            "fine_max_vnd": None,
            "citations": [],
            "transition_citations": [],
            "eligible_version_ids": [],
        }

        wrong_vehicle = by_id[f"synthetic-{offense}-wrong-vehicle"]
        assert wrong_vehicle["request"]["incident_date"] == "2024-12-31"
        assert wrong_vehicle["request"]["profile"]["ordinary_motorcycle"] is False
        collision = by_id[f"synthetic-{offense}-collision-profile"]
        assert collision["request"]["incident_date"] == "2025-01-01"
        assert collision["request"]["profile"]["no_collision"] is False
        for case in (wrong_vehicle, collision):
            assert case["expected"]["status"] == "insufficient_evidence"
            assert case["expected"]["reason"] == "unsupported_profile"
            assert case["expected"]["missing_field"] is None
            assert case["expected"]["version_id"] is None
            assert case["expected"]["fine_min_vnd"] is None
            assert case["expected"]["fine_max_vnd"] is None
            assert case["expected"]["citations"] == []
            assert case["expected"]["transition_citations"] == []
            assert case["expected"]["eligible_version_ids"] == []


def test_builder_does_not_import_or_call_engine() -> None:
    tree = ast.parse(BUILDER_PATH.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
            imported.update(f"{node.module}.{alias.name}" for alias in node.names)
    assert "legal_scraper.pilot" not in imported
    assert "legal_scraper.pilot.answer_pilot" not in imported
    assert "answer_pilot" not in BUILDER_PATH.read_text(encoding="utf-8")

def test_out_of_window_dates_have_no_answer_or_sources(cases: list[dict]) -> None:
    by_id = _by_id(cases)
    for offense in OFFENSE_ORDER:
        below = by_id[f"synthetic-{offense}-below-window"]
        above = by_id[f"synthetic-{offense}-above-window"]
        assert below["request"]["incident_date"] == "2024-11-30"
        assert above["request"]["incident_date"] == "2025-02-01"

        for case in (below, above):
            assert case["request"]["offense"] == offense
            assert all(
                value is True for value in case["request"]["profile"].values()
            )
            assert case["expected"] == {
                "status": "insufficient_evidence",
                "reason": "out_of_window",
                "missing_field": None,
                "suggested_offense": None,
                "version_id": None,
                "fine_min_vnd": None,
                "fine_max_vnd": None,
                "citations": [],
                "transition_citations": [],
                "eligible_version_ids": [],
            }


def test_write_read_jsonl_round_trip_is_idempotent(
    corpus: ReviewedCorpus, tmp_path: Path
) -> None:
    output = tmp_path / "nested" / "synthetic.jsonl"
    first = write_cases(CORPUS_PATH, output)
    first_bytes = output.read_bytes()
    second = write_cases(CORPUS_PATH, output)

    assert first == second == build_cases(corpus)
    assert output.read_bytes() == first_bytes
    assert first_bytes.endswith(b"\n")
    assert b"\n\n" not in first_bytes

    lines = first_bytes.decode("utf-8").splitlines()
    assert len(lines) == 30
    assert [json.loads(line) for line in lines] == first
    assert all(line.strip() for line in lines)


def test_queries_are_unique_and_do_not_overlap_holdout(
    cases: list[dict],
) -> None:
    queries = [case["request"]["query"] for case in cases]
    assert len(set(queries)) == len(OFFENSE_ORDER)

    if not HOLDOUT_PATH.is_file():
        pytest.skip("holdout is authored by a separate task and is not present")
    holdout_queries = {
        json.loads(line)["request"]["query"]
        for line in HOLDOUT_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    assert set(queries).isdisjoint(holdout_queries)