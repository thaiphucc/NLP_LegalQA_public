"""Independent fixture checks for the frozen, nonpersonal pilot holdout."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from legal_scraper.pilot_data import load_corpus


ROOT = Path(__file__).resolve().parents[2]
HOLDOUT = ROOT / "qa_dataset" / "pilot" / "holdout.jsonl"
CORPUS = ROOT / "data" / "pilot" / "corpus.json"

EXPECTED_VERSIONS = {
    "red_light@2024-12-01": (600000, 1000000),
    "red_light@2025-01-01": (4000000, 6000000),
    "rider_helmet@2024-12-01": (400000, 600000),
    "rider_helmet@2025-01-01": (400000, 600000),
    "wrong_lane@2024-12-01": (400000, 600000),
    "wrong_lane@2025-01-01": (600000, 800000),
}

PROFILE_FIELDS = {
    "adult_driver",
    "ordinary_motorcycle",
    "public_road_vn",
    "completed",
    "no_collision",
    "one_offense",
    "no_special_instructions",
    "ordinary_conduct",
}


def _rows() -> list[dict]:
    return [
        json.loads(line)
        for line in HOLDOUT.read_text(encoding="utf-8").splitlines()
        if line
    ]


def _citation_refs(citations) -> list[dict]:
    return [
        {
            "kind": citation.kind.value,
            "document_number": citation.document_number,
            "locator": citation.locator,
        }
        for citation in citations
    ]


def _assert_answered_expectation(expected: dict, version, corpus) -> None:
    assert (expected["fine_min_vnd"], expected["fine_max_vnd"]) == EXPECTED_VERSIONS[
        expected["version_id"]
    ]
    assert (expected["fine_min_vnd"], expected["fine_max_vnd"]) == (
        version.fine_min_vnd,
        version.fine_max_vnd,
    )
    assert expected["citations"] == _citation_refs(version.evidence)
    assert expected["transition_citations"] == _citation_refs(
        corpus.transition_evidence
    )
    assert expected["eligible_version_ids"] == [version.id]


def test_holdout_has_exact_frozen_strata_and_unique_ids():
    rows = _rows()
    assert len(rows) == 30
    assert Counter(row["stratum"] for row in rows) == {
        "direct": 6,
        "clarify_then_answer": 12,
        "near_miss": 6,
        "coverage_or_fact": 6,
    }
    assert len({row["id"] for row in rows}) == 30


def test_every_request_has_the_full_nullable_fact_contract():
    for row in _rows():
        request = row["request"]
        assert set(request) == {"query", "incident_date", "offense", "profile"}
        assert 1 <= len(request["query"].strip()) <= 500
        assert set(request["profile"]) == PROFILE_FIELDS
        assert all(
            value is None or isinstance(value, bool)
            for value in request["profile"].values()
        )


def test_direct_cases_are_one_per_offense_and_epoch_and_match_corpus():
    corpus = load_corpus(CORPUS)
    by_id = {version.id: version for version in corpus.versions}
    direct = [row for row in _rows() if row["stratum"] == "direct"]

    assert {row["expected"]["version_id"] for row in direct} == set(EXPECTED_VERSIONS)
    for row in direct:
        expected = row["expected"]
        assert row["request"]["offense"] == expected["version_id"].split("@")[0]
        assert expected["status"] == "answered"
        assert expected["reason"] == "verified"
        _assert_answered_expectation(expected, by_id[expected["version_id"]], corpus)


def test_difficult_cases_are_two_per_offense_epoch_and_require_one_confirmation():
    corpus = load_corpus(CORPUS)
    by_id = {version.id: version for version in corpus.versions}
    difficult = [row for row in _rows() if row["stratum"] == "clarify_then_answer"]
    counts = Counter()

    for row in difficult:
        request = row["request"]
        initial = row["expected"]
        assert request["offense"] is None
        assert all(value is True for value in request["profile"].values())
        assert initial["status"] == "needs_clarification"
        assert initial["reason"] == "missing_offense"
        assert initial["missing_field"] == "offense"
        assert initial["version_id"] is None
        assert initial["fine_min_vnd"] is None
        assert initial["fine_max_vnd"] is None
        assert initial["citations"] == []
        assert initial["transition_citations"] == []
        assert row["continuation"] == {"offense": initial["suggested_offense"]}

        answered = row["expected_after_continuation"]
        version_id = answered["version_id"]
        counts[version_id] += 1
        assert initial["suggested_offense"] == version_id.split("@")[0]
        assert answered["status"] == "answered"
        assert answered["reason"] == "verified"
        _assert_answered_expectation(answered, by_id[version_id], corpus)

    assert counts == Counter({version_id: 2 for version_id in EXPECTED_VERSIONS})


def test_near_misses_and_coverage_cases_never_return_fines_or_citations():
    for row in _rows():
        if row["stratum"] not in {"near_miss", "coverage_or_fact"}:
            continue
        expected = row["expected"]
        assert expected["status"] in {"needs_clarification", "insufficient_evidence"}
        assert expected["version_id"] is None
        assert expected["fine_min_vnd"] is None
        assert expected["fine_max_vnd"] is None
        assert expected["citations"] == []
        assert expected["transition_citations"] == []
        assert expected["eligible_version_ids"] == []
        assert not (
            row["stratum"] == "coverage_or_fact"
            and "expected_after_continuation" in row
        )


def test_near_miss_profiles_cover_all_explicit_out_of_scope_fact_shapes():
    near = {row["id"]: row for row in _rows() if row["stratum"] == "near_miss"}
    assert set(near) == {
        "near-other-vehicle",
        "near-passenger-helmet",
        "near-sidewalk",
        "near-collision",
        "near-conflicting-directions",
        "near-ongoing-incident",
    }
    for row in near.values():
        assert row["expected"]["reason"] == "unsupported_profile"
        assert any(value is False for value in row["request"]["profile"].values())


def test_coverage_cases_pin_boundaries_missing_fields_and_unknown_offense():
    coverage = {
        row["id"]: row for row in _rows() if row["stratum"] == "coverage_or_fact"
    }
    assert set(coverage) == {
        "coverage-below-window",
        "coverage-above-window",
        "coverage-missing-date",
        "coverage-missing-profile",
        "coverage-multiple-offenses",
        "coverage-unknown-offense",
    }
    assert coverage["coverage-below-window"]["request"]["incident_date"] == "2024-11-30"
    assert coverage["coverage-above-window"]["request"]["incident_date"] == "2025-02-01"
    for case_id in ("coverage-below-window", "coverage-above-window"):
        assert coverage[case_id]["expected"]["reason"] == "out_of_window"
