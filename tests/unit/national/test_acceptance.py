"""Acceptance-fixture structure and repeatability checks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from legal_scraper.national.acceptance import run_acceptance, validate_fixtures


FIXTURE_DIR = Path(__file__).resolve().parents[2] / "fixtures" / "national"
CORPUS_PATH = FIXTURE_DIR / "acceptance_corpus.json"
CASES_PATH = FIXTURE_DIR / "acceptance_cases.json"
REPORT_PATH = FIXTURE_DIR / "acceptance_report.json"


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_acceptance_fixture_has_60_hand_authored_cases_and_report_matches() -> None:
    corpus = _load(CORPUS_PATH)
    cases_payload = _load(CASES_PATH)
    cases = validate_fixtures(corpus, cases_payload)

    assert len(cases) == 60
    assert len(corpus["documents"]) == 33
    assert corpus["synthetic_fixture"] is True
    assert cases_payload["synthetic_fixture"] is True
    assert {case["category"] for case in cases} == {
        "retrieval",
        "applicability",
        "hard_negative_history",
    }
    long_quotes = [
        citation["quote"]
        for case in cases
        for citation in case["expected_citations"]
    ]
    assert len(long_quotes) == 40
    assert all(len(quote) >= 50 for quote in long_quotes)
    assert sum(
        1
        for case in cases
        if case["subcategory"] == "applicability_yes"
    ) == 10
    assert sum(
        1
        for case in cases
        if case["subcategory"] == "applicability_no_certain_answer"
    ) == 10
    assert sum(1 for case in cases if case["subcategory"] == "retrieval_active") == 10
    assert sum(1 for case in cases if case["subcategory"] == "retrieval_expired") == 10

    report = _load(REPORT_PATH)
    assert report["case_count"] == 60
    assert report["deterministic_repeat_equal"] is True
    assert len(report["runs"]) == 2
    assert report["fixture"]["corpus_sha256"] == hashlib.sha256(
        CORPUS_PATH.read_bytes()
    ).hexdigest()
    assert report["fixture"]["cases_sha256"] == hashlib.sha256(
        CASES_PATH.read_bytes()
    ).hexdigest()
    first, second = report["runs"]
    for mode in ("fulltext", "hybrid"):
        metrics = first[mode]
        assert metrics["cases"] == 60
        assert metrics["overall_passed"] == metrics["cases"] - len(metrics["misses"])
        assert sum(metrics["miss_summary"].values()) == len(metrics["misses"])
        assert set(metrics["miss_summary"]) == {"retrieval_miss", "resolver_unknown"}
        assert metrics["cases_detail"]
        assert first[mode]["cases_detail"] == second[mode]["cases_detail"]
    assert first["discrepancies"] == second["discrepancies"]


def test_acceptance_runner_runs_twice_from_fresh_stores() -> None:
    report = run_acceptance(
        corpus_path=CORPUS_PATH,
        cases_path=CASES_PATH,
        repeat=2,
    )

    assert report["case_count"] == 60
    assert report["deterministic_repeat_equal"] is True
    assert len(report["runs"]) == 2
    assert report["runs"][0]["fulltext"]["cases_detail"] == report["runs"][1][
        "fulltext"
    ]["cases_detail"]
    assert report["runs"][0]["hybrid"]["cases_detail"] == report["runs"][1][
        "hybrid"
    ]["cases_detail"]
    for run in report["runs"]:
        for mode in ("fulltext", "hybrid"):
            metrics = run[mode]
            assert metrics["counts"]["expected_citations"] == 40
            assert metrics["citation_recall"] == 1.0
            assert metrics["miss_summary"]["retrieval_miss"] >= 0
            assert metrics["miss_summary"]["resolver_unknown"] >= 0
