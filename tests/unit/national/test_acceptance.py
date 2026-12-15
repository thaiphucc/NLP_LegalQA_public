"""Acceptance-fixture structure and repeatability checks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from legal_scraper.national.acceptance import (
    _aggregate,
    _evaluate_case,
    run_acceptance,
    validate_fixtures,
)
from legal_scraper.national.answers import Answer
from legal_scraper.national.evidence import Citation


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


def test_acceptance_cli_exit_codes_for_wrong_unstable_and_missing_runs(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import legal_scraper.national.__main__ as cli

    def mode_summary(*, passed: bool) -> dict:
        return {
            "cases": 60,
            "overall_passed": 60 if passed else 59,
            "overall_pass_rate": 1.0 if passed else 59 / 60,
            "answer_accuracy": 1.0 if passed else 59 / 60,
            "fact_accuracy": 1.0 if passed else 59 / 60,
            "citation_accuracy": 1.0 if passed else 59 / 60,
            "citation_precision": 1.0,
            "citation_recall": 1.0,
            "miss_summary": {"retrieval_miss": 0 if passed else 1, "resolver_unknown": 0},
        }

    def report(*, passed: bool, deterministic: bool = True, runs: int = 2) -> dict:
        return {
            "case_count": 60,
            "deterministic_repeat_equal": deterministic,
            "runs": [
                {
                    "run": index,
                    "fulltext": mode_summary(passed=passed),
                    "hybrid": mode_summary(passed=passed),
                    "discrepancies": [],
                }
                for index in range(1, runs + 1)
            ],
        }

    output = tmp_path / "report.json"
    monkeypatch.setattr(cli, "write_acceptance_report", lambda payload, path: Path(path))
    argv = [
        "acceptance",
        "--corpus",
        str(CORPUS_PATH),
        "--cases",
        str(CASES_PATH),
        "--output",
        str(output),
        "--repeat",
        "2",
    ]

    monkeypatch.setattr(cli, "run_acceptance", lambda **kwargs: report(passed=True))
    assert cli.main(argv) == 0

    monkeypatch.setattr(cli, "run_acceptance", lambda **kwargs: report(passed=False))
    assert cli.main(argv) == 1

    monkeypatch.setattr(
        cli,
        "run_acceptance",
        lambda **kwargs: report(passed=True, deterministic=False),
    )
    assert cli.main(argv) == 1

    monkeypatch.setattr(
        cli,
        "run_acceptance",
        lambda **kwargs: report(passed=True, runs=1),
    )
    assert cli.main(argv) == 1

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



def _expected_citation(**overrides: object) -> dict[str, str]:
    values: dict[str, str] = {
        "source_id": "acc-doc-01",
        "document_number": "101/2025/QH15",
        "structural_path": "main/article:1/clause:1",
        "quote": "Quote one.",
    }
    values.update({key: str(value) for key, value in overrides.items()})
    return values


def _citation(**overrides: object) -> Citation:
    values: dict[str, object] = {
        "span_id": "span-1",
        "snapshot_id": "acceptance-snapshot",
        "status": "valid",
        "source_id": "acc-doc-01",
        "document_number": "101/2025/QH15",
        "structural_path": "main/article:1/clause:1",
        "quote": "Quote one.",
    }
    values.update(overrides)
    return Citation(**values)


def _case(
    expected_citations: list[dict[str, str]],
    *,
    case_id: str = "T01",
    category: str = "retrieval",
) -> dict[str, object]:
    return {
        "case_id": case_id,
        "category": category,
        "subcategory": "retrieval_active",
        "expected_status": "quoted",
        "expected_reason": None,
        "expected_applicable": None,
        "expected_facts": [],
        "expected_citations": expected_citations,
    }


def _answer(citations: list[Citation]) -> Answer:
    return Answer(
        snapshot_id="acceptance-snapshot",
        mode="lookup",
        status="quoted",
        answer="answer",
        citations=tuple(citations),
    )


def test_evaluate_case_accepts_exact_single_citation() -> None:
    expected = _expected_citation()
    result = _evaluate_case(_case([expected]), _answer([_citation()]))

    assert result["citation_pass"] is True
    assert result["passed"] is True
    assert result["matched_expected_citations"] == 1
    assert result["correct_actual_citations"] == 1
    assert result["unexpected_actual_citations"] == 0


def test_evaluate_case_rejects_duplicate_actual_citation() -> None:
    expected = _expected_citation()
    result = _evaluate_case(
        _case([expected]), _answer([_citation(), _citation()])
    )

    assert result["citation_pass"] is False
    assert result["passed"] is False
    assert result["matched_expected_citations"] == 1
    assert result["correct_actual_citations"] == 1
    assert result["unexpected_actual_citations"] == 1


def test_evaluate_case_rejects_extra_actual_citation() -> None:
    expected = _expected_citation()
    extra = _citation(
        span_id="span-2",
        source_id="acc-doc-02",
        document_number="102/2025/QH15",
        structural_path="main/article:2/clause:1",
        quote="Quote two.",
    )
    result = _evaluate_case(
        _case([expected]), _answer([_citation(), extra])
    )

    assert result["citation_pass"] is False
    assert result["passed"] is False
    assert result["matched_expected_citations"] == 1
    assert result["correct_actual_citations"] == 1
    assert result["unexpected_actual_citations"] == 1


def test_evaluate_case_rejects_missing_citation() -> None:
    expected = _expected_citation()
    result = _evaluate_case(_case([expected]), _answer([]))

    assert result["citation_pass"] is False
    assert result["passed"] is False
    assert result["matched_expected_citations"] == 0
    assert result["correct_actual_citations"] == 0
    assert result["unexpected_actual_citations"] == 0


@pytest.mark.parametrize(
    "overrides",
    [
        {"source_id": "acc-doc-99"},
        {"document_number": "999/2025/QH15"},
        {"structural_path": "main/article:9/clause:1"},
        {"quote": "Different quote."},
    ],
)
def test_evaluate_case_rejects_wrong_citation_field(
    overrides: dict[str, str],
) -> None:
    expected = _expected_citation()
    result = _evaluate_case(
        _case([expected]), _answer([_citation(**overrides)])
    )

    assert result["citation_pass"] is False
    assert result["passed"] is False
    assert result["matched_expected_citations"] == 0
    assert result["correct_actual_citations"] == 0
    assert result["unexpected_actual_citations"] == 1


def test_evaluate_case_matches_two_expected_citations_one_to_one() -> None:
    first = _expected_citation()
    second = _expected_citation(
        source_id="acc-doc-02",
        document_number="102/2025/QH15",
        structural_path="main/article:2/clause:1",
        quote="Quote two.",
    )
    citations = [
        _citation(),
        _citation(
            span_id="span-2",
            source_id="acc-doc-02",
            document_number="102/2025/QH15",
            structural_path="main/article:2/clause:1",
            quote="Quote two.",
        ),
    ]

    ordered = _evaluate_case(_case([first, second]), _answer(citations))
    assert ordered["citation_pass"] is True
    assert ordered["passed"] is True
    assert ordered["matched_expected_citations"] == 2
    assert ordered["correct_actual_citations"] == 2
    assert ordered["unexpected_actual_citations"] == 0

    reversed_result = _evaluate_case(
        _case([first, second]), _answer(list(reversed(citations)))
    )
    assert reversed_result["citation_pass"] is True
    assert reversed_result["matched_expected_citations"] == 2
    assert reversed_result["unexpected_actual_citations"] == 0

    missing_second = _evaluate_case(_case([first, second]), _answer([citations[0]]))
    assert missing_second["citation_pass"] is False
    assert missing_second["matched_expected_citations"] == 1
    assert missing_second["correct_actual_citations"] == 1
    assert missing_second["unexpected_actual_citations"] == 0

    duplicate_first = _evaluate_case(
        _case([first, second]),
        _answer([citations[0], citations[0], citations[1]]),
    )
    assert duplicate_first["citation_pass"] is False
    assert duplicate_first["matched_expected_citations"] == 2
    assert duplicate_first["correct_actual_citations"] == 2
    assert duplicate_first["unexpected_actual_citations"] == 1


def test_aggregate_precision_and_recall_reflect_strict_one_to_one() -> None:
    expected = _expected_citation()
    results = [
        _evaluate_case(_case([expected], case_id="T01"), _answer([_citation()])),
        _evaluate_case(
            _case([expected], case_id="T02"),
            _answer([_citation(), _citation()]),
        ),
        _evaluate_case(
            _case([expected], case_id="T03"),
            _answer([_citation(source_id="acc-doc-99")]),
        ),
        _evaluate_case(_case([expected], case_id="T04"), _answer([])),
    ]

    metrics = _aggregate(results)

    assert metrics["cases"] == 4
    assert metrics["overall_passed"] == 1
    assert metrics["citation_accuracy"] == 0.25
    assert metrics["counts"] == {
        "expected_citations": 4,
        "actual_citations": 4,
        "matched_expected_citations": 2,
        "correct_actual_citations": 2,
        "unexpected_actual_citations": 2,
    }
    assert metrics["citation_precision"] == 0.5
    assert metrics["citation_recall"] == 0.5
    assert metrics["by_category"]["retrieval"]["citation_accuracy"] == 0.25
    assert metrics["miss_summary"] == {"retrieval_miss": 3, "resolver_unknown": 0}
