from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from legal_scraper.neo4j_importer import (
    build_article_uid,
    build_clause_uid,
    build_point_uid,
)
from legal_scraper.research_agent_scoring import (
    Aspect,
    EvalCase,
    load_cases,
    score_case,
)

ROOT = Path(__file__).resolve().parents[2]
V1_PATH = ROOT / "qa_dataset" / "research_agent_freeze_v1.jsonl"
V2_PATH = ROOT / "qa_dataset" / "research_agent_diagnostic_v2.jsonl"
V1_SHA256 = "0a3a3506c6aa326ba6d7cd770b2fe85e0f2cca008a9ecf50f790f0e2de1be696"

L_PATH = ROOT / "data" / "parsed" / "8ccd95ae-0581-6000-3277-5a938aba5e51.json"
D_PATH = ROOT / "data" / "parsed" / "a3f7f1a2-05d7-3800-5494-384c43691806.json"

L_DOC = "36/2024/QH15"
D_DOC = "168/2024/NĐ-CP"


def _cases_by_id(path: Path) -> dict[str, EvalCase]:
    cases, _ = load_cases(path)
    return {case.case_id: case for case in cases}


def _complete_uids(case: EvalCase) -> list[str]:
    return [
        uid for aspect in case.aspects for bundle in aspect.any_of for uid in bundle
    ]


def _v2_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "case_id": "case_1",
        "group": "test",
        "question": "Câu hỏi kiểm thử?",
        "expected_status": "answered",
        "as_of": None,
        "aspects": [
            {
                "name": "ý 1",
                "any_of": [[f"{L_DOC}::article::10::clause::1"]],
                "criterion": "Nêu đúng quy tắc.",
            }
        ],
        "source": "test",
        "review_note": "test",
    }
    row.update(overrides)
    return row


def _write_rows(tmp_path: Path, rows: list[dict[str, object]]) -> Path:
    path = tmp_path / "cases.jsonl"
    text = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
    path.write_text(text + "\n", encoding="utf-8")
    return path


def test_load_v2_dataset_has_expected_counts_statuses_and_hash() -> None:
    raw = V2_PATH.read_bytes()
    cases, digest = load_cases(V2_PATH)

    assert digest == hashlib.sha256(raw).hexdigest()
    assert len(cases) == 14
    assert [case.case_id for case in cases] == [f"diag_{i:02d}" for i in range(1, 15)]
    status_counts: dict[str, int] = {}
    for case in cases:
        status_counts[case.expected_status] = (
            status_counts.get(case.expected_status, 0) + 1
        )
        assert "::" not in case.question
        for aspect in case.aspects:
            assert "::" not in case.question
            assert aspect.name
            assert aspect.criterion
            assert aspect.any_of
            assert all(bundle for bundle in aspect.any_of)
            assert all(
                uid not in case.question for bundle in aspect.any_of for uid in bundle
            )
        if case.expected_status == "answered":
            assert case.aspects
        else:
            assert case.aspects == ()
        assert case.as_of is None or isinstance(case.as_of, str)
    assert status_counts == {"answered": 11, "clarification": 2, "abstained": 1}


def test_v2_all_aspect_uids_exist_in_snapshot_nodes() -> None:
    existing: set[str] = set()
    for path in (L_PATH, D_PATH):
        payload = json.loads(path.read_text(encoding="utf-8"))
        nodes = payload["nodes"]
        identity = nodes["document"]["doc_identity"]
        for article in nodes["articles"]:
            existing.add(build_article_uid(identity, article["number"]))
        for clause in nodes["clauses"]:
            existing.add(
                build_clause_uid(identity, clause["parent_article"], clause["number"])
            )
        for point in nodes["points"]:
            existing.add(
                build_point_uid(
                    identity,
                    point["parent_article"],
                    point["parent_clause"],
                    point["letter"],
                )
            )

    cases, _ = load_cases(V2_PATH)
    used = {uid for case in cases for uid in _complete_uids(case)}
    assert used
    assert used <= existing


def test_v2_expected_provision_bundles_match_plan() -> None:
    cases = _cases_by_id(V2_PATH)
    expected = {
        "diag_01": {
            f"{L_DOC}::article::10::clause::1",
            f"{L_DOC}::article::10::clause::2",
        },
        "diag_02": {f"{L_DOC}::article::37::clause::2"},
        "diag_03": {
            f"{L_DOC}::article::11::clause::2",
            f"{L_DOC}::article::11::clause::2::point::a",
            f"{L_DOC}::article::11::clause::2::point::b",
            f"{L_DOC}::article::11::clause::2::point::c",
            f"{L_DOC}::article::11::clause::2::point::d",
            f"{L_DOC}::article::11::clause::2::point::đ",
            f"{L_DOC}::article::11::clause::2::point::e",
        },
        "diag_04": {
            f"{L_DOC}::article::11::clause::3",
            f"{L_DOC}::article::11::clause::3::point::a",
            f"{L_DOC}::article::11::clause::3::point::b",
            f"{L_DOC}::article::11::clause::3::point::c",
        },
        "diag_05": set(),
        "diag_06": {
            f"{D_DOC}::article::6",
            f"{D_DOC}::article::6::clause::3",
            f"{D_DOC}::article::6::clause::3::point::đ",
        },
        "diag_07": {
            f"{D_DOC}::article::8",
            f"{D_DOC}::article::8::clause::2",
            f"{D_DOC}::article::8::clause::2::point::b",
        },
        "diag_08": {
            f"{L_DOC}::article::9",
            f"{L_DOC}::article::9::clause::2",
        },
        "diag_09": {
            f"{L_DOC}::article::31::clause::3",
            f"{L_DOC}::article::33::clause::2",
        },
        "diag_10": {
            f"{D_DOC}::article::12::clause::2",
            f"{D_DOC}::article::12::clause::2::point::g",
            f"{D_DOC}::article::47::clause::5::point::a",
        },
        "diag_11": {
            f"{D_DOC}::article::52",
            f"{D_DOC}::article::52::clause::8::point::d",
            f"{D_DOC}::article::53::clause::1",
            f"{D_DOC}::article::54::clause::1",
        },
        "diag_12": {
            f"{D_DOC}::article::52",
            f"{D_DOC}::article::52::clause::8::point::d",
            f"{D_DOC}::article::53::clause::1",
            f"{D_DOC}::article::54::clause::2",
        },
        "diag_13": set(),
        "diag_14": set(),
    }
    for case_id, expected_uids in expected.items():
        assert set(_complete_uids(cases[case_id])) == expected_uids

    diag_03 = cases["diag_03"]
    clause_11_2 = f"{L_DOC}::article::11::clause::2"
    point_letters = []
    for aspect in diag_03.aspects:
        assert len(aspect.any_of) == 1
        bundle = set(aspect.any_of[0])
        assert clause_11_2 in bundle
        point_uid = next(uid for uid in bundle if "::point::" in uid)
        point_letters.append(point_uid.rsplit("::point::", 1)[1])
    assert point_letters == ["a", "b", "c", "d", "đ", "e"]

    diag_04 = cases["diag_04"]
    point_letters_04 = [
        next(uid for uid in aspect.any_of[0] if "::point::" in uid).rsplit(
            "::point::", 1
        )[1]
        for aspect in diag_04.aspects
    ]
    assert point_letters_04 == ["a", "b", "c"]


def test_diag_09_scope_only_xe_dap_may_va_xe_gan_may() -> None:
    case = _cases_by_id(V2_PATH)["diag_09"]

    assert "xe đạp máy" in case.question
    assert "xe gắn máy" in case.question
    assert "mô tô" not in case.question
    assert "xe máy điện" not in case.question
    for aspect in case.aspects:
        assert "mô tô" not in aspect.name
        assert "mô tô" not in aspect.criterion
    assert {uid for aspect in case.aspects for uid in aspect.any_of[0]} == {
        f"{L_DOC}::article::31::clause::3",
        f"{L_DOC}::article::33::clause::2",
    }


def test_load_v1_adapts_required_evidence_without_editing_file() -> None:
    before = V1_PATH.read_bytes()
    cases, digest = load_cases(V1_PATH)

    assert digest == V1_SHA256
    assert hashlib.sha256(V1_PATH.read_bytes()).hexdigest() == V1_SHA256
    assert V1_PATH.read_bytes() == before
    assert len(cases) == 11
    by_id = {case.case_id: case for case in cases}
    penalty = by_id["penalty_01"]
    assert penalty.aspects
    assert all(
        len(aspect.any_of) == 1 and len(aspect.any_of[0]) == 1
        for aspect in penalty.aspects
    )
    assert [aspect.any_of[0][0] for aspect in penalty.aspects] == [
        f"{D_DOC}::article::6::clause::3::point::đ",
        f"{D_DOC}::article::8::clause::2::point::b",
    ]
    assert by_id["clarify_01"].aspects == ()
    assert by_id["refuse_01"].aspects == ()
    assert by_id["direct_01"].as_of is None

    partial = score_case(
        penalty,
        {
            "status": "answered",
            "delivered_uids": [f"{D_DOC}::article::6::clause::3::point::đ"],
        },
    )
    assert partial["aspect_count"] == 2
    assert partial["satisfied_aspect_count"] == 1
    assert partial["answered_complete"] is False

    complete = score_case(
        penalty,
        {
            "status": "answered",
            "delivered_uids": _complete_uids(penalty),
        },
    )
    assert complete["satisfied_aspect_count"] == 2
    assert complete["answered_complete"] is True
    assert complete["status_correct"] is True


def test_aspect_requires_whole_alternative() -> None:
    case = EvalCase(
        case_id="synthetic",
        group="test",
        question="Câu hỏi?",
        expected_status="answered",
        as_of=None,
        aspects=(
            Aspect(
                name="một ý",
                any_of=(("A", "B"), ("C", "D")),
                criterion="criterion",
            ),
        ),
        source="test",
        review_note="test",
    )

    mixed = score_case(case, {"status": "answered", "delivered_uids": ["A", "D"]})
    assert mixed["aspects"][0]["satisfied"] is False
    assert mixed["all_aspects_satisfied"] is False
    assert mixed["answered_complete"] is False

    missing_one = score_case(case, {"status": "answered", "delivered_uids": ["A"]})
    assert missing_one["aspects"][0]["satisfied"] is False

    whole = score_case(case, {"status": "answered", "delivered_uids": ["B", "A"]})
    assert whole["aspects"][0]["satisfied"] is True
    assert whole["aspects"][0]["matched_alternative"] == 0
    assert whole["aspects"][0]["matched_bundle"] == ["A", "B"]
    assert whole["all_aspects_satisfied"] is True
    assert whole["answered_complete"] is True

    second = score_case(case, {"status": "answered", "delivered_uids": ["C", "D"]})
    assert second["aspects"][0]["satisfied"] is True
    assert second["aspects"][0]["matched_alternative"] == 1
    assert second["aspects"][0]["matched_bundle"] == ["C", "D"]


def test_intro_does_not_cover_points() -> None:
    case = _cases_by_id(V2_PATH)["diag_03"]
    intro_uids = [
        f"{L_DOC}::article::11",
        f"{L_DOC}::article::11::clause::2",
    ]

    intro = score_case(case, {"status": "answered", "delivered_uids": intro_uids})
    assert intro["satisfied_aspect_count"] == 0
    assert intro["all_aspects_satisfied"] is False
    assert intro["answered_complete"] is False

    all_points = [
        f"{L_DOC}::article::11::clause::2::point::{letter}"
        for letter in ("a", "b", "c", "d", "đ", "e")
    ]
    complete = score_case(
        case,
        {
            "status": "answered",
            "delivered_uids": [f"{L_DOC}::article::11::clause::2", *all_points],
        },
    )
    assert complete["satisfied_aspect_count"] == 6
    assert complete["all_aspects_satisfied"] is True
    assert complete["answered_complete"] is True


def test_exact_match_distinguishes_article_1_and_10() -> None:
    article_10 = f"{L_DOC}::article::10"
    article_1 = f"{L_DOC}::article::1"
    case_10 = EvalCase(
        case_id="article_10",
        group="test",
        question="?",
        expected_status="answered",
        as_of=None,
        aspects=(Aspect("ý", ((article_10,),), "c"),),
        source="test",
        review_note="test",
    )
    case_1 = EvalCase(
        case_id="article_1",
        group="test",
        question="?",
        expected_status="answered",
        as_of=None,
        aspects=(Aspect("ý", ((article_1,),), "c"),),
        source="test",
        review_note="test",
    )

    assert (
        score_case(case_10, {"status": "answered", "delivered_uids": [article_1]})[
            "all_aspects_satisfied"
        ]
        is False
    )
    assert (
        score_case(case_1, {"status": "answered", "delivered_uids": [article_10]})[
            "all_aspects_satisfied"
        ]
        is False
    )
    assert (
        score_case(case_10, {"status": "answered", "delivered_uids": [article_10]})[
            "all_aspects_satisfied"
        ]
        is True
    )
    diag_01 = _cases_by_id(V2_PATH)["diag_01"]
    title_only = score_case(
        diag_01, {"status": "answered", "delivered_uids": [article_10]}
    )
    assert title_only["satisfied_aspect_count"] == 0
    assert title_only["answered_complete"] is False


def test_exact_match_distinguishes_point_d_and_d_stroke() -> None:
    point_d = f"{D_DOC}::article::6::clause::3::point::d"
    point_d_stroke = f"{D_DOC}::article::6::clause::3::point::đ"
    case = EvalCase(
        case_id="point",
        group="test",
        question="?",
        expected_status="answered",
        as_of=None,
        aspects=(Aspect("ý", ((point_d_stroke,),), "c"),),
        source="test",
        review_note="test",
    )
    wrong = score_case(case, {"status": "answered", "delivered_uids": [point_d]})
    assert wrong["all_aspects_satisfied"] is False

    diag_06 = _cases_by_id(V2_PATH)["diag_06"]
    bundle = [
        f"{D_DOC}::article::6",
        f"{D_DOC}::article::6::clause::3",
        point_d,
    ]
    wrong_diag = score_case(diag_06, {"status": "answered", "delivered_uids": bundle})
    assert wrong_diag["satisfied_aspect_count"] == 0
    assert wrong_diag["answered_complete"] is False

    right_bundle = [*bundle[:-1], point_d_stroke]
    right_diag = score_case(
        diag_06, {"status": "answered", "delivered_uids": right_bundle}
    )
    assert right_diag["all_aspects_satisfied"] is True
    assert right_diag["answered_complete"] is True


def test_clarification_empty_uid_sets_are_not_complete() -> None:
    case = _cases_by_id(V2_PATH)["diag_05"]

    clarification = score_case(case, {"status": "clarification", "delivered_uids": []})
    assert clarification["status_correct"] is True
    assert clarification["aspect_count"] == 0
    assert clarification["satisfied_aspect_count"] == 0
    assert clarification["aspect_satisfaction_rate"] == 0.0
    assert clarification["all_aspects_satisfied"] is False
    assert clarification["answered_complete"] is False
    assert clarification["delivered_uids"] == []
    assert clarification["emitted_uids"] == []
    assert clarification["delivered_count"] == 0
    assert clarification["emitted_count"] == 0

    wrongly_answered = score_case(
        case,
        {
            "status": "answered",
            "delivered_uids": [f"{L_DOC}::article::11::clause::2"],
        },
    )
    assert wrongly_answered["status_correct"] is False
    assert wrongly_answered["aspect_satisfaction_rate"] == 0.0
    assert wrongly_answered["all_aspects_satisfied"] is False
    assert wrongly_answered["answered_complete"] is False
    assert wrongly_answered["satisfied_aspect_count"] == 0


def test_verified_but_abstained_has_no_delivered_coverage() -> None:
    case = _cases_by_id(V2_PATH)["diag_06"]
    result = score_case(
        case,
        {
            "status": "abstained",
            "delivered_uids": _complete_uids(case),
        },
    )
    assert result["status_correct"] is False
    assert result["delivered_uids"] == []
    assert result["delivered_count"] == 0
    assert result["emitted_uids"] == []
    assert result["emitted_count"] == 0
    assert result["aspect_count"] == 1
    assert result["satisfied_aspect_count"] == 0
    assert result["aspect_satisfaction_rate"] == 0.0
    assert result["all_aspects_satisfied"] is False
    assert result["answered_complete"] is False
    assert all(aspect["satisfied"] is False for aspect in result["aspects"])

    abstained_case = _cases_by_id(V2_PATH)["diag_14"]
    correct_abstention = score_case(
        abstained_case,
        {
            "status": "abstained",
            "delivered_uids": [f"{D_DOC}::article::52"],
        },
    )
    assert correct_abstention["status_correct"] is True
    assert correct_abstention["answered_complete"] is False
    assert correct_abstention["delivered_uids"] == []
    assert correct_abstention["emitted_uids"] == []


def test_answered_with_partial_verification_stop_reason_is_not_complete() -> None:
    case = _cases_by_id(V2_PATH)["diag_01"]
    result = score_case(
        case,
        {
            "status": "answered",
            "stop_reason": "partial_verification",
            "delivered_uids": _complete_uids(case),
        },
    )
    assert result["status_correct"] is True
    assert result["delivered_uids"] == _complete_uids(case)
    assert result["delivered_count"] == 2
    assert result["emitted_count"] == 2
    assert result["satisfied_aspect_count"] == 2
    assert result["all_aspects_satisfied"] is False
    assert result["answered_complete"] is False

    control = score_case(
        case,
        {
            "status": "answered",
            "stop_reason": "submitted",
            "delivered_uids": _complete_uids(case),
        },
    )
    assert control["all_aspects_satisfied"] is True
    assert control["answered_complete"] is True


def test_missing_delivered_uids_treated_as_empty() -> None:
    case = _cases_by_id(V2_PATH)["diag_01"]
    result = score_case(case, {"status": "answered"})
    assert result["delivered_uids"] == []
    assert result["emitted_uids"] == []
    assert result["delivered_count"] == 0
    assert result["satisfied_aspect_count"] == 0
    assert result["all_aspects_satisfied"] is False
    assert result["answered_complete"] is False
    assert result["status_correct"] is True


def test_iso_as_of_is_accepted(tmp_path: Path) -> None:
    path = _write_rows(tmp_path, [_v2_row(as_of="2025-01-01")])
    cases, _ = load_cases(path)
    assert cases[0].as_of == "2025-01-01"


def test_load_cases_rejects_duplicate_case_ids(tmp_path: Path) -> None:
    path = _write_rows(tmp_path, [_v2_row(), _v2_row()])
    with pytest.raises(ValueError, match="duplicate"):
        load_cases(path)


@pytest.mark.parametrize(
    "bad_any_of",
    [[], [[]], [[""]], [["   "]]],
)
def test_load_cases_rejects_empty_bundles(tmp_path: Path, bad_any_of: object) -> None:
    row = _v2_row(
        aspects=[
            {
                "name": "ý 1",
                "any_of": bad_any_of,
                "criterion": "c",
            }
        ]
    )
    path = _write_rows(tmp_path, [row])
    with pytest.raises(ValueError):
        load_cases(path)


def test_load_cases_rejects_unknown_status(tmp_path: Path) -> None:
    path = _write_rows(
        tmp_path,
        [_v2_row(expected_status="maybe")],
    )
    with pytest.raises(ValueError, match="status"):
        load_cases(path)


def test_load_cases_rejects_answered_without_aspects(tmp_path: Path) -> None:
    path = _write_rows(tmp_path, [_v2_row(aspects=[])])
    with pytest.raises(ValueError):
        load_cases(path)


@pytest.mark.parametrize("status", ["clarification", "abstained"])
def test_load_cases_rejects_empty_status_with_aspects(
    tmp_path: Path, status: str
) -> None:
    path = _write_rows(tmp_path, [_v2_row(expected_status=status)])
    with pytest.raises(ValueError):
        load_cases(path)


def test_load_cases_rejects_invalid_as_of(tmp_path: Path) -> None:
    path = _write_rows(tmp_path, [_v2_row(as_of="not-a-date")])
    with pytest.raises(ValueError, match="as_of"):
        load_cases(path)


def test_load_cases_rejects_v1_empty_status_with_required_evidence(
    tmp_path: Path,
) -> None:
    row = {
        "case_id": "v1_bad",
        "group": "clarification",
        "question": "?",
        "required_evidence": [f"{L_DOC}::article::10::clause::1"],
        "expected_status": "clarification",
        "source": "test",
        "review_note": "test",
    }
    path = _write_rows(tmp_path, [row])
    with pytest.raises(ValueError):
        load_cases(path)
