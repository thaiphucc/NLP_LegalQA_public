"""Focused tests for the shared pilot evidence gate and lexical discovery.

The corpus is the maintainer source-reviewed official snapshot. No test calls
a model, reads ``.env`` or writes repository data. Alias objects are built
locally so fixed-mode behavior is deterministic.
"""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from legal_scraper.pilot import (
    OFFENSE_LABELS,
    PROFILE_FIELDS,
    PilotAgentUnavailable,
    PilotProfile,
    PilotRequest,
    PilotResult,
    ToolCallRecord,
    answer_pilot,
    follow_version,
    lookup_version,
    search_versions,
    tokenize,
)
from legal_scraper.pilot_aliases import PilotAliases
from legal_scraper.pilot_data import Offense, load_corpus


REPO_ROOT = Path(__file__).resolve().parents[2]
CORPUS_PATH = REPO_ROOT / "data" / "pilot" / "corpus.json"
PRE_DATE = date(2024, 12, 31)
POST_DATE = date(2025, 1, 1)

BASE_ALIASES = {
    Offense.RED_LIGHT: [
        "den tin hieu do",
        "vut qua nga tu den",
        "can den giao thong",
        "khong chap hanh hieu lenh",
    ],
    Offense.RIDER_HELMET: [
        "mu bao hiem xe may",
        "quai mu chua dat",
        "doi mu cho nguoi lai",
        "bao hiem tren dau",
    ],
    Offense.WRONG_LANE: [
        "sai lan duong chay",
        "phan duong trai phep",
        "lan cung chieu xe",
        "dai phan cach co dinh",
    ],
}

EXPECTED_KEYS = {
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


@pytest.fixture(scope="module")
def corpus():
    return load_corpus(CORPUS_PATH)


def _profile(**overrides) -> PilotProfile:
    values = {field: True for field in PROFILE_FIELDS}
    values.update(overrides)
    return PilotProfile(**values)


def _request(corpus, **overrides) -> PilotRequest:
    payload = {
        "query": "Tôi không chấp hành hiệu lệnh của đèn tín hiệu giao thông.",
        "incident_date": PRE_DATE,
        "offense": Offense.RED_LIGHT,
        "profile": _profile(),
    }
    payload.update(overrides)
    return PilotRequest(**payload)


def _aliases(extra: dict[Offense, list[str]] | None = None) -> PilotAliases:
    phrases = {offense: list(values) for offense, values in BASE_ALIASES.items()}
    for offense, values in (extra or {}).items():
        phrases[offense].extend(values)
    return PilotAliases(
        aliases=phrases,
        corpus_sha256="0" * 64,
        provider_model="test:deterministic",
        prompt_version="pilot-alias-v1",
    )


def _conduct_locator(result: PilotResult) -> str:
    return next(c.locator for c in result.sources if c.kind.value == "conduct")


def _no_answer(result: PilotResult) -> None:
    assert result.version_id is None
    assert result.fine_min_vnd is None
    assert result.fine_max_vnd is None
    assert result.sources == []


# ---------------------------------------------------------------------------
# Request/profile contract
# ---------------------------------------------------------------------------


def test_profile_fields_are_nullable_in_exact_order() -> None:
    assert tuple(PilotProfile.model_fields) == (
        "adult_driver",
        "ordinary_motorcycle",
        "public_road_vn",
        "completed",
        "no_collision",
        "one_offense",
        "no_special_instructions",
        "ordinary_conduct",
    )
    assert all(value is None for value in PilotProfile().model_dump().values())


def test_query_is_trimmed_and_blank_or_overlong_queries_are_rejected() -> None:
    request = PilotRequest(query="  đèn đỏ  ")
    assert request.query == "đèn đỏ"
    assert request.incident_date is None
    assert request.offense is None
    assert request.mode == "fixed"
    assert all(value is None for value in request.profile.model_dump().values())

    for bad in ("", "   ", "a" * 501):
        with pytest.raises(ValidationError):
            PilotRequest(query=bad)


def test_request_rejects_extra_fields_and_non_iso_or_datetime_dates() -> None:
    with pytest.raises(ValidationError):
        PilotRequest(query="đèn đỏ", extra="nope")
    with pytest.raises(ValidationError):
        PilotRequest(query="đèn đỏ", profile={"adult_driver": True, "extra": True})
    for bad_date in ("2025-1-01", "2025-01-01T00:00:00", "01/01/2025", 1735689600):
        with pytest.raises(ValidationError):
            PilotRequest(query="đèn đỏ", incident_date=bad_date)
    with pytest.raises(ValidationError):
        PilotRequest(query="đèn đỏ", incident_date=datetime(2025, 1, 1))
    assert PilotRequest(
        query="đèn đỏ", incident_date="2025-01-01"
    ).incident_date == date(2025, 1, 1)


# ---------------------------------------------------------------------------
# Gate behavior and exact verified answers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("incident_date", "version_id", "fines", "conduct_locator"),
    [
        (
            PRE_DATE,
            "red_light@2024-12-01",
            (600000, 1000000),
            "Điều 6 khoản 4 điểm e",
        ),
        (
            POST_DATE,
            "red_light@2025-01-01",
            (4000000, 6000000),
            "Điều 7 khoản 7 điểm c",
        ),
    ],
)
def test_red_light_date_switch_has_exact_version_fines_and_citations(
    corpus, incident_date, version_id, fines, conduct_locator
) -> None:
    result = answer_pilot(_request(corpus, incident_date=incident_date), corpus, None)

    assert result.status == "answered"
    assert result.reason == "verified"
    assert result.version_id == version_id
    assert (result.fine_min_vnd, result.fine_max_vnd) == fines
    assert result.missing_field is None
    assert result.suggested_offense is None
    assert result.observed_version_ids == [version_id]
    assert result.tool_calls == []
    assert conduct_locator in _conduct_locator(result)
    version = next(v for v in corpus.versions if v.id == version_id)
    assert result.sources == [*version.evidence, *corpus.transition_evidence]
    assert {c.kind.value for c in result.sources} >= {"conduct", "amount", "transition"}
    assert "600.000" in result.answer or "4.000.000" in result.answer
    assert "không chấp hành hiệu lệnh của đèn tín hiệu giao thông" in result.answer


@pytest.mark.parametrize(
    ("offense", "incident_date", "version_id", "fines"),
    [
        (Offense.RIDER_HELMET, PRE_DATE, "rider_helmet@2024-12-01", (400000, 600000)),
        (Offense.RIDER_HELMET, POST_DATE, "rider_helmet@2025-01-01", (400000, 600000)),
        (Offense.WRONG_LANE, PRE_DATE, "wrong_lane@2024-12-01", (400000, 600000)),
        (Offense.WRONG_LANE, POST_DATE, "wrong_lane@2025-01-01", (600000, 800000)),
    ],
)
def test_helmet_and_wrong_lane_exact_both_epochs(
    corpus, offense, incident_date, version_id, fines
) -> None:
    result = answer_pilot(
        _request(corpus, offense=offense, incident_date=incident_date), corpus, None
    )

    assert result.status == "answered"
    assert result.version_id == version_id
    assert (result.fine_min_vnd, result.fine_max_vnd) == fines
    assert result.observed_version_ids == [version_id]


def test_pre_2025_helmet_keeps_amendment_insertion_and_repeal_citations(corpus) -> None:
    result = answer_pilot(
        _request(corpus, offense=Offense.RIDER_HELMET, incident_date=PRE_DATE),
        corpus,
        None,
    )

    locators = {c.locator for c in result.sources}
    assert any("Điều 2 khoản 4 điểm b" in locator for locator in locators)
    assert any("Điều 2 khoản 36 điểm b" in locator for locator in locators)
    assert any(c.document_number == "123/2021/NĐ-CP" for c in result.sources)


@pytest.mark.parametrize("boundary", [date(2024, 12, 1), date(2025, 1, 31)])
def test_window_boundaries_are_inclusive(corpus, boundary) -> None:
    result = answer_pilot(_request(corpus, incident_date=boundary), corpus, None)
    assert result.status == "answered"
    assert result.reason == "verified"


@pytest.mark.parametrize(
    "outside", [date(2024, 11, 30), date(2025, 2, 1), date(2026, 8, 16)]
)
def test_out_of_window_has_no_answer_fines_sources_or_observations(
    corpus, outside
) -> None:
    result = answer_pilot(_request(corpus, incident_date=outside), corpus, None)

    assert result.status == "insufficient_evidence"
    assert result.reason == "out_of_window"
    assert result.missing_field is None
    assert result.suggested_offense is None
    assert result.observed_version_ids == []
    assert result.tool_calls == []
    _no_answer(result)


def test_missing_date_precedes_profile_checks(corpus) -> None:
    result = answer_pilot(
        PilotRequest(query="đèn đỏ", profile=PilotProfile()), corpus, None
    )

    assert result.status == "needs_clarification"
    assert result.reason == "missing_date"
    assert result.missing_field == "incident_date"
    assert result.suggested_offense is None
    _no_answer(result)


@pytest.mark.parametrize(
    "false_field", ["completed", "no_collision", "ordinary_conduct"]
)
def test_any_explicit_false_flag_is_unsupported_before_date(
    corpus, false_field
) -> None:
    profile = PilotProfile(**{false_field: False})
    result = answer_pilot(
        PilotRequest(query="đèn đỏ", incident_date=None, profile=profile),
        corpus,
        None,
    )

    assert result.status == "insufficient_evidence"
    assert result.reason == "unsupported_profile"
    assert result.missing_field is None
    assert result.observed_version_ids == []
    _no_answer(result)


def test_first_null_profile_flag_in_order_excluding_ordinary_conduct(corpus) -> None:
    result = answer_pilot(
        _request(
            corpus,
            profile=PilotProfile(adult_driver=True),
        ),
        corpus,
        None,
    )

    assert result.status == "needs_clarification"
    assert result.reason == "missing_profile"
    assert result.missing_field == "ordinary_motorcycle"
    _no_answer(result)


def test_confirmed_offense_requires_ordinary_conduct_before_answer(corpus) -> None:
    result = answer_pilot(
        _request(corpus, profile=_profile(ordinary_conduct=None)), corpus, None
    )

    assert result.status == "needs_clarification"
    assert result.reason == "missing_profile"
    assert result.missing_field == "ordinary_conduct"
    assert result.observed_version_ids == []
    _no_answer(result)


def test_unconfirmed_offense_discovers_before_ordinary_conduct(corpus) -> None:
    result = answer_pilot(
        _request(
            corpus,
            offense=None,
            profile=_profile(ordinary_conduct=None),
        ),
        corpus,
        None,
    )

    assert result.status == "needs_clarification"
    assert result.reason == "missing_offense"
    assert result.missing_field == "offense"
    assert result.suggested_offense is Offense.RED_LIGHT
    _no_answer(result)


def test_no_verified_provision_when_selected_row_is_absent(corpus) -> None:
    incomplete = corpus.model_copy(
        update={
            "versions": [
                v for v in corpus.versions if v.offense is not Offense.RED_LIGHT
            ]
        }
    )
    result = answer_pilot(_request(corpus), incomplete, None)

    assert result.status == "insufficient_evidence"
    assert result.reason == "no_verified_provision"
    assert result.observed_version_ids == []
    _no_answer(result)


# ---------------------------------------------------------------------------
# Lexical discovery
# ---------------------------------------------------------------------------


def test_tokenize_folds_vietnamese_accents_d_and_punctuation() -> None:
    assert tokenize("  KHÔNG đội mũ! ") == ("khong", "doi", "mu")
    assert tokenize("Đường bộ, 2025.") == ("duong", "bo", "2025")
    assert tokenize("mũ-bảo hiểm") == ("mu", "bao", "hiem")


def test_fixed_discovery_suggests_unique_top_without_answering(corpus) -> None:
    result = answer_pilot(
        _request(
            corpus,
            query="đèn tín hiệu",
            offense=None,
        ),
        corpus,
        None,
    )

    assert result.status == "needs_clarification"
    assert result.reason == "missing_offense"
    assert result.missing_field == "offense"
    assert result.suggested_offense is Offense.RED_LIGHT
    assert result.observed_version_ids == ["red_light@2024-12-01"]
    assert result.tool_calls == [
        ToolCallRecord(action="search", outcome="candidates:1")
    ]
    _no_answer(result)


def test_fixed_discovery_without_overlap_has_no_suggestion(corpus) -> None:
    result = answer_pilot(
        _request(corpus, query="zzzz qqqq", offense=None), corpus, None
    )

    assert result.status == "needs_clarification"
    assert result.reason == "missing_offense"
    assert result.suggested_offense is None
    assert result.observed_version_ids == []
    assert result.tool_calls == [
        ToolCallRecord(action="search", outcome="candidates:0")
    ]
    _no_answer(result)


def test_alias_enrichment_can_create_a_suggestion_and_never_enters_evidence(
    corpus,
) -> None:
    request = _request(corpus, query="zzz qqq", offense=None)
    raw = answer_pilot(request, corpus, None)
    enriched = answer_pilot(request, corpus, _aliases({Offense.RED_LIGHT: ["zzz qqq"]}))

    assert raw.suggested_offense is None
    assert enriched.suggested_offense is Offense.RED_LIGHT
    assert enriched.observed_version_ids == ["red_light@2024-12-01"]

    answered = answer_pilot(
        _request(corpus, query="zzz qqq", offense=Offense.RED_LIGHT),
        corpus,
        _aliases({Offense.RED_LIGHT: ["zzz qqq"]}),
    )
    assert answered.status == "answered"
    assert "zzz" not in answered.answer
    assert all("zzz" not in c.quote for c in answered.sources)
    assert all("zzz" not in c.locator for c in answered.sources)


def test_score_is_max_over_single_phrases_not_token_union(corpus) -> None:
    aliases = _aliases({Offense.RED_LIGHT: ["alpha beta", "gamma delta"]})
    hits = search_versions(corpus, aliases, "alpha beta gamma delta", PRE_DATE)

    assert len(hits) == 1
    assert hits[0].version.offense is Offense.RED_LIGHT
    assert hits[0].score == pytest.approx(0.5)
    assert hits[0].matched_tokens == ("alpha", "beta")


def test_hit_with_fewer_than_two_overlapping_tokens_is_excluded(corpus) -> None:
    aliases = _aliases({Offense.RED_LIGHT: ["alpha beta"]})
    assert search_versions(corpus, aliases, "alpha", PRE_DATE) == []
    assert search_versions(corpus, aliases, "alpha zzzz", PRE_DATE) == []


def test_search_sorts_by_score_then_version_id_and_honors_limit(corpus) -> None:
    aliases = _aliases(
        {
            Offense.RED_LIGHT: ["alpha beta gamma delta"],
            Offense.RIDER_HELMET: ["alpha beta"],
            Offense.WRONG_LANE: ["gamma delta"],
        }
    )

    hits = search_versions(corpus, aliases, "alpha beta gamma delta", PRE_DATE)

    assert [hit.version.id for hit in hits] == [
        "red_light@2024-12-01",
        "rider_helmet@2024-12-01",
        "wrong_lane@2024-12-01",
    ]
    assert [hit.score for hit in hits] == [
        pytest.approx(1.0),
        pytest.approx(0.5),
        pytest.approx(0.5),
    ]
    assert [
        hit.version.id
        for hit in search_versions(
            corpus, aliases, "alpha beta gamma delta", PRE_DATE, limit=2
        )
    ] == ["red_light@2024-12-01", "rider_helmet@2024-12-01"]


def test_tied_top_scores_produce_no_fixed_suggestion(corpus) -> None:
    aliases = _aliases(
        {
            Offense.RED_LIGHT: ["alpha beta"],
            Offense.RIDER_HELMET: ["gamma delta"],
        }
    )
    result = answer_pilot(
        _request(corpus, query="alpha beta gamma delta", offense=None),
        corpus,
        aliases,
    )

    assert result.suggested_offense is None
    assert result.observed_version_ids == [
        "red_light@2024-12-01",
        "rider_helmet@2024-12-01",
    ]
    assert result.tool_calls == [
        ToolCallRecord(action="search", outcome="candidates:2")
    ]


def test_search_only_observes_versions_eligible_on_incident_date(corpus) -> None:
    query = "không chấp hành hiệu lệnh của đèn tín hiệu giao thông"
    pre = search_versions(corpus, None, query, PRE_DATE)
    post = search_versions(corpus, None, query, POST_DATE)

    assert pre and all(
        hit.version.valid_from <= PRE_DATE < hit.version.valid_until for hit in pre
    )
    assert post and all(
        hit.version.valid_from <= POST_DATE < hit.version.valid_until for hit in post
    )
    assert "red_light@2025-01-01" not in {hit.version.id for hit in pre}
    assert "red_light@2024-12-01" not in {hit.version.id for hit in post}


# ---------------------------------------------------------------------------
# Shared lookup/follow helpers and agent hook
# ---------------------------------------------------------------------------


def test_lookup_version_is_exact_and_computes_eligibility(corpus) -> None:
    pre = lookup_version(corpus, "red_light@2024-12-01", PRE_DATE)
    post = lookup_version(corpus, "red_light@2024-12-01", POST_DATE)

    assert pre is not None and pre.eligible is True
    assert pre.version.id == "red_light@2024-12-01"
    assert pre.conduct_excerpt.startswith("e) Không chấp hành")
    assert post is not None and post.eligible is False
    assert lookup_version(corpus, "red_light@2030-01-01", PRE_DATE) is None
    assert lookup_version(corpus, "fabricated", PRE_DATE) is None


def test_follow_version_uses_stored_lineage_not_dates(corpus) -> None:
    forward = follow_version(corpus, "red_light@2024-12-01")
    backward = follow_version(corpus, "red_light@2025-01-01")

    assert forward is not None
    assert forward.direction == "successor"
    assert forward.target is not None
    assert forward.target.id == "red_light@2025-01-01"
    assert backward is not None
    assert backward.direction == "predecessor"
    assert backward.target is not None
    assert backward.target.id == "red_light@2024-12-01"
    assert follow_version(corpus, "fabricated") is None


def test_confirmed_offense_bypasses_aliases_and_planner(corpus) -> None:
    def forbidden_planner(_observation):
        raise AssertionError("planner must not be called for a confirmed offense")

    result = answer_pilot(
        _request(
            corpus,
            query="zzz qqq",
            offense=Offense.RED_LIGHT,
            incident_date=POST_DATE,
            mode="agent",
        ),
        corpus,
        _aliases({Offense.RED_LIGHT: ["zzz qqq"]}),
        planner=forbidden_planner,
    )

    assert result.status == "answered"
    assert result.version_id == "red_light@2025-01-01"
    assert result.tool_calls == []
    assert result.observed_version_ids == ["red_light@2025-01-01"]
    assert all("zzz" not in c.quote for c in result.sources)


def test_fixed_mode_ignores_supplied_planner(corpus) -> None:
    def forbidden_planner(_observation):
        raise AssertionError("fixed mode must not call a planner")

    result = answer_pilot(
        _request(corpus, offense=None),
        corpus,
        None,
        planner=forbidden_planner,
    )
    assert result.reason == "missing_offense"


def test_agent_mode_without_planner_is_operational_unavailable(corpus) -> None:
    with pytest.raises(PilotAgentUnavailable):
        answer_pilot(
            _request(corpus, offense=None, mode="agent"), corpus, None, planner=None
        )
    # The generic message never contains provider or question details.
    assert str(PilotAgentUnavailable()) == "Pilot agent unavailable"


def test_result_has_all_json_keys_and_no_reasoning_payload(corpus) -> None:
    result = answer_pilot(_request(corpus, offense=None), corpus, _aliases())

    payload = result.model_dump(mode="json")
    assert set(payload) == EXPECTED_KEYS
    json.dumps(payload)
    assert isinstance(payload["tool_calls"], list)
    assert all(set(call) == {"action", "outcome"} for call in payload["tool_calls"])
    assert (
        OFFENSE_LABELS[Offense.RED_LIGHT]
        in answer_pilot(_request(corpus), corpus, None).answer
    )
