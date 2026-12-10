"""Focused tests for the bounded read-only pilot agent.

All planners are deterministic fakes and the only mocked model transport is a
fake ``requests.Session``; no test opens a socket or calls a model. The real
reviewed corpus supplies official conduct excerpts and lineage.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest
import requests
from pydantic import ValidationError

import legal_scraper.pilot_agent as agent_module
from legal_scraper.config import ConfigurationError
from legal_scraper.pilot import (
    PROFILE_FIELDS,
    PilotAgentUnavailable,
    PilotProfile,
    PilotRequest,
    PilotResult,
    answer_pilot,
)
from legal_scraper.pilot_agent import (
    ACTION_ADAPTER,
    PILOT_AGENT_PROMPT_VERSION,
    PILOT_AGENT_SYSTEM_PROMPT,
    FollowVersionAction,
    FollowVersionToolResult,
    InvalidPlannerAction,
    LookupAction,
    PilotAction,
    PlannerObservation,
    SearchAction,
    SearchResultItem,
    SearchToolResult,
    SuggestAction,
    make_local_planner,
    run_agent_discovery,
)
from legal_scraper.pilot_aliases import PilotAliases
from legal_scraper.pilot_data import CitationKind, Offense, load_corpus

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
        "offense": None,
        "profile": _profile(),
        "mode": "agent",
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


def _scripted(*actions: PilotAction | Exception):
    """Return a planner that replays ``actions`` and counts model calls."""

    state = {"calls": 0}

    def planner(_observation: PlannerObservation) -> PilotAction:
        index = state["calls"]
        state["calls"] += 1
        action = actions[min(index, len(actions) - 1)]
        if isinstance(action, Exception):
            raise action
        return action

    return planner, state


def _no_answer(result: PilotResult) -> None:
    assert result.status == "needs_clarification"
    assert result.version_id is None
    assert result.fine_min_vnd is None
    assert result.fine_max_vnd is None
    assert result.sources == []


# ---------------------------------------------------------------------------
# Action and observation contracts
# ---------------------------------------------------------------------------


def test_action_schemas_trim_and_reject_extras_and_bad_lengths() -> None:
    assert SearchAction(query="  den do  ").query == "den do"
    assert LookupAction(version_id="  red_light@2024-12-01 ").version_id == (
        "red_light@2024-12-01"
    )
    assert SuggestAction(offense=None).offense is None

    with pytest.raises(ValidationError):
        SearchAction(query="x", extra="nope")
    with pytest.raises(ValidationError):
        SearchAction(query="")
    with pytest.raises(ValidationError):
        SearchAction(query="x" * 121)
    with pytest.raises(ValidationError):
        LookupAction(version_id="")
    with pytest.raises(ValidationError):
        LookupAction(version_id="x" * 101)
    with pytest.raises(ValidationError):
        FollowVersionAction(version_id="")
    with pytest.raises(ValidationError):
        SuggestAction(offense="car")
    with pytest.raises(ValidationError):
        PlannerObservation(
            query="q", incident_date=PRE_DATE, tool_results=[], extra="nope"
        )


def test_discriminated_adapter_requires_exactly_one_known_action() -> None:
    action = ACTION_ADAPTER.validate_python({"action": "search", "query": "abc"})
    assert isinstance(action, SearchAction)
    assert isinstance(
        ACTION_ADAPTER.validate_python({"action": "suggest", "offense": None}),
        SuggestAction,
    )
    for payload in (
        {"action": "unknown"},
        {"action": "search", "query": "abc", "extra": 1},
        {"action": "lookup"},
        {"action": "suggest", "offense": "red_light", "query": "extra"},
    ):
        with pytest.raises(ValidationError):
            ACTION_ADAPTER.validate_python(payload)


# ---------------------------------------------------------------------------
# Search and suggestion boundaries
# ---------------------------------------------------------------------------


def test_search_tool_returns_at_most_three_official_eligible_excerpts(corpus) -> None:
    seen: list[PlannerObservation] = []

    def planner(observation: PlannerObservation) -> PilotAction:
        seen.append(observation)
        if len(seen) == 1:
            return SearchAction(
                query="không chấp hành hiệu lệnh đèn tín hiệu giao thông"
            )
        return SuggestAction(offense=None)

    result = run_agent_discovery(_request(corpus), corpus, None, planner)

    assert len(seen) == 2
    search_result = seen[1].tool_results[0]
    assert isinstance(search_result, SearchToolResult)
    assert search_result.query == ("không chấp hành hiệu lệnh đèn tín hiệu giao thông")
    assert 1 <= len(search_result.results) <= 3
    official_quotes = {
        citation.quote
        for version in corpus.versions
        for citation in version.evidence
        if citation.kind is CitationKind.CONDUCT
    }
    for item in search_result.results:
        assert isinstance(item, SearchResultItem)
        assert item.eligible is True
        assert item.conduct_excerpt in official_quotes
        assert "Phạt tiền" not in item.conduct_excerpt
        assert item.version_id.endswith("@2024-12-01")
        assert item.valid_from <= PRE_DATE < item.valid_until
        assert isinstance(item.score, float)
    assert result.observed_version_ids == [
        item.version_id for item in search_result.results
    ]
    assert all(
        version_id.endswith("@2024-12-01") for version_id in result.observed_version_ids
    )


def test_search_result_never_contains_amount_or_fine_fields(corpus) -> None:
    def planner(observation: PlannerObservation) -> PilotAction:
        if not observation.tool_results:
            return SearchAction(query="mũ bảo hiểm cho người đi mô tô")
        return SuggestAction(offense=None)

    result = run_agent_discovery(_request(corpus), corpus, None, planner)
    payload = result.model_dump(mode="json")
    serialized = json.dumps(payload, ensure_ascii=False)
    assert "fine_min_vnd" not in serialized
    assert "fine_max_vnd" not in serialized
    assert "Phạt tiền" not in serialized


def test_agent_can_choose_any_eligible_observed_offense_without_fixed_tie_rule(
    corpus,
) -> None:
    aliases = _aliases(
        {
            Offense.RED_LIGHT: ["alpha beta"],
            Offense.RIDER_HELMET: ["alpha beta delta"],
        }
    )

    def planner(observation: PlannerObservation) -> PilotAction:
        if not observation.tool_results:
            return SearchAction(query="alpha beta")
        return SuggestAction(offense=Offense.RIDER_HELMET)

    result = run_agent_discovery(
        _request(corpus, query="alpha beta"), corpus, aliases, planner
    )

    assert result.suggested_offense is Offense.RIDER_HELMET
    assert result.reason is None
    assert result.observed_version_ids == [
        "red_light@2024-12-01",
        "rider_helmet@2024-12-01",
    ]
    assert [call.outcome for call in result.tool_calls] == [
        "candidates:2",
        "suggested",
    ]
    assert result.model_calls == 2


def test_suggest_null_is_accepted_without_observations(corpus) -> None:
    planner, state = _scripted(SuggestAction(offense=None))
    result = run_agent_discovery(_request(corpus), corpus, None, planner)

    assert result.suggested_offense is None
    assert result.reason == "agent_no_suggestion"
    assert result.observed_version_ids == []
    assert [(c.action, c.outcome) for c in result.tool_calls] == [
        ("suggest", "no_suggestion")
    ]
    assert result.model_calls == state["calls"] == 1


@pytest.mark.parametrize("offense", [Offense.RED_LIGHT, Offense.WRONG_LANE])
def test_suggest_unobserved_offense_is_rejected(corpus, offense) -> None:
    planner, _ = _scripted(SuggestAction(offense=offense))
    result = run_agent_discovery(_request(corpus), corpus, None, planner)

    assert result.suggested_offense is None
    assert result.reason == "agent_no_suggestion"
    assert [(c.action, c.outcome) for c in result.tool_calls] == [
        ("suggest", "invalid")
    ]


def test_suggest_eligible_observed_offense_works(corpus) -> None:
    planner, state = _scripted(
        SearchAction(query="mũ bảo hiểm cho người đi mô tô"),
        SuggestAction(offense=Offense.RIDER_HELMET),
    )
    result = run_agent_discovery(_request(corpus), corpus, None, planner)

    assert result.suggested_offense is Offense.RIDER_HELMET
    assert result.reason is None
    assert result.observed_version_ids == ["rider_helmet@2024-12-01"]
    assert [(c.action, c.outcome) for c in result.tool_calls] == [
        ("search", "candidates:1"),
        ("suggest", "suggested"),
    ]
    assert result.model_calls == state["calls"] == 2


# ---------------------------------------------------------------------------
# Lookup and lineage boundaries
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "version_id", ["fabricated", "red_light@2025-01-01", "red_light@1999-01-01"]
)
def test_lookup_requires_an_already_observed_id(corpus, version_id) -> None:
    planner, _ = _scripted(
        LookupAction(version_id=version_id),
        SuggestAction(offense=Offense.RED_LIGHT),
    )
    result = run_agent_discovery(_request(corpus), corpus, None, planner)

    assert result.suggested_offense is None
    assert result.reason == "agent_no_suggestion"
    assert result.observed_version_ids == []
    assert [(c.action, c.outcome) for c in result.tool_calls] == [("lookup", "invalid")]


def test_lookup_observed_but_date_ineligible_does_not_justify_suggestion(
    corpus,
) -> None:
    # The pre-epoch search observes only pre IDs. Looking up the post ID is
    # impossible until it is observed; after observing it via follow, its
    # ineligible lookup still cannot add a new suggestable offense.
    planner, _ = _scripted(
        SearchAction(query="không chấp hành hiệu lệnh"),
        FollowVersionAction(version_id="red_light@2024-12-01"),
        LookupAction(version_id="red_light@2025-01-01"),
        SuggestAction(offense=Offense.RED_LIGHT),
    )
    result = run_agent_discovery(_request(corpus), corpus, None, planner)

    assert result.suggested_offense is Offense.RED_LIGHT
    assert result.observed_version_ids == ["red_light@2024-12-01"]
    assert [(c.action, c.outcome) for c in result.tool_calls] == [
        ("search", "candidates:1"),
        ("follow_version", "successor"),
        ("lookup", "ineligible"),
        ("suggest", "suggested"),
    ]
    assert result.model_calls == 4


def test_follow_pre_to_post_is_ineligible_and_not_observed_on_pre_date(
    corpus,
) -> None:
    captured: list[FollowVersionToolResult] = []

    def planner(observation: PlannerObservation) -> PilotAction:
        if not observation.tool_results:
            return SearchAction(query="không chấp hành hiệu lệnh")
        if len(observation.tool_results) == 1:
            return FollowVersionAction(version_id="red_light@2024-12-01")
        follow = observation.tool_results[-1]
        assert isinstance(follow, FollowVersionToolResult)
        captured.append(follow)
        return SuggestAction(offense=None)

    result = run_agent_discovery(_request(corpus), corpus, None, planner)

    assert len(captured) == 1
    follow = captured[0]
    assert follow.source_version_id == "red_light@2024-12-01"
    assert follow.version_id == "red_light@2025-01-01"
    assert follow.direction == "successor"
    assert follow.eligible is False
    assert follow.conduct_excerpt
    assert result.observed_version_ids == ["red_light@2024-12-01"]
    assert [(c.action, c.outcome) for c in result.tool_calls] == [
        ("search", "candidates:1"),
        ("follow_version", "successor"),
        ("suggest", "no_suggestion"),
    ]


def test_follow_post_to_pre_is_ineligible_and_not_observed_on_post_date(
    corpus,
) -> None:
    captured: list[FollowVersionToolResult] = []

    def planner(observation: PlannerObservation) -> PilotAction:
        if not observation.tool_results:
            return SearchAction(query="không chấp hành hiệu lệnh")
        if len(observation.tool_results) == 1:
            return FollowVersionAction(version_id="red_light@2025-01-01")
        follow = observation.tool_results[-1]
        assert isinstance(follow, FollowVersionToolResult)
        captured.append(follow)
        return SuggestAction(offense=None)

    result = run_agent_discovery(
        _request(corpus, incident_date=POST_DATE), corpus, None, planner
    )

    assert len(captured) == 1
    assert captured[0].version_id == "red_light@2024-12-01"
    assert captured[0].direction == "predecessor"
    assert captured[0].eligible is False
    assert result.observed_version_ids == ["red_light@2025-01-01"]


def test_followed_version_alone_never_adds_a_suggestable_offense(corpus) -> None:
    # Synthetic in-memory lineage mutation: the post-epoch red-light row is
    # relabelled wrong_lane. Following into it must not make wrong_lane
    # suggestable, because only eligible search/lookup can do that.
    mutated_versions = [
        version.model_copy(update={"offense": Offense.WRONG_LANE})
        if version.id == "red_light@2025-01-01"
        else version
        for version in corpus.versions
    ]
    mutated = corpus.model_copy(update={"versions": mutated_versions})
    planner, _ = _scripted(
        SearchAction(query="không chấp hành hiệu lệnh"),
        FollowVersionAction(version_id="red_light@2024-12-01"),
        SuggestAction(offense=Offense.WRONG_LANE),
    )

    result = run_agent_discovery(_request(corpus), mutated, None, planner)

    assert result.suggested_offense is None
    assert result.reason == "agent_no_suggestion"
    assert result.observed_version_ids == ["red_light@2024-12-01"]
    assert [(c.action, c.outcome) for c in result.tool_calls][-1] == (
        "suggest",
        "invalid",
    )


def test_follow_without_lineage_target_reports_no_successor(corpus) -> None:
    mutated = corpus.model_copy(
        update={
            "versions": [
                version
                for version in corpus.versions
                if version.id != "red_light@2025-01-01"
            ]
        }
    )
    planner, _ = _scripted(
        SearchAction(query="không chấp hành hiệu lệnh"),
        FollowVersionAction(version_id="red_light@2024-12-01"),
        SuggestAction(offense=None),
    )
    result = run_agent_discovery(_request(corpus), mutated, None, planner)

    assert [(c.action, c.outcome) for c in result.tool_calls] == [
        ("search", "candidates:1"),
        ("follow_version", "no_successor"),
        ("suggest", "no_suggestion"),
    ]


# ---------------------------------------------------------------------------
# Loop limits and invalid planner behavior
# ---------------------------------------------------------------------------


def test_repeated_action_stops_before_second_execution(corpus) -> None:
    planner, state = _scripted(
        SearchAction(query="không chấp hành hiệu lệnh"),
        SearchAction(query="không chấp hành hiệu lệnh"),
        SuggestAction(offense=Offense.RED_LIGHT),
    )
    result = run_agent_discovery(_request(corpus), corpus, None, planner)

    assert result.suggested_offense is None
    assert result.reason == "agent_no_suggestion"
    assert [(c.action, c.outcome) for c in result.tool_calls] == [
        ("search", "candidates:1"),
        ("search", "repeated"),
    ]
    assert state["calls"] == 2


def test_fourth_tool_action_is_not_executed_after_three_tools(corpus) -> None:
    observations: list[PlannerObservation] = []

    def planner(observation: PlannerObservation) -> PilotAction:
        observations.append(observation)
        queries = [
            "không chấp hành hiệu lệnh",
            "hiệu lệnh của đèn",
            "hiệu lệnh của người",
            "đèn tín hiệu của người",
        ]
        index = len(observations) - 1
        return SearchAction(query=queries[index])

    result = run_agent_discovery(_request(corpus), corpus, None, planner)

    assert result.reason == "agent_no_suggestion"
    assert len(observations) == 4
    assert len(observations[3].tool_results) == 3
    assert [(c.action, c.outcome) for c in result.tool_calls] == [
        ("search", "candidates:1"),
        ("search", "candidates:1"),
        ("search", "candidates:1"),
        ("search", "cap_reached"),
    ]
    assert result.model_calls == 4


def test_three_tools_then_final_suggestion_is_allowed(corpus) -> None:
    planner, state = _scripted(
        SearchAction(query="không chấp hành hiệu lệnh"),
        SearchAction(query="hiệu lệnh của đèn"),
        SearchAction(query="hiệu lệnh của người"),
        SuggestAction(offense=Offense.RED_LIGHT),
    )
    result = run_agent_discovery(_request(corpus), corpus, None, planner)

    assert result.suggested_offense is Offense.RED_LIGHT
    assert result.reason is None
    assert [call.action for call in result.tool_calls] == [
        "search",
        "search",
        "search",
        "suggest",
    ]
    assert result.model_calls == state["calls"] == 4


def test_invalid_planner_action_stops_without_suggestion(corpus) -> None:
    planner, state = _scripted(InvalidPlannerAction("bad json"))
    result = run_agent_discovery(_request(corpus), corpus, None, planner)

    assert result.suggested_offense is None
    assert result.reason == "agent_no_suggestion"
    assert [(c.action, c.outcome) for c in result.tool_calls] == [
        ("invalid", "invalid_action")
    ]
    assert result.model_calls == state["calls"] == 1


def test_non_action_planner_return_stops_without_suggestion(corpus) -> None:
    def planner(_observation: PlannerObservation):
        return {"action": "search", "query": "raw dict"}

    result = run_agent_discovery(_request(corpus), corpus, None, planner)

    assert result.reason == "agent_no_suggestion"
    assert [(c.action, c.outcome) for c in result.tool_calls] == [
        ("invalid", "invalid_action")
    ]


def test_agent_unavailable_propagates_and_fixed_mode_still_works(corpus) -> None:
    def unavailable(_observation: PlannerObservation) -> PilotAction:
        raise PilotAgentUnavailable()

    with pytest.raises(PilotAgentUnavailable):
        answer_pilot(_request(corpus), corpus, None, planner=unavailable)

    fixed = answer_pilot(
        _request(corpus, mode="fixed"), corpus, None, planner=unavailable
    )
    assert fixed.status == "needs_clarification"
    assert fixed.reason == "missing_offense"


def test_unexpected_planner_error_is_generic_unavailable(corpus) -> None:
    def broken(_observation: PlannerObservation) -> PilotAction:
        raise RuntimeError("secret raw failure detail")

    with pytest.raises(PilotAgentUnavailable) as caught:
        run_agent_discovery(_request(corpus), corpus, None, broken)
    assert str(caught.value) == "Pilot agent unavailable"
    assert "secret" not in str(caught.value)


def test_direct_agent_discovery_requires_a_date(corpus) -> None:
    planner, _ = _scripted(SuggestAction(offense=None))
    with pytest.raises(ValueError):
        run_agent_discovery(_request(corpus, incident_date=None), corpus, None, planner)


# ---------------------------------------------------------------------------
# Shared gate integration
# ---------------------------------------------------------------------------


def test_agent_suggestion_requires_user_confirmation_before_answer(corpus) -> None:
    planner, _ = _scripted(
        SearchAction(query="không chấp hành hiệu lệnh"),
        SuggestAction(offense=Offense.RED_LIGHT),
    )
    request = _request(corpus)
    suggestion = answer_pilot(request, corpus, None, planner=planner)

    _no_answer(suggestion)
    assert suggestion.reason == "missing_offense"
    assert suggestion.missing_field == "offense"
    assert suggestion.suggested_offense is Offense.RED_LIGHT
    assert suggestion.observed_version_ids == ["red_light@2024-12-01"]
    assert [call.action for call in suggestion.tool_calls] == [
        "search",
        "suggest",
    ]

    def forbidden(_observation: PlannerObservation) -> PilotAction:
        raise AssertionError("confirmed facts must not call the planner")

    answered = answer_pilot(
        _request(
            corpus,
            offense=Offense.RED_LIGHT,
            incident_date=PRE_DATE,
            mode="agent",
        ),
        corpus,
        None,
        planner=forbidden,
    )
    assert answered.status == "answered"
    assert answered.reason == "verified"
    assert answered.version_id == "red_light@2024-12-01"
    assert (answered.fine_min_vnd, answered.fine_max_vnd) == (600000, 1000000)
    assert answered.sources
    assert answered.tool_calls == []


def test_unconfirmed_offense_is_resolved_before_ordinary_conduct(corpus) -> None:
    planner, _ = _scripted(
        SearchAction(query="không chấp hành hiệu lệnh"),
        SuggestAction(offense=Offense.RED_LIGHT),
    )
    request = _request(
        corpus,
        profile=_profile(ordinary_conduct=None),
        offense=None,
        mode="agent",
    )
    result = answer_pilot(request, corpus, None, planner=planner)

    _no_answer(result)
    assert result.reason == "missing_offense"
    assert result.missing_field == "offense"
    assert result.suggested_offense is Offense.RED_LIGHT


def test_confirmed_agent_request_never_calls_planner(corpus) -> None:
    def forbidden(_observation: PlannerObservation) -> PilotAction:
        raise AssertionError("planner must not be called for a confirmed offense")

    result = answer_pilot(
        _request(corpus, offense=Offense.RED_LIGHT, mode="agent"),
        corpus,
        None,
        planner=forbidden,
    )
    assert result.status == "answered"
    assert result.reason == "verified"
    assert result.tool_calls == []


# ---------------------------------------------------------------------------
# Local planner configuration and transport security
# ---------------------------------------------------------------------------


def _local_env(
    monkeypatch,
    base_url: str | None,
    *,
    provider: str | None = "local",
    model: str | None = "local-model",
    api_key: str | None = None,
) -> None:
    for name in ("OPENAI_API_BASE", "LLM_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    if provider is None:
        monkeypatch.delenv("LLM_PROVIDER", raising=False)
    else:
        monkeypatch.setenv("LLM_PROVIDER", provider)
    if base_url is None:
        monkeypatch.delenv("LLM_BASE_URL", raising=False)
    else:
        monkeypatch.setenv("LLM_BASE_URL", base_url)
    if model is None:
        monkeypatch.delenv("LLM_MODEL", raising=False)
    else:
        monkeypatch.setenv("LLM_MODEL", model)
    if api_key is not None:
        monkeypatch.setenv("LLM_API_KEY", api_key)


def test_local_planner_accepts_literal_loopback(monkeypatch) -> None:
    _local_env(monkeypatch, "http://127.0.0.1:8123/v1", provider="  LOCAL ")
    planner = make_local_planner()
    assert callable(planner)


def test_local_planner_requires_explicit_llm_base_url(monkeypatch) -> None:
    _local_env(monkeypatch, None)
    monkeypatch.setenv("OPENAI_API_BASE", "http://127.0.0.1:8123/v1")

    with pytest.raises(PilotAgentUnavailable):
        make_local_planner()


@pytest.mark.parametrize(
    "base_url",
    [
        "https://127.0.0.1:8000/v1",
        "http://localhost:8000/v1",
        "http://127.0.0.2:8000/v1",
        "http://[::1]:8000/v1",
        "http://127.0.0.1/v1",
        "http://127.0.0.1:8000",
        "http://127.0.0.1:8000/v2",
        "http://127.0.0.1:8000/v1/extra",
        "http://user:pass@127.0.0.1:8000/v1",
        "http://127.0.0.1:8000/v1?key=value",
        "http://127.0.0.1:8000/v1#fragment",
        "http://example.com:8000/v1",
        "http://127.0.0.1:notaport/v1",
    ],
)
def test_local_planner_rejects_non_loopback_endpoints(monkeypatch, base_url) -> None:
    _local_env(monkeypatch, base_url)
    with pytest.raises(ConfigurationError) as caught:
        make_local_planner()
    assert str(caught.value) == (
        "LLM_BASE_URL must be literal loopback http://127.0.0.1:<port>/v1"
    )
    assert base_url not in str(caught.value)


def test_local_planner_rejects_non_local_provider(monkeypatch) -> None:
    _local_env(monkeypatch, "http://127.0.0.1:8123/v1", provider="openrouter")
    with pytest.raises(ConfigurationError):
        make_local_planner()


@pytest.mark.parametrize(
    "provider,base_url,model",
    [
        (None, "http://127.0.0.1:8123/v1", "local-model"),
        ("local", None, "local-model"),
        ("local", "http://127.0.0.1:8123/v1", None),
    ],
)
def test_missing_local_configuration_is_unavailable(
    monkeypatch, provider, base_url, model
) -> None:
    _local_env(monkeypatch, base_url, provider=provider, model=model)
    with pytest.raises(PilotAgentUnavailable):
        make_local_planner()


class _FakeResponse:
    def __init__(
        self,
        status_code: int = 200,
        payload: object = None,
        *,
        json_error: Exception | None = None,
    ) -> None:
        self.status_code = status_code
        self._payload = payload
        self._json_error = json_error

    def json(self) -> object:
        if self._json_error is not None:
            raise self._json_error
        return self._payload


class _FakeSession:
    def __init__(self, response: _FakeResponse | Exception) -> None:
        self.trust_env = True
        self._response = response
        self.calls: list[tuple[str, dict]] = []
        self.mounts: list[tuple[str, object]] = []

    def mount(self, prefix: str, adapter: object) -> None:
        self.mounts.append((prefix, adapter))

    def post(self, url: str, **kwargs):
        self.calls.append((url, kwargs))
        if isinstance(self._response, Exception):
            raise self._response
        return self._response


def _install_fake_session(monkeypatch, response: _FakeResponse | Exception):
    fake = _FakeSession(response)
    monkeypatch.setattr(agent_module.requests, "Session", lambda: fake)
    return fake


def _action_response(action: dict) -> _FakeResponse:
    return _FakeResponse(
        200,
        {"choices": [{"message": {"content": json.dumps(action)}}]},
    )


def _observation() -> PlannerObservation:
    return PlannerObservation(query="đèn đỏ", incident_date=PRE_DATE)


def test_local_transport_request_shape_and_hardening(monkeypatch) -> None:
    _local_env(
        monkeypatch,
        "http://127.0.0.1:8123/v1/",
        model="local-model",
    )
    fake = _install_fake_session(
        monkeypatch,
        _action_response({"action": "suggest", "offense": None}),
    )
    planner = make_local_planner()
    observation = _observation()

    action = planner(observation)

    assert isinstance(action, SuggestAction)
    assert action.offense is None
    assert fake.trust_env is False
    assert [prefix for prefix, _ in fake.mounts] == ["http://", "https://"]
    for _, adapter in fake.mounts:
        assert getattr(adapter, "max_retries").total == 0

    assert len(fake.calls) == 1
    url, kwargs = fake.calls[0]
    assert url == "http://127.0.0.1:8123/v1/chat/completions"
    assert kwargs["timeout"] == 6
    assert kwargs["allow_redirects"] is False
    assert "Authorization" not in kwargs["headers"]

    body = kwargs["json"]
    assert body["model"] == "local-model"
    assert body["temperature"] == 0
    assert body["max_tokens"] == 256
    assert len(body["messages"]) == 2
    assert body["messages"][0] == {
        "role": "system",
        "content": PILOT_AGENT_SYSTEM_PROMPT,
    }
    assert body["messages"][1] == {
        "role": "user",
        "content": observation.model_dump_json(),
    }
    assert PILOT_AGENT_PROMPT_VERSION == "pilot-agent-v1"
    assert PILOT_AGENT_PROMPT_VERSION in body["messages"][0]["content"]
    assert "no markdown" in body["messages"][0]["content"]


def test_local_transport_sends_authorization_only_for_real_key(monkeypatch) -> None:
    _local_env(
        monkeypatch,
        "http://127.0.0.1:8123/v1",
        api_key="secret-local-key",
    )
    fake = _install_fake_session(
        monkeypatch,
        _action_response({"action": "suggest", "offense": "red_light"}),
    )
    make_local_planner()(_observation())

    headers = fake.calls[0][1]["headers"]
    assert headers["Authorization"] == "Bearer secret-local-key"
    assert "secret-local-key" not in fake.calls[0][0]
    assert "secret-local-key" not in json.dumps(fake.calls[0][1]["json"])


@pytest.mark.parametrize(
    "response",
    [
        _FakeResponse(302, {"choices": [{"message": {"content": "{}"}}]}),
        _FakeResponse(500, {"error": "raw provider detail"}),
        _FakeResponse(200, ["not", "an", "object"]),
        _FakeResponse(200, {"choices": []}),
        _FakeResponse(200, {"choices": [{"message": {}}]}),
        _FakeResponse(200, {"choices": [{"message": {"content": 42}}]}),
        _FakeResponse(200, json_error=ValueError("bad json")),
    ],
)
def test_transport_failures_are_generic_unavailable(monkeypatch, response) -> None:
    _local_env(monkeypatch, "http://127.0.0.1:8123/v1")
    fake = _install_fake_session(monkeypatch, response)
    planner = make_local_planner()

    with pytest.raises(PilotAgentUnavailable) as caught:
        planner(_observation())
    assert str(caught.value) == "Pilot agent unavailable"
    assert "raw provider detail" not in str(caught.value)
    # A redirect response is never followed: exactly one POST is made.
    assert len(fake.calls) == 1
    assert fake.calls[0][1]["allow_redirects"] is False


def test_transport_request_exception_is_unavailable(monkeypatch) -> None:
    _local_env(monkeypatch, "http://127.0.0.1:8123/v1")
    _install_fake_session(monkeypatch, requests.ConnectionError("raw socket detail"))
    planner = make_local_planner()

    with pytest.raises(PilotAgentUnavailable) as caught:
        planner(_observation())
    assert str(caught.value) == "Pilot agent unavailable"
    assert "raw socket detail" not in str(caught.value)


@pytest.mark.parametrize(
    "content",
    [
        "",
        '```json\n{"action":"suggest","offense":null}\n```',
        '{"action":"suggest","offense":null} trailing',
        '{"action":"suggest","offense":null}{"action":"suggest","offense":null}',
        '{"action":"unknown"}',
        '{"action":"search","query":"x","extra":1}',
    ],
)
def test_malformed_action_content_is_invalid_not_unavailable(
    monkeypatch, content
) -> None:
    _local_env(monkeypatch, "http://127.0.0.1:8123/v1")
    _install_fake_session(
        monkeypatch,
        _FakeResponse(200, {"choices": [{"message": {"content": content}}]}),
    )
    planner = make_local_planner()

    with pytest.raises(InvalidPlannerAction):
        planner(_observation())


def test_valid_action_content_is_parsed_with_discriminated_union(
    monkeypatch,
) -> None:
    _local_env(monkeypatch, "http://127.0.0.1:8123/v1")
    _install_fake_session(
        monkeypatch,
        _action_response({"action": "lookup", "version_id": " red_light@2024-12-01 "}),
    )
    action = make_local_planner()(_observation())
    assert isinstance(action, LookupAction)
    assert action.version_id == "red_light@2024-12-01"
