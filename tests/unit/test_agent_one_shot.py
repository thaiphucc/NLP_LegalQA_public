from __future__ import annotations

import copy
import json
from typing import Any

import pytest

from legal_scraper.research_agent.contracts import (
    AbstainAction,
    AskClarificationAction,
    Candidate,
    Claim,
    Evidence,
    Observation,
    ReadProvisionAction,
    SearchProvisionsAction,
    SubmitAnswerAction,
)
from legal_scraper.research_agent.loop import (
    AgentLimits,
    AgentTimeoutError,
)
from legal_scraper.research_agent.metrics import RunMetrics
from legal_scraper.research_agent.one_shot import run_one_shot
from legal_scraper.research_agent.opencode_go import ModelTurn

RUN_ID = "0123abcd"
ARTICLE_UID = "100/2019/NĐ-CP::article::6"
CLAUSE_UID = "100/2019/NĐ-CP::article::6::clause::1"
DEFAULT_CLAIM_TEXT = "Điều 6 quy định mức phạt tiền là 1.000.000 đồng."
DEFAULT_QUOTE = "Điều 6 quy định mức phạt tiền là 1.000.000 đồng."


def candidate(index: int, *, uid: str = ARTICLE_UID) -> Candidate:
    return Candidate(
        candidate_id=f"cand_{RUN_ID}_{index}",
        uid=uid,
        label="Article",
        uid_formatted="Điều 6 100/2019/NĐ-CP",
        title="Điều 6",
        excerpt="Điều 6 xem trước.",
    )


def evidence(
    index: int,
    *,
    uid: str = ARTICLE_UID,
    label: str = "Article",
    quote: str = DEFAULT_QUOTE,
) -> Evidence:
    return Evidence(
        evidence_id=f"ev_{RUN_ID}_{index}",
        uid=uid,
        label=label,
        uid_formatted="Điều 6 100/2019/NĐ-CP",
        quote=quote,
        document_number=uid.split("::")[0],
    )


def claim(text: str = DEFAULT_CLAIM_TEXT, *evidence_ids: str) -> Claim:
    return Claim(text=text, evidence_ids=list(evidence_ids))


def search_observation(candidate_count: int = 5) -> Observation:
    return Observation(
        step=0,
        action="search_provisions",
        code="ok",
        candidates=[candidate(index) for index in range(1, candidate_count + 1)],
    )


def read_observation(
    ref: str,
    *,
    items: list[Evidence],
    uid: str = ARTICLE_UID,
) -> Observation:
    index = ref.rsplit("_", 1)[-1]
    return Observation(
        step=0,
        action="read_provision",
        code="ok",
        candidates=[candidate(int(index))],
        evidence=items,
        provision_uid=uid,
    )


class FakeOneShotTools:
    def __init__(
        self,
        search: Observation | None = None,
        *,
        reads: dict[str, Observation] | None = None,
        clock: Any = None,
        clock_advance: float = 0.0,
    ) -> None:
        self.search = search if search is not None else search_observation()
        self.reads = dict(reads or {})
        self.executed: list[tuple[Any, int]] = []
        self.clock = clock
        self.clock_advance = clock_advance

    def execute(self, action: Any, *, step: int = 0) -> Observation:
        self.executed.append((action, step))
        if self.clock is not None and self.clock_advance:
            self.clock.now += self.clock_advance
        if isinstance(action, SearchProvisionsAction):
            return self.search.model_copy(update={"step": step})
        if isinstance(action, ReadProvisionAction):
            observation = self.reads.get(action.ref)
            if observation is not None:
                return observation.model_copy(update={"step": step})
            return Observation(step=step, action=action.action, code="ok")
        raise AssertionError(f"Unexpected action: {action!r}")


class FakeOneShotModel:
    def __init__(self, turns: list[Any]) -> None:
        self.turns = list(turns)
        self.calls: list[dict[str, Any]] = []

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        session_id: str,
        max_tokens: int,
        timeout_seconds: float,
        temperature: float = 0,
    ) -> ModelTurn:
        call = {
            "messages": copy.deepcopy(messages),
            "tools": copy.deepcopy(tools),
            "session_id": session_id,
            "max_tokens": max_tokens,
            "timeout_seconds": timeout_seconds,
            "temperature": temperature,
        }
        self.calls.append(call)
        if not self.turns:
            raise AssertionError("Unexpected extra model call")
        entry = self.turns.pop(0)
        if isinstance(entry, BaseException):
            raise entry
        if callable(entry):
            return entry(call)
        return entry


def research_turn(action: Any, *, call_id: str = "call_1") -> ModelTurn:
    arguments = action.model_dump(mode="json")
    arguments.pop("action", None)
    arguments_json = json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))
    return ModelTurn(
        assistant_message={
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": action.action, "arguments": arguments_json},
                }
            ],
        },
        action=action,
        arguments=arguments_json,
        input_tokens=10,
        output_tokens=5,
    )


def verification_turn(
    verdict: str = "supported",
    evidence_ids: tuple[str, ...] = (f"ev_{RUN_ID}_1",),
) -> ModelTurn:
    return ModelTurn(
        assistant_message={
            "role": "assistant",
            "content": json.dumps(
                {"verdict": verdict, "evidence_ids": list(evidence_ids)},
                ensure_ascii=False,
                separators=(",", ":"),
            ),
        },
        action=None,
        arguments=None,
        input_tokens=7,
        output_tokens=3,
    )


class MutableClock:
    def __init__(self, now: float = 100.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def test_one_shot_runs_one_hybrid_search_and_at_most_three_reads() -> None:
    items = [evidence(1)]
    reads = {
        f"cand_{RUN_ID}_{index}": read_observation(
            f"cand_{RUN_ID}_{index}", items=items
        )
        for index in range(1, 6)
    }
    tools = FakeOneShotTools(reads=reads)
    model = FakeOneShotModel(
        [research_turn(AskClarificationAction(question="Bạn cần gì?"))]
    )
    metrics = RunMetrics()

    result = run_one_shot(
        "Điều 6 quy định gì?",
        model,
        tools,
        AgentLimits(clock=MutableClock(100.0)),
        session_id="ses_one_shot",
        metrics=metrics,
        deadline_at=1000.0,
    )

    assert result.status == "clarification"
    assert result.stop_reason == "clarification_requested"
    assert result.strategy == "agent"
    actions = [action for action, _ in tools.executed]
    assert isinstance(actions[0], SearchProvisionsAction)
    assert actions[0].mode == "hybrid"
    assert len(actions) == 4
    assert all(isinstance(action, ReadProvisionAction) for action in actions[1:])
    assert [action.ref for action in actions[1:]] == [
        f"cand_{RUN_ID}_1",
        f"cand_{RUN_ID}_2",
        f"cand_{RUN_ID}_3",
    ]
    assert len(model.calls) == 1
    snapshot = metrics.snapshot()
    assert snapshot["model_started"] == 1
    assert snapshot["model_completed"] == 1
    assert snapshot["tool_started"] == 4
    assert snapshot["tool_completed"] == 4
    assert snapshot["phases"]["search"]["started"] == 1
    assert snapshot["phases"]["read"]["started"] == 3
    assert snapshot["phases"]["finish"]["last_code"] == "clarification_requested"


def test_one_shot_uses_terminal_only_schema_and_exact_subsecond_deadline() -> None:
    clock = MutableClock(100.0)
    tools = FakeOneShotTools(clock=clock)
    model = FakeOneShotModel(
        [research_turn(AskClarificationAction(question="Bạn cần gì?"))]
    )
    metrics = RunMetrics()

    run_one_shot(
        "Điều 6 quy định gì?",
        model,
        tools,
        AgentLimits(clock=clock),
        session_id="ses_one_shot",
        metrics=metrics,
        deadline_at=100.25,
    )

    offered_names = [item["function"]["name"] for item in model.calls[0]["tools"]]
    assert offered_names == ["ask_clarification", "abstain", "submit_answer"]
    assert model.calls[0]["timeout_seconds"] == pytest.approx(0.25)
    assert model.calls[0]["timeout_seconds"] < 1.0


def test_one_shot_recomputes_remaining_time_after_tool_waits() -> None:
    clock = MutableClock(100.0)
    tools = FakeOneShotTools(clock=clock, clock_advance=0.5)
    model = FakeOneShotModel(
        [research_turn(AskClarificationAction(question="Bạn cần gì?"))]
    )
    metrics = RunMetrics()

    run_one_shot(
        "Điều 6 quy định gì?",
        model,
        tools,
        AgentLimits(clock=clock),
        session_id="ses_one_shot",
        metrics=metrics,
        deadline_at=103.0,
    )

    # one search + one read consumed 1.0s of the 2.0s budget
    assert model.calls[0]["timeout_seconds"] == pytest.approx(1.0)


def test_one_shot_expired_deadline_times_out_before_tools_and_model() -> None:
    clock = MutableClock(100.0)
    tools = FakeOneShotTools(clock=clock)
    model = FakeOneShotModel([])
    metrics = RunMetrics()

    with pytest.raises(AgentTimeoutError):
        run_one_shot(
            "Điều 6 quy định gì?",
            model,
            tools,
            AgentLimits(clock=clock),
            session_id="ses_one_shot",
            metrics=metrics,
            deadline_at=99.5,
        )

    assert tools.executed == []
    assert model.calls == []


def test_one_shot_clarification_and_abstain_terminal_actions() -> None:
    for action, expected_status, expected_stop in (
        (
            AskClarificationAction(question="Bạn đi xe loại nào?"),
            "clarification",
            "clarification_requested",
        ),
        (
            AbstainAction(missing=["không đủ căn cứ"]),
            "abstained",
            "abstained",
        ),
    ):
        tools = FakeOneShotTools(
            search=Observation(
                step=0,
                action="search_provisions",
                code="no_results",
            ),
            reads={},
        )
        model = FakeOneShotModel([research_turn(action)])
        metrics = RunMetrics()
        result = run_one_shot(
            "Điều 6 quy định gì?",
            model,
            tools,
            AgentLimits(clock=MutableClock(100.0)),
            session_id="ses_one_shot",
            metrics=metrics,
            deadline_at=1000.0,
        )
        assert result.status == expected_status
        assert result.stop_reason == expected_stop
        assert result.claims == []
        assert result.evidence == []
        assert len(model.calls) == 1
        assert result.usage.model_calls == 1


def test_one_shot_omitted_evidence_is_not_shown_or_citable() -> None:
    visible_evidence = evidence(1)
    hidden_quote = "Điều 6 quy định mức phạt tiền là 9.999.000 đồng. " * 80
    hidden_evidence = evidence(
        2,
        uid="100/2019/NĐ-CP::article::7",
        quote=hidden_quote,
    )
    ref = f"cand_{RUN_ID}_1"
    tools = FakeOneShotTools(
        search_observation(1),
        reads={ref: read_observation(ref, items=[visible_evidence, hidden_evidence])},
    )
    model = FakeOneShotModel(
        [
            research_turn(
                SubmitAnswerAction(
                    claims=[claim(DEFAULT_CLAIM_TEXT, hidden_evidence.evidence_id)]
                )
            )
        ]
    )
    metrics = RunMetrics()

    result = run_one_shot(
        "Điều 6 quy định gì?",
        model,
        tools,
        AgentLimits(
            max_observation_chars=900,
            clock=MutableClock(100.0),
        ),
        session_id="ses_one_shot",
        metrics=metrics,
        deadline_at=1000.0,
    )

    message_text = model.calls[0]["messages"][-1]["content"]
    assert hidden_evidence.evidence_id not in message_text
    assert hidden_quote[:40] not in message_text
    assert result.status == "abstained"
    assert result.stop_reason == "validation_failed"
    assert result.claims == []
    assert result.evidence == []
    assert len(model.calls) == 1
    snapshot = metrics.snapshot()
    assert snapshot["claims_submitted"] == 1
    assert snapshot["claims_emitted"] == 0
    assert snapshot["uids"]["emitted"] == []
    assert hidden_evidence.uid not in snapshot["uids"]["visible"]


def test_one_shot_supported_subset_controls_public_sources() -> None:
    evidence_one = evidence(1)
    evidence_two = evidence(
        2,
        uid=CLAUSE_UID,
        label="Clause",
        quote="Khoản 1 Điều 6 quy định mức phạt tiền là 1.000.000 đồng.",
    )
    ref = f"cand_{RUN_ID}_1"
    tools = FakeOneShotTools(
        search_observation(1),
        reads={ref: read_observation(ref, items=[evidence_one, evidence_two])},
    )
    submitted_claim = claim(
        DEFAULT_CLAIM_TEXT,
        evidence_one.evidence_id,
        evidence_two.evidence_id,
    )
    model = FakeOneShotModel(
        [
            research_turn(SubmitAnswerAction(claims=[submitted_claim])),
            verification_turn("supported", (evidence_one.evidence_id,)),
        ]
    )
    metrics = RunMetrics()

    result = run_one_shot(
        "Điều 6 quy định gì?",
        model,
        tools,
        AgentLimits(clock=MutableClock(100.0)),
        session_id="ses_one_shot",
        metrics=metrics,
        deadline_at=1000.0,
    )

    assert result.status == "answered"
    assert result.stop_reason == "submitted"
    assert len(result.claims) == 1
    assert result.claims[0].evidence_ids == [evidence_one.evidence_id]
    assert [item.evidence_id for item in result.evidence] == [evidence_one.evidence_id]
    assert len(model.calls) == 2
    assert model.calls[1]["tools"] is None
    snapshot = metrics.snapshot()
    assert snapshot["uids"]["emitted"] == [evidence_one.uid]
    assert snapshot["uids"]["supported"] == [evidence_one.uid]
    assert evidence_two.uid not in snapshot["uids"]["emitted"]
    assert snapshot["claims_emitted"] == 1


def test_one_shot_subset_loses_required_amount_and_abstains() -> None:
    partial_quote = evidence(1, quote="Điều 6 quy định mức phạt tiền.")
    amount_quote = evidence(
        2,
        quote="Mức phạt tiền là 1.000.000 đồng.",
    )
    ref = f"cand_{RUN_ID}_1"
    tools = FakeOneShotTools(
        search_observation(1),
        reads={ref: read_observation(ref, items=[partial_quote, amount_quote])},
    )
    submitted_claim = claim(
        DEFAULT_CLAIM_TEXT,
        partial_quote.evidence_id,
        amount_quote.evidence_id,
    )
    model = FakeOneShotModel(
        [
            research_turn(SubmitAnswerAction(claims=[submitted_claim])),
            verification_turn("supported", (partial_quote.evidence_id,)),
        ]
    )
    metrics = RunMetrics()

    result = run_one_shot(
        "Điều 6 quy định gì?",
        model,
        tools,
        AgentLimits(clock=MutableClock(100.0)),
        session_id="ses_one_shot",
        metrics=metrics,
        deadline_at=1000.0,
    )

    assert result.status == "abstained"
    assert result.stop_reason == "verification_failed"
    assert result.claims == []
    assert result.evidence == []
    assert len(model.calls) == 2
    snapshot = metrics.snapshot()
    assert snapshot["claims_submitted"] == 1
    assert snapshot["claims_emitted"] == 0
    assert snapshot["claims_supported"] == 0
    assert snapshot["submissions"] == [
        {
            "submission_index": 0,
            "claim_index": 0,
            "hard_codes": ["amount_mismatch"],
            "semantic_outcome": "hard_failed",
            "reused": False,
            "emitted": False,
        }
    ]
    assert snapshot["uids"]["emitted"] == []


def test_one_shot_never_calls_amendment_or_locate_tools() -> None:
    visible_evidence = evidence(1)
    ref = f"cand_{RUN_ID}_1"
    tools = FakeOneShotTools(
        search_observation(1),
        reads={ref: read_observation(ref, items=[visible_evidence])},
    )
    model = FakeOneShotModel(
        [research_turn(AskClarificationAction(question="Bạn cần gì?"))]
    )
    metrics = RunMetrics()

    result = run_one_shot(
        "Điều 6 quy định gì?",
        model,
        tools,
        AgentLimits(clock=MutableClock(100.0)),
        session_id="ses_one_shot",
        metrics=metrics,
        deadline_at=1000.0,
    )

    assert result.status == "clarification"
    assert [action.action for action, _ in tools.executed] == [
        "search_provisions",
        "read_provision",
    ]
    assert len(result.trace) >= 1
    assert all(
        event.tool not in {"follow_amendments", "locate_provision"}
        for event in result.trace
        if event.event == "tool"
    )


def test_one_shot_preserves_all_read_roots_before_descendants() -> None:
    roots: list[Evidence] = []
    descendants: list[Evidence] = []
    reads: dict[str, Observation] = {}
    for offset, (article, amount) in enumerate(
        (("6", "1.000.000"), ("7", "2.000.000"), ("8", "3.000.000"))
    ):
        root_uid = f"100/2019/NĐ-CP::article::{article}"
        clause_uid = f"{root_uid}::clause::1"
        root_item = evidence(
            offset * 2 + 1,
            uid=root_uid,
            label="Article",
            quote=f"Điều {article} quy định mức phạt tiền là {amount} đồng.",
        )
        descendant_item = evidence(
            offset * 2 + 2,
            uid=clause_uid,
            label="Clause",
            quote=f"Khoản 1 Điều {article} mô tả chi tiết. " * 12,
        )
        roots.append(root_item)
        descendants.append(descendant_item)
        ref = f"cand_{RUN_ID}_{offset + 1}"
        reads[ref] = read_observation(
            ref,
            items=[root_item, descendant_item],
            uid=root_uid,
        )
    tools = FakeOneShotTools(
        search_observation(3),
        reads=reads,
    )
    claim_seven = claim(
        "Điều 7 quy định mức phạt tiền là 2.000.000 đồng.",
        roots[1].evidence_id,
    )
    claim_eight = claim(
        "Điều 8 quy định mức phạt tiền là 3.000.000 đồng.",
        roots[2].evidence_id,
    )
    model = FakeOneShotModel(
        [
            research_turn(
                SubmitAnswerAction(claims=[claim_seven, claim_eight]),
                call_id="call_submit",
            ),
            verification_turn("supported", (roots[1].evidence_id,)),
            verification_turn("supported", (roots[2].evidence_id,)),
        ]
    )
    limits = AgentLimits(
        max_observation_chars=1400,
        clock=MutableClock(100.0),
    )
    metrics = RunMetrics()

    result = run_one_shot(
        "Điều 7 và Điều 8 quy định gì?",
        model,
        tools,
        limits,
        session_id="ses_one_shot",
        metrics=metrics,
        deadline_at=1000.0,
    )

    user_content = model.calls[0]["messages"][-1]["content"]
    assert len(user_content) <= limits.max_observation_chars
    assert roots[1].evidence_id in user_content
    assert roots[2].evidence_id in user_content
    assert roots[1].quote in user_content
    assert roots[2].quote in user_content
    assert descendants[2].evidence_id not in user_content
    assert result.status == "answered"
    assert [item.evidence_id for item in result.evidence] == [
        roots[1].evidence_id,
        roots[2].evidence_id,
    ]
    snapshot = metrics.snapshot()
    assert set(snapshot["uids"]["visible"]) >= {
        roots[1].uid,
        roots[2].uid,
    }
