"""Shared fixed-source one-shot runner over visible-only observations."""

from __future__ import annotations

import json
from typing import Any

from legal_scraper.research_agent import loop as loop_module
from legal_scraper.research_agent.contracts import (
    AbstainAction,
    AgentResult,
    AskClarificationAction,
    Observation,
    ReadProvisionAction,
    SearchProvisionsAction,
    SubmitAnswerAction,
    tool_definitions,
)
from legal_scraper.research_agent.graph_tools import (
    GraphToolError,
    GraphUnavailableError,
)
from legal_scraper.research_agent.loop import (
    AgentLimits,
    AgentTimeoutError,
    ResearchModel,
    ResearchTools,
)
from legal_scraper.research_agent.metrics import RunMetrics
from legal_scraper.research_agent.observations import RenderedObservation
from legal_scraper.research_agent.opencode_go import ProviderError

_TERMINAL_TOOL_NAMES = frozenset({"ask_clarification", "abstain", "submit_answer"})
_ONE_SHOT_SYSTEM_PROMPT = (
    "Bạn là trợ lý pháp luật giao thông Việt Nam. Chỉ dùng các evidence_id "
    "được cung cấp. Gọi đúng một công cụ kết thúc: submit_answer nếu đủ căn "
    "cứ, ask_clarification nếu thiếu dữ kiện, abstain nếu không thể kết luận. "
    "Không bịa nguồn hoặc số liệu."
)


def _execute_fixed_tool(
    state: loop_module._RunState,
    action: SearchProvisionsAction | ReadProvisionAction,
    *,
    phase: str,
    tool: str,
) -> Observation:
    started_at = state.limits.clock()
    remaining_seconds = loop_module._ensure_time(state, started_at)
    state.tool_calls += 1
    step = state.tool_calls
    span_id = loop_module._metric_start(state, phase, tool=tool)
    try:
        observation = loop_module._execute_tool_with_deadline(
            state,
            action,
            step=step,
            timeout_seconds=remaining_seconds,
        )
    except AgentTimeoutError:
        raise
    except GraphUnavailableError:
        loop_module._metric_end(state, span_id, code="graph_unavailable")
        raise
    except GraphToolError as exc:
        observation = Observation(step=step, action=action.action, code=exc.code)
    except BaseException:
        loop_module._metric_end(state, span_id, code="error")
        raise
    result_code = loop_module._safe_result_code(observation.code)
    if span_id is not None:
        loop_module._metric_end(
            state,
            span_id,
            code=result_code,
            **loop_module._tool_metrics_fields(state, action, observation),
        )
    tool_end = state.limits.clock()
    loop_module._ensure_time(state, tool_end)
    state.append_trace(
        "tool",
        action.action,
        result_code,
        tool=action.action,
        uid=loop_module._observation_uid(observation),
        candidate_count=len(observation.candidates),
        elapsed_ms=loop_module._elapsed_ms(started_at, tool_end),
    )
    return observation


def _question_prefix(question: str) -> str:
    return (
        '{"question":'
        + json.dumps(question, ensure_ascii=False, separators=(",", ":"))
        + ","
    )


def _render_sources(
    state: loop_module._RunState,
    question: str,
) -> RenderedObservation:
    search_action = SearchProvisionsAction(
        query=question[:500],
        mode="hybrid",
    )
    search_observation = _execute_fixed_tool(
        state,
        search_action,
        phase="search",
        tool="search_provisions",
    )
    candidates = list(search_observation.candidates[:3])
    max_reads = min(3, max(0, state.limits.max_tool_calls - 1))
    read_observations: list[Observation] = []
    truncated = False
    for candidate in candidates[:max_reads]:
        read_observation = _execute_fixed_tool(
            state,
            ReadProvisionAction(ref=candidate.candidate_id),
            phase="read",
            tool="read_provision",
        )
        read_observations.append(read_observation)
        if read_observation.code in {
            "read_truncated",
            "relations_truncated",
            "observation_truncated",
        }:
            truncated = True
    roots: list[Any] = []
    descendants: list[Any] = []
    seen_evidence_ids: set[str] = set()
    for read_observation in read_observations:
        root_uid = read_observation.provision_uid
        for item in read_observation.evidence:
            if item.evidence_id in seen_evidence_ids:
                continue
            seen_evidence_ids.add(item.evidence_id)
            if root_uid is not None and item.uid == root_uid:
                roots.append(item)
            else:
                descendants.append(item)
    merged_evidence = [*roots, *descendants]
    code = "observation_truncated" if truncated else "ok"
    merged_observation = Observation(
        step=state.tool_calls,
        action="read_provision",
        code=code,
        evidence=merged_evidence,
        provision_uid=None,
    )
    render_remaining = loop_module._ensure_time(state)
    render_budget = state.limits.max_observation_chars - (
        len(_question_prefix(question)) - 1
    )
    return loop_module._render_tool_observation(
        state,
        merged_observation,
        remaining_seconds=render_remaining,
        max_chars=render_budget,
    )


def _terminal_tools() -> list[dict[str, Any]]:
    return [
        item
        for item in tool_definitions()
        if item["function"]["name"] in _TERMINAL_TOOL_NAMES
    ]


def _one_shot_messages(
    question: str, rendered: RenderedObservation
) -> list[dict[str, Any]]:
    if rendered.content.startswith("{"):
        user_content = _question_prefix(question) + rendered.content[1:]
    else:
        user_content = json.dumps(
            {"question": question},
            ensure_ascii=False,
            separators=(",", ":"),
        )
    return [
        {"role": "system", "content": _ONE_SHOT_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def _submit_once(
    state: loop_module._RunState,
    action: SubmitAnswerAction,
) -> AgentResult:
    submission_index = state.submission_count
    state.submission_count += 1
    submission = loop_module._new_submission_metrics(state, action, submission_index)
    state.active_submission = submission
    try:
        check = loop_module.verify_submission(
            state,
            action,
            final_submission=True,
        )
        return loop_module._finish_final_submission(
            state,
            action,
            check,
            submission,
        )
    except AgentTimeoutError:
        loop_module._flush_submission_timeout(state, submission)
        raise
    except ProviderError:
        loop_module._flush_submission_failure(
            state,
            submission,
            semantic_outcome="not_attempted",
        )
        raise
    except BaseException:
        loop_module._flush_submission_failure(
            state,
            submission,
            semantic_outcome="not_attempted",
        )
        raise
    finally:
        state.active_submission = None


def run_one_shot(
    question: str,
    model: ResearchModel,
    tools: ResearchTools,
    limits: AgentLimits,
    *,
    session_id: str,
    metrics: RunMetrics,
    deadline_at: float,
) -> AgentResult:
    """Run the fixed-source one-shot path with the shared verifier and sources."""

    validated_question = loop_module._validate_question(question)
    if not isinstance(limits, AgentLimits):
        raise TypeError("limits must be AgentLimits")
    resolved_session_id = loop_module._resolve_session_id(session_id)
    validated_metrics = loop_module._validate_metrics(metrics)
    validated_deadline = loop_module._validate_deadline_at(deadline_at)
    started_at = limits.clock()
    effective_deadline = started_at + limits.timeout_seconds
    if validated_deadline is not None:
        effective_deadline = min(effective_deadline, validated_deadline)
    state = loop_module._RunState(
        question=validated_question,
        question_context=validated_question,
        model=model,
        tools=tools,
        limits=limits,
        session_id=resolved_session_id,
        messages=[],
        started_at=started_at,
        deadline_at=effective_deadline,
        metrics=validated_metrics,
        allow_follow=False,
    )
    rendered = _render_sources(state, validated_question)
    state.messages.extend(_one_shot_messages(validated_question, rendered))
    loop_module._accept_rendered(state, rendered)

    offered_tools = _terminal_tools()
    now = limits.clock()
    remaining_seconds = loop_module._ensure_time(state, now)
    state.model_calls += 1
    turn, elapsed, input_tokens, output_tokens = loop_module._complete_model_phase(
        state,
        "research_model",
        list(state.messages),
        offered_tools,
        started_at=now,
        timeout_seconds=remaining_seconds,
    )
    if (
        turn.action is None
        or not isinstance(turn.tool_call_id, str)
        or not isinstance(turn.assistant_message, dict)
    ):
        raise ProviderError("protocol_error")
    action = turn.action
    if not isinstance(
        action,
        (SubmitAnswerAction, AskClarificationAction, AbstainAction),
    ):
        raise ProviderError("invalid_tool_call")
    state.append_trace(
        "model",
        "research",
        action.action,
        elapsed_ms=elapsed,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )
    if isinstance(action, AskClarificationAction):
        return state.finish(
            status="clarification",
            answer=action.question,
            stop_reason="clarification_requested",
        )
    if isinstance(action, AbstainAction):
        answer = "Chưa đủ căn cứ để kết luận.\n" + "\n".join(
            f"- {item}" for item in action.missing
        )
        return state.finish(
            status="abstained",
            answer=answer,
            stop_reason="abstained",
            missing=list(action.missing),
        )
    return _submit_once(state, action)


__all__ = ["run_one_shot"]
