"""Evaluation-only variant runners invoked by the isolated worker.

The parent evaluation harness never imports model or retrieval clients. This
module runs inside the worker generation for the two non-agent arms:

- ``legacy_pipeline``: fixed reference retrieval plus one free-text generation
  with the existing legacy QA prompts and the remaining monotonic deadline.
- ``one_shot``: delegates to D's shared
  ``legal_scraper.research_agent.one_shot.run_one_shot`` implementation. No
  one-shot policy is duplicated here.

Both variants return only safe result data plus an optional in-memory
``AgentResult`` for local review. The worker strips review content unless the
job explicitly requested review, and the parent never persists it.
"""

from __future__ import annotations

import time
from datetime import datetime
from typing import Any

from legal_scraper.prompts import _QA_FEW_SHOT_SYSTEM_PROMPT, _QA_USER_PROMPT
from legal_scraper.research_agent.contracts import AgentResult, Usage
from legal_scraper.research_agent.loop import AgentTimeoutError
from legal_scraper.retrieval import retrieve_and_build_context

__all__ = ["run_eval_variant"]


def _clock_for(limits: Any) -> Any:
    clock = getattr(limits, "clock", None)
    return clock if callable(clock) else time.monotonic


def _load_run_one_shot() -> Any:
    """Lazy import so this module exists before D's shared one-shot lands."""

    from legal_scraper.research_agent.one_shot import run_one_shot

    return run_one_shot


def _legacy_usage(turn: Any) -> dict[str, Any]:
    reported = bool(getattr(turn, "usage_reported", True))
    if reported:
        input_tokens: int | None = int(getattr(turn, "input_tokens", 0) or 0)
        output_tokens: int | None = int(getattr(turn, "output_tokens", 0) or 0)
        usage_status = "complete"
        missing_turns = 0
    else:
        input_tokens = None
        output_tokens = None
        usage_status = "unknown"
        missing_turns = 1
    return {
        "model_calls": 1,
        "tool_calls": 0,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "usage_reported": reported,
        "usage_status": usage_status,
        "usage_missing_turns": missing_turns,
    }


def _end_model_span(
    metrics: Any,
    span_id: int | None,
    *,
    code: str,
    turn: Any | None = None,
    active_error: BaseException | None = None,
) -> None:
    if metrics is None or span_id is None:
        return
    end = getattr(metrics, "end", None)
    if not callable(end):
        return
    fields: dict[str, object] = {"usage_reported": False}
    if turn is not None:
        reported = bool(getattr(turn, "usage_reported", True))
        fields["usage_reported"] = reported
        if reported:
            fields["input_tokens"] = int(getattr(turn, "input_tokens", 0) or 0)
            fields["output_tokens"] = int(getattr(turn, "output_tokens", 0) or 0)
    try:
        end(span_id, code=code, **fields)
    except Exception as metrics_error:
        if active_error is None:
            raise
        active_error.add_note(
            "metrics recording failed during error handling: "
            f"{type(metrics_error).__name__}"
        )


def _run_legacy(
    *,
    question: str,
    session_id: str,
    embedder: Any,
    reranker: Any,
    provider: Any,
    limits: Any,
    metrics: Any,
    deadline_at: float,
) -> Any:
    from legal_scraper.research_agent.worker import EvalRunOutcome

    clock = _clock_for(limits)
    started = clock()
    if started >= deadline_at:
        raise AgentTimeoutError()

    retrieval = retrieve_and_build_context(
        embedder=embedder,
        reranker=reranker,
        query=question,
        decompose=False,
    )
    if clock() >= deadline_at:
        raise AgentTimeoutError()
    remaining_seconds = deadline_at - clock()
    if remaining_seconds <= 0:
        raise AgentTimeoutError()

    user_prompt = _QA_USER_PROMPT.format(
        query=question,
        context=retrieval.context_str,
        current_date=datetime.now().strftime("%Y-%m-%d"),
        rewritten_section="",
    )
    messages = [
        {"role": "system", "content": _QA_FEW_SHOT_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    span_id: int | None = None
    if metrics is not None and callable(getattr(metrics, "start", None)):
        span_id = metrics.start("research_model")
    try:
        turn = provider.complete(
            messages,
            None,
            session_id=session_id,
            max_tokens=4096,
            timeout_seconds=remaining_seconds,
            temperature=0.1,
        )
    except BaseException as exc:
        code = "timeout" if isinstance(exc, AgentTimeoutError) else "error"
        _end_model_span(metrics, span_id, code=code, active_error=exc)
        raise

    usage = _legacy_usage(turn)
    finished = clock()
    if finished >= deadline_at:
        timeout_error = AgentTimeoutError()
        _end_model_span(
            metrics,
            span_id,
            code="timeout",
            turn=turn,
            active_error=timeout_error,
        )
        raise timeout_error
    _end_model_span(metrics, span_id, code="ok", turn=turn)

    content = turn.content
    nonempty_generation = bool((content or "").strip())
    retrieved_uids = list(
        dict.fromkeys(
            result.uid
            for result in retrieval.final_results
            if isinstance(getattr(result, "uid", None), str)
        )
    )
    elapsed_ms = max(0, int(round((finished - started) * 1000)))
    payload: dict[str, Any] = {
        "status": "answered" if nonempty_generation else "error",
        "stop_reason": "legacy_generation",
        "error_code": None,
        "nonempty_generation": nonempty_generation,
        "retrieved_uids": retrieved_uids,
        "retrieved_evidence_items": len(retrieval.final_results),
        "usage": usage,
        "claims_submitted": None,
        "claims_supported": None,
    }
    review_result: AgentResult | None = None
    if content is not None:
        review_result = AgentResult(
            status="answered" if nonempty_generation else "abstained",
            answer=content,
            claims=[],
            evidence=[],
            trace=[],
            stop_reason="legacy_generation",
            usage=Usage(
                model_calls=1,
                tool_calls=0,
                input_tokens=usage["input_tokens"] or 0,
                output_tokens=usage["output_tokens"] or 0,
                elapsed_ms=elapsed_ms,
            ),
        )
    return EvalRunOutcome(result=payload, agent_result=review_result)


def run_eval_variant(
    variant: str,
    *,
    question: str,
    history: list[dict[str, str]],
    session_id: str,
    embedder: Any,
    reranker: Any,
    provider: Any,
    toolbox: Any,
    limits: Any,
    metrics: Any,
    deadline_at: float,
) -> Any:
    """Run one non-agent evaluation variant inside the worker process."""

    del history  # evaluation requests are single-turn; no prior chat context
    if variant == "legacy_pipeline":
        return _run_legacy(
            question=question,
            session_id=session_id,
            embedder=embedder,
            reranker=reranker,
            provider=provider,
            limits=limits,
            metrics=metrics,
            deadline_at=deadline_at,
        )
    if variant == "one_shot":
        run_one_shot = _load_run_one_shot()
        return run_one_shot(
            question,
            provider,
            toolbox,
            limits,
            session_id=session_id,
            metrics=metrics,
            deadline_at=deadline_at,
        )
    raise ValueError(f"Unsupported eval variant: {variant}")
