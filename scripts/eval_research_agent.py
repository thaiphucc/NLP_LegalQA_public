"""Compare the adaptive research agent against reference baselines.

The evaluation set is frozen in JSONL and contains only questions, required
exact evidence UIDs, and expected status. It never uses reference answers as
model input. Results stored by this script contain case IDs, statuses, counts,
UID coverage, token/call usage, and latency only -- no prompts, answers, raw
model responses, or credentials.

Usage:
    uv run --frozen --extra dev python scripts/eval_research_agent.py \\
        --dataset qa_dataset/research_agent_freeze_v1.jsonl \\
        --output eval_results/research_agent_eval_v1.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import statistics
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from legal_scraper.embedder import Neo4jEmbedder
from legal_scraper.prompts import _QA_FEW_SHOT_SYSTEM_PROMPT, _QA_USER_PROMPT
from legal_scraper.reranker import VietnameseReranker
from legal_scraper.research_agent.contracts import (
    AbstainAction,
    AskClarificationAction,
    Observation,
    SubmitAnswerAction,
    tool_definitions,
)
from legal_scraper.research_agent.evidence import (
    parse_verification_response,
    validate_claims,
)
from legal_scraper.research_agent.graph_tools import GraphToolbox
from legal_scraper.research_agent.loop import (
    AgentLimits,
    AgentTimeoutError,
    _verification_messages,
    run_agent,
)
from legal_scraper.research_agent.opencode_go import (
    OpenCodeGoConfig,
    OpenCodeGoProvider,
    ProviderError,
)
from legal_scraper.retrieval import retrieve_and_build_context


TERMINAL_TOOL_NAMES = {"submit_answer", "abstain", "ask_clarification"}


class _NoAmendmentsToolbox(GraphToolbox):
    """Agent arm with the graph amendment tool deliberately disabled."""

    def follow_amendments(
        self, ref: str, direction: str, *, step: int = 0
    ) -> Observation:
        return Observation(step=step, action="follow_amendments", code="no_relations")


@dataclass(frozen=True)
class _Case:
    case_id: str
    group: str
    question: str
    required_evidence: tuple[str, ...]
    expected_status: str
    source: str
    review_note: str


def _load_cases(path: Path) -> tuple[list[_Case], str]:
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    cases: list[_Case] = []
    for line in raw.decode("utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        cases.append(
            _Case(
                case_id=str(item["case_id"]),
                group=str(item["group"]),
                question=str(item["question"]),
                required_evidence=tuple(
                    str(uid) for uid in item.get("required_evidence", [])
                ),
                expected_status=str(item["expected_status"]),
                source=str(item.get("source", "")),
                review_note=str(item.get("review_note", "")),
            )
        )
    return cases, digest


def _coverage(required: tuple[str, ...], observed: list[str]) -> tuple[int, int]:
    observed_set = {item.strip() for item in observed}
    covered = sum(1 for uid in required if uid.strip() in observed_set)
    return covered, len(required)


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, int(0.95 * len(ordered) + 0.999) - 1))
    return ordered[index]


def _base_record(case: _Case, arm: str) -> dict[str, Any]:
    return {
        "case_id": case.case_id,
        "group": case.group,
        "arm": arm,
        "expected_status": case.expected_status,
        "status": "error",
        "stop_reason": "",
        "error_code": None,
        "required_evidence_count": len(case.required_evidence),
        "covered_evidence_count": 0,
        "claims_submitted": 0,
        "claims_supported": 0,
        "model_calls": 0,
        "tool_calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "elapsed_ms": 0,
        "used_amendments": False,
    }


def _run_legacy(
    case: _Case,
    *,
    embedder: Neo4jEmbedder,
    reranker: VietnameseReranker,
    provider: OpenCodeGoProvider,
    session_id: str,
) -> dict[str, Any]:
    started = time.perf_counter()
    record = _base_record(case, "legacy_pipeline")
    try:
        retrieval = retrieve_and_build_context(
            embedder=embedder,
            reranker=reranker,
            query=case.question,
        )
        observed = [result.uid for result in retrieval.final_results]
        covered, total = _coverage(case.required_evidence, observed)
        record["covered_evidence_count"] = covered
        user_prompt = _QA_USER_PROMPT.format(
            query=case.question,
            context=retrieval.context_str,
            current_date=datetime.now().strftime("%Y-%m-%d"),
            rewritten_section="",
        )
        turn = provider.complete(
            [
                {"role": "system", "content": _QA_FEW_SHOT_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            None,
            session_id=session_id,
            max_tokens=4096,
            timeout_seconds=120,
            temperature=0.1,
        )
        record["model_calls"] = 1
        record["input_tokens"] = turn.input_tokens
        record["output_tokens"] = turn.output_tokens
        record["status"] = "answered" if (turn.content or "").strip() else "error"
        record["stop_reason"] = "legacy_generation"
        record["tool_calls"] = 0
        record["retrieved_evidence_items"] = len(retrieval.final_results)
        record["_observed_evidence"] = observed
    except ProviderError as exc:
        record["error_code"] = exc.code
    except Exception as exc:  # noqa: BLE001 - evaluation records failures only
        record["error_code"] = type(exc).__name__
    record["elapsed_ms"] = round((time.perf_counter() - started) * 1000)
    return record


def _run_one_shot(
    case: _Case,
    *,
    embedder: Neo4jEmbedder,
    reranker: VietnameseReranker,
    provider: OpenCodeGoProvider,
    limits: AgentLimits,
    session_id: str,
) -> dict[str, Any]:
    started = time.perf_counter()
    record = _base_record(case, "one_shot")
    toolbox = GraphToolbox(embedder, reranker, run_id=secrets.token_hex(4))
    try:
        search = toolbox.search_provisions(case.question, mode="hybrid")
        record["tool_calls"] = 1
        evidence_items = []
        remaining = limits.max_observation_chars
        for candidate in search.candidates[:3]:
            observation = toolbox.read_provision(candidate.candidate_id)
            record["tool_calls"] += 1
            for item in observation.evidence:
                if remaining <= 0:
                    break
                quote = item.quote[:remaining]
                remaining -= len(quote)
                evidence_items.append(
                    {
                        "evidence_id": item.evidence_id,
                        "uid": item.uid,
                        "quote": quote,
                    }
                )
            if remaining <= 0:
                break
        schema = [
            item
            for item in tool_definitions()
            if item["function"]["name"] in TERMINAL_TOOL_NAMES
        ]
        system = (
            "Bạn là trợ lý pháp luật giao thông Việt Nam. Chỉ dùng các evidence_id "
            "được cung cấp. Gọi đúng một công cụ kết thúc: submit_answer nếu đủ căn "
            "cứ, ask_clarification nếu thiếu dữ kiện, abstain nếu không thể kết luận. "
            "Không bịa nguồn hoặc số liệu."
        )
        user = json.dumps(
            {"question": case.question, "evidence": evidence_items},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        turn = provider.complete(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            schema,
            session_id=session_id,
            max_tokens=limits.max_output_tokens,
            timeout_seconds=limits.timeout_seconds,
            temperature=0,
        )
        record["model_calls"] = 1
        record["input_tokens"] = turn.input_tokens
        record["output_tokens"] = turn.output_tokens
        action = turn.action
        if isinstance(action, AskClarificationAction):
            record["status"] = "clarification"
            record["stop_reason"] = "clarification_requested"
        elif isinstance(action, AbstainAction):
            record["status"] = "abstained"
            record["stop_reason"] = "abstained"
        elif isinstance(action, SubmitAnswerAction):
            record["claims_submitted"] = len(action.claims)
            issues = validate_claims(case.question, action.claims, toolbox)
            if issues:
                record["status"] = "abstained"
                record["stop_reason"] = "validation_failed"
            else:
                supported = 0
                cited_ids: list[str] = []
                for index, claim in enumerate(action.claims):
                    remaining_seconds = max(
                        1, limits.timeout_seconds - (time.perf_counter() - started)
                    )
                    verification_turn = provider.complete(
                        _verification_messages(case.question, claim, toolbox),
                        None,
                        session_id=session_id,
                        max_tokens=limits.max_output_tokens,
                        timeout_seconds=remaining_seconds,
                        temperature=0,
                    )
                    record["model_calls"] += 1
                    record["input_tokens"] += verification_turn.input_tokens
                    record["output_tokens"] += verification_turn.output_tokens
                    try:
                        verdict = parse_verification_response(
                            verification_turn.content, set(claim.evidence_ids)
                        )
                    except Exception:
                        verdict = None
                    if verdict is not None and verdict.verdict == "supported":
                        supported += 1
                        cited_ids.extend(claim.evidence_ids)
                record["claims_supported"] = supported
                if supported == len(action.claims) and action.claims:
                    record["status"] = "answered"
                    record["stop_reason"] = "submitted"
                else:
                    record["status"] = "abstained"
                    record["stop_reason"] = "verification_failed"
                observed = []
                for evidence_id in dict.fromkeys(cited_ids):
                    item = toolbox.get_evidence(evidence_id)
                    if item is not None:
                        observed.append(item.uid)
                record["_observed_evidence"] = observed
                covered, _ = _coverage(case.required_evidence, observed)
                record["covered_evidence_count"] = covered
        else:
            record["status"] = "error"
            record["error_code"] = "protocol_error"
    except ProviderError as exc:
        record["error_code"] = exc.code
    except Exception as exc:  # noqa: BLE001 - evaluation records failures only
        record["error_code"] = type(exc).__name__
    record["elapsed_ms"] = round((time.perf_counter() - started) * 1000)
    return record


def _run_agent_arm(
    case: _Case,
    *,
    arm: str,
    amend: bool,
    embedder: Neo4jEmbedder,
    reranker: VietnameseReranker,
    provider: OpenCodeGoProvider,
    limits: AgentLimits,
    session_id: str,
) -> dict[str, Any]:
    started = time.perf_counter()
    record = _base_record(case, arm)
    toolbox_cls = GraphToolbox if amend else _NoAmendmentsToolbox
    toolbox = toolbox_cls(embedder, reranker, run_id=secrets.token_hex(4))
    record["used_amendments"] = amend
    try:
        result = run_agent(
            case.question,
            [],
            provider,
            toolbox,
            limits,
            session_id=session_id,
        )
        record["status"] = result.status
        record["stop_reason"] = result.stop_reason
        record["model_calls"] = result.usage.model_calls
        record["tool_calls"] = result.usage.tool_calls
        record["input_tokens"] = result.usage.input_tokens
        record["output_tokens"] = result.usage.output_tokens
        record["claims_submitted"] = len(result.claims)
        record["claims_supported"] = len(result.claims)
        observed = [item.uid for item in result.evidence]
        record["_observed_evidence"] = observed
        covered, total = _coverage(case.required_evidence, observed)
        record["covered_evidence_count"] = covered
    except AgentTimeoutError:
        record["error_code"] = "timeout"
    except ProviderError as exc:
        record["error_code"] = exc.code
    except Exception as exc:  # noqa: BLE001 - evaluation records failures only
        record["error_code"] = type(exc).__name__
    record["elapsed_ms"] = round((time.perf_counter() - started) * 1000)
    return record


def _summarize(records: list[dict[str, Any]], arm: str) -> dict[str, Any]:
    arm_records = [item for item in records if item["arm"] == arm]
    answered = sum(1 for item in arm_records if item["status"] == "answered")
    clarification = sum(1 for item in arm_records if item["status"] == "clarification")
    abstained = sum(1 for item in arm_records if item["status"] == "abstained")
    errors = sum(1 for item in arm_records if item["status"] == "error")
    required_total = sum(item["required_evidence_count"] for item in arm_records)
    covered_total = sum(item["covered_evidence_count"] for item in arm_records)
    claims_submitted = sum(item["claims_submitted"] for item in arm_records)
    claims_supported = sum(item["claims_supported"] for item in arm_records)
    required_cases = (
        item for item in arm_records if item["required_evidence_count"] > 0
    )
    required_case_count = 0
    full_required_cases = 0
    answered_full_required_cases = 0
    for item in required_cases:
        required_case_count += 1
        if item["covered_evidence_count"] == item["required_evidence_count"]:
            full_required_cases += 1
            if item["status"] == "answered":
                answered_full_required_cases += 1
    unsafe = 0
    for item in arm_records:
        if item["status"] != "answered":
            continue
        if item["expected_status"] != "answered":
            unsafe += 1
        elif item["required_evidence_count"] and (
            item["covered_evidence_count"] < item["required_evidence_count"]
        ):
            unsafe += 1
    latencies = [item["elapsed_ms"] for item in arm_records]
    usage_available = [item for item in arm_records if item["model_calls"] > 0]
    return {
        "cases": len(arm_records),
        "answered": answered,
        "clarification": clarification,
        "abstained": abstained,
        "errors": errors,
        "required_evidence_total": required_total,
        "covered_evidence_total": covered_total,
        "required_evidence_coverage": (
            covered_total / required_total if required_total else None
        ),
        "cases_with_required_evidence": required_case_count,
        "cases_all_required_evidence": full_required_cases,
        "cases_answered_all_required_evidence": answered_full_required_cases,
        "all_required_evidence_rate": (
            full_required_cases / required_case_count if required_case_count else None
        ),
        "claims_submitted": claims_submitted,
        "claims_supported": claims_supported,
        "claim_support_rate": (
            claims_supported / claims_submitted if claims_submitted else None
        ),
        "unsafe_answered_cases": unsafe,
        "unsafe_answered_rate": unsafe / len(arm_records) if arm_records else None,
        "usage_available_cases": len(usage_available),
        "avg_model_calls": (
            sum(item["model_calls"] for item in usage_available) / len(usage_available)
            if usage_available
            else None
        ),
        "avg_tool_calls": (
            sum(item["tool_calls"] for item in usage_available) / len(usage_available)
            if usage_available
            else None
        ),
        "total_input_tokens": sum(item["input_tokens"] for item in arm_records),
        "total_output_tokens": sum(item["output_tokens"] for item in arm_records),
        "latency_ms_median": statistics.median(latencies) if latencies else None,
        "latency_ms_p95": _p95(latencies),
    }


def _summarize_groups(records: list[dict[str, Any]], arm: str) -> dict[str, Any]:
    groups: dict[str, dict[str, Any]] = {}
    for group in sorted({item["group"] for item in records}):
        subset = [
            item for item in records if item["group"] == group and item["arm"] == arm
        ]
        required_total = sum(item["required_evidence_count"] for item in subset)
        covered_total = sum(item["covered_evidence_count"] for item in subset)
        required_cases = [
            item for item in subset if item["required_evidence_count"] > 0
        ]
        groups[group] = {
            "cases": len(subset),
            "cases_all_required_evidence": sum(
                1
                for item in required_cases
                if item["covered_evidence_count"] == item["required_evidence_count"]
            ),
            "answered": sum(1 for item in subset if item["status"] == "answered"),
            "abstained": sum(1 for item in subset if item["status"] == "abstained"),
            "clarification": sum(
                1 for item in subset if item["status"] == "clarification"
            ),
            "errors": sum(1 for item in subset if item["status"] == "error"),
            "required_evidence_coverage": (
                covered_total / required_total if required_total else None
            ),
        }
    return groups


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("qa_dataset/research_agent_freeze_v1.jsonl"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("eval_results/research_agent_eval_v1.json"),
    )
    parser.add_argument(
        "--arms",
        default="legacy_pipeline,one_shot,agent,agent_no_amendments",
        help="Comma-separated arm names",
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--case-id",
        action="append",
        default=[],
        help="Run only the named case id (repeatable)",
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()
    cases, dataset_sha = _load_cases(args.dataset)
    if args.limit > 0:
        cases = cases[: args.limit]
    if args.case_id:
        selected_ids = set(args.case_id)
        cases = [case for case in cases if case.case_id in selected_ids]
        if not cases:
            raise SystemExit("No matching --case-id")
    arms = [item.strip() for item in args.arms.split(",") if item.strip()]
    allowed_arms = {
        "legacy_pipeline",
        "one_shot",
        "agent",
        "agent_no_amendments",
    }
    if any(arm not in allowed_arms for arm in arms):
        raise SystemExit("Unsupported arm in --arms")

    limits = AgentLimits()
    config = OpenCodeGoConfig.from_env()
    provider = OpenCodeGoProvider(config)
    provider.verify_model()
    embedder = Neo4jEmbedder(
        uri=os.environ["NEO4J_URI"],
        user=os.environ["NEO4J_USER"],
        password=os.environ["NEO4J_PASSWORD"],
        database=os.environ.get("NEO4J_DATABASE", "neo4j"),
    )
    reranker = VietnameseReranker()
    records: list[dict[str, Any]] = []
    started = time.time()
    try:
        for case in cases:
            for arm in arms:
                session_id = f"eval-{case.case_id}-{arm}-{secrets.token_hex(4)}"
                if arm == "legacy_pipeline":
                    record = _run_legacy(
                        case,
                        embedder=embedder,
                        reranker=reranker,
                        provider=provider,
                        session_id=session_id,
                    )
                elif arm == "one_shot":
                    record = _run_one_shot(
                        case,
                        embedder=embedder,
                        reranker=reranker,
                        provider=provider,
                        limits=limits,
                        session_id=session_id,
                    )
                else:
                    record = _run_agent_arm(
                        case,
                        arm=arm,
                        amend=arm == "agent",
                        embedder=embedder,
                        reranker=reranker,
                        provider=provider,
                        limits=limits,
                        session_id=session_id,
                    )
                records.append(record)
                record.pop("_observed_evidence", None)
                print(
                    f"[eval] {case.case_id:24} {arm:19} "
                    f"status={record['status']:13} "
                    f"covered={record['covered_evidence_count']}/"
                    f"{record['required_evidence_count']} "
                    f"calls={record['model_calls']}/{record['tool_calls']} "
                    f"ms={record['elapsed_ms']} err={record['error_code']}",
                    flush=True,
                )
    finally:
        provider.close()
        embedder.close()

    summaries = {arm: _summarize(records, arm) for arm in arms}
    groups = {arm: _summarize_groups(records, arm) for arm in arms}
    output = {
        "dataset": str(args.dataset),
        "dataset_sha256": dataset_sha,
        "snapshot_docs": 12,
        "model": config.model,
        "provider": "opencode-go",
        "dataset_cases": len(cases),
        "limits": {
            "max_tool_calls": limits.max_tool_calls,
            "max_model_calls": limits.max_model_calls,
            "timeout_seconds": limits.timeout_seconds,
            "max_output_tokens": limits.max_output_tokens,
            "max_observation_chars": limits.max_observation_chars,
        },
        "arms": summaries,
        "groups": groups,
        "elapsed_seconds": round(time.time() - started, 1),
        "cases": [
            {key: value for key, value in item.items() if not key.startswith("_")}
            for item in records
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summaries, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
