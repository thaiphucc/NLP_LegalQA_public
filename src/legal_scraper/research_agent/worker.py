"""Isolated research-agent worker process protocol and job runtime."""

from __future__ import annotations

import json
import math
import re
import secrets
import time
from dataclasses import dataclass, field
from multiprocessing.connection import Connection
from typing import Any, Callable, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from legal_scraper.research_agent.contracts import AgentResult

MAX_FRAME_BYTES = 4 * 1024 * 1024

_MAX_QUESTION_CHARS = 20000
_MAX_HISTORY_MESSAGES = 100
_MAX_HISTORY_CONTENT_CHARS = 20000
_MAX_HISTORY_TOTAL_CHARS = 40000

_SAFE_ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"
_SAFE_CODE_PATTERN = r"^[a-z][a-z0-9_]{0,63}$"
_SAFE_SESSION_PATTERN = r"^[A-Za-z0-9_-]{1,128}$"
_SAFE_VARIANT_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"
_SAFE_DETAIL_PATTERN = r"^[A-Za-z0-9_.:-]{1,120}$"
_SAFE_CODE_RE = re.compile(_SAFE_CODE_PATTERN)

_FATAL_INIT_CODES = frozenset(
    {
        "missing_credentials",
        "invalid_model",
        "unsupported_model",
        "unauthorized",
        "forbidden",
        "configuration_error",
    }
)


class FrameTooLargeError(ValueError):
    """A worker wire frame exceeded the configured byte limit."""


class ProtocolError(ValueError):
    """A worker wire frame was malformed, invalid, or not JSON-safe."""


class WorkerInitFailure(RuntimeError):
    """Safe, typed worker initialization failure."""

    def __init__(
        self,
        code: str,
        *,
        fatal: bool,
        detail: str | None = None,
    ) -> None:
        safe_code = code if _SAFE_CODE_RE.fullmatch(code) else "initialization_error"
        self.code = safe_code
        self.fatal = bool(fatal)
        self.detail = detail
        super().__init__(safe_code)


class WorkerJobError(RuntimeError):
    """Safe, typed per-job failure."""

    def __init__(
        self,
        code: str,
        *,
        fatal: bool,
        detail: str | None = None,
    ) -> None:
        safe_code = code if _SAFE_CODE_RE.fullmatch(code) else "internal_error"
        self.code = safe_code
        self.fatal = bool(fatal)
        self.detail = detail
        super().__init__(safe_code)


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


def _is_json_safe(value: object, *, depth: int = 0, max_depth: int = 32) -> bool:
    if depth > max_depth:
        return False
    if value is None or isinstance(value, (bool, str)):
        return True
    if isinstance(value, int):
        return not isinstance(value, bool)
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, (list, tuple)):
        return all(
            _is_json_safe(item, depth=depth + 1, max_depth=max_depth) for item in value
        )
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            return False
        return all(
            _is_json_safe(item, depth=depth + 1, max_depth=max_depth)
            for item in value.values()
        )
    return False


class WorkerHistoryMessage(_StrictModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=_MAX_HISTORY_CONTENT_CHARS)


class WorkerJob(_StrictModel):
    type: Literal["job"] = "job"
    generation: int = Field(ge=1)
    request_id: str = Field(pattern=_SAFE_ID_PATTERN)
    kind: Literal["probe", "chat", "eval"]
    question: str | None = Field(default=None, max_length=_MAX_QUESTION_CHARS)
    history: list[WorkerHistoryMessage] = Field(
        default_factory=list, max_length=_MAX_HISTORY_MESSAGES
    )
    session_id: str = Field(pattern=_SAFE_SESSION_PATTERN)
    deadline_at: float = Field(gt=0, allow_inf_nan=False)
    variant: str | None = Field(default=None, pattern=_SAFE_VARIANT_PATTERN)
    review: bool = False
    snapshot_probe: bool = False

    @field_validator("question")
    @classmethod
    def _question_not_blank(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("question must not be blank")
        return value

    @model_validator(mode="after")
    def _validate_shape(self) -> "WorkerJob":
        if self.kind == "probe":
            if self.question is not None:
                raise ValueError("probe jobs must not carry a question")
            if self.variant is not None:
                raise ValueError("probe jobs must not carry a variant")
            if self.review:
                raise ValueError("probe jobs must not carry review")
            if self.history:
                raise ValueError("probe jobs must not carry history")
        else:
            if self.question is None or not self.question.strip():
                raise ValueError("chat and eval jobs require a question")
            if self.kind == "eval" and self.variant is None:
                raise ValueError("eval jobs require a variant")
            if self.kind != "eval" and self.variant is not None:
                raise ValueError("only eval jobs may carry a variant")
            if self.kind != "eval" and self.review:
                raise ValueError("only eval jobs may carry review")
            if self.snapshot_probe:
                raise ValueError("only probe jobs may carry snapshot_probe")
        total_history = sum(len(item.content) for item in self.history)
        if total_history > _MAX_HISTORY_TOTAL_CHARS:
            raise ValueError("history content is too long")
        return self


class WorkerReply(_StrictModel):
    generation: int = Field(ge=1)
    request_id: str = Field(pattern=_SAFE_ID_PATTERN)
    kind: Literal["probe", "chat", "eval"]
    status: Literal["result", "failure", "timeout"]
    result: dict[str, Any] | None = None
    code: str | None = Field(default=None, pattern=_SAFE_CODE_PATTERN)
    progress: dict[str, Any] | None = None
    waited_ms: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _validate_terminal_shape(self) -> "WorkerReply":
        if self.status == "result":
            if self.result is None or self.code is not None:
                raise ValueError("result replies require result and no code")
        else:
            if self.result is not None or self.code is None:
                raise ValueError(
                    "failure and timeout replies require code and no result"
                )
        return self


class ReadyPacket(_StrictModel):
    type: Literal["ready"]
    generation: int = Field(ge=1)


class ProgressPacket(_StrictModel):
    type: Literal["progress"]
    generation: int = Field(ge=1)
    request_id: str = Field(pattern=_SAFE_ID_PATTERN)
    event: dict[str, Any]

    @field_validator("event")
    @classmethod
    def _event_must_be_safe_json(cls, value: dict[str, Any]) -> dict[str, Any]:
        if not _is_json_safe(value):
            raise ValueError("progress event must be safe JSON")
        return value


class ResultPacket(_StrictModel):
    type: Literal["result"]
    generation: int = Field(ge=1)
    request_id: str = Field(pattern=_SAFE_ID_PATTERN)
    result: dict[str, Any]


class FailurePacket(_StrictModel):
    type: Literal["failure"]
    generation: int = Field(ge=1)
    request_id: str | None = Field(default=None, pattern=_SAFE_ID_PATTERN)
    stage: Literal["startup", "job"]
    code: str = Field(pattern=_SAFE_CODE_PATTERN)
    detail: str | None = Field(default=None, pattern=_SAFE_DETAIL_PATTERN)
    fatal: bool = False


class ShutdownCommand(_StrictModel):
    type: Literal["shutdown"]
    generation: int = Field(ge=1)


_WORKER_PACKET_MODELS: dict[str, type[BaseModel]] = {
    "ready": ReadyPacket,
    "progress": ProgressPacket,
    "result": ResultPacket,
    "failure": FailurePacket,
}


def encode_packet(packet: BaseModel, *, max_bytes: int = MAX_FRAME_BYTES) -> bytes:
    if not isinstance(packet, BaseModel):
        raise TypeError("packet must be a pydantic model")
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 1:
        raise ValueError("max_bytes must be a positive integer")
    try:
        dumped = packet.model_dump(mode="python")
        if not _is_json_safe(dumped):
            raise ProtocolError("packet is not safe JSON")
        payload = json.dumps(
            dumped,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
    except RecursionError:
        raise ProtocolError("packet is too deeply nested") from None
    except ProtocolError:
        raise
    except Exception:
        raise ProtocolError("packet is not safe JSON") from None
    if len(payload) > max_bytes:
        raise FrameTooLargeError("packet exceeds frame limit")
    return payload


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"unsupported JSON constant: {value}")


def _decode_json_object(data: bytes, *, max_bytes: int) -> dict[str, Any]:
    if not isinstance(data, (bytes, bytearray)):
        raise ProtocolError("frame must be bytes")
    if len(data) > max_bytes:
        raise FrameTooLargeError("frame exceeds limit")
    try:
        decoded = data.decode("utf-8")
        payload = json.loads(decoded, parse_constant=_reject_json_constant)
    except RecursionError:
        raise ProtocolError("frame is too deeply nested") from None
    except (UnicodeDecodeError, ValueError, TypeError):
        raise ProtocolError("frame is not valid JSON") from None
    if not isinstance(payload, dict):
        raise ProtocolError("frame must contain a JSON object")
    if not _is_json_safe(payload):
        raise ProtocolError("frame is not safe JSON")
    return payload


def decode_worker_packet(
    data: bytes, *, max_bytes: int = MAX_FRAME_BYTES
) -> ReadyPacket | ProgressPacket | ResultPacket | FailurePacket:
    payload = _decode_json_object(data, max_bytes=max_bytes)
    packet_type = payload.get("type")
    model = (
        _WORKER_PACKET_MODELS.get(packet_type) if isinstance(packet_type, str) else None
    )
    if model is None:
        raise ProtocolError("unknown worker packet type")
    try:
        return model.model_validate(payload)  # type: ignore[return-value]
    except (ValidationError, RecursionError):
        raise ProtocolError("invalid worker packet") from None


def decode_command(
    data: bytes, *, max_bytes: int = MAX_FRAME_BYTES
) -> WorkerJob | ShutdownCommand:
    payload = _decode_json_object(data, max_bytes=max_bytes)
    packet_type = payload.get("type")
    if packet_type == "job":
        model: type[BaseModel] = WorkerJob
    elif packet_type == "shutdown":
        model = ShutdownCommand
    else:
        raise ProtocolError("unknown command type")
    try:
        return model.model_validate(payload)  # type: ignore[return-value]
    except (ValidationError, RecursionError):
        raise ProtocolError("invalid command") from None


@dataclass(frozen=True)
class EvalRunOutcome:
    """Result payload plus optional in-memory AgentResult for review only."""

    result: dict[str, Any]
    agent_result: AgentResult | None = None


def database_readiness_problem(status: object) -> str | dict[str, object] | None:
    """Classify a database status mapping shared with API readiness checks."""

    if not isinstance(status, dict):
        return "Neo4j readiness status is invalid"
    documents = status.get("documents")
    retrieval_nodes = status.get("retrieval_nodes")
    if (
        isinstance(documents, bool)
        or not isinstance(documents, int)
        or isinstance(retrieval_nodes, bool)
        or not isinstance(retrieval_nodes, int)
    ):
        return "Neo4j readiness status is invalid"
    if documents <= 0 or retrieval_nodes <= 0:
        return "Neo4j is empty; run scripts/bootstrap_neo4j.py"
    missing_indexes = status.get("missing_indexes")
    offline_indexes = status.get("offline_indexes")
    incomplete_embeddings = status.get("incomplete_embeddings")
    for key_value in (missing_indexes, offline_indexes, incomplete_embeddings):
        if not isinstance(key_value, list) or not all(
            isinstance(item, str) for item in key_value
        ):
            return "Neo4j readiness status is invalid"
    if missing_indexes or offline_indexes:
        return {
            "message": "Retrieval indexes are not ready",
            "missing_indexes": list(missing_indexes),
            "offline_indexes": list(offline_indexes),
        }
    if incomplete_embeddings:
        return {
            "message": "Retrieval embeddings are incomplete",
            "labels": list(incomplete_embeddings),
        }
    return None


@dataclass
class WorkerComponents:
    embedder: Any
    reranker: Any
    provider: Any
    _closed: bool = field(default=False, init=False, repr=False)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for component in (self.provider, self.embedder):
            close = getattr(component, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass


def _close_component(component: Any) -> None:
    close = getattr(component, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            pass


def _config_detail(code: str) -> str | None:
    if code == "missing_credentials":
        return "OPENCODE_API_KEY"
    if code == "invalid_model":
        return "OPENCODE_GO_MODEL"
    if code in {"unauthorized", "forbidden"}:
        return "OPENCODE_API_KEY"
    return None


def initialize_components() -> WorkerComponents:
    from legal_scraper.config import ConfigurationError, Neo4jConfig
    from legal_scraper.research_agent.opencode_go import (
        OpenCodeGoConfig,
        OpenCodeGoProvider,
        ProviderError,
    )

    try:
        neo4j = Neo4jConfig.from_env()
    except ConfigurationError as exc:
        message = str(exc)
        detail = next(
            (
                name
                for name in ("NEO4J_URI", "NEO4J_USER", "NEO4J_PASSWORD")
                if name in message
            ),
            None,
        )
        raise WorkerInitFailure(
            "configuration_error", detail=detail, fatal=True
        ) from None
    try:
        provider_config = OpenCodeGoConfig.from_env()
    except ProviderError as exc:
        raise WorkerInitFailure(
            exc.code, detail=_config_detail(exc.code), fatal=True
        ) from None

    from legal_scraper.embedder import Neo4jEmbedder
    from legal_scraper.reranker import VietnameseReranker

    embedder = None
    provider = None
    try:
        embedder = Neo4jEmbedder(
            uri=neo4j.uri,
            user=neo4j.user,
            password=neo4j.password,
            database=neo4j.database,
        )
        provider = OpenCodeGoProvider(provider_config)
        provider.verify_model()
        reranker = VietnameseReranker()
    except ProviderError as exc:
        _close_component(provider)
        _close_component(embedder)
        raise WorkerInitFailure(
            exc.code,
            detail=_config_detail(exc.code),
            fatal=exc.code in _FATAL_INIT_CODES,
        ) from None
    except Exception:
        _close_component(provider)
        _close_component(embedder)
        raise WorkerInitFailure("initialization_error", fatal=False) from None
    return WorkerComponents(embedder=embedder, reranker=reranker, provider=provider)


def _default_metrics_factory(
    generation: int,
    request_id: str,
    on_event: Callable[[dict[str, object]], None],
) -> Any:
    from legal_scraper.research_agent.metrics import RunMetrics

    return RunMetrics(
        on_event=on_event,
        generation=generation,
        request_id=request_id,
    )


def _default_toolbox_factory(
    embedder: Any,
    reranker: Any,
    *,
    run_id: str,
    metrics: Any,
) -> Any:
    from legal_scraper.research_agent.graph_tools import GraphToolbox

    return GraphToolbox(
        embedder,
        reranker,
        run_id=run_id,
        metrics=metrics,
    )


def _default_run_agent(
    question: str,
    history: list[dict[str, str]],
    model: Any,
    tools: Any,
    limits: Any,
    *,
    session_id: str | None = None,
    metrics: Any = None,
    deadline_at: float | None = None,
    allow_follow: bool = True,
) -> AgentResult:
    from legal_scraper.research_agent.loop import run_agent

    return run_agent(
        question,
        history,
        model,
        tools,
        limits,
        session_id=session_id,
        metrics=metrics,
        deadline_at=deadline_at,
        allow_follow=allow_follow,
    )


def _default_probe(embedder: Any) -> dict[str, Any]:
    return embedder.get_database_status()


def _default_snapshot_identity(embedder: Any) -> dict[str, Any]:
    from legal_scraper.research_agent.snapshot_identity import (
        query_live_snapshot_identity,
    )

    return query_live_snapshot_identity(embedder)


def _default_eval_runner(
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
) -> AgentResult | EvalRunOutcome | dict[str, Any]:
    try:
        from legal_scraper.research_agent.eval_runtime import run_eval_variant
    except ModuleNotFoundError as exc:
        if exc.name == "legal_scraper.research_agent.eval_runtime":
            raise WorkerJobError("unsupported_variant", fatal=False) from None
        raise
    return run_eval_variant(
        variant,
        question=question,
        history=history,
        session_id=session_id,
        embedder=embedder,
        reranker=reranker,
        provider=provider,
        toolbox=toolbox,
        limits=limits,
        metrics=metrics,
        deadline_at=deadline_at,
    )


def _observed_uids_from_snapshot(snapshot: dict[str, Any]) -> list[str]:
    uids = snapshot.get("uids")
    if not isinstance(uids, dict):
        return []
    observed: set[str] = set()
    for key in ("read", "visible"):
        values = uids.get(key)
        if isinstance(values, (list, tuple)):
            for item in values:
                if isinstance(item, str):
                    observed.add(item)
    return sorted(observed)


def _translate_job_error(exc: BaseException) -> WorkerJobError:
    from legal_scraper.research_agent.opencode_go import ProviderError

    if isinstance(exc, ProviderError):
        if exc.code in {"unauthorized", "forbidden"}:
            return WorkerJobError(
                exc.code,
                fatal=True,
                detail=_config_detail(exc.code),
            )
        return WorkerJobError(exc.code, fatal=False)
    if isinstance(exc, OSError):
        return WorkerJobError("graph_unavailable", fatal=False)
    try:
        from neo4j.exceptions import Neo4jError, ServiceUnavailable

        if isinstance(exc, (Neo4jError, ServiceUnavailable)):
            return WorkerJobError("graph_unavailable", fatal=False)
    except Exception:
        pass
    try:
        from legal_scraper.research_agent.graph_tools import (
            GraphToolError,
            GraphUnavailableError,
        )
    except Exception:
        GraphToolError = None  # type: ignore[assignment,misc]
        GraphUnavailableError = None  # type: ignore[assignment,misc]
    if GraphUnavailableError is not None and isinstance(exc, GraphUnavailableError):
        return WorkerJobError("graph_unavailable", fatal=False)
    if GraphToolError is not None and isinstance(exc, GraphToolError):
        code = getattr(exc, "code", "graph_tool_error")
        return WorkerJobError(
            code if isinstance(code, str) else "graph_tool_error",
            fatal=False,
        )
    try:
        from legal_scraper.research_agent.loop import AgentTimeoutError

        if isinstance(exc, AgentTimeoutError):
            return WorkerJobError("timeout", fatal=True)
    except Exception:
        pass
    return WorkerJobError("internal_error", fatal=True)


class WorkerRuntime:
    """Per-generation component holder executing independent jobs."""

    _AGENT_EVAL_VARIANTS = frozenset({"agent", "agent_no_amendments"})
    _EVAL_VARIANTS = frozenset(
        {"agent", "agent_no_amendments", "legacy_pipeline", "one_shot"}
    )

    def __init__(
        self,
        components: WorkerComponents,
        *,
        generation: int,
        clock: Callable[[], float] = time.monotonic,
        run_agent_fn: Callable[..., AgentResult] | None = None,
        toolbox_factory: Callable[..., Any] | None = None,
        metrics_factory: Callable[..., Any] | None = None,
        probe_fn: Callable[[Any], dict[str, Any]] | None = None,
        eval_runner: Callable[..., Any] | None = None,
        snapshot_identity_fn: Callable[[Any], dict[str, Any]] | None = None,
    ) -> None:
        if (
            isinstance(generation, bool)
            or not isinstance(generation, int)
            or generation < 1
        ):
            raise ValueError("generation must be a positive integer")
        if not callable(clock):
            raise ValueError("clock must be callable")
        if eval_runner is not None and not callable(eval_runner):
            raise ValueError("eval_runner must be callable")
        if snapshot_identity_fn is not None and not callable(snapshot_identity_fn):
            raise ValueError("snapshot_identity_fn must be callable")
        self._components = components
        self._generation = generation
        self._clock = clock
        self._run_agent_fn = run_agent_fn
        self._toolbox_factory = toolbox_factory
        self._metrics_factory = metrics_factory
        self._probe_fn = probe_fn
        self._eval_runner = eval_runner
        self._snapshot_identity_fn = snapshot_identity_fn

    def close(self) -> None:
        self._components.close()

    def _evaluate_deadline(self, job: WorkerJob) -> None:
        if self._clock() >= job.deadline_at:
            raise WorkerJobError("timeout", fatal=True)

    def _ensure_database_ready(self, job: WorkerJob) -> None:
        probe = self._probe_fn or _default_probe
        try:
            status = probe(self._components.embedder)
        except Exception:
            raise WorkerJobError("graph_unavailable", fatal=False) from None
        if database_readiness_problem(status) is not None:
            raise WorkerJobError("graph_unavailable", fatal=False)
        self._evaluate_deadline(job)

    def _metrics_snapshot(self, metrics: Any) -> dict[str, Any]:
        snapshot = (
            metrics.snapshot() if callable(getattr(metrics, "snapshot", None)) else {}
        )
        if not isinstance(snapshot, dict) or not _is_json_safe(snapshot):
            raise WorkerJobError("internal_error", fatal=True)
        return snapshot

    @staticmethod
    def _agent_result_dict(value: object) -> dict[str, Any]:
        if isinstance(value, AgentResult):
            return value.model_dump(mode="json")
        try:
            return AgentResult.model_validate(value).model_dump(mode="json")
        except Exception:
            raise WorkerJobError("internal_error", fatal=True) from None

    def _normalize_eval_outcome(
        self,
        job: WorkerJob,
        outcome: object,
        metrics: Any,
    ) -> dict[str, Any]:
        snapshot = self._metrics_snapshot(metrics)
        observed_uids = _observed_uids_from_snapshot(snapshot)
        review_result: AgentResult | None = None
        if isinstance(outcome, AgentResult):
            result = outcome
            payload: dict[str, Any] = {
                "status": result.status,
                "stop_reason": result.stop_reason,
                "usage": result.usage.model_dump(mode="json"),
                "metrics": snapshot,
                "observed_uids": observed_uids,
            }
            review_result = result
        elif isinstance(outcome, EvalRunOutcome):
            if not isinstance(outcome.result, dict) or not _is_json_safe(
                outcome.result
            ):
                raise WorkerJobError("internal_error", fatal=True)
            payload = dict(outcome.result)
            raw_review = payload.pop("review_result", None)
            payload["metrics"] = snapshot
            payload["observed_uids"] = observed_uids
            if outcome.agent_result is not None:
                if isinstance(outcome.agent_result, AgentResult):
                    review_result = outcome.agent_result
                else:
                    try:
                        review_result = AgentResult.model_validate(outcome.agent_result)
                    except Exception:
                        raise WorkerJobError("internal_error", fatal=True) from None
            elif job.review and raw_review is not None:
                try:
                    review_result = AgentResult.model_validate(raw_review)
                except Exception:
                    raise WorkerJobError("internal_error", fatal=True) from None
        elif isinstance(outcome, dict):
            if not _is_json_safe(outcome):
                raise WorkerJobError("internal_error", fatal=True)
            payload = dict(outcome)
            raw_review = payload.pop("review_result", None)
            payload["metrics"] = snapshot
            payload["observed_uids"] = observed_uids
            if job.review and raw_review is not None:
                try:
                    review_result = AgentResult.model_validate(raw_review)
                except Exception:
                    raise WorkerJobError("internal_error", fatal=True) from None
        else:
            raise WorkerJobError("internal_error", fatal=True)
        if job.review and review_result is not None:
            payload["review_result"] = review_result.model_dump(mode="json")
        else:
            payload.pop("review_result", None)
        return payload

    def execute(
        self,
        job: WorkerJob,
        *,
        emit_progress: Callable[[dict[str, Any]], None],
    ) -> dict[str, Any]:
        if not isinstance(job, WorkerJob):
            raise TypeError("job must be a WorkerJob")
        if job.generation != self._generation:
            raise WorkerJobError("stale_generation", fatal=True)
        self._evaluate_deadline(job)

        if job.kind == "probe":
            probe = self._probe_fn or _default_probe
            try:
                status = probe(self._components.embedder)
            except Exception:
                raise WorkerJobError("graph_unavailable", fatal=False) from None
            if not isinstance(status, dict) or not _is_json_safe(status):
                raise WorkerJobError("internal_error", fatal=True)
            self._evaluate_deadline(job)
            result = dict(status)
            if job.snapshot_probe:
                self._evaluate_deadline(job)
                identity_fn = self._snapshot_identity_fn or _default_snapshot_identity
                try:
                    identity = identity_fn(self._components.embedder)
                except WorkerJobError:
                    raise
                except Exception:
                    self._evaluate_deadline(job)
                    raise WorkerJobError(
                        "snapshot_identity_unavailable", fatal=False
                    ) from None
                self._evaluate_deadline(job)
                if not isinstance(identity, dict) or not _is_json_safe(identity):
                    raise WorkerJobError("snapshot_identity_unavailable", fatal=False)
                result.update(identity)
                if not _is_json_safe(result):
                    raise WorkerJobError("snapshot_identity_unavailable", fatal=False)
                self._evaluate_deadline(job)
            return result

        variant = job.variant if job.kind == "eval" else None
        if job.kind == "eval" and variant not in self._EVAL_VARIANTS:
            raise WorkerJobError("unsupported_variant", fatal=False)
        self._ensure_database_ready(job)

        metrics_factory = self._metrics_factory or _default_metrics_factory
        metrics = metrics_factory(job.generation, job.request_id, emit_progress)
        toolbox_factory = self._toolbox_factory or _default_toolbox_factory
        toolbox = toolbox_factory(
            self._components.embedder,
            self._components.reranker,
            run_id=secrets.token_hex(4),
            metrics=metrics,
        )
        from legal_scraper.research_agent.loop import AgentLimits

        limits = AgentLimits(clock=self._clock)
        history = [message.model_dump() for message in job.history]
        question = job.question
        assert question is not None
        try:
            if job.kind == "chat" or variant in self._AGENT_EVAL_VARIANTS:
                allow_follow = job.kind == "chat" or variant == "agent"
                run_agent_fn = self._run_agent_fn or _default_run_agent
                outcome: object = run_agent_fn(
                    question,
                    history,
                    self._components.provider,
                    toolbox,
                    limits,
                    session_id=job.session_id,
                    metrics=metrics,
                    deadline_at=job.deadline_at,
                    allow_follow=allow_follow,
                )
            else:
                eval_runner = self._eval_runner or _default_eval_runner
                outcome = eval_runner(
                    variant,
                    question=question,
                    history=history,
                    session_id=job.session_id,
                    embedder=self._components.embedder,
                    reranker=self._components.reranker,
                    provider=self._components.provider,
                    toolbox=toolbox,
                    limits=limits,
                    metrics=metrics,
                    deadline_at=job.deadline_at,
                )
        except WorkerJobError:
            raise
        except Exception as exc:
            raise _translate_job_error(exc) from None
        self._evaluate_deadline(job)
        if job.kind == "chat":
            return self._agent_result_dict(outcome)
        return self._normalize_eval_outcome(job, outcome, metrics)


class WorkerSession:
    """Synchronous request/response loop for one worker generation."""

    def __init__(
        self,
        conn: Connection,
        runtime: WorkerRuntime,
        *,
        generation: int,
        frame_limit_bytes: int = MAX_FRAME_BYTES,
    ) -> None:
        if (
            isinstance(generation, bool)
            or not isinstance(generation, int)
            or generation < 1
        ):
            raise ValueError("generation must be a positive integer")
        if (
            isinstance(frame_limit_bytes, bool)
            or not isinstance(frame_limit_bytes, int)
            or frame_limit_bytes < 1
        ):
            raise ValueError("frame_limit_bytes must be a positive integer")
        self._conn = conn
        self._runtime = runtime
        self._generation = generation
        self._frame_limit_bytes = frame_limit_bytes

    def _close_connection(self) -> None:
        try:
            self._conn.close()
        except Exception:
            pass

    def _send_payload(self, payload: bytes) -> bool:
        try:
            self._conn.send_bytes(payload)
        except (OSError, EOFError, ValueError):
            self._close_connection()
            return False
        return True

    def _encode(self, packet: BaseModel) -> bytes | None:
        try:
            return encode_packet(packet, max_bytes=self._frame_limit_bytes)
        except (FrameTooLargeError, ProtocolError):
            return None

    def _build_failure(
        self,
        *,
        code: str,
        fatal: bool,
        request_id: str | None,
        stage: str,
        detail: str | None,
    ) -> FailurePacket | None:
        try:
            return FailurePacket(
                type="failure",
                generation=self._generation,
                request_id=request_id,
                stage=stage,
                code=code,
                detail=detail,
                fatal=fatal,
            )
        except ValidationError:
            return None

    def _send_failure(
        self,
        *,
        code: str,
        fatal: bool,
        request_id: str | None = None,
        stage: str = "job",
        detail: str | None = None,
    ) -> bool:
        """Send a failure terminal packet; True only if the original packet was sent.

        If encoding the original failure fails, attempt a minimal fallback (without
        detail/request id), then close the connection so the parent sees EOF instead
        of waiting for a timeout. Progress encode failures are handled separately and
        intentionally dropped without ending the job.
        """

        original = self._build_failure(
            code=code,
            fatal=fatal,
            request_id=request_id,
            stage=stage,
            detail=detail,
        )
        if original is not None:
            payload = self._encode(original)
            if payload is not None:
                return self._send_payload(payload)
        candidates: list[tuple[str, str | None]] = []
        if detail is not None:
            candidates.append((code, request_id))
            if request_id is not None:
                candidates.append((code, None))
        elif request_id is not None:
            candidates.append((code, None))
        if code != "protocol_error":
            candidates.append(("protocol_error", None))
        for fallback_code, fallback_request_id in candidates:
            fallback = self._build_failure(
                code=fallback_code,
                fatal=fatal,
                request_id=fallback_request_id,
                stage=stage,
                detail=None,
            )
            if fallback is None:
                continue
            payload = self._encode(fallback)
            if payload is None:
                continue
            self._send_payload(payload)
            break
        self._close_connection()
        return False

    def _send_ready(self) -> bool:
        try:
            payload = encode_packet(
                ReadyPacket(type="ready", generation=self._generation),
                max_bytes=self._frame_limit_bytes,
            )
        except FrameTooLargeError:
            self._send_failure(
                code="frame_too_large",
                fatal=False,
                stage="startup",
            )
            self._close_connection()
            return False
        except ProtocolError:
            self._send_failure(
                code="protocol_error",
                fatal=False,
                stage="startup",
            )
            self._close_connection()
            return False
        return self._send_payload(payload)

    def _send_result(self, request_id: str, result: dict[str, Any]) -> bool:
        try:
            payload = encode_packet(
                ResultPacket(
                    type="result",
                    generation=self._generation,
                    request_id=request_id,
                    result=result,
                ),
                max_bytes=self._frame_limit_bytes,
            )
        except FrameTooLargeError:
            self._send_failure(
                code="frame_too_large",
                fatal=True,
                request_id=request_id,
            )
            self._close_connection()
            return False
        except (ValidationError, ProtocolError):
            self._send_failure(
                code="internal_error",
                fatal=True,
                request_id=request_id,
            )
            self._close_connection()
            return False
        return self._send_payload(payload)

    def serve(self) -> None:
        try:
            if not self._send_ready():
                return
            while True:
                try:
                    data = self._conn.recv_bytes(self._frame_limit_bytes)
                except (EOFError, OSError, ValueError):
                    return
                try:
                    command = decode_command(data, max_bytes=self._frame_limit_bytes)
                except ProtocolError:
                    self._send_failure(code="protocol_error", fatal=True)
                    return
                if isinstance(command, ShutdownCommand):
                    if command.generation != self._generation:
                        self._send_failure(code="stale_generation", fatal=True)
                    return
                if command.generation != self._generation:
                    self._send_failure(
                        code="stale_generation",
                        fatal=True,
                        request_id=command.request_id,
                    )
                    return
                disconnected = False

                def emit_progress(
                    event: dict[str, Any], job: WorkerJob = command
                ) -> None:
                    nonlocal disconnected
                    try:
                        packet = ProgressPacket(
                            type="progress",
                            generation=self._generation,
                            request_id=job.request_id,
                            event=event,
                        )
                    except ValidationError:
                        return
                    payload = self._encode(packet)
                    if payload is None:
                        # Progress is best-effort: encode failures are dropped without
                        # aborting the job. Terminal packets never take this path.
                        return
                    if not self._send_payload(payload):
                        disconnected = True

                try:
                    result = self._runtime.execute(command, emit_progress=emit_progress)
                except WorkerJobError as exc:
                    sent = self._send_failure(
                        code=exc.code,
                        detail=exc.detail,
                        fatal=exc.fatal,
                        request_id=command.request_id,
                    )
                    if not sent or exc.fatal or disconnected:
                        return
                    continue
                except Exception:
                    self._send_failure(
                        code="internal_error",
                        fatal=True,
                        request_id=command.request_id,
                    )
                    return
                if disconnected:
                    return
                if not self._send_result(command.request_id, result):
                    return
        finally:
            self._runtime.close()


def _close_quietly(conn: Connection) -> None:
    try:
        conn.close()
    except Exception:
        pass


def _send_startup_failure(
    conn: Connection,
    generation: int,
    *,
    code: str,
    detail: str | None,
    fatal: bool,
) -> None:
    try:
        packet = FailurePacket(
            type="failure",
            generation=generation,
            request_id=None,
            stage="startup",
            code=code,
            detail=detail,
            fatal=fatal,
        )
        conn.send_bytes(encode_packet(packet))
    except Exception:
        pass


def worker_main(conn: Connection, generation: int) -> None:
    """Module-level spawn entry point for one worker generation."""

    try:
        components = initialize_components()
    except WorkerInitFailure as exc:
        _send_startup_failure(
            conn,
            generation,
            code=exc.code,
            detail=exc.detail,
            fatal=exc.fatal,
        )
        _close_quietly(conn)
        return
    except Exception:
        _send_startup_failure(
            conn,
            generation,
            code="initialization_error",
            detail=None,
            fatal=False,
        )
        _close_quietly(conn)
        return
    runtime = WorkerRuntime(components, generation=generation)
    session = WorkerSession(conn, runtime, generation=generation)
    try:
        session.serve()
    finally:
        runtime.close()
        _close_quietly(conn)


__all__ = [
    "MAX_FRAME_BYTES",
    "EvalRunOutcome",
    "FailurePacket",
    "FrameTooLargeError",
    "ProgressPacket",
    "ProtocolError",
    "ReadyPacket",
    "ResultPacket",
    "ShutdownCommand",
    "WorkerComponents",
    "WorkerHistoryMessage",
    "WorkerInitFailure",
    "WorkerJob",
    "WorkerJobError",
    "WorkerReply",
    "WorkerRuntime",
    "WorkerSession",
    "database_readiness_problem",
    "decode_command",
    "decode_worker_packet",
    "encode_packet",
    "initialize_components",
    "worker_main",
]
