"""FastAPI backend for the Vietnamese Legal Graph RAG application."""

from __future__ import annotations

import os
import re
import secrets
import time
from contextlib import asynccontextmanager
from typing import Any, Callable, Literal

import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from neo4j.exceptions import Neo4jError, ServiceUnavailable
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from legal_scraper.config import ConfigurationError, RuntimeConfig
from legal_scraper.research_agent.contracts import AgentResult, Claim, TraceEvent
from legal_scraper.research_agent.worker import WorkerJob


try:
    from dotenv import load_dotenv
except ModuleNotFoundError:  # pragma: no cover

    def load_dotenv(*args, **kwargs):
        return False


load_dotenv()


_MAX_CHAT_MESSAGE_CHARS = 20000
_MAX_CHAT_HISTORY_MESSAGES = 100
_MAX_CHAT_HISTORY_TOTAL_CHARS = 40000
_AGENT_REQUEST_TIMEOUT_SECONDS = 120.0
_AGENT_PROBE_TIMEOUT_SECONDS = 5.0
_READY_RETRY_AFTER_SECONDS = 2
_RETRY_AFTER_HEADERS = {"Retry-After": str(_READY_RETRY_AFTER_SECONDS)}
_SAFE_ERROR_CODE_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_SAFE_SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_AGENT_WORKER_FATAL_CODES = frozenset(
    {
        "missing_credentials",
        "invalid_model",
        "unsupported_model",
        "unauthorized",
        "forbidden",
        "configuration_error",
    }
)
_AGENT_SAFE_ERROR_DETAILS = frozenset(
    {
        "OPENCODE_API_KEY",
        "OPENCODE_GO_MODEL",
        "NEO4J_URI",
        "NEO4J_USER",
        "NEO4J_PASSWORD",
        "NEO4J_DATABASE",
    }
)
_READY_TRANSIENT_FAILURE_CODES = frozenset(
    {
        "busy",
        "not_ready",
        "stale_generation",
        "closed",
        "worker_crashed",
        "protocol_error",
        "frame_too_large",
        "internal_error",
        "timeout",
    }
)


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: str = Field(..., pattern="^(user|assistant)$")
    content: str = Field(..., max_length=_MAX_CHAT_MESSAGE_CHARS)


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    chat_history: list[ChatMessage] = Field(
        default_factory=list, max_length=_MAX_CHAT_HISTORY_MESSAGES
    )
    conversation_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{8,128}$")

    @field_validator("query")
    @classmethod
    def _query_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("query must not be blank")
        return value

    @model_validator(mode="after")
    def _bounded_history_total(self) -> "ChatRequest":
        total = sum(len(message.content) for message in self.chat_history)
        if total > _MAX_CHAT_HISTORY_TOTAL_CHARS:
            raise ValueError("chat_history total content is too long")
        return self

    decompose: bool = True
    hybrid: bool = True
    aggregate: str = Field(default="rrf", pattern="^(rrf|mean_score|max)$")
    fetch_k: int = Field(default=30, ge=1, le=200)
    rerank_top: int = Field(default=15, ge=1, le=100)
    top_k: int = Field(default=8, ge=1, le=50)
    max_history: int = Field(default=10, ge=1, le=50)
    labels: list[Literal["Article", "Clause", "Point"]] = Field(
        default_factory=lambda: ["Article", "Clause", "Point"]
    )
    expand: bool = False


class AmendmentItem(BaseModel):
    document_number: str | None = None
    document_title: str | None = None
    provision: str | None = None
    relation_type: str | None = None
    effective_date: str | None = None
    status: str | None = None
    source_url: str | None = None


class SourceItem(BaseModel):
    uid: str
    label: str
    score: float | None = None
    uid_formatted: str
    context_snippet: str
    evidence_excerpt: str | None = None
    evidence_id: str | None = None
    document_number: str | None = None
    document_title: str | None = None
    source_url: str | None = None
    effective_date: str | None = None
    expire_date: str | None = None
    status: str | None = None
    amended_by: list[AmendmentItem] = Field(default_factory=list)


class ChatResponse(BaseModel):
    answer: str
    intent: str
    mode: str = "real"
    sources: list[SourceItem] = Field(default_factory=list)
    timings: dict[str, float] = Field(default_factory=dict)
    rewritten_query: str | None = None
    sub_queries: list[str] = Field(default_factory=list)
    cypher_query: str | None = None
    strategy: str | None = None
    status: str | None = None
    claims: list[Claim] | None = None
    trace: list[TraceEvent] | None = None
    stop_reason: str | None = None
    missing: list[str] = Field(default_factory=list)


_components: dict[str, Any] = {}


def _demo_mode_enabled() -> bool:
    return os.getenv("LEGALQA_DEMO", "").lower() in {"1", "true", "yes", "on"}


def _configured_runtime_hint() -> str:
    if os.getenv("LEGALQA_CHAT_RUNTIME", "").strip().lower() == "agent":
        return "agent"
    if _demo_mode_enabled():
        return "demo"
    return "pipeline"


def _runtime_name() -> str:
    runtime = _components.get("runtime")
    if runtime in {"demo", "pipeline", "agent"}:
        return runtime
    if _components.get("demo_mode"):
        return "demo"
    if _components.get("agent_supervisor") is not None:
        return "agent"
    return "pipeline"


def _detect_reranker_device() -> str:
    try:
        import torch
    except Exception:
        return "cpu"
    try:
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize shared components and expose startup failures via readiness."""
    try:
        settings = RuntimeConfig.from_env()
    except ConfigurationError as exc:
        _components.clear()
        _components["runtime"] = _configured_runtime_hint()
        _components["startup_error"] = str(exc)
        print(f"[api] Configuration error: {exc}")
        yield
        _components.clear()
        return

    if settings.demo_mode:
        _components.update(
            {
                "runtime": "demo",
                "demo_mode": True,
                "provider": "demo",
                "model_name": "offline-demo",
                "settings": settings,
            }
        )
        print("[api] Demo mode enabled. Heavy RAG components were not loaded.")
        yield
        _components.clear()
        return

    if settings.chat_runtime == "agent":
        from legal_scraper.research_agent.supervisor import WorkerSupervisor

        assert settings.neo4j is not None
        assert settings.opencode_go is not None
        _components.update(
            {
                "runtime": "agent",
                "settings": settings,
                "provider": "opencode-go",
                "model_name": settings.opencode_go.model,
                "reranker_device": _detect_reranker_device(),
            }
        )
        print("[api] Starting research agent worker...")
        started = time.time()
        supervisor = None
        try:
            supervisor = WorkerSupervisor()
            supervisor.start()
            _components["agent_supervisor"] = supervisor
            print(f"[api] Agent worker started in {time.time() - started:.1f}s")
        except Exception as exc:
            if supervisor is not None:
                try:
                    supervisor.close()
                except Exception:
                    pass
            _components.pop("agent_supervisor", None)
            _components["startup_error"] = "Agent worker initialization failed"
            print(f"[api] Agent worker initialization failed: {type(exc).__name__}")

        try:
            yield
        finally:
            current_supervisor = _components.get("agent_supervisor")
            if current_supervisor is not None:
                try:
                    current_supervisor.close()
                except Exception as exc:
                    print(f"[api] Agent worker shutdown failed: {type(exc).__name__}")
            _components.clear()
            print("[api] Shutdown complete.")
        return

    from legal_scraper.embedder import Neo4jEmbedder
    from legal_scraper.generator import AnswerGenerator
    from legal_scraper.query_rewriter import QueryRewriter
    from legal_scraper.reranker import VietnameseReranker
    from legal_scraper.router import QueryRouter

    assert settings.neo4j is not None
    assert settings.llm is not None
    embedder = None
    print("[api] Initializing full RAG components...")
    started = time.time()
    try:
        embedder = Neo4jEmbedder(
            uri=settings.neo4j.uri,
            user=settings.neo4j.user,
            password=settings.neo4j.password,
            database=settings.neo4j.database,
        )
        rewriter = QueryRewriter()
        router = QueryRouter()
        generator = AnswerGenerator(raise_on_error=True)
        reranker = VietnameseReranker()

        cypher_tool = None
        if settings.enable_cypher_query:
            if settings.llm.provider != "openrouter":
                print("[api] Cypher queries require LLM_PROVIDER=openrouter; disabled.")
            else:
                try:
                    from legal_scraper.text2cypher import Neo4jGeminiQuery

                    cypher_tool = Neo4jGeminiQuery(
                        url=settings.neo4j.uri,
                        user=settings.neo4j.user,
                        password=settings.neo4j.password,
                        gemini_api_key=settings.llm.api_key,
                    )
                except Exception as exc:
                    print(f"[api] Cypher tool disabled: {exc}")

        _components.update(
            {
                "runtime": "pipeline",
                "settings": settings,
                "embedder": embedder,
                "rewriter": rewriter,
                "router": router,
                "generator": generator,
                "reranker": reranker,
                "cypher_tool": cypher_tool,
                "provider": settings.llm.provider,
                "model_name": settings.llm.model,
                "reranker_device": reranker.device,
            }
        )
        print(f"[api] Components loaded in {time.time() - started:.1f}s")
    except Exception as exc:
        if embedder is not None:
            embedder.close()
        _components.clear()
        _components["runtime"] = "pipeline"
        _components["startup_error"] = f"Component initialization failed: {exc}"
        print(f"[api] Component initialization failed: {exc}")

    yield

    current_embedder = _components.get("embedder")
    if current_embedder is not None:
        current_embedder.close()
    _components.clear()
    print("[api] Shutdown complete.")


app = FastAPI(
    title="Legal QA API",
    description="Vietnamese traffic-law Graph RAG chatbot API",
    version="1.0.0",
    lifespan=lifespan,
)

allow_origins = [
    origin.strip()
    for origin in os.getenv("ALLOWED_ORIGINS", "http://localhost:8501").split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


def _database_readiness(embedder) -> dict[str, Any]:
    return embedder.get_database_status()


def _database_readiness_problem(status: object) -> str | dict[str, object] | None:
    from legal_scraper.research_agent.worker import database_readiness_problem

    return database_readiness_problem(status)


def _validate_database_status(status: object) -> dict[str, Any]:
    problem = _database_readiness_problem(status)
    if problem is not None:
        raise HTTPException(status_code=503, detail=problem)
    if not isinstance(status, dict):
        raise HTTPException(
            status_code=503,
            detail="Neo4j is unavailable; start or configure the database",
        )
    return status


def _agent_supervisor_state(supervisor: Any) -> str | None:
    if supervisor is None:
        return None
    try:
        state = supervisor.state()
    except Exception:
        return None
    return state if isinstance(state, str) else None


def _agent_worker_error_summary(supervisor: Any) -> str | None:
    if supervisor is None:
        return None
    state = _agent_supervisor_state(supervisor)
    if state is None:
        return "The research agent is unavailable."
    if state in {"ready", "starting", "recovering"}:
        return None
    if state not in {"degraded", "closing", "closed"}:
        return None
    code = getattr(supervisor, "last_error_code", None)
    detail = getattr(supervisor, "last_error_detail", None)
    if isinstance(code, str) and _SAFE_ERROR_CODE_RE.fullmatch(code):
        message = f"The research agent is unavailable: {code}"
        if isinstance(detail, str) and detail in _AGENT_SAFE_ERROR_DETAILS:
            message += f" ({detail})"
        return message
    return "The research agent is unavailable."


def _ready_retry_headers(
    supervisor: Any, *, reply_code: Any = None
) -> dict[str, str] | None:
    state = _agent_supervisor_state(supervisor)
    if state in {"busy", "recovering", "starting"}:
        return dict(_RETRY_AFTER_HEADERS)
    if isinstance(reply_code, str) and reply_code in _READY_TRANSIENT_FAILURE_CODES:
        return dict(_RETRY_AFTER_HEADERS)
    return None


def _deadline_after(supervisor: Any, timeout_seconds: float) -> float:
    try:
        deadline = float(supervisor.deadline_after(timeout_seconds))
    except Exception:
        raise HTTPException(status_code=503, detail=_AGENT_ERROR_DETAILS[503]) from None
    return deadline


def _deadline_passed(supervisor: Any, deadline_at: float) -> bool:
    try:
        now = float(supervisor.deadline_after(0.0))
    except Exception:
        return True
    return now >= deadline_at


def _reply_matches_job(job: WorkerJob, reply: Any) -> bool:
    return (
        getattr(reply, "generation", None) == job.generation
        and getattr(reply, "request_id", None) == job.request_id
        and getattr(reply, "kind", None) == job.kind
    )


def _probe_llm(settings: RuntimeConfig) -> None:
    assert settings.llm is not None
    headers = {}
    if settings.llm.api_key != "not-needed":
        headers["Authorization"] = f"Bearer {settings.llm.api_key}"
    try:
        response = requests.get(settings.llm.models_url, headers=headers, timeout=8)
    except requests.RequestException as exc:
        raise RuntimeError("LLM endpoint is unreachable") from exc
    if response.status_code >= 400:
        raise RuntimeError(
            f"LLM endpoint returned HTTP {response.status_code}; check URL and API key"
        )


def _require_ready(*, check_llm: bool = False) -> dict[str, Any]:
    startup_error = _components.get("startup_error")
    if startup_error:
        raise HTTPException(status_code=503, detail=startup_error)
    runtime = _runtime_name()
    if _components.get("demo_mode"):
        return {"status": "ready", "mode": "demo", "runtime": "demo"}
    embedder = _components.get("embedder")
    settings = _components.get("settings")
    if embedder is None or settings is None:
        raise HTTPException(status_code=503, detail="Components are initializing")
    try:
        database = _database_readiness(embedder)
    except (Neo4jError, ServiceUnavailable, OSError) as exc:
        raise HTTPException(
            status_code=503,
            detail="Neo4j is unavailable; start or configure the database",
        ) from exc
    database = _validate_database_status(database)
    if check_llm and runtime != "agent":
        try:
            _probe_llm(settings)
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"status": "ready", "mode": "real", "runtime": runtime, **database}


@app.get("/health")
def health():
    """Liveness endpoint. Use /ready before routing user traffic."""
    startup_error = _components.get("startup_error")
    runtime = _runtime_name()
    if runtime == "agent":
        supervisor = _components.get("agent_supervisor")
        if not startup_error:
            startup_error = _agent_worker_error_summary(supervisor)
        state = _agent_supervisor_state(supervisor)
        ready = supervisor is not None and not startup_error and state == "ready"
        return {
            "status": "ok" if ready else "degraded",
            "ready": ready,
            "runtime": "agent",
            "demo_mode": False,
            "provider": _components.get("provider"),
            "model": _components.get("model_name"),
            "reranker_device": _components.get("reranker_device"),
            "startup_error": startup_error,
        }
    initialized = bool(_components) and not startup_error
    return {
        "status": "ok" if initialized else "degraded",
        "ready": initialized,
        "runtime": runtime,
        "demo_mode": bool(_components.get("demo_mode")),
        "provider": _components.get("provider"),
        "model": _components.get("model_name"),
        "reranker_device": _components.get("reranker_device"),
        "startup_error": startup_error,
    }


@app.get("/ready")
def ready(check_llm: bool = False):
    """Readiness endpoint for configuration, data, indexes and optional LLM probe."""
    if _runtime_name() == "agent":
        return _agent_ready()
    return _require_ready(check_llm=check_llm)


def _generate(call: Callable[[], str]) -> str:
    from legal_scraper.generator import AnswerGenerationError

    try:
        return call()
    except AnswerGenerationError as exc:
        raise HTTPException(
            status_code=502,
            detail="The LLM provider failed to generate an answer; check provider logs and credentials",
        ) from exc


def _complete_timings(
    timings: dict[str, float], request_started: float
) -> dict[str, float]:
    completed = dict(timings)
    completed["total"] = round(time.perf_counter() - request_started, 3)
    return completed


_AGENT_PROVIDER_ERROR_STATUSES: dict[str, int] = {
    "rate_limited": 429,
    "timeout": 504,
    "protocol_error": 502,
    "invalid_tool_call": 502,
    "invalid_tool_id": 502,
    "truncated": 502,
    "missing_credentials": 503,
    "invalid_model": 503,
    "unsupported_model": 503,
    "unauthorized": 503,
    "forbidden": 503,
    "network_error": 503,
    "unexpected_status": 503,
}
_AGENT_ERROR_DETAILS: dict[int, str] = {
    504: "The research agent timed out.",
    429: "The research agent rate limit was exceeded.",
    502: "The research agent returned an invalid model response.",
    503: "The research agent is unavailable.",
}


def _agent_ready() -> dict[str, Any]:
    startup_error = _components.get("startup_error")
    if startup_error:
        raise HTTPException(status_code=503, detail=startup_error)
    supervisor = _components.get("agent_supervisor")
    if supervisor is None:
        raise HTTPException(status_code=503, detail=_AGENT_ERROR_DETAILS[503])
    state = _agent_supervisor_state(supervisor)
    if state in {"busy", "recovering", "starting"}:
        raise HTTPException(
            status_code=503,
            detail=_AGENT_ERROR_DETAILS[503],
            headers=dict(_RETRY_AFTER_HEADERS),
        )
    if state == "degraded":
        detail = _agent_worker_error_summary(supervisor) or _AGENT_ERROR_DETAILS[503]
        code = getattr(supervisor, "last_error_code", None)
        headers = (
            None if code in _AGENT_WORKER_FATAL_CODES else dict(_RETRY_AFTER_HEADERS)
        )
        raise HTTPException(status_code=503, detail=detail, headers=headers)
    if state != "ready":
        raise HTTPException(status_code=503, detail=_AGENT_ERROR_DETAILS[503])

    deadline_at = _deadline_after(supervisor, _AGENT_PROBE_TIMEOUT_SECONDS)
    try:
        generation = supervisor.generation
    except Exception:
        raise HTTPException(status_code=503, detail=_AGENT_ERROR_DETAILS[503]) from None
    try:
        probe_job = WorkerJob(
            generation=generation,
            request_id=secrets.token_hex(8),
            kind="probe",
            session_id="probe",
            deadline_at=deadline_at,
        )
    except Exception:
        raise HTTPException(status_code=503, detail=_AGENT_ERROR_DETAILS[503]) from None
    try:
        reply = supervisor.execute(probe_job, deadline_at=deadline_at)
    except Exception:
        raise HTTPException(status_code=503, detail=_AGENT_ERROR_DETAILS[503]) from None
    if _deadline_passed(supervisor, deadline_at):
        raise HTTPException(
            status_code=503,
            detail=_AGENT_ERROR_DETAILS[503],
            headers=_ready_retry_headers(supervisor),
        )
    if not _reply_matches_job(probe_job, reply):
        raise HTTPException(
            status_code=503,
            detail=_AGENT_ERROR_DETAILS[503],
            headers=_ready_retry_headers(supervisor),
        )
    status = getattr(reply, "status", None)
    if status == "timeout":
        raise HTTPException(
            status_code=503,
            detail=_AGENT_ERROR_DETAILS[503],
            headers=dict(_RETRY_AFTER_HEADERS),
        )
    if status == "failure":
        reply_code = getattr(reply, "code", None)
        if reply_code == "graph_unavailable":
            raise HTTPException(
                status_code=503,
                detail="Neo4j is unavailable; start or configure the database",
            )
        raise HTTPException(
            status_code=503,
            detail=_AGENT_ERROR_DETAILS[503],
            headers=_ready_retry_headers(supervisor, reply_code=reply_code),
        )
    if status != "result" or not isinstance(getattr(reply, "result", None), dict):
        raise HTTPException(
            status_code=503,
            detail=_AGENT_ERROR_DETAILS[503],
            headers=_ready_retry_headers(supervisor),
        )
    try:
        database = _validate_database_status(reply.result)
    except HTTPException as exc:
        headers = _ready_retry_headers(supervisor)
        if exc.headers:
            headers = exc.headers
        raise HTTPException(
            status_code=503, detail=exc.detail, headers=headers
        ) from None
    return {"status": "ready", "mode": "real", "runtime": "agent", **database}


def _agent_failure_http_error(reply: Any, supervisor: Any) -> HTTPException:
    code = getattr(reply, "code", None)
    if code == "graph_unavailable":
        return HTTPException(
            status_code=503,
            detail="Neo4j is unavailable; start or configure the database",
        )
    if isinstance(code, str) and code in _AGENT_PROVIDER_ERROR_STATUSES:
        status_code = _AGENT_PROVIDER_ERROR_STATUSES[code]
        if code == "protocol_error" and _agent_supervisor_state(supervisor) in {
            "recovering",
            "degraded",
            "closing",
            "closed",
        }:
            status_code = 503
        return HTTPException(
            status_code=status_code,
            detail=_AGENT_ERROR_DETAILS.get(status_code, _AGENT_ERROR_DETAILS[503]),
        )
    return HTTPException(status_code=503, detail=_AGENT_ERROR_DETAILS[503])


def _run_agent_chat(req: ChatRequest) -> ChatResponse:
    if any(message.model_extra for message in req.chat_history):
        raise HTTPException(
            status_code=422,
            detail="Agent chat history accepts only role and content",
        )

    if _components.get("startup_error"):
        raise HTTPException(status_code=503, detail=_AGENT_ERROR_DETAILS[503])
    supervisor = _components.get("agent_supervisor")
    if supervisor is None:
        raise HTTPException(status_code=503, detail=_AGENT_ERROR_DETAILS[503])

    request_deadline = _deadline_after(supervisor, _AGENT_REQUEST_TIMEOUT_SECONDS)
    conversation_id = req.conversation_id or secrets.token_hex(16)
    history = [
        {"role": message.role, "content": message.content}
        for message in req.chat_history
    ][-req.max_history * 2 :]
    if (
        not _SAFE_SESSION_RE.fullmatch(conversation_id)
        or len(history) > _MAX_CHAT_HISTORY_MESSAGES
        or sum(len(item["content"]) for item in history) > _MAX_CHAT_HISTORY_TOTAL_CHARS
    ):
        raise HTTPException(status_code=422, detail="Invalid chat request")

    if _agent_supervisor_state(supervisor) != "ready":
        raise HTTPException(status_code=503, detail=_AGENT_ERROR_DETAILS[503])

    try:
        generation = supervisor.generation
    except Exception:
        raise HTTPException(status_code=503, detail=_AGENT_ERROR_DETAILS[503]) from None
    try:
        job = WorkerJob(
            generation=generation,
            request_id=secrets.token_hex(8),
            kind="chat",
            question=req.query,
            history=history,
            session_id=conversation_id,
            deadline_at=request_deadline,
        )
    except ValidationError:
        raise HTTPException(status_code=422, detail="Invalid chat request") from None
    except Exception:
        raise HTTPException(status_code=503, detail=_AGENT_ERROR_DETAILS[503]) from None

    try:
        reply = supervisor.execute(job, deadline_at=request_deadline)
    except Exception:
        raise HTTPException(status_code=503, detail=_AGENT_ERROR_DETAILS[503]) from None

    if _deadline_passed(supervisor, request_deadline):
        raise HTTPException(status_code=504, detail=_AGENT_ERROR_DETAILS[504])
    if not _reply_matches_job(job, reply):
        raise HTTPException(status_code=504, detail=_AGENT_ERROR_DETAILS[504])
    status = getattr(reply, "status", None)
    if status == "timeout":
        raise HTTPException(status_code=504, detail=_AGENT_ERROR_DETAILS[504])
    if status == "failure":
        raise _agent_failure_http_error(reply, supervisor)
    if status != "result" or not isinstance(getattr(reply, "result", None), dict):
        raise HTTPException(status_code=503, detail=_AGENT_ERROR_DETAILS[503])
    try:
        result = AgentResult.model_validate(reply.result)
    except Exception:
        raise HTTPException(status_code=502, detail=_AGENT_ERROR_DETAILS[502]) from None

    cited_ids = {
        evidence_id for claim in result.claims for evidence_id in claim.evidence_ids
    }
    seen_ids: set[str] = set()
    sources: list[SourceItem] = []
    for item in result.evidence:
        if item.evidence_id not in cited_ids or item.evidence_id in seen_ids:
            continue
        seen_ids.add(item.evidence_id)
        context = item.context or item.quote
        sources.append(
            SourceItem(
                uid=item.uid,
                label=item.label,
                score=None,
                evidence_id=item.evidence_id,
                uid_formatted=item.uid_formatted,
                context_snippet=context[:300],
                evidence_excerpt=item.quote,
                document_number=item.document_number,
                document_title=item.document_title,
                source_url=item.source_url,
                effective_date=item.effective_date,
                expire_date=item.expire_date,
                status=item.status,
                amended_by=[],
            )
        )

    return ChatResponse(
        answer=result.answer,
        intent="retrieve",
        mode="real",
        sources=sources,
        timings={"total": round(result.usage.elapsed_ms / 1000, 3)},
        strategy=result.strategy,
        status=result.status,
        claims=result.claims,
        trace=result.trace,
        stop_reason=result.stop_reason,
        missing=list(result.missing),
    )


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    if _components.get("demo_mode"):
        from legal_scraper.demo import build_demo_response

        demo_response = build_demo_response(req.query)
        demo_response["mode"] = "demo"
        return ChatResponse(**demo_response)

    if _runtime_name() == "agent":
        return _run_agent_chat(req)

    request_started = time.perf_counter()
    _require_ready(check_llm=False)

    from legal_scraper.embedder import Neo4jEmbedder

    embedder: Neo4jEmbedder = _components["embedder"]
    rewriter = _components["rewriter"]
    router = _components["router"]
    generator = _components["generator"]
    reranker = _components["reranker"]

    timings: dict[str, float] = {}
    history = [
        {"role": message.role, "content": message.content}
        for message in req.chat_history
    ]
    history = history[-req.max_history * 2 :]

    started = time.perf_counter()
    intent = router.route(req.query)
    timings["route"] = round(time.perf_counter() - started, 3)

    if intent == "reject":
        return ChatResponse(
            answer=(
                "Xin lỗi, tôi chỉ hỗ trợ câu hỏi về pháp luật giao thông đường bộ "
                "Việt Nam."
            ),
            intent=intent,
            timings=_complete_timings(timings, request_started),
        )

    if intent == "direct_answer":
        started = time.perf_counter()
        answer = _generate(lambda: generator.generate_direct_answer(req.query))
        timings["generation"] = round(time.perf_counter() - started, 3)
        return ChatResponse(
            answer=answer,
            intent=intent,
            timings=_complete_timings(timings, request_started),
        )

    started = time.perf_counter()
    rewritten_query = rewriter.rewrite(history, req.query)
    timings["rewrite"] = round(time.perf_counter() - started, 3)

    if intent == "cypher_query":
        cypher_tool = _components.get("cypher_tool")
        if cypher_tool is None:
            raise HTTPException(
                status_code=503,
                detail="Cypher query mode is disabled; set ENABLE_CYPHER_QUERY=1 with OpenRouter",
            )
        started = time.perf_counter()
        try:
            raw_result, generated_cypher = cypher_tool.run(rewritten_query)
        except Exception as exc:
            raise HTTPException(status_code=502, detail="Cypher query failed") from exc
        answer = (
            raw_result
            if isinstance(raw_result, str)
            else _generate(
                lambda: generator.generate_cypher_answer(
                    rewritten_query, str(raw_result)
                )
            )
        )
        timings["cypher"] = round(time.perf_counter() - started, 3)
        return ChatResponse(
            answer=answer,
            intent=intent,
            timings=_complete_timings(timings, request_started),
            rewritten_query=rewritten_query if rewritten_query != req.query else None,
            cypher_query=generated_cypher,
        )

    from legal_scraper.retrieval import retrieve_and_build_context

    try:
        retrieval = retrieve_and_build_context(
            embedder=embedder,
            reranker=reranker,
            query=rewritten_query,
            decompose=req.decompose,
            hybrid=req.hybrid,
            aggregate=req.aggregate,
            fetch_k=req.fetch_k,
            rerank_top=req.rerank_top,
            top_k=req.top_k,
            labels=req.labels,
            expand=req.expand,
        )
    except (Neo4jError, ServiceUnavailable, OSError) as exc:
        raise HTTPException(status_code=503, detail="Neo4j retrieval failed") from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail="Retrieval pipeline failed"
        ) from exc

    timings.update(retrieval.timings)
    if not retrieval.final_results:
        return ChatResponse(
            answer="Không tìm thấy kết quả phù hợp trong cơ sở dữ liệu pháp luật.",
            intent=intent,
            timings=_complete_timings(timings, request_started),
            rewritten_query=rewritten_query if rewritten_query != req.query else None,
            sub_queries=retrieval.sub_queries,
        )

    sources = []
    for result, (_, adjusted_score) in zip(
        retrieval.final_results, retrieval.final_scores
    ):
        context = retrieval.context_map.get((result.uid, result.label), "")
        evidence_start = context.find("\nĐiều ") + 1
        metadata = retrieval.source_metadata_map.get(result.uid, {})
        amendments = [
            AmendmentItem(
                document_number=amendment.get("amending_document_number"),
                document_title=amendment.get("amending_document_title"),
                provision=Neo4jEmbedder.format_uid_vn(
                    amendment.get("amending_uid", "")
                ),
                relation_type=amendment.get("relation_type"),
                effective_date=str(amendment["effect_date"])[:10]
                if amendment.get("effect_date")
                else None,
                status=amendment.get("status"),
                source_url=amendment.get("source_url"),
            )
            for amendment in retrieval.amends_map.get(result.uid, [])
        ]
        sources.append(
            SourceItem(
                uid=result.uid,
                label=result.label,
                score=round(adjusted_score, 4),
                uid_formatted=Neo4jEmbedder.format_uid_vn(result.uid),
                context_snippet=context[:300],
                evidence_excerpt=context[evidence_start:][:1800] or None,
                document_number=metadata.get("document_number"),
                document_title=metadata.get("document_title"),
                source_url=metadata.get("source_url"),
                effective_date=metadata.get("effective_date"),
                expire_date=metadata.get("expire_date"),
                status=metadata.get("status"),
                amended_by=amendments,
            )
        )

    started = time.perf_counter()
    answer = _generate(
        lambda: generator.generate_rag_answer(
            req.query,
            retrieval.context_str,
            rewritten_query=rewritten_query,
        )
    )
    timings["generation"] = round(time.perf_counter() - started, 3)
    answer = answer.encode("utf-8", errors="replace").decode("utf-8")

    return ChatResponse(
        answer=answer,
        intent=intent,
        sources=sources,
        timings=_complete_timings(timings, request_started),
        rewritten_query=rewritten_query if rewritten_query != req.query else None,
        sub_queries=retrieval.sub_queries,
    )


def main():
    import uvicorn

    host = os.getenv("LEGALQA_API_HOST", "127.0.0.1").strip() or "127.0.0.1"
    uvicorn.run(
        "legal_scraper.api:app",
        host=host,
        port=int(os.getenv("PORT", "8000")),
        reload=False,
    )


if __name__ == "__main__":
    main()
