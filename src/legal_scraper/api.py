"""FastAPI backend for the Vietnamese Legal Graph RAG application."""

from __future__ import annotations

import os
import secrets
import time
from contextlib import asynccontextmanager
from typing import Any, Callable, Literal

import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from neo4j.exceptions import Neo4jError, ServiceUnavailable
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from legal_scraper.config import ConfigurationError, RuntimeConfig
from legal_scraper.research_agent.contracts import Claim, TraceEvent


try:
    from dotenv import load_dotenv
except ModuleNotFoundError:  # pragma: no cover

    def load_dotenv(*args, **kwargs):
        return False


load_dotenv()


_MAX_CHAT_MESSAGE_CHARS = 20000
_MAX_CHAT_HISTORY_MESSAGES = 100
_MAX_CHAT_HISTORY_TOTAL_CHARS = 40000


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
    if _components.get("agent_model") is not None:
        return "agent"
    return "pipeline"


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
        from legal_scraper.embedder import Neo4jEmbedder
        from legal_scraper.reranker import VietnameseReranker
        from legal_scraper.research_agent.opencode_go import (
            OpenCodeGoProvider,
            ProviderError,
        )

        assert settings.neo4j is not None
        assert settings.opencode_go is not None
        embedder = None
        provider = None
        print("[api] Initializing research agent components...")
        started = time.time()
        try:
            embedder = Neo4jEmbedder(
                uri=settings.neo4j.uri,
                user=settings.neo4j.user,
                password=settings.neo4j.password,
                database=settings.neo4j.database,
            )
            reranker = VietnameseReranker()
            provider = OpenCodeGoProvider(settings.opencode_go)
            provider.verify_model()
            _components.update(
                {
                    "runtime": "agent",
                    "settings": settings,
                    "embedder": embedder,
                    "reranker": reranker,
                    "agent_model": provider,
                    "provider": "opencode-go",
                    "model_name": settings.opencode_go.model,
                    "reranker_device": reranker.device,
                }
            )
            print(f"[api] Agent components loaded in {time.time() - started:.1f}s")
        except ProviderError as exc:
            if embedder is not None:
                embedder.close()
            if provider is not None:
                provider.close()
            _components.clear()
            _components["runtime"] = "agent"
            _components["startup_error"] = (
                f"Agent model verification failed: {exc.code}"
            )
            print(f"[api] Agent model verification failed: {exc.code}")
        except Exception as exc:
            if embedder is not None:
                embedder.close()
            if provider is not None:
                provider.close()
            _components.clear()
            _components["runtime"] = "agent"
            _components["startup_error"] = "Agent component initialization failed"
            print(f"[api] Agent component initialization failed: {type(exc).__name__}")

        yield

        current_embedder = _components.get("embedder")
        if current_embedder is not None:
            current_embedder.close()
        agent_model = _components.get("agent_model")
        if agent_model is not None:
            agent_model.close()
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
    if database["documents"] == 0 or database["retrieval_nodes"] == 0:
        raise HTTPException(
            status_code=503,
            detail="Neo4j is empty; run scripts/bootstrap_neo4j.py",
        )
    if database["missing_indexes"] or database["offline_indexes"]:
        raise HTTPException(
            status_code=503,
            detail={
                "message": "Retrieval indexes are not ready",
                "missing_indexes": database["missing_indexes"],
                "offline_indexes": database["offline_indexes"],
            },
        )
    if database["incomplete_embeddings"]:
        raise HTTPException(
            status_code=503,
            detail={
                "message": "Retrieval embeddings are incomplete",
                "labels": database["incomplete_embeddings"],
            },
        )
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
    initialized = bool(_components) and not startup_error
    return {
        "status": "ok" if initialized else "degraded",
        "ready": initialized,
        "runtime": _runtime_name(),
        "demo_mode": bool(_components.get("demo_mode")),
        "provider": _components.get("provider"),
        "model": _components.get("model_name"),
        "reranker_device": _components.get("reranker_device"),
        "startup_error": startup_error,
    }


@app.get("/ready")
def ready(check_llm: bool = False):
    """Readiness endpoint for configuration, data, indexes and optional LLM probe."""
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


def _run_agent_chat(req: ChatRequest) -> ChatResponse:
    from legal_scraper.research_agent.graph_tools import (
        GraphToolbox,
        GraphUnavailableError,
    )
    from legal_scraper.research_agent.loop import (
        AgentLimits,
        AgentTimeoutError,
        run_agent,
    )
    from legal_scraper.research_agent.opencode_go import ProviderError

    if any(message.model_extra for message in req.chat_history):
        raise HTTPException(
            status_code=422,
            detail="Agent chat history accepts only role and content",
        )

    embedder = _components.get("embedder")
    reranker = _components.get("reranker")
    agent_model = _components.get("agent_model")
    if embedder is None or agent_model is None:
        raise HTTPException(status_code=503, detail=_AGENT_ERROR_DETAILS[503])

    conversation_id = req.conversation_id or secrets.token_hex(16)
    history = [
        {"role": message.role, "content": message.content}
        for message in req.chat_history
    ][-req.max_history * 2 :]

    try:
        toolbox = GraphToolbox(embedder, reranker, run_id=secrets.token_hex(4))
        result = run_agent(
            req.query,
            history,
            agent_model,
            toolbox,
            AgentLimits(),
            session_id=conversation_id,
        )
    except AgentTimeoutError as exc:
        raise HTTPException(status_code=504, detail=_AGENT_ERROR_DETAILS[504]) from exc
    except ProviderError as exc:
        status_code = _AGENT_PROVIDER_ERROR_STATUSES.get(exc.code, 503)
        raise HTTPException(
            status_code=status_code, detail=_AGENT_ERROR_DETAILS[status_code]
        ) from exc
    except (GraphUnavailableError, Neo4jError, ServiceUnavailable, OSError) as exc:
        raise HTTPException(status_code=503, detail=_AGENT_ERROR_DETAILS[503]) from exc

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

    request_started = time.perf_counter()
    _require_ready(check_llm=False)

    if _runtime_name() == "agent":
        return _run_agent_chat(req)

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
