"""FastAPI backend for the Vietnamese Legal Graph RAG application."""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from typing import Any, Callable, Literal

import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from neo4j.exceptions import Neo4jError, ServiceUnavailable
from pydantic import BaseModel, Field

from legal_scraper.config import ConfigurationError, RuntimeConfig


try:
    from dotenv import load_dotenv
except ModuleNotFoundError:  # pragma: no cover

    def load_dotenv(*args, **kwargs):
        return False


load_dotenv()


class ChatMessage(BaseModel):
    role: str = Field(..., pattern="^(user|assistant)$")
    content: str


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    chat_history: list[ChatMessage] = Field(default_factory=list)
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


class SourceItem(BaseModel):
    uid: str
    label: str
    score: float
    uid_formatted: str
    context_snippet: str


class ChatResponse(BaseModel):
    answer: str
    intent: str
    mode: str = "real"
    sources: list[SourceItem] = Field(default_factory=list)
    timings: dict[str, float] = Field(default_factory=dict)
    rewritten_query: str | None = None
    sub_queries: list[str] = Field(default_factory=list)
    cypher_query: str | None = None


_components: dict[str, Any] = {}
REQUIRED_INDEXES = {
    "Article_fulltext_index",
    "Clause_fulltext_index",
    "Point_fulltext_index",
    "Article_embedding_index",
    "Clause_embedding_index",
    "Point_embedding_index",
}


def _demo_mode_enabled() -> bool:
    return os.getenv("LEGALQA_DEMO", "").lower() in {"1", "true", "yes", "on"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize shared components and expose startup failures via readiness."""
    try:
        settings = RuntimeConfig.from_env()
    except ConfigurationError as exc:
        _components["startup_error"] = str(exc)
        print(f"[api] Configuration error: {exc}")
        yield
        _components.clear()
        return

    if settings.demo_mode:
        _components.update(
            {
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
                "settings": settings,
                "embedder": embedder,
                "rewriter": rewriter,
                "router": router,
                "generator": generator,
                "reranker": reranker,
                "cypher_tool": cypher_tool,
                "provider": settings.llm.provider,
                "model_name": settings.llm.model,
            }
        )
        print(f"[api] Components loaded in {time.time() - started:.1f}s")
    except Exception as exc:
        if embedder is not None:
            embedder.close()
        _components.clear()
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
    with embedder._get_driver().session(database=embedder.database) as session:
        documents = session.run("MATCH (n:Document) RETURN count(n) AS count").single()[
            "count"
        ]
        retrieval_nodes = session.run(
            "MATCH (n) WHERE n:Article OR n:Clause OR n:Point RETURN count(n) AS count"
        ).single()["count"]
        index_rows = session.run("SHOW INDEXES YIELD name, state RETURN name, state")
        index_states = {row["name"]: row["state"] for row in index_rows}

    missing_indexes = sorted(REQUIRED_INDEXES - index_states.keys())
    offline_indexes = sorted(
        name
        for name in REQUIRED_INDEXES
        if name in index_states and index_states[name] != "ONLINE"
    )
    return {
        "documents": documents,
        "retrieval_nodes": retrieval_nodes,
        "missing_indexes": missing_indexes,
        "offline_indexes": offline_indexes,
    }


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
    if _components.get("demo_mode"):
        return {"status": "ready", "mode": "demo"}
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
    if check_llm:
        try:
            _probe_llm(settings)
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"status": "ready", "mode": "real", **database}


@app.get("/health")
def health():
    """Liveness endpoint. Use /ready before routing user traffic."""
    startup_error = _components.get("startup_error")
    initialized = bool(_components) and not startup_error
    return {
        "status": "ok" if initialized else "degraded",
        "ready": initialized and bool(_components.get("demo_mode")),
        "demo_mode": bool(_components.get("demo_mode")),
        "provider": _components.get("provider"),
        "model": _components.get("model_name"),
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


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    if _components.get("demo_mode"):
        from legal_scraper.demo import build_demo_response

        demo_response = build_demo_response(req.query)
        demo_response["mode"] = "demo"
        return ChatResponse(**demo_response)

    _require_ready(check_llm=False)

    from legal_scraper.embedder import Neo4jEmbedder

    embedder: Neo4jEmbedder = _components["embedder"]
    rewriter = _components["rewriter"]
    router = _components["router"]
    generator = _components["generator"]
    reranker = _components["reranker"]

    timings: dict[str, float] = {}
    history = [message.model_dump() for message in req.chat_history]
    history = history[-req.max_history * 2 :]

    started = time.time()
    intent = router.route(req.query)
    timings["route"] = round(time.time() - started, 3)

    if intent == "reject":
        return ChatResponse(
            answer=(
                "Xin lỗi, tôi chỉ hỗ trợ câu hỏi về pháp luật giao thông đường bộ "
                "Việt Nam."
            ),
            intent=intent,
            timings=timings,
        )

    if intent == "direct_answer":
        started = time.time()
        answer = _generate(lambda: generator.generate_direct_answer(req.query))
        timings["generation"] = round(time.time() - started, 3)
        return ChatResponse(answer=answer, intent=intent, timings=timings)

    started = time.time()
    rewritten_query = rewriter.rewrite(history, req.query)
    timings["rewrite"] = round(time.time() - started, 3)

    if intent == "cypher_query":
        cypher_tool = _components.get("cypher_tool")
        if cypher_tool is None:
            raise HTTPException(
                status_code=503,
                detail="Cypher query mode is disabled; set ENABLE_CYPHER_QUERY=1 with OpenRouter",
            )
        started = time.time()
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
        timings["cypher"] = round(time.time() - started, 3)
        return ChatResponse(
            answer=answer,
            intent=intent,
            timings=timings,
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
            timings=timings,
            rewritten_query=rewritten_query if rewritten_query != req.query else None,
            sub_queries=retrieval.sub_queries,
        )

    sources = []
    for result, (_, adjusted_score) in zip(
        retrieval.final_results, retrieval.final_scores
    ):
        context = retrieval.context_map.get((result.uid, result.label), "")
        sources.append(
            SourceItem(
                uid=result.uid,
                label=result.label,
                score=round(adjusted_score, 4),
                uid_formatted=Neo4jEmbedder.format_uid_vn(result.uid),
                context_snippet=context[:300],
            )
        )

    started = time.time()
    answer = _generate(
        lambda: generator.generate_rag_answer(
            req.query,
            retrieval.context_str,
            rewritten_query=rewritten_query,
        )
    )
    timings["generation"] = round(time.time() - started, 3)
    answer = answer.encode("utf-8", errors="replace").decode("utf-8")

    return ChatResponse(
        answer=answer,
        intent=intent,
        sources=sources,
        timings=timings,
        rewritten_query=rewritten_query if rewritten_query != req.query else None,
        sub_queries=retrieval.sub_queries,
    )


def main():
    import uvicorn

    uvicorn.run(
        "legal_scraper.api:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000")),
        reload=False,
    )


if __name__ == "__main__":
    main()
