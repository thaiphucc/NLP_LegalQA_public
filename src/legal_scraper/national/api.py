"""FastAPI endpoints for the published national legal corpus."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from neo4j.exceptions import Neo4jError
from pydantic import BaseModel, ConfigDict, Field, field_validator

from legal_scraper.national.answers import (
    Answer,
    Question,
    answer,
    latest_ready_snapshot,
)
from legal_scraper.national.graph import (
    GraphConfigError,
    SnapshotNotReadyError,
    load_national_config,
)
from legal_scraper.national.search import (
    Neo4jSearchBackend,
    SearchBackend,
)
from legal_scraper.national.source import NationalError
from legal_scraper.national.store import NationalStore


class QuestionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., min_length=1, max_length=4000)
    mode: Literal["lookup", "applicability"] = "lookup"
    as_of: date | None = None
    jurisdiction: str | None = Field(default=None, max_length=200)
    document_id: str | None = Field(default=None, max_length=200)
    retrieval_mode: Literal["fulltext", "hybrid"] | None = None

    @field_validator("query")
    @classmethod
    def _strip_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("query must not be blank")
        return cleaned


class NationalRuntime:
    def __init__(
        self,
        store: NationalStore | None = None,
        backend: SearchBackend | None = None,
    ) -> None:
        self._store = store
        self._backend = backend
        self._driver: Any = None

    def store(self) -> NationalStore:
        if self._store is None:
            self._store = NationalStore()
        return self._store

    def backend(self) -> SearchBackend:
        if self._backend is None:
            config = load_national_config()
            self._driver = config.create_driver()
            self._backend = Neo4jSearchBackend(self._driver)
        return self._backend

    def close(self) -> None:
        if self._driver is not None:
            self._driver.close()
            self._driver = None


def _service_error() -> HTTPException:
    return HTTPException(status_code=503, detail="national corpus service unavailable")


def _ready_context(runtime: NationalRuntime) -> tuple[NationalStore, SearchBackend, str]:
    try:
        store = runtime.store()
        snapshot_id = latest_ready_snapshot(store)
        if snapshot_id is None:
            raise SnapshotNotReadyError("no ready national snapshot")
        backend = runtime.backend()
        backend.ensure_ready(snapshot_id)
        return store, backend, snapshot_id
    except (NationalError, Neo4jError, GraphConfigError, OSError, TimeoutError) as exc:
        raise _service_error() from exc


def _resolve_coverage_path(store: NationalStore, value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = store.data_dir / path
    return path


def create_app(
    *,
    store: NationalStore | None = None,
    backend: SearchBackend | None = None,
) -> FastAPI:
    runtime = NationalRuntime(store=store, backend=backend)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        try:
            yield
        finally:
            runtime.close()

    app = FastAPI(title="LegalQA National Corpus", lifespan=lifespan)

    @app.get("/national/ready")
    def ready() -> dict[str, Any]:
        _, _, snapshot_id = _ready_context(runtime)
        return {"status": "ready", "snapshot_id": snapshot_id}

    @app.get("/national/coverage")
    def coverage() -> dict[str, Any]:
        store, _, snapshot_id = _ready_context(runtime)
        snapshot = store.get_snapshot(snapshot_id)
        if snapshot is None or not snapshot.get("coverage_path"):
            raise _service_error()
        path = _resolve_coverage_path(store, str(snapshot["coverage_path"]))
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise _service_error() from exc
        if not isinstance(payload, dict):
            raise _service_error()
        return payload

    @app.post("/national/answers")
    def answers(request: QuestionRequest) -> dict[str, Any]:
        store, backend, snapshot_id = _ready_context(runtime)
        question = Question(
            query=request.query,
            mode=request.mode,
            as_of=request.as_of,
            jurisdiction=request.jurisdiction,
            document_id=request.document_id,
            retrieval_mode=request.retrieval_mode,
        )
        try:
            result: Answer = answer(
                question,
                store=store,
                backend=backend,
                snapshot_id=snapshot_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except (NationalError, Neo4jError, GraphConfigError, OSError, TimeoutError) as exc:
            raise _service_error() from exc
        return result.to_dict()

    return app


app = create_app()
