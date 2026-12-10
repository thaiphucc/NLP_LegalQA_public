"""Standalone FastAPI surface for the reviewed LegalQA pilot.

The legacy application in :mod:`legal_scraper.api` is intentionally separate.
This module loads only the reviewed pilot manifest (and optional synthetic
aliases) in its lifespan. A local agent planner is constructed lazily, only
when an agent-mode request actually reaches offense discovery.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from legal_scraper.pilot import (
    COVERAGE_FROM,
    COVERAGE_THROUGH,
    PilotAgentUnavailable,
    PilotRequest,
    answer_pilot,
)
from legal_scraper.pilot_aliases import load_aliases
from legal_scraper.pilot_data import ReviewedCorpus, load_corpus_bytes

if TYPE_CHECKING:
    from legal_scraper.pilot_agent import PilotPlanner

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORPUS_PATH = REPO_ROOT / "data" / "pilot" / "corpus.json"
AGENT_UNAVAILABLE_DETAIL = "Pilot agent unavailable"


def _repo_path(raw: str) -> Path:
    """Resolve a configured path against the repository, never the cwd."""
    path = Path(raw)
    return path if path.is_absolute() else REPO_ROOT / path


def _configured_aliases_path() -> Path | None:
    """Return the configured alias path, preserving an explicitly empty value.

    An unset variable disables enrichment. A set-but-empty variable becomes
    the repository directory, which fails visibly during lifespan loading.
    """
    if "PILOT_ALIASES_PATH" not in os.environ:
        return None
    return _repo_path(os.environ["PILOT_ALIASES_PATH"])


def _default_planner_factory() -> PilotPlanner:
    """Import and construct the local planner only when discovery needs it."""
    from legal_scraper.pilot_agent import make_local_planner

    return make_local_planner()


class _LazyPlanner:
    """Call a planner factory at most once, on the first model invocation."""

    __slots__ = ("_factory", "_planner")

    def __init__(self, factory: Callable[[], PilotPlanner]) -> None:
        self._factory = factory
        self._planner: PilotPlanner | None = None

    def __call__(self, observation: Any) -> Any:
        if self._planner is None:
            try:
                planner = self._factory()
            except Exception as exc:
                raise PilotAgentUnavailable from exc
            if not callable(planner):
                raise PilotAgentUnavailable
            self._planner = planner
        return self._planner(observation)


def _root_error_class(exc: BaseException) -> str:
    """Return only a class name from the cause chain, never a message."""
    current = exc
    seen: set[int] = set()
    while id(current) not in seen and current.__cause__ is not None:
        seen.add(id(current))
        current = current.__cause__
    return type(current).__name__


def make_app(
    corpus_path: Path,
    aliases_path: Path | None,
    planner_factory: Callable[[], PilotPlanner],
) -> FastAPI:
    """Build the standalone pilot API around explicit data paths."""
    corpus_path = Path(corpus_path)
    aliases_path = Path(aliases_path) if aliases_path is not None else None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            corpus_bytes = corpus_path.read_bytes()
            corpus, corpus_hash = load_corpus_bytes(corpus_bytes)
            aliases = (
                load_aliases(
                    aliases_path,
                    corpus_path,
                    corpus_bytes=corpus_bytes,
                    corpus_bytes_sha256=corpus_hash,
                )
                if aliases_path is not None
                else None
            )
        except Exception as exc:
            raise RuntimeError("Pilot data failed validation") from exc

        app.state.corpus = corpus
        app.state.aliases = aliases
        app.state.snapshot_id = corpus.snapshot_id
        app.state.reviewed_on = corpus.reviewed_on
        app.state.aliases_enabled = aliases is not None
        app.state.loaded = True
        try:
            yield
        finally:
            app.state.loaded = False

    app = FastAPI(title="LegalQA Pilot", lifespan=lifespan)
    app.state.loaded = False

    @app.get("/pilot/info")
    def pilot_info() -> dict[str, Any]:
        corpus: ReviewedCorpus = app.state.corpus
        return {
            "snapshot_id": corpus.snapshot_id,
            "reviewed_on": corpus.reviewed_on.isoformat(),
            "coverage_from": COVERAGE_FROM.isoformat(),
            "coverage_through": COVERAGE_THROUGH.isoformat(),
            "default_mode": "fixed",
            "aliases_enabled": app.state.aliases_enabled,
        }

    @app.post("/pilot/answers")
    def pilot_answers(request: PilotRequest) -> JSONResponse:
        planner = _LazyPlanner(planner_factory) if request.mode == "agent" else None
        try:
            result = answer_pilot(
                request,
                app.state.corpus,
                app.state.aliases,
                planner,
            )
        except PilotAgentUnavailable as exc:
            logger.error(
                "pilot_agent_unavailable stage=agent_discovery error=%s",
                _root_error_class(exc),
            )
            raise HTTPException(
                status_code=503,
                detail=AGENT_UNAVAILABLE_DETAIL,
            ) from exc
        return JSONResponse(content=result.model_dump(mode="json"))

    return app


app = make_app(
    DEFAULT_CORPUS_PATH,
    _configured_aliases_path(),
    _default_planner_factory,
)


__all__ = [
    "AGENT_UNAVAILABLE_DETAIL",
    "DEFAULT_CORPUS_PATH",
    "REPO_ROOT",
    "app",
    "make_app",
]
