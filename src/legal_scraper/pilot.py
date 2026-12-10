"""Shared evidence gate and lexical discovery for the LegalQA pilot.

The pilot answers only from the reviewed, versioned corpus. A request is
answered only after every scope fact is explicitly confirmed; retrieval and
agent suggestions can never supply facts or penalties. The agent is an
optional discovery strategy: the deterministic gate in this module remains
the single authority for any fine range or citation.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from datetime import date, datetime
from typing import TYPE_CHECKING, Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from legal_scraper.pilot_aliases import PilotAliases
from legal_scraper.pilot_data import (
    COVERAGE_END_EXCLUSIVE,
    COVERAGE_FROM,
    COVERAGE_THROUGH,
    Citation,
    CitationKind,
    Offense,
    ProvisionVersion,
    ReviewedCorpus,
)

if TYPE_CHECKING:
    from legal_scraper.pilot_agent import PilotPlanner

PROFILE_FIELDS: tuple[str, ...] = (
    "adult_driver",
    "ordinary_motorcycle",
    "public_road_vn",
    "completed",
    "no_collision",
    "one_offense",
    "no_special_instructions",
    "ordinary_conduct",
)

OFFENSE_LABELS: dict[Offense, str] = {
    Offense.RED_LIGHT: "không chấp hành hiệu lệnh của đèn tín hiệu giao thông",
    Offense.RIDER_HELMET: (
        "không đội “mũ bảo hiểm cho người đi mô tô, xe máy” "
        "hoặc đội không cài quai đúng quy cách"
    ),
    Offense.WRONG_LANE: "đi không đúng phần đường, làn đường quy định",
}

_PROFILE_QUESTIONS: dict[str, str] = {
    "adult_driver": "Người điều khiển xe đã đủ tuổi thành niên chưa?",
    "ordinary_motorcycle": (
        "Phương tiện có phải là xe mô tô, xe gắn máy thông thường không?"
    ),
    "public_road_vn": "Hành vi có xảy ra trên đường bộ tại Việt Nam không?",
    "completed": "Hành vi vi phạm đã xảy ra và kết thúc chưa?",
    "no_collision": "Vụ việc có không xảy ra tai nạn hoặc va chạm không?",
    "one_offense": "Vụ việc có chỉ liên quan đến một hành vi vi phạm không?",
    "no_special_instructions": (
        "Vụ việc có không có hướng dẫn hoặc tình tiết đặc biệt nào khác không?"
    ),
    "ordinary_conduct": (
        "Hành vi có đúng trường hợp thông thường trong phạm vi bản thử nghiệm không?"
    ),
}

_MISSING_DATE_ANSWER = (
    "Vui lòng cho biết ngày xảy ra hành vi (từ 01/12/2024 đến 31/01/2025)."
)
_MISSING_OFFENSE_ANSWER = (
    "Vui lòng xác nhận một trong ba hành vi thuộc phạm vi bản thử nghiệm."
)
_AGENT_NO_SUGGESTION_ANSWER = (
    "Chưa đủ căn cứ để gợi ý hành vi. "
    "Vui lòng xác nhận một trong ba hành vi thuộc phạm vi bản thử nghiệm."
)
_UNSUPPORTED_ANSWER = (
    "Tình huống không thuộc phạm vi bản thử nghiệm; "
    "không có mức phạt cơ bản nào được đưa ra."
)
_OUT_OF_WINDOW_ANSWER = (
    "Bản thử nghiệm chỉ áp dụng cho ngày từ 01/12/2024 đến 31/01/2025."
)
_NO_VERIFIED_ANSWER = (
    "Không có quy định đã kiểm chứng cho hành vi và ngày này "
    "trong dữ liệu bản thử nghiệm."
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_ISO_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


class PilotAgentUnavailable(Exception):
    """Operational agent failure; the API may report it without details."""

    def __init__(self, message: str = "Pilot agent unavailable") -> None:
        super().__init__(message)


class _Contract(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PilotProfile(_Contract):
    """Nullable scope facts; ``None`` means not yet confirmed."""

    adult_driver: bool | None = None
    ordinary_motorcycle: bool | None = None
    public_road_vn: bool | None = None
    completed: bool | None = None
    no_collision: bool | None = None
    one_offense: bool | None = None
    no_special_instructions: bool | None = None
    ordinary_conduct: bool | None = None


class PilotRequest(_Contract):
    """One hypothetical pilot request.

    ``offense`` is a confirmed selection only; model/search output is never
    written back into this field.
    """

    query: str
    incident_date: date | None = None
    offense: Offense | None = None
    profile: PilotProfile = Field(default_factory=PilotProfile)
    mode: Literal["fixed", "agent"] = "fixed"

    @field_validator("query", mode="before")
    @classmethod
    def _strip_query(cls, value: object) -> object:
        if not isinstance(value, str):
            raise ValueError("query must be a string")
        value = value.strip()
        if not 1 <= len(value) <= 500:
            raise ValueError("query must contain 1 to 500 characters")
        return value

    @field_validator("incident_date", mode="before")
    @classmethod
    def _strict_iso_date(cls, value: object) -> object:
        if value is None:
            return None
        if isinstance(value, datetime):
            raise ValueError("incident_date must be an ISO date, not a datetime")
        if isinstance(value, date):
            return value
        if isinstance(value, str) and _ISO_DATE_RE.fullmatch(value):
            try:
                return date.fromisoformat(value)
            except ValueError:
                pass
        raise ValueError("incident_date must be a strict ISO date (YYYY-MM-DD)")


class ToolCallRecord(_Contract):
    """One action name and a stable, text-free outcome."""

    action: str
    outcome: str


class PilotResult(_Contract):
    """The complete JSON response; no reasoning or raw retrieval text."""

    status: Literal["answered", "needs_clarification", "insufficient_evidence"]
    reason: str
    answer: str
    missing_field: str | None = None
    suggested_offense: Offense | None = None
    version_id: str | None = None
    fine_min_vnd: int | None = None
    fine_max_vnd: int | None = None
    sources: list[Citation] = Field(default_factory=list)
    observed_version_ids: list[str] = Field(default_factory=list)
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)


@dataclass(frozen=True)
class SearchHit:
    """One eligible version and its best single-phrase lexical score."""

    version: ProvisionVersion
    score: float
    matched_tokens: tuple[str, ...]


@dataclass(frozen=True)
class VersionLookup:
    """An exact stored version and its eligibility on the request date."""

    version: ProvisionVersion
    eligible: bool
    conduct_excerpt: str


@dataclass(frozen=True)
class VersionFollow:
    """One stored lineage step; dates never determine the target."""

    source: ProvisionVersion
    target: ProvisionVersion | None
    direction: Literal["predecessor", "successor"] | None


def tokenize(text: str) -> tuple[str, ...]:
    """Return accent-insensitive lowercase alphanumeric search tokens.

    Vietnamese combining marks are removed by Unicode decomposition; ``đ``
    is folded explicitly because it has no canonical decomposition.
    """

    decomposed = unicodedata.normalize("NFKD", text)
    unmarked = "".join(
        character for character in decomposed if not unicodedata.combining(character)
    )
    folded = unmarked.casefold().replace("đ", "d").lower()
    return tuple(_TOKEN_RE.findall(folded))


def _is_eligible(version: ProvisionVersion, incident_date: date) -> bool:
    return version.valid_from <= incident_date < version.valid_until


def _phrase_tokens(
    corpus: ReviewedCorpus,
    aliases: PilotAliases | None,
) -> list[tuple[ProvisionVersion, tuple[frozenset[str], ...]]]:
    """Build one token set per conduct quote or alias phrase, never a union."""

    index: list[tuple[ProvisionVersion, tuple[frozenset[str], ...]]] = []
    for version in corpus.versions:
        phrases = [
            frozenset(tokenize(citation.quote))
            for citation in version.evidence
            if citation.kind is CitationKind.CONDUCT
        ]
        if aliases is not None:
            phrases.extend(
                frozenset(tokenize(alias))
                for alias in aliases.aliases.get(version.offense, ())
            )
        index.append((version, tuple(phrases)))
    return index


def search_versions(
    corpus: ReviewedCorpus,
    aliases: PilotAliases | None,
    query: str,
    incident_date: date,
    limit: int = 3,
) -> list[SearchHit]:
    """Rank date-eligible versions by their best single-phrase token overlap.

    The score is the fraction of distinct query tokens found in one conduct
    quote or one alias phrase. Hits with fewer than two overlapping tokens are
    excluded; ties are broken by version ID.
    """

    if limit <= 0:
        return []
    query_tokens = frozenset(tokenize(query))
    if len(query_tokens) < 2:
        return []

    hits: list[SearchHit] = []
    for version, phrase_token_sets in _phrase_tokens(corpus, aliases):
        if not _is_eligible(version, incident_date):
            continue
        best_overlap: frozenset[str] = frozenset()
        for phrase_tokens in phrase_token_sets:
            overlap = query_tokens & phrase_tokens
            if len(overlap) < 2:
                continue
            if len(overlap) > len(best_overlap):
                best_overlap = overlap
        if len(best_overlap) < 2:
            continue
        hits.append(
            SearchHit(
                version=version,
                score=len(best_overlap) / len(query_tokens),
                matched_tokens=tuple(sorted(best_overlap)),
            )
        )

    hits.sort(key=lambda hit: (-hit.score, hit.version.id))
    return hits[:limit]


def lookup_version(
    corpus: ReviewedCorpus,
    version_id: str,
    incident_date: date,
) -> VersionLookup | None:
    """Look up an exact stored version ID and compute date eligibility."""

    version = next((item for item in corpus.versions if item.id == version_id), None)
    if version is None:
        return None
    conduct_excerpt = next(
        (
            citation.quote
            for citation in version.evidence
            if citation.kind is CitationKind.CONDUCT
        ),
        "",
    )
    return VersionLookup(
        version=version,
        eligible=_is_eligible(version, incident_date),
        conduct_excerpt=conduct_excerpt,
    )


def follow_version(
    corpus: ReviewedCorpus,
    version_id: str,
) -> VersionFollow | None:
    """Follow the stored predecessor, or the single successor if none exists."""

    source = next((item for item in corpus.versions if item.id == version_id), None)
    if source is None:
        return None
    by_id = {version.id: version for version in corpus.versions}
    if source.supersedes is not None:
        return VersionFollow(
            source=source,
            target=by_id.get(source.supersedes),
            direction="predecessor",
        )
    successors = [
        version for version in corpus.versions if version.supersedes == source.id
    ]
    if len(successors) == 1:
        return VersionFollow(
            source=source,
            target=successors[0],
            direction="successor",
        )
    return VersionFollow(source=source, target=None, direction=None)


def _format_vnd(value: int) -> str:
    return f"{value:,}".replace(",", ".")


def _answered(
    corpus: ReviewedCorpus,
    version: ProvisionVersion,
    incident_date: date,
) -> PilotResult:
    label = OFFENSE_LABELS[version.offense]
    answer = (
        "Mức phạt tiền cơ bản theo dữ liệu đã kiểm chứng cho hành vi "
        f"{label}, ngày {incident_date:%d/%m/%Y}: "
        f"từ {_format_vnd(version.fine_min_vnd)} đồng "
        f"đến {_format_vnd(version.fine_max_vnd)} đồng. "
        "Không bao gồm hình thức xử phạt bổ sung hoặc các tình tiết "
        "ngoài phạm vi bản thử nghiệm."
    )
    return PilotResult(
        status="answered",
        reason="verified",
        answer=answer,
        version_id=version.id,
        fine_min_vnd=version.fine_min_vnd,
        fine_max_vnd=version.fine_max_vnd,
        sources=[*version.evidence, *corpus.transition_evidence],
        observed_version_ids=[version.id],
    )


def _unique_in_order(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))


def _agent_discovery(
    request: PilotRequest,
    corpus: ReviewedCorpus,
    aliases: PilotAliases | None,
    planner: Callable[[Any], Any],
) -> PilotResult:
    from legal_scraper.pilot_agent import run_agent_discovery

    discovery = run_agent_discovery(request, corpus, aliases, planner)
    observed = _unique_in_order(list(discovery.observed_version_ids))
    tool_calls = list(discovery.tool_calls)
    if discovery.suggested_offense is not None:
        return PilotResult(
            status="needs_clarification",
            reason="missing_offense",
            answer=_MISSING_OFFENSE_ANSWER,
            missing_field="offense",
            suggested_offense=discovery.suggested_offense,
            observed_version_ids=observed,
            tool_calls=tool_calls,
        )
    return PilotResult(
        status="needs_clarification",
        reason=discovery.reason or "agent_no_suggestion",
        answer=_AGENT_NO_SUGGESTION_ANSWER,
        missing_field="offense",
        observed_version_ids=observed,
        tool_calls=tool_calls,
    )


def answer_pilot(
    request: PilotRequest,
    corpus: ReviewedCorpus,
    aliases: PilotAliases | None,
    planner: PilotPlanner | None = None,
) -> PilotResult:
    """Apply the deterministic evidence gate and return one complete result.

    Fixed mode performs lexical discovery only when the offense is
    unconfirmed. Agent mode is invoked only at that same point; confirmed
    facts and final answers never call a model or search.
    """

    for field in PROFILE_FIELDS:
        if getattr(request.profile, field) is False:
            return PilotResult(
                status="insufficient_evidence",
                reason="unsupported_profile",
                answer=_UNSUPPORTED_ANSWER,
            )

    if request.incident_date is None:
        return PilotResult(
            status="needs_clarification",
            reason="missing_date",
            answer=_MISSING_DATE_ANSWER,
            missing_field="incident_date",
        )

    if not COVERAGE_FROM <= request.incident_date < COVERAGE_END_EXCLUSIVE:
        return PilotResult(
            status="insufficient_evidence",
            reason="out_of_window",
            answer=_OUT_OF_WINDOW_ANSWER,
        )

    for field in PROFILE_FIELDS[:-1]:
        if getattr(request.profile, field) is None:
            return PilotResult(
                status="needs_clarification",
                reason="missing_profile",
                answer=_PROFILE_QUESTIONS[field],
                missing_field=field,
            )

    if request.offense is None:
        if request.mode == "agent":
            if planner is None:
                raise PilotAgentUnavailable
            return _agent_discovery(request, corpus, aliases, planner)

        hits = search_versions(
            corpus,
            aliases,
            request.query,
            request.incident_date,
        )
        observed = [hit.version.id for hit in hits]
        suggestion = None
        if hits and (len(hits) == 1 or hits[0].score > hits[1].score):
            suggestion = hits[0].version.offense
        return PilotResult(
            status="needs_clarification",
            reason="missing_offense",
            answer=_MISSING_OFFENSE_ANSWER,
            missing_field="offense",
            suggested_offense=suggestion,
            observed_version_ids=observed,
            tool_calls=[
                ToolCallRecord(action="search", outcome=f"candidates:{len(hits)}")
            ],
        )

    if request.profile.ordinary_conduct is None:
        return PilotResult(
            status="needs_clarification",
            reason="missing_profile",
            answer=_PROFILE_QUESTIONS["ordinary_conduct"],
            missing_field="ordinary_conduct",
        )

    matches = [
        version
        for version in corpus.versions
        if version.offense is request.offense
        and _is_eligible(version, request.incident_date)
    ]
    if len(matches) != 1:
        return PilotResult(
            status="insufficient_evidence",
            reason="no_verified_provision",
            answer=_NO_VERIFIED_ANSWER,
        )
    return _answered(corpus, matches[0], request.incident_date)


__all__ = [
    "COVERAGE_END_EXCLUSIVE",
    "COVERAGE_FROM",
    "COVERAGE_THROUGH",
    "OFFENSE_LABELS",
    "PROFILE_FIELDS",
    "PilotAgentUnavailable",
    "PilotProfile",
    "PilotRequest",
    "PilotResult",
    "SearchHit",
    "ToolCallRecord",
    "VersionFollow",
    "VersionLookup",
    "answer_pilot",
    "follow_version",
    "lookup_version",
    "search_versions",
    "tokenize",
]
