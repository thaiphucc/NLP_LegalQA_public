"""Strict shared contracts for model actions, observations, and results."""

from __future__ import annotations

import json
from typing import Annotated, Any, Literal, TypeAlias

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    field_validator,
    model_validator,
)

ActionName: TypeAlias = Literal[
    "search_provisions",
    "locate_provision",
    "read_provision",
    "follow_amendments",
    "ask_clarification",
    "abstain",
    "submit_answer",
]
ProvisionLabel: TypeAlias = Literal["Article", "Clause", "Point"]
Direction: TypeAlias = Literal["incoming", "outgoing"]
CandidateId: TypeAlias = Annotated[str, Field(pattern=r"^cand_[0-9a-f]{8}_[0-9]{1,4}$")]
EvidenceId: TypeAlias = Annotated[str, Field(pattern=r"^ev_[0-9a-f]{8}_[0-9]{1,4}$")]
MissingItem: TypeAlias = Annotated[str, Field(min_length=1, max_length=500)]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _strip_nonblank_text(value: object) -> object:
    if not isinstance(value, str):
        return value
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("Text must not be blank")
    return cleaned


class SearchProvisionsAction(Contract):
    action: Literal["search_provisions"] = "search_provisions"
    query: str = Field(min_length=1, max_length=500)
    mode: Literal["hybrid", "keyword"] = "hybrid"

    @field_validator("query", mode="before")
    @classmethod
    def _strip_query(cls, value: object) -> object:
        return _strip_nonblank_text(value)


class LocateProvisionAction(Contract):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "allOf": [
                {
                    "if": {
                        "required": ["point"],
                        "properties": {"point": {"type": "string"}},
                    },
                    "then": {
                        "required": ["clause"],
                        "properties": {"clause": {"type": "string"}},
                    },
                }
            ]
        },
    )

    action: Literal["locate_provision"] = "locate_provision"
    document: str = Field(min_length=1, max_length=100)
    article: str = Field(min_length=1, max_length=30)
    clause: str | None = Field(default=None, min_length=1, max_length=30)
    point: str | None = Field(default=None, min_length=1, max_length=10)

    @field_validator("document", "article", "clause", "point", mode="before")
    @classmethod
    def _strip_and_check_locator(cls, value: object) -> object:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("Locator components must be strings")
        if any(
            ord(character) < 32 or 127 <= ord(character) <= 159 for character in value
        ):
            raise ValueError("Locator components must not contain control characters")
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Locator components must not be blank")
        if "::" in cleaned:
            raise ValueError("Locator components must not contain '::'")
        return cleaned

    @model_validator(mode="after")
    def _point_requires_clause(self) -> LocateProvisionAction:
        if self.point is not None and self.clause is None:
            raise ValueError("point requires clause")
        return self


class ReadProvisionAction(Contract):
    action: Literal["read_provision"] = "read_provision"
    ref: CandidateId


class FollowAmendmentsAction(Contract):
    action: Literal["follow_amendments"] = "follow_amendments"
    ref: CandidateId
    direction: Direction


class AskClarificationAction(Contract):
    action: Literal["ask_clarification"] = "ask_clarification"
    question: str = Field(min_length=1, max_length=1000)

    @field_validator("question", mode="before")
    @classmethod
    def _strip_question(cls, value: object) -> object:
        return _strip_nonblank_text(value)


class AbstainAction(Contract):
    action: Literal["abstain"] = "abstain"
    missing: list[MissingItem] = Field(min_length=1, max_length=8)

    @field_validator("missing", mode="before")
    @classmethod
    def _strip_missing_items(cls, value: object) -> object:
        if not isinstance(value, (list, tuple)):
            return value
        return [_strip_nonblank_text(item) for item in value]


class Claim(Contract):
    text: str = Field(min_length=1, max_length=2000)
    evidence_ids: list[EvidenceId] = Field(min_length=1, max_length=8)

    @field_validator("text", mode="before")
    @classmethod
    def _strip_text(cls, value: object) -> object:
        return _strip_nonblank_text(value)

    @field_validator("evidence_ids", mode="after")
    @classmethod
    def _evidence_ids_are_unique(cls, value: list[str]) -> list[str]:
        if len(value) != len(set(value)):
            raise ValueError("evidence_ids must not contain duplicates")
        return value


class SubmitAnswerAction(Contract):
    action: Literal["submit_answer"] = "submit_answer"
    claims: list[Claim] = Field(min_length=1, max_length=6)


ActionUnion: TypeAlias = (
    SearchProvisionsAction
    | LocateProvisionAction
    | ReadProvisionAction
    | FollowAmendmentsAction
    | AskClarificationAction
    | AbstainAction
    | SubmitAnswerAction
)
Action: TypeAlias = Annotated[ActionUnion, Field(discriminator="action")]
ACTION_ADAPTER: TypeAdapter[Action] = TypeAdapter(Action)


class Candidate(Contract):
    candidate_id: CandidateId
    uid: str
    label: ProvisionLabel
    uid_formatted: str
    title: str | None = None
    excerpt: str
    score: float | None = None


class Evidence(Contract):
    evidence_id: EvidenceId
    uid: str
    label: ProvisionLabel
    uid_formatted: str
    quote: str
    context: str | None = None
    document_number: str | None = None
    document_title: str | None = None
    source_url: str | None = None
    effective_date: str | None = None
    expire_date: str | None = None
    status: str | None = None


class AmendmentRelation(Contract):
    amending_uid: str
    amending_label: ProvisionLabel
    amended_uid: str
    amended_label: ProvisionLabel
    relation_type: str
    scope: Literal["direct", "via_parent"]
    via_uid: str | None = None
    amending_document_number: str | None = None
    amending_document_title: str | None = None
    source_url: str | None = None
    amending_ref: CandidateId | None = None
    amended_ref: CandidateId | None = None


class Observation(Contract):
    step: int = Field(ge=0)
    action: ActionName
    code: str = Field(min_length=1, max_length=64)
    candidates: list[Candidate] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    relations: list[AmendmentRelation] = Field(default_factory=list)
    start_uid: str | None = None
    direction: Direction | None = None
    provision_uid: str | None = None

    @field_validator("code", mode="before")
    @classmethod
    def _strip_code(cls, value: object) -> object:
        return _strip_nonblank_text(value)


class TraceEvent(Contract):
    step: int = Field(ge=0)
    event: Literal["model", "tool", "verification", "stop"]
    purpose_code: str = Field(min_length=1, max_length=64)
    result_code: str = Field(min_length=1, max_length=64)
    tool: str | None = None
    uid: str | None = None
    candidate_count: int | None = Field(default=None, ge=0)
    amendment_step: int | None = Field(default=None, ge=0)
    elapsed_ms: int = Field(ge=0)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    stop_reason: str | None = None

    @field_validator("purpose_code", "result_code", mode="before")
    @classmethod
    def _strip_codes(cls, value: object) -> object:
        return _strip_nonblank_text(value)


class Usage(Contract):
    model_calls: int = Field(ge=0)
    tool_calls: int = Field(ge=0)
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    elapsed_ms: int = Field(ge=0)


class AgentResult(Contract):
    status: Literal["answered", "clarification", "abstained"]
    answer: str
    claims: list[Claim]
    evidence: list[Evidence]
    trace: list[TraceEvent]
    stop_reason: str
    usage: Usage
    strategy: Literal["agent"] = "agent"
    missing: list[str] = Field(default_factory=list)

    @field_validator("missing", mode="before")
    @classmethod
    def _strip_missing_items(cls, value: object) -> object:
        if not isinstance(value, (list, tuple)):
            return value
        return [_strip_nonblank_text(item) for item in value]


_TOOL_DESCRIPTIONS = {
    "search_provisions": (
        "Return preview candidate IDs by hybrid or keyword search; previews are not citable."
    ),
    "locate_provision": (
        "Resolve a document/article/clause/point locator directly to a candidate ID without search."
    ),
    "read_provision": (
        "Read a candidate ref from this run into verbatim segments with evidence IDs; "
        "only evidence IDs returned by read_provision are citable."
    ),
    "follow_amendments": (
        "Amendments: incoming on target or its Article/Clause finds amenders/repealers "
        "(scope direct/via_parent); outgoing only follows edges originating at exact "
        "ref (Article excludes Clause/Point descendants). Missing edges do not prove "
        "currency."
    ),
    "ask_clarification": "Terminal action: ask a structured clarification question.",
    "abstain": "Terminal action: stop and list the missing information.",
    "submit_answer": (
        "Terminal action: submit structured claims citing only evidence IDs returned by "
        "read_provision in this run."
    ),
}
_ACTION_MODELS = (
    SearchProvisionsAction,
    LocateProvisionAction,
    ReadProvisionAction,
    FollowAmendmentsAction,
    AskClarificationAction,
    AbstainAction,
    SubmitAnswerAction,
)
_ACTION_MODEL_BY_NAME = {
    model.model_fields["action"].default: model for model in _ACTION_MODELS
}


def tool_definitions() -> list[dict[str, Any]]:
    """Build OpenAI function schemas from the same models used for validation."""

    definitions: list[dict[str, Any]] = []
    for action_name, model in _ACTION_MODEL_BY_NAME.items():
        parameters = model.model_json_schema()
        parameters["properties"].pop("action", None)
        if "required" in parameters:
            parameters["required"] = [
                field_name
                for field_name in parameters["required"]
                if field_name != "action"
            ]
            if not parameters["required"]:
                del parameters["required"]
        definitions.append(
            {
                "type": "function",
                "function": {
                    "name": action_name,
                    "description": _TOOL_DESCRIPTIONS[action_name],
                    "parameters": parameters,
                },
            }
        )
    return definitions


def validate_tool_call(name: str, arguments_json: str) -> ActionUnion:
    """Validate exactly one model tool call without executing prose or JSON content."""

    model = _ACTION_MODEL_BY_NAME.get(name)
    if model is None:
        raise ValueError("Unknown tool name")
    try:
        arguments = json.loads(arguments_json)
    except (json.JSONDecodeError, TypeError):
        raise ValueError("Tool arguments must be a JSON object") from None
    if not isinstance(arguments, dict):
        raise ValueError("Tool arguments must be a JSON object")
    if "action" in arguments:
        raise ValueError("Tool arguments must not include the action discriminator")
    return ACTION_ADAPTER.validate_python({"action": name, **arguments})


__all__ = [
    "ACTION_ADAPTER",
    "AbstainAction",
    "Action",
    "ActionName",
    "ActionUnion",
    "AgentResult",
    "AmendmentRelation",
    "AskClarificationAction",
    "Candidate",
    "Claim",
    "Evidence",
    "FollowAmendmentsAction",
    "LocateProvisionAction",
    "Observation",
    "ReadProvisionAction",
    "SearchProvisionsAction",
    "SubmitAnswerAction",
    "TraceEvent",
    "Usage",
    "tool_definitions",
    "validate_tool_call",
]
