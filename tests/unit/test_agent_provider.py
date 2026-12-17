from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pytest
import requests
from pydantic import ValidationError

from legal_scraper.research_agent.contracts import (
    ACTION_ADAPTER,
    AbstainAction,
    AskClarificationAction,
    Claim,
    LocateProvisionAction,
    Observation,
    ReadProvisionAction,
    SearchProvisionsAction,
    SubmitAnswerAction,
    TraceEvent,
    tool_definitions,
    validate_tool_call,
)
from legal_scraper.research_agent.opencode_go import (
    OPENCODE_GO_CHAT_COMPLETIONS_URL,
    OPENCODE_GO_MODELS_URL,
    USER_AGENT,
    OpenCodeGoConfig,
    OpenCodeGoProvider,
    ProviderError,
)

TEST_KEY = "unit-test-credential"
TEST_MODEL = "glm-5.3-flash"
TEST_SESSION_ID = "ses_unit_test"
CANDIDATE_ID = "cand_0123abcd_1"
EVIDENCE_ID = "ev_0123abcd_1"


class FakeResponse:
    def __init__(self, status_code: int = 200, payload: object = None) -> None:
        self.status_code = status_code
        self.payload = payload

    def json(self) -> object:
        if isinstance(self.payload, Exception):
            raise self.payload
        return self.payload


@dataclass
class FakeSession:
    responses: list[FakeResponse | requests.RequestException] = field(
        default_factory=list
    )
    calls: list[dict[str, Any]] = field(default_factory=list)
    mounts: dict[str, object] = field(default_factory=dict)
    trust_env: bool = True
    closed: bool = False

    def mount(self, prefix: str, adapter: object) -> None:
        self.mounts[prefix] = adapter

    def get(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append({"method": "GET", "url": url, **kwargs})
        return self._next_response()

    def post(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append({"method": "POST", "url": url, **kwargs})
        return self._next_response()

    def close(self) -> None:
        self.closed = True

    def _next_response(self) -> FakeResponse:
        if not self.responses:
            raise AssertionError("No fake response was configured")
        response = self.responses.pop(0)
        if isinstance(response, requests.RequestException):
            raise response
        return response


def make_provider(session: FakeSession, model: str = TEST_MODEL) -> OpenCodeGoProvider:
    return OpenCodeGoProvider(
        OpenCodeGoConfig(api_key=TEST_KEY, model=model),
        session=session,  # type: ignore[arg-type]
    )


def model_catalog(
    *,
    model_id: str = TEST_MODEL,
    tools_supported: bool = True,
    chat_api: bool = True,
    choices: list[str] | None = None,
) -> dict[str, Any]:
    if choices is None:
        choices = ["auto"]
    model: dict[str, Any] = {
        "id": model_id,
        "capabilities": {"tools": {"supported": tools_supported}},
    }
    if chat_api:
        model["api"] = {
            "chat-completions": {"capabilities": {"tools": {"choice": choices}}}
        }
    return {"object": "list", "data": [model]}


def native_call(
    *,
    identifier: object = "call_1",
    name: object = "search_provisions",
    arguments: object = '{"query":"traffic fines"}',
    call_type: object = "function",
) -> dict[str, Any]:
    return {
        "id": identifier,
        "type": call_type,
        "function": {"name": name, "arguments": arguments},
    }


def completion_payload(
    *,
    content: str | None = None,
    calls: list[dict[str, Any]] | None = None,
    finish_reason: str = "tool_calls",
    reasoning_content: str | None = None,
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if calls is not None:
        message["tool_calls"] = calls
    if reasoning_content is not None:
        message["reasoning_content"] = reasoning_content
    return {
        "choices": [{"finish_reason": finish_reason, "message": message}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 7},
    }


def function_tools() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {"name": "search_provisions", "parameters": {"type": "object"}},
        }
    ]


def complete(
    provider: OpenCodeGoProvider,
    *,
    messages: list[dict[str, Any]] | None = None,
    tools: list[dict[str, Any]] | None = None,
) -> Any:
    if messages is None:
        messages = [{"role": "user", "content": "Which provision applies?"}]
    if tools is None:
        tools = function_tools()
    return provider.complete(
        messages,
        tools,
        session_id=TEST_SESSION_ID,
        max_tokens=256,
        timeout_seconds=4.5,
    )


@pytest.mark.parametrize(
    "definition", tool_definitions(), ids=lambda item: item["function"]["name"]
)
def test_tool_schema_omits_action_discriminator(definition: dict[str, Any]) -> None:
    parameters = definition["function"]["parameters"]

    assert "action" not in parameters["properties"]
    assert "action" not in parameters.get("required", [])
    assert parameters["additionalProperties"] is False


@pytest.mark.parametrize(
    ("name", "required_text"),
    [
        ("search_provisions", ["candidate IDs", "not citable", "hybrid", "keyword"]),
        ("locate_provision", ["directly", "candidate ID", "without search"]),
        ("read_provision", ["verbatim", "evidence IDs", "read_provision", "citable"]),
        (
            "follow_amendments",
            ["incoming", "outgoing", "scope", "via_parent", "do not prove"],
        ),
        ("ask_clarification", ["Terminal action", "clarification"]),
        ("abstain", ["Terminal action", "missing"]),
        ("submit_answer", ["Terminal action", "read_provision", "this run"]),
    ],
)
def test_tool_description_explains_safe_usage(
    name: str, required_text: list[str]
) -> None:
    definition = next(
        item for item in tool_definitions() if item["function"]["name"] == name
    )
    description = definition["function"]["description"]

    assert len(description) < 250
    assert not any(character.isdigit() for character in description)
    assert all(fragment in description for fragment in required_text)


def test_validate_tool_call_returns_typed_action_with_default_mode() -> None:
    action = validate_tool_call("search_provisions", '{"query":"traffic"}')

    assert isinstance(action, SearchProvisionsAction)
    assert action.mode == "hybrid"
    assert ACTION_ADAPTER.validate_python(action.model_dump()) == action


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("unknown_tool", "{}"),
        ("search_provisions", "not-json"),
        ("search_provisions", "[]"),
        ("search_provisions", '{"query":"traffic","extra":true}'),
        ("search_provisions", '{"action":"search_provisions","query":"traffic"}'),
        ("read_provision", '{"ref":"candidate-1"}'),
        ("follow_amendments", '{"ref":"cand_0123abcd_1","direction":"sideways"}'),
    ],
)
def test_validate_tool_call_rejects_untrusted_arguments(
    name: str, arguments: str
) -> None:
    with pytest.raises(ValueError):
        validate_tool_call(name, arguments)


def test_locate_schema_advertises_non_null_point_clause_dependency() -> None:
    definition = next(
        item
        for item in tool_definitions()
        if item["function"]["name"] == "locate_provision"
    )
    schema = definition["function"]["parameters"]

    assert "dependentRequired" not in schema
    assert schema["allOf"] == [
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
    with pytest.raises(ValueError):
        validate_tool_call(
            "locate_provision",
            '{"document":"decree","article":"6","point":"a"}',
        )


@pytest.mark.parametrize(
    "arguments",
    [
        '{"document":"decree","article":"6"}',
        '{"document":"decree","article":"6","clause":null}',
        '{"document":"decree","article":"6","clause":"2"}',
        '{"document":"decree","article":"6","point":null}',
        '{"document":"decree","article":"6","point":null,"clause":null}',
        '{"document":"decree","article":"6","point":null,"clause":"2"}',
    ],
    ids=[
        "point-and-clause-absent",
        "point-absent-clause-null",
        "point-absent-clause-string",
        "point-null-clause-absent",
        "point-and-clause-null",
        "point-null-clause-string",
    ],
)
def test_locator_accepts_absent_or_null_point(arguments: str) -> None:
    action = validate_tool_call("locate_provision", arguments)

    assert isinstance(action, LocateProvisionAction)
    assert action.point is None


def test_locator_strips_components_and_resolves_to_candidate_model() -> None:
    action = validate_tool_call(
        "locate_provision",
        '{"document":"  decree  ","article":" 6 ","clause":" 2 ","point":" a "}',
    )

    assert isinstance(action, LocateProvisionAction)
    assert (action.document, action.article, action.clause, action.point) == (
        "decree",
        "6",
        "2",
        "a",
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"document": "   "},
        {"article": "6::7"},
        {"clause": "2\n"},
        {"point": "a", "clause": None},
    ],
)
def test_locator_rejects_ambiguous_or_malformed_components(
    overrides: dict[str, Any],
) -> None:
    values = {"document": "decree", "article": "6", "clause": "2", **overrides}

    with pytest.raises(ValidationError):
        LocateProvisionAction(**values)


@pytest.mark.parametrize(
    ("model", "kwargs"),
    [
        (SearchProvisionsAction, {"query": " \t\n "}),
        (AskClarificationAction, {"question": "   "}),
        (AbstainAction, {"missing": ["event date", " \t "]}),
        (Claim, {"text": " \n ", "evidence_ids": [EVIDENCE_ID]}),
        (
            Observation,
            {"step": 0, "action": "search_provisions", "code": "   "},
        ),
        (
            TraceEvent,
            {
                "step": 0,
                "event": "tool",
                "purpose_code": "search",
                "result_code": " \n ",
                "elapsed_ms": 0,
            },
        ),
    ],
)
def test_contract_text_rejects_whitespace_only_values(
    model: type[Any], kwargs: dict[str, Any]
) -> None:
    with pytest.raises(ValidationError):
        model(**kwargs)


@pytest.mark.parametrize(
    ("model", "kwargs", "attribute", "expected"),
    [
        (
            SearchProvisionsAction,
            {"query": f"  {'q' * 500} \n"},
            "query",
            "q" * 500,
        ),
        (
            AskClarificationAction,
            {"question": f"\n{'q' * 1000}  "},
            "question",
            "q" * 1000,
        ),
        (
            AbstainAction,
            {"missing": [f"  {'m' * 500} \t"]},
            "missing",
            ["m" * 500],
        ),
        (
            Claim,
            {"text": f"  {'c' * 2000} \n", "evidence_ids": [EVIDENCE_ID]},
            "text",
            "c" * 2000,
        ),
        (
            Observation,
            {"step": 0, "action": "search_provisions", "code": f"  {'o' * 64} "},
            "code",
            "o" * 64,
        ),
        (
            TraceEvent,
            {
                "step": 0,
                "event": "tool",
                "purpose_code": f"  {'p' * 64} ",
                "result_code": " ok ",
                "elapsed_ms": 0,
            },
            "purpose_code",
            "p" * 64,
        ),
    ],
)
def test_contract_text_is_stripped_before_length_validation(
    model: type[Any], kwargs: dict[str, Any], attribute: str, expected: object
) -> None:
    instance = model(**kwargs)

    assert getattr(instance, attribute) == expected


def test_claim_rejects_duplicate_evidence_ids() -> None:
    with pytest.raises(ValidationError):
        Claim(text="Supported", evidence_ids=[EVIDENCE_ID, EVIDENCE_ID])


def test_submit_answer_rejects_invalid_evidence_id() -> None:
    with pytest.raises(ValidationError):
        SubmitAnswerAction(
            claims=[{"text": "Supported", "evidence_ids": ["evidence-1"]}]
        )


def test_observation_accepts_optional_direction_and_start_uid() -> None:
    observation = Observation(
        step=0,
        action="follow_amendments",
        code="ok",
        start_uid="uid::article",
        direction="incoming",
    )

    assert observation.direction == "incoming"
    assert observation.candidates == []


def test_config_from_env_reads_backend_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENCODE_API_KEY", TEST_KEY)
    monkeypatch.setenv("OPENCODE_GO_MODEL", TEST_MODEL)

    config = OpenCodeGoConfig.from_env()

    assert config.api_key == TEST_KEY
    assert config.model == TEST_MODEL
    assert TEST_KEY not in repr(config)


@pytest.mark.parametrize("api_key", [None, "", "   ", "your-api-key"])
def test_config_rejects_missing_or_placeholder_credentials(
    monkeypatch: pytest.MonkeyPatch, api_key: str | None
) -> None:
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    monkeypatch.setenv("OPENCODE_GO_MODEL", TEST_MODEL)
    if api_key is not None:
        monkeypatch.setenv("OPENCODE_API_KEY", api_key)

    with pytest.raises(ProviderError) as error:
        OpenCodeGoConfig.from_env()

    assert error.value.code == "missing_credentials"


@pytest.mark.parametrize("model", [None, "", "your-model"])
def test_config_rejects_missing_or_placeholder_model(
    monkeypatch: pytest.MonkeyPatch, model: str | None
) -> None:
    monkeypatch.setenv("OPENCODE_API_KEY", TEST_KEY)
    monkeypatch.delenv("OPENCODE_GO_MODEL", raising=False)
    if model is not None:
        monkeypatch.setenv("OPENCODE_GO_MODEL", model)

    with pytest.raises(ProviderError) as error:
        OpenCodeGoConfig.from_env()

    assert error.value.code == "invalid_model"


def test_default_session_disables_proxy_environment_and_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = FakeSession()
    monkeypatch.setattr(requests, "Session", lambda: session)

    provider = OpenCodeGoProvider(OpenCodeGoConfig(api_key=TEST_KEY, model=TEST_MODEL))

    assert provider._session is session
    assert session.trust_env is False
    assert set(session.mounts) == {"http://", "https://"}
    assert all(adapter.max_retries.total == 0 for adapter in session.mounts.values())


def test_verify_model_checks_catalog_endpoint_and_auth_headers() -> None:
    session = FakeSession([FakeResponse(payload=model_catalog())])

    selected = make_provider(session).verify_model(timeout_seconds=3)

    assert selected["id"] == TEST_MODEL
    assert session.calls == [
        {
            "method": "GET",
            "url": OPENCODE_GO_MODELS_URL,
            "headers": {
                "Authorization": f"Bearer {TEST_KEY}",
                "Accept": "application/json",
                "User-Agent": USER_AGENT,
            },
            "timeout": 3,
            "allow_redirects": False,
        }
    ]


def test_verify_model_rejects_absent_model() -> None:
    session = FakeSession(
        [FakeResponse(payload=model_catalog(model_id="different-model"))]
    )

    with pytest.raises(ProviderError) as error:
        make_provider(session).verify_model()

    assert error.value.code == "invalid_model"


@pytest.mark.parametrize(
    "catalog",
    [
        model_catalog(tools_supported=False),
        model_catalog(chat_api=False),
        model_catalog(choices=[]),
        model_catalog(choices=["required"]),
    ],
    ids=["tools-disabled", "chat-api-missing", "choice-missing", "only-required"],
)
def test_verify_model_rejects_unsupported_native_tool_protocol(
    catalog: dict[str, Any],
) -> None:
    session = FakeSession([FakeResponse(payload=catalog)])

    with pytest.raises(ProviderError) as error:
        make_provider(session).verify_model()

    assert error.value.code == "unsupported_model"


def test_complete_sends_auto_tool_choice_and_returns_usage() -> None:
    session = FakeSession(
        [FakeResponse(payload=completion_payload(calls=[native_call()], content=None))]
    )

    turn = complete(make_provider(session))

    assert isinstance(turn.action, SearchProvisionsAction)
    assert turn.action.query == "traffic fines"
    assert turn.arguments == '{"query":"traffic fines"}'
    assert (turn.input_tokens, turn.output_tokens) == (11, 7)
    assert turn.usage_reported is True
    request = session.calls[0]
    assert request["method"] == "POST"
    assert request["url"] == OPENCODE_GO_CHAT_COMPLETIONS_URL
    assert request["headers"] == {
        "Authorization": f"Bearer {TEST_KEY}",
        "Accept": "application/json",
        "User-Agent": USER_AGENT,
        "x-opencode-session": TEST_SESSION_ID,
    }
    assert request["json"]["model"] == TEST_MODEL
    assert request["json"]["tool_choice"] == "auto"
    assert request["json"]["tool_choice"] != "required"
    assert request["json"]["parallel_tool_calls"] is False
    assert request["json"]["tools"] == function_tools()
    assert request["json"]["max_tokens"] == 256
    assert request["json"]["temperature"] == 0
    assert request["timeout"] == 4.5
    assert request["allow_redirects"] is False


def test_missing_usage_is_not_zero() -> None:
    missing_payload = completion_payload(calls=[native_call()])
    missing_payload.pop("usage")
    null_payload = completion_payload(calls=[native_call()])
    null_payload["usage"] = None
    zero_payload = completion_payload(calls=[native_call()])
    zero_payload["usage"] = {"prompt_tokens": 0, "completion_tokens": 0}
    partial_payload = completion_payload(calls=[native_call()])
    partial_payload["usage"] = {"prompt_tokens": 9}
    session = FakeSession(
        [
            FakeResponse(payload=missing_payload),
            FakeResponse(payload=null_payload),
            FakeResponse(payload=zero_payload),
            FakeResponse(payload=partial_payload),
        ]
    )
    provider = make_provider(session)

    missing_turn = complete(provider)
    null_turn = complete(provider)
    zero_turn = complete(provider)
    partial_turn = complete(provider)

    assert missing_turn.usage_reported is False
    assert (missing_turn.input_tokens, missing_turn.output_tokens) == (0, 0)
    assert null_turn.usage_reported is False
    assert (null_turn.input_tokens, null_turn.output_tokens) == (0, 0)
    assert zero_turn.usage_reported is True
    assert (zero_turn.input_tokens, zero_turn.output_tokens) == (0, 0)
    assert partial_turn.usage_reported is False


@pytest.mark.parametrize(
    "usage",
    [
        {"prompt_tokens": -1, "completion_tokens": 1},
        {"prompt_tokens": 1, "completion_tokens": -1},
        {"prompt_tokens": True, "completion_tokens": 1},
        {"prompt_tokens": 1.5, "completion_tokens": 1},
        {"prompt_tokens": "1", "completion_tokens": 1},
        {"prompt_tokens": 1, "completion_tokens": False},
        [],
        "raw-usage",
    ],
    ids=[
        "negative-prompt",
        "negative-completion",
        "bool-prompt",
        "float-prompt",
        "string-prompt",
        "bool-completion",
        "list-usage",
        "string-usage",
    ],
)
def test_invalid_usage_counts_are_protocol_errors(usage: object) -> None:
    payload = completion_payload(calls=[native_call()])
    payload["usage"] = usage
    session = FakeSession([FakeResponse(payload=payload)])

    with pytest.raises(ProviderError) as error:
        complete(make_provider(session))

    assert error.value.code == "protocol_error"


def test_native_tool_turn_preserves_id_and_accepts_matching_tool_result() -> None:
    first_response = FakeResponse(
        payload=completion_payload(
            calls=[native_call(identifier="call_native")],
            content="I will search.",
            reasoning_content="private-model-reasoning",
        )
    )
    second_response = FakeResponse(
        payload=completion_payload(calls=[native_call(identifier="call_next")])
    )
    session = FakeSession([first_response, second_response])
    provider = make_provider(session)

    first_turn = complete(provider)
    messages = [
        {"role": "user", "content": "Which provision applies?"},
        first_turn.assistant_message,
        {
            "role": "tool",
            "tool_call_id": first_turn.tool_call_id,
            "content": '{"code":"ok"}',
        },
    ]
    complete(provider, messages=messages)

    assert first_turn.tool_call_id == "call_native"
    assert first_turn.assistant_message == {
        "role": "assistant",
        "content": "I will search.",
        "tool_calls": [native_call(identifier="call_native")],
        "reasoning_content": "private-model-reasoning",
    }
    sent_messages = session.calls[1]["json"]["messages"]
    assert sent_messages[1]["tool_calls"][0]["id"] == "call_native"
    assert sent_messages[2]["role"] == "tool"
    assert sent_messages[2]["tool_call_id"] == "call_native"


@pytest.mark.parametrize(
    "content",
    ["I would search now.", '{"action":"search_provisions","query":"traffic"}'],
    ids=["prose", "json-content"],
)
def test_content_without_native_tool_call_is_rejected(content: str) -> None:
    session = FakeSession([FakeResponse(payload=completion_payload(content=content))])

    with pytest.raises(ProviderError) as error:
        complete(make_provider(session))

    assert error.value.code == "invalid_tool_call"
    assert len(session.calls) == 1


def test_multiple_native_tool_calls_are_rejected() -> None:
    payload = completion_payload(
        calls=[native_call(), native_call(identifier="call_2")]
    )
    session = FakeSession([FakeResponse(payload=payload)])

    with pytest.raises(ProviderError) as error:
        complete(make_provider(session))

    assert error.value.code == "invalid_tool_call"


def test_registered_tool_not_offered_in_request_is_rejected() -> None:
    payload = completion_payload(
        calls=[
            native_call(
                name="read_provision",
                arguments='{"ref":"cand_0123abcd_1"}',
            )
        ]
    )
    session = FakeSession([FakeResponse(payload=payload)])

    with pytest.raises(ProviderError) as error:
        complete(make_provider(session), tools=function_tools())

    assert error.value.code == "invalid_tool_call"


@pytest.mark.parametrize(
    "tools",
    [
        ["not-an-object"],
        [{"type": "custom", "function": {"name": "search_provisions"}}],
        [{"type": "function", "function": {}}],
        [{"type": "function", "function": {"name": "  "}}],
        [function_tools()[0], function_tools()[0]],
    ],
    ids=["not-object", "wrong-type", "missing-name", "blank-name", "duplicate-name"],
)
def test_malformed_offered_tools_are_rejected_before_request(
    tools: list[dict[str, Any]],
) -> None:
    session = FakeSession()

    with pytest.raises(ProviderError) as error:
        complete(make_provider(session), tools=tools)

    assert error.value.code == "protocol_error"
    assert session.calls == []


@pytest.mark.parametrize(
    "call",
    [
        native_call(name="unknown_tool"),
        native_call(arguments='{"query":"traffic","extra":true}'),
        native_call(name="read_provision", arguments='{"ref":"invalid"}'),
        native_call(arguments="not-json"),
        native_call(call_type="custom"),
        native_call(name="search_provisions", arguments=None),
    ],
    ids=[
        "unknown-name",
        "extra-argument",
        "invalid-ref",
        "bad-json",
        "bad-type",
        "bad-arguments",
    ],
)
def test_invalid_native_tool_call_has_typed_error(call: dict[str, Any]) -> None:
    session = FakeSession([FakeResponse(payload=completion_payload(calls=[call]))])

    with pytest.raises(ProviderError) as error:
        complete(make_provider(session))

    assert error.value.code == "invalid_tool_call"


@pytest.mark.parametrize("identifier", [None, "", "  ", "call\n"])
def test_response_with_invalid_tool_call_id_is_rejected(identifier: object) -> None:
    session = FakeSession(
        [
            FakeResponse(
                payload=completion_payload(calls=[native_call(identifier=identifier)])
            )
        ]
    )

    with pytest.raises(ProviderError) as error:
        complete(make_provider(session))

    assert error.value.code == "invalid_tool_id"


@pytest.mark.parametrize("tool_call_id", [None, "wrong_call"])
def test_tool_message_with_missing_or_wrong_id_is_rejected_before_request(
    tool_call_id: str | None,
) -> None:
    session = FakeSession()
    tool_message: dict[str, Any] = {"role": "tool", "content": '{"code":"ok"}'}
    if tool_call_id is not None:
        tool_message["tool_call_id"] = tool_call_id
    messages = [
        {"role": "user", "content": "Question"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [native_call(identifier="expected_call")],
        },
        tool_message,
    ]

    with pytest.raises(ProviderError) as error:
        complete(make_provider(session), messages=messages)

    assert error.value.code == "invalid_tool_id"
    assert session.calls == []


def test_tool_message_without_prior_native_call_is_rejected() -> None:
    session = FakeSession()
    messages = [{"role": "tool", "tool_call_id": "call_1", "content": "result"}]

    with pytest.raises(ProviderError) as error:
        complete(make_provider(session), messages=messages)

    assert error.value.code == "invalid_tool_id"
    assert session.calls == []


def test_semantic_completion_returns_content_without_executing_tools() -> None:
    content = '{"verdict":"supported"}'
    session = FakeSession(
        [
            FakeResponse(
                payload=completion_payload(content=content, finish_reason="stop")
            )
        ]
    )
    provider = make_provider(session)

    turn = provider.complete(
        [{"role": "user", "content": "Check this claim"}],
        None,
        session_id=TEST_SESSION_ID,
        max_tokens=128,
        timeout_seconds=2,
    )

    assert turn.content == content
    assert turn.action is None
    assert turn.arguments is None
    assert "tools" not in session.calls[0]["json"]
    assert "tool_choice" not in session.calls[0]["json"]
    assert "parallel_tool_calls" not in session.calls[0]["json"]


def test_truncated_completion_has_typed_error() -> None:
    session = FakeSession(
        [
            FakeResponse(
                payload=completion_payload(
                    calls=[native_call()], finish_reason="length", content="partial"
                )
            )
        ]
    )

    with pytest.raises(ProviderError) as error:
        complete(make_provider(session))

    assert error.value.code == "truncated"


@pytest.mark.parametrize(
    "exception", [requests.ConnectTimeout(), requests.ReadTimeout()]
)
def test_timeout_has_typed_error_without_retry(exception: requests.Timeout) -> None:
    session = FakeSession([exception])

    with pytest.raises(ProviderError) as error:
        complete(make_provider(session))

    assert error.value.code == "timeout"
    assert len(session.calls) == 1


def test_network_failure_has_typed_error_without_retry() -> None:
    session = FakeSession([requests.ConnectionError("raw network detail")])

    with pytest.raises(ProviderError) as error:
        complete(make_provider(session))

    assert error.value.code == "network_error"
    assert "raw network detail" not in str(error.value)
    assert len(session.calls) == 1


@pytest.mark.parametrize(
    ("status_code", "code"),
    [
        (401, "unauthorized"),
        (403, "forbidden"),
        (429, "rate_limited"),
        (500, "unexpected_status"),
        (302, "unexpected_status"),
    ],
)
def test_http_errors_are_typed_and_hide_secret_and_body(
    status_code: int, code: str
) -> None:
    response_body = {"error": {"message": f"{TEST_KEY} private-provider-body"}}
    session = FakeSession(
        [FakeResponse(status_code=status_code, payload=response_body)]
    )

    with pytest.raises(ProviderError) as error:
        complete(make_provider(session))

    assert error.value.code == code
    assert TEST_KEY not in str(error.value)
    assert "private-provider-body" not in str(error.value)
    assert len(session.calls) == 1


def test_invalid_response_json_is_protocol_error_without_body_leak() -> None:
    session = FakeSession([FakeResponse(payload=ValueError("private-provider-body"))])

    with pytest.raises(ProviderError) as error:
        complete(make_provider(session))

    assert error.value.code == "protocol_error"
    assert "private-provider-body" not in str(error.value)


def test_read_provision_contract_accepts_run_scoped_candidate_id() -> None:
    action = ReadProvisionAction(ref=CANDIDATE_ID)

    assert action.ref == CANDIDATE_ID
