"""Minimal, retry-free OpenCode Go Chat Completions provider.

The endpoint and session header follow the official OpenCode Console harness
contract: https://opencode.ai/docs/console/harnesses/#base-urls
Native tool calls follow the Chat Completions protocol:
https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any, Literal, TypeAlias

import requests
from requests.adapters import HTTPAdapter

from legal_scraper.research_agent.contracts import ActionUnion, validate_tool_call

OPENCODE_GO_BASE_URL = "https://opencode.ai/inference/go"
OPENCODE_GO_CHAT_COMPLETIONS_URL = (
    "https://opencode.ai/inference/go/openai/v1/chat/completions"
)
OPENCODE_GO_MODELS_URL = "https://opencode.ai/inference/go/v1/models"
USER_AGENT = "LegalQA-ResearchAgent/0.1"

ProviderErrorCode: TypeAlias = Literal[
    "missing_credentials",
    "invalid_model",
    "unsupported_model",
    "unauthorized",
    "forbidden",
    "rate_limited",
    "timeout",
    "network_error",
    "truncated",
    "invalid_tool_call",
    "invalid_tool_id",
    "protocol_error",
    "unexpected_status",
]

_ERROR_MESSAGES: dict[ProviderErrorCode, str] = {
    "missing_credentials": "OpenCode Go credentials are not configured.",
    "invalid_model": "The configured OpenCode Go model is invalid or unavailable.",
    "unsupported_model": "The configured model does not support the required native tool protocol.",
    "unauthorized": "OpenCode Go rejected the configured credentials.",
    "forbidden": "OpenCode Go denied access to this operation.",
    "rate_limited": "OpenCode Go rate limit or quota was exceeded.",
    "timeout": "The OpenCode Go request timed out.",
    "network_error": "The OpenCode Go request failed before a valid response was received.",
    "truncated": "The OpenCode Go response was truncated.",
    "invalid_tool_call": "The model returned an invalid native tool call.",
    "invalid_tool_id": "The conversation contains an invalid tool call ID.",
    "protocol_error": "OpenCode Go returned an invalid protocol response.",
    "unexpected_status": "OpenCode Go returned an unexpected HTTP status.",
}
_STATUS_ERRORS: dict[int, ProviderErrorCode] = {
    401: "unauthorized",
    403: "forbidden",
    429: "rate_limited",
}
_PLACEHOLDER_VALUES = frozenset(
    {
        "",
        "...",
        "change-me",
        "change_me",
        "changeme",
        "dummy",
        "not-needed",
        "opencode_api_key",
        "opencode_go_model",
        "placeholder",
        "replace-me",
        "replace_me",
        "test",
        "xxx",
        "your-api-key",
        "your_api_key",
        "your-model",
        "your_model",
        "your-opencode-api-key",
        "your_opencode_api_key",
    }
)


class ProviderError(Exception):
    """A typed provider failure whose message contains no provider response data."""

    def __init__(self, code: ProviderErrorCode) -> None:
        self.code = code
        super().__init__(_ERROR_MESSAGES[code])


@dataclass(frozen=True)
class OpenCodeGoConfig:
    api_key: str = field(repr=False)
    model: str

    @classmethod
    def from_env(cls) -> OpenCodeGoConfig:
        api_key = os.getenv("OPENCODE_API_KEY", "").strip()
        model = os.getenv("OPENCODE_GO_MODEL", "").strip()
        if _is_placeholder(api_key):
            raise ProviderError("missing_credentials")
        if _is_placeholder(model):
            raise ProviderError("invalid_model")
        return cls(api_key=api_key, model=model)


@dataclass(frozen=True)
class ModelTurn:
    """One validated model response, ready to append to a conversation."""

    assistant_message: dict[str, Any]
    action: ActionUnion | None
    arguments: str | None
    input_tokens: int
    output_tokens: int
    usage_reported: bool = True

    @property
    def content(self) -> str | None:
        return self.assistant_message["content"]

    @property
    def tool_call_id(self) -> str | None:
        if self.action is None:
            return None
        return self.assistant_message["tool_calls"][0]["id"]


def _is_placeholder(value: str) -> bool:
    normalized = value.strip().lower()
    return normalized in _PLACEHOLDER_VALUES or (
        normalized.startswith("<") and normalized.endswith(">")
    )


def _valid_tool_id(value: object) -> bool:
    return (
        isinstance(value, str)
        and bool(value)
        and value == value.strip()
        and not any(ord(character) < 32 or ord(character) == 127 for character in value)
    )


def _assistant_tool_ids(message: dict[str, Any]) -> list[str]:
    calls = message.get("tool_calls")
    if calls is None:
        return []
    if not isinstance(calls, list):
        raise ProviderError("invalid_tool_call")
    identifiers: list[str] = []
    for call in calls:
        if not isinstance(call, dict):
            raise ProviderError("invalid_tool_call")
        identifier = call.get("id")
        if not _valid_tool_id(identifier):
            raise ProviderError("invalid_tool_id")
        identifiers.append(identifier)
    if len(identifiers) != len(set(identifiers)):
        raise ProviderError("invalid_tool_id")
    return identifiers


def _validate_messages(messages: object) -> None:
    if not isinstance(messages, list) or not messages:
        raise ProviderError("protocol_error")
    pending_ids: list[str] = []
    answered_ids: set[str] = set()
    for message in messages:
        if not isinstance(message, dict) or not isinstance(message.get("role"), str):
            raise ProviderError("protocol_error")
        role = message["role"]
        if role == "assistant":
            if pending_ids and answered_ids != set(pending_ids):
                raise ProviderError("invalid_tool_id")
            pending_ids = _assistant_tool_ids(message)
            answered_ids = set()
            continue
        if role == "tool":
            identifier = message.get("tool_call_id")
            if (
                not pending_ids
                or not _valid_tool_id(identifier)
                or identifier not in pending_ids
                or identifier in answered_ids
            ):
                raise ProviderError("invalid_tool_id")
            answered_ids.add(identifier)
            continue
        if pending_ids and answered_ids != set(pending_ids):
            raise ProviderError("invalid_tool_id")
        pending_ids = []
        answered_ids = set()
    if pending_ids and answered_ids != set(pending_ids):
        raise ProviderError("invalid_tool_id")


def _decode_response(response: requests.Response) -> dict[str, Any]:
    if response.status_code != 200:
        code = _STATUS_ERRORS.get(response.status_code, "unexpected_status")
        raise ProviderError(code)
    try:
        payload = response.json()
    except ValueError:
        raise ProviderError("protocol_error") from None
    if not isinstance(payload, dict):
        raise ProviderError("protocol_error")
    return payload


def _token_count(usage: dict[str, Any], key: str) -> int:
    value = usage.get(key, 0)
    if type(value) is not int or value < 0:
        raise ProviderError("protocol_error")
    return value


def _usage_counts(payload: dict[str, Any]) -> tuple[int, int, bool]:
    usage = payload.get("usage")
    if usage is None:
        return 0, 0, False
    if not isinstance(usage, dict):
        raise ProviderError("protocol_error")
    has_prompt = "prompt_tokens" in usage
    has_completion = "completion_tokens" in usage
    prompt_tokens = _token_count(usage, "prompt_tokens")
    completion_tokens = _token_count(usage, "completion_tokens")
    return prompt_tokens, completion_tokens, has_prompt and has_completion


def _response_message(payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    choices = payload.get("choices")
    if (
        not isinstance(choices, list)
        or len(choices) != 1
        or not isinstance(choices[0], dict)
    ):
        raise ProviderError("protocol_error")
    choice = choices[0]
    if choice.get("finish_reason") == "length":
        raise ProviderError("truncated")
    message = choice.get("message")
    if not isinstance(message, dict) or message.get("role") != "assistant":
        raise ProviderError("protocol_error")
    return choice, message


def _reasoning_content(message: dict[str, Any]) -> str | None:
    if "reasoning_content" not in message:
        return None
    value = message["reasoning_content"]
    if not isinstance(value, str):
        raise ProviderError("protocol_error")
    return value


def _offered_tool_names(tools: object) -> set[str]:
    if not isinstance(tools, list):
        raise ProviderError("protocol_error")
    names: set[str] = set()
    for offered in tools:
        if not isinstance(offered, dict) or offered.get("type") != "function":
            raise ProviderError("protocol_error")
        function = offered.get("function")
        if not isinstance(function, dict) or not isinstance(function.get("name"), str):
            raise ProviderError("protocol_error")
        name = function["name"]
        if not name.strip() or name != name.strip() or name in names:
            raise ProviderError("protocol_error")
        names.add(name)
    return names


class OpenCodeGoProvider:
    """OpenCode Go transport with strict native tool-call validation."""

    def __init__(
        self,
        config: OpenCodeGoConfig,
        *,
        session: requests.Session | None = None,
    ) -> None:
        self.config = config
        if session is not None:
            self._session = session
        else:
            self._session = requests.Session()
            self._session.trust_env = False
            adapter = HTTPAdapter(max_retries=0)
            self._session.mount("http://", adapter)
            self._session.mount("https://", adapter)

    def close(self) -> None:
        self._session.close()

    def _auth_headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.config.api_key}",
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
        }

    def verify_model(self, *, timeout_seconds: float = 10.0) -> dict[str, Any]:
        """Require the selected model to expose native tools with automatic choice."""

        try:
            response = self._session.get(
                OPENCODE_GO_MODELS_URL,
                headers=self._auth_headers(),
                timeout=timeout_seconds,
                allow_redirects=False,
            )
        except requests.Timeout:
            raise ProviderError("timeout") from None
        except requests.RequestException:
            raise ProviderError("network_error") from None
        payload = _decode_response(response)
        entries = payload.get("data")
        if not isinstance(entries, list):
            raise ProviderError("protocol_error")
        selected = next(
            (
                entry
                for entry in entries
                if isinstance(entry, dict) and entry.get("id") == self.config.model
            ),
            None,
        )
        if selected is None:
            raise ProviderError("invalid_model")

        capabilities = selected.get("capabilities")
        tool_capabilities = (
            capabilities.get("tools") if isinstance(capabilities, dict) else None
        )
        apis = selected.get("api")
        chat_api = apis.get("chat-completions") if isinstance(apis, dict) else None
        api_capabilities = (
            chat_api.get("capabilities") if isinstance(chat_api, dict) else None
        )
        api_tools = (
            api_capabilities.get("tools")
            if isinstance(api_capabilities, dict)
            else None
        )
        choices = api_tools.get("choice") if isinstance(api_tools, dict) else None
        if (
            not isinstance(tool_capabilities, dict)
            or tool_capabilities.get("supported") is not True
            or not isinstance(chat_api, dict)
            or not isinstance(choices, list)
            or "auto" not in choices
        ):
            raise ProviderError("unsupported_model")
        return selected

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        session_id: str,
        max_tokens: int,
        timeout_seconds: float,
        temperature: float = 0,
    ) -> ModelTurn:
        """Request one model turn and validate, but never execute, its action."""

        _validate_messages(messages)
        offered_names = _offered_tool_names(tools) if tools is not None else set()
        if (
            not isinstance(session_id, str)
            or not session_id.strip()
            or any(
                ord(character) < 32 or ord(character) == 127 for character in session_id
            )
            or type(max_tokens) is not int
            or max_tokens <= 0
            or isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(timeout_seconds)
            or timeout_seconds <= 0
            or not math.isfinite(temperature)
        ):
            raise ProviderError("protocol_error")
        body: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools is not None:
            body["tools"] = tools
            body["tool_choice"] = "auto"
            body["parallel_tool_calls"] = False
        headers = self._auth_headers()
        headers["x-opencode-session"] = session_id.strip()
        try:
            response = self._session.post(
                OPENCODE_GO_CHAT_COMPLETIONS_URL,
                json=body,
                headers=headers,
                timeout=timeout_seconds,
                allow_redirects=False,
            )
        except requests.Timeout:
            raise ProviderError("timeout") from None
        except requests.RequestException:
            raise ProviderError("network_error") from None
        payload = _decode_response(response)
        _, message = _response_message(payload)
        input_tokens, output_tokens, usage_reported = _usage_counts(payload)
        reasoning_content = _reasoning_content(message)
        content = message.get("content")
        if content is not None and not isinstance(content, str):
            raise ProviderError("protocol_error")

        if tools is None:
            if not isinstance(content, str):
                raise ProviderError("protocol_error")
            assistant_message: dict[str, Any] = {
                "role": "assistant",
                "content": content,
            }
            if reasoning_content is not None:
                assistant_message["reasoning_content"] = reasoning_content
            return ModelTurn(
                assistant_message=assistant_message,
                action=None,
                arguments=None,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                usage_reported=usage_reported,
            )

        calls = message.get("tool_calls")
        if (
            not isinstance(calls, list)
            or len(calls) != 1
            or not isinstance(calls[0], dict)
        ):
            raise ProviderError("invalid_tool_call")
        call = calls[0]
        identifier = call.get("id")
        if not _valid_tool_id(identifier):
            raise ProviderError("invalid_tool_id")
        function = call.get("function")
        if (
            call.get("type") != "function"
            or not isinstance(function, dict)
            or not isinstance(function.get("name"), str)
            or not function["name"].strip()
            or not isinstance(function.get("arguments"), str)
        ):
            raise ProviderError("invalid_tool_call")
        name = function["name"]
        arguments = function["arguments"]
        if name not in offered_names:
            raise ProviderError("invalid_tool_call")
        try:
            action = validate_tool_call(name, arguments)
        except ValueError:
            raise ProviderError("invalid_tool_call") from None
        assistant_message = {
            "role": "assistant",
            "content": content,
            "tool_calls": [
                {
                    "id": identifier,
                    "type": "function",
                    "function": {"name": name, "arguments": arguments},
                }
            ],
        }
        if reasoning_content is not None:
            assistant_message["reasoning_content"] = reasoning_content
        return ModelTurn(
            assistant_message=assistant_message,
            action=action,
            arguments=arguments,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            usage_reported=usage_reported,
        )


__all__ = [
    "OPENCODE_GO_BASE_URL",
    "OPENCODE_GO_CHAT_COMPLETIONS_URL",
    "OPENCODE_GO_MODELS_URL",
    "USER_AGENT",
    "ModelTurn",
    "OpenCodeGoConfig",
    "OpenCodeGoProvider",
    "ProviderError",
    "ProviderErrorCode",
]
