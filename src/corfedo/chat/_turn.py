"""The turn rules of Corfedo's stateful chat models, independent of the chat framework."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal, TypedDict, TypeVar, cast
from uuid import UUID

from pydantic import JsonValue, ValidationError

from .._client import CorfedoClient
from .._errors import CorfedoError, CorfedoFailure
from ..ai import AiRunStream
from ..models import (
    AiClientTool,
    AiReference,
    AiRunLimits,
    AiSources,
    AiToolCall,
    AiToolResult,
    ApiModel,
    SendAiMessage,
    SubmitAiToolResults,
)
from ._errors import CorfedoOutputDiscardedError, CorfedoRunError, CorfedoUnsupportedInputError

M = TypeVar("M", bound=ApiModel)

_OPTION_KEYS = frozenset({"conversation_id", "sources", "references", "limits", "tools"})


class CorfedoChatOptions(TypedDict, total=False):
    """Per-call Corfedo inputs of a chat model call.

    ``sources``, ``references``, ``limits`` and ``tools`` apply to a call that sends a user message; a call that sends
    tool results continues a run whose inputs are fixed. Models may be given as API models or as their JSON objects.
    The profile an administrator set for API access answers.
    """

    conversation_id: UUID | str
    """The conversation to continue; absent continues the conversation named by the history, or starts one."""
    sources: AiSources | Mapping[str, Any]
    """The repositories and saved contexts the run reads; absent reads every authorized repository."""
    references: Sequence[AiReference | Mapping[str, Any]]
    """What the message is about: repositories, files (optionally lines) or directories."""
    limits: AiRunLimits | Mapping[str, Any]
    """Limits lowering the profile's."""
    tools: Sequence[str]
    """The core tools the run may use; absent allows the profile's tools."""


@dataclass(frozen=True, slots=True)
class ChatOptions:
    """Validated per-call options; None fields are absent."""

    conversation_id: UUID | None = None
    sources: AiSources | None = None
    references: list[AiReference] | None = None
    limits: AiRunLimits | None = None
    tools: list[str] | None = None

    def over(self, base: ChatOptions | None) -> ChatOptions:
        """These options, with fields they leave absent taken from ``base``."""
        if base is None:
            return self
        values = {name: getattr(self, name) for name in _OPTION_KEYS if getattr(self, name) is not None}
        return replace(base, **values)


@dataclass(frozen=True, slots=True)
class UserMessage:
    text: str | None
    """None when the content is not only text."""


@dataclass(frozen=True, slots=True)
class AssistantMessage:
    conversation_id: UUID | None


@dataclass(frozen=True, slots=True)
class ToolMessage:
    results: Callable[[], list[AiToolResult]]
    """Read only for the tool results the call sends."""


@dataclass(frozen=True, slots=True)
class UnsupportedMessage:
    """Content Corfedo cannot take; rejected only when the call would send it."""

    input: str
    reason: str


HistoryMessage = UserMessage | AssistantMessage | ToolMessage | UnsupportedMessage


@dataclass(frozen=True, slots=True)
class ChatRequest:
    messages: Sequence[HistoryMessage]
    options: ChatOptions | None
    client_tools: list[AiClientTool] = field(default_factory=list[AiClientTool])
    output_schema: JsonValue = None
    """The JSON Schema of a structured answer; None for text."""


@dataclass(frozen=True, slots=True)
class ChatTurn:
    """What one chat model call sends: a new user message, or the tool results of the conversation's pending turn."""

    conversation_id: UUID | None
    text: str | None
    results: list[AiToolResult] | None
    structured: bool


@dataclass(frozen=True, slots=True)
class TextUpdate:
    step: int
    text: str


@dataclass(frozen=True, slots=True)
class CallsUpdate:
    calls: list[AiToolCall]


def unsupported(input: str, reason: str) -> CorfedoUnsupportedInputError:
    return CorfedoUnsupportedInputError(input, reason)


def read_chat_options(value: object, name: str, separator: str = ".") -> ChatOptions | None:
    """Reads per-call Corfedo options; unknown keys and malformed values are unsupported input, named
    ``{name}{separator}{key}``."""
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise unsupported(name, "Corfedo options are a mapping.")
    options = cast(Mapping[str, object], value)
    name += separator
    for key in options:
        if key not in _OPTION_KEYS:
            raise unsupported(f"{name}{key}", "This option is not a Corfedo option.")
    references = options.get("references")
    tools = options.get("tools")
    if tools is not None and (
        isinstance(tools, str)
        or not isinstance(tools, Sequence)
        or not all(isinstance(tool, str) for tool in cast(Sequence[object], tools))
    ):
        raise unsupported(f"{name}tools", "Core tools are a list of tool names.")
    if references is not None and (isinstance(references, str) or not isinstance(references, Sequence)):
        raise unsupported(f"{name}references", "References are a list.")
    return ChatOptions(
        conversation_id=read_id(options.get("conversation_id"), f"{name}conversation_id"),
        sources=_model(AiSources, options.get("sources"), f"{name}sources"),
        references=None
        if references is None
        else [_item(AiReference, item, f"{name}references") for item in cast(Sequence[object], references)],
        limits=_model(AiRunLimits, options.get("limits"), f"{name}limits"),
        tools=None if tools is None else [cast(str, tool) for tool in cast(Sequence[object], tools)],
    )


def read_id(value: object, name: str) -> UUID | None:
    """A Corfedo ID given as a UUID or its text; anything else is unsupported input."""
    if value is None:
        return None
    if isinstance(value, str):
        try:
            value = UUID(value)
        except ValueError:
            raise unsupported(name, "A Corfedo ID is required.") from None
    if not isinstance(value, UUID) or value.int == 0:
        raise unsupported(name, "A Corfedo ID is required.")
    return value


def _model(model: type[M], value: object, name: str) -> M | None:
    return None if value is None else _item(model, value, name)


def _item(model: type[M], value: object, name: str) -> M:
    if isinstance(value, model):
        return value
    if not isinstance(value, Mapping):
        raise unsupported(name, f"A {model.__name__} or its JSON object is required.")
    try:
        return model.model_validate_json(json.dumps(value))
    except (TypeError, ValueError, ValidationError):
        raise unsupported(name, f"A {model.__name__} or its JSON object is required.") from None


def metadata_conversation(metadata: object) -> UUID | None:
    """The conversation ID in Corfedo metadata that a chat model attached to a message it returned."""
    if not isinstance(metadata, Mapping):
        return None
    value = cast(Mapping[str, object], metadata).get("conversation_id")
    try:
        return read_id(value, "conversation_id")
    except CorfedoUnsupportedInputError:
        return None


def call_id(value: object, input: str) -> UUID:
    """A client tool call ID from the history; anything else is unsupported input."""
    try:
        identifier = read_id(value, input)
    except CorfedoUnsupportedInputError:
        identifier = None
    if identifier is None:
        raise unsupported(input, "The call ID must come from a Corfedo tool call.")
    return identifier


def read_turn(request: ChatRequest) -> ChatTurn:
    """Decides what a call sends.

    Without a conversation identity the prompt must be exactly one user message. With one, from the options or from
    the metadata of the history's latest assistant message, the prompt ends with the new user message or with the
    results of the pending turn's calls; earlier messages are the conversation's history in Corfedo and are not sent
    or checked.

    The latest assistant message must be one Corfedo returned, so that the history and the conversation in Corfedo
    hold the same turns. An explicit ``conversation_id`` option continues that conversation anyway, without the turns
    Corfedo has not seen; its answer is again the latest assistant message.
    """
    messages = request.messages
    option = request.options.conversation_id if request.options is not None else None
    latest = next((i for i in range(len(messages) - 1, -1, -1) if isinstance(messages[i], AssistantMessage)), None)
    history: UUID | None = None
    if latest is not None:
        history = cast(AssistantMessage, messages[latest]).conversation_id
        if history is None and option is None:
            earlier = (m.conversation_id for m in reversed(messages[:latest]) if isinstance(m, AssistantMessage))
            raise foreign_answer(next(filter(None, earlier), None))
    if option is not None and history is not None and option != history:
        raise unsupported("conversation_id", "The option names another conversation than the history.")
    conversation = option or history
    if not messages:
        raise unsupported("messages", "Send the new user message.")
    last = messages[-1]
    if isinstance(last, UnsupportedMessage):
        raise unsupported(last.input, last.reason)
    structured = request.output_schema is not None
    if conversation is None and (len(messages) != 1 or not isinstance(last, UserMessage)):
        raise unsupported(
            "messages", "Corfedo keeps the history. Send only the new user message or continue a conversation."
        )
    if isinstance(last, UserMessage):
        if last.text is None:
            raise unsupported("user message content", "A user message is text.")
        return ChatTurn(conversation, last.text, None, structured)
    if isinstance(last, AssistantMessage):
        raise unsupported("assistant message", "The prompt ends with a user message or with tool results.")
    first = len(messages) - 1
    while first > 0 and isinstance(messages[first - 1], ToolMessage | UnsupportedMessage):
        first -= 1
    for message in messages[first:]:
        if isinstance(message, UnsupportedMessage):
            raise unsupported(message.input, message.reason)
    results = [
        result for message in messages[first:] if isinstance(message, ToolMessage) for result in message.results()
    ]
    if not results:
        raise unsupported("tool message", "Tool results are required.")
    return ChatTurn(conversation, None, results, structured)


def foreign_answer(conversation: UUID | None) -> CorfedoUnsupportedInputError:
    """The latest assistant message did not come from Corfedo; ``conversation`` is the one an earlier answer named."""
    if conversation is None:
        return unsupported(
            "assistant message", "The latest assistant message did not come from Corfedo. Start a new conversation."
        )
    return unsupported(
        "assistant message",
        "The latest assistant message did not come from Corfedo. Set the conversation_id option to "
        f"{conversation} to continue that conversation without the later turns, or start a new conversation.",
    )


def open_turn(client: CorfedoClient, turn: ChatTurn, request: ChatRequest) -> AiRunStream:
    """Starts the call's stream: the message with its options, or the tool results without them."""
    if turn.results is not None:
        assert turn.conversation_id is not None
        return client.ai.stream_tool_results(turn.conversation_id, SubmitAiToolResults(results=turn.results))
    assert turn.text is not None
    options = request.options or ChatOptions()
    return client.ai.stream(
        SendAiMessage(
            text=turn.text,
            conversation_id=turn.conversation_id,
            sources=options.sources,
            references=options.references,
            limits=options.limits,
            tools=options.tools,
            client_tools=request.client_tools or None,
            output_schema=request.output_schema,
        )
    )


async def follow_turn(
    run: AiRunStream, stream_text: bool, tool_results: bool
) -> AsyncIterator[TextUpdate | CallsUpdate]:
    """Follows a turn's run.

    With ``stream_text`` the updates carry each step's text as it arrives and fail with
    ``CorfedoOutputDiscardedError`` when text already returned is discarded, by ``text.discarded`` or by a snapshot
    without it, on any connection of the call. Without it, as for structured or non-streaming calls, no text is
    returned and no discard affects the call. The first snapshot of a tool-result call holds the steps earlier calls
    returned; their text is not returned again.
    """
    yielded: dict[int, str] = {}
    delivered: set[int] = set()
    baseline = tool_results
    async with run:
        async for item in run:
            match item.type:
                case "text.delta":
                    if not stream_text:
                        continue
                    baseline = False
                    yielded[item.step] = yielded.get(item.step, "") + item.text
                    yield TextUpdate(item.step, item.text)
                case "text.discarded":
                    if any(step >= item.step and text for step, text in yielded.items()):
                        raise _discarded(run)
                    yielded = {step: text for step, text in yielded.items() if step < item.step}
                case "run.snapshot":
                    if baseline:
                        delivered.update(step.step for step in item.steps if step.committed)
                    baseline = False
                    steps = {step.step: step.text for step in item.steps}
                    if any(text and not steps.get(step, "").startswith(text) for step, text in yielded.items()):
                        raise _discarded(run)
                    for step, text in sorted(steps.items()):
                        known = yielded.get(step, "")
                        if not stream_text or step in delivered or len(text) == len(known):
                            continue
                        yielded[step] = text
                        yield TextUpdate(step, text[len(known) :])
                case "tool.started":
                    baseline = False
                case "run.requires_action":
                    yield CallsUpdate(run.required_calls)
                case _:
                    pass


def answer_text(run: AiRunStream) -> str:
    """The answer of an ended run as text: Markdown, or the JSON text of a structured answer."""
    answer = run.answer
    if answer is None:
        assert run.run_id is not None and run.conversation_id is not None
        raise CorfedoRunError(run.run_id, run.conversation_id, run.outcome or "failed", run.failure_category)
    return answer if isinstance(answer, str) else json.dumps(answer, ensure_ascii=False)


def turn_finish(run: AiRunStream) -> Literal["stop", "length", "tool_calls"]:
    """``tool_calls`` when the run waits for the caller's tools, ``length`` for a truncated answer, else ``stop``."""
    if run.status != "ended":
        return "tool_calls"
    return "length" if run.outcome == "completedTruncated" else "stop"


def finish_metadata(run: AiRunStream) -> dict[str, JsonValue]:
    """The run's conversation and run IDs, with the outcome and citation map of an ended run, as JSON."""
    metadata: dict[str, JsonValue] = {"conversation_id": str(run.conversation_id), "run_id": str(run.run_id)}
    if run.outcome is not None:
        metadata["outcome"] = run.outcome
    if run.failure_category is not None:
        metadata["failure_category"] = run.failure_category
    if run.citations is not None:
        metadata["citations"] = {key: citation.model_dump(mode="json") for key, citation in run.citations.items()}
    return metadata


def tool_arguments(call: AiToolCall) -> dict[str, Any]:
    """A client tool call's arguments: the JSON object its parameter schema describes."""
    if not isinstance(call.arguments, dict):
        raise CorfedoError(CorfedoFailure.PROTOCOL_INCOMPATIBLE, "streamAiRunEvents")
    return call.arguments


def _discarded(run: AiRunStream) -> CorfedoOutputDiscardedError:
    assert run.run_id is not None and run.conversation_id is not None
    return CorfedoOutputDiscardedError(run.run_id, run.conversation_id)
