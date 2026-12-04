"""Corfedo's agent as a Microsoft Agent Framework chat client, and Corfedo tools for Agent Framework. Requires the
``agent-framework`` extra (``pip install 'corfedo[agent-framework]'``)."""

from __future__ import annotations

from collections.abc import AsyncIterable, Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from typing import Any, ClassVar, Generic, cast

try:
    from agent_framework import (
        BaseChatClient,
        ChatAndFunctionMiddlewareTypes,
        ChatMiddlewareLayer,
        ChatOptions,
        ChatResponse,
        ChatResponseUpdate,
        Content,
        FunctionInvocationConfiguration,
        FunctionInvocationLayer,
        FunctionTool,
        Message,
        MiddlewareFailure,
        ResponseStream,
        UsageDetails,
    )
    from agent_framework.observability import ChatTelemetryLayer
    from pydantic import BaseModel
    from typing_extensions import TypeVar
except ImportError as error:  # pragma: no cover
    raise ImportError(
        "corfedo.agent_framework requires the 'agent-framework' extra: pip install 'corfedo[agent-framework]'"
    ) from error

from ._client import CorfedoClient
from .ai import AiRunStream
from .chat import CorfedoOutputDiscardedError, CorfedoRunError, CorfedoUnsupportedInputError
from .chat._turn import (
    AssistantMessage,
    ChatRequest,
    HistoryMessage,
    TextUpdate,
    ToolMessage,
    UserMessage,
    answer_text,
    call_id,
    finish_metadata,
    follow_turn,
    metadata_conversation,
    open_turn,
    read_chat_options,
    read_id,
    read_turn,
    tool_arguments,
    turn_finish,
    unsupported,
)
from .chat._turn import ChatOptions as CorfedoOptions
from .models import AiClientTool, AiReference, AiRunLimits, AiSources, AiToolResult
from .tools import CorfedoToolError, CorfedoTools, ToolGroup

__all__ = [
    "CorfedoChatClient",
    "CorfedoChatClientOptions",
    "CorfedoOutputDiscardedError",
    "CorfedoRunError",
    "CorfedoUnsupportedInputError",
    "get_corfedo_tools",
]


def _function(tools: CorfedoTools, name: str) -> Callable[..., Awaitable[str]]:
    async def call(**arguments: Any) -> str:
        try:
            return await tools.execute(name, arguments)
        except CorfedoToolError as error:
            if error.requires_consumer:
                raise MiddlewareFailure(str(error)) from error
            # Agent Framework hides the message of a raised error from the model unless detailed errors are on,
            # and these messages say what to change.
            return str(error)

    return call


def get_corfedo_tools(
    client: CorfedoClient,
    *,
    groups: Iterable[ToolGroup] | None = None,
    tools: Iterable[str] = (),
    maximum_result_bytes: int = 512 * 1024,
) -> list[FunctionTool]:
    """Corfedo tools for a consumer-owned client as Agent Framework function tools. Creation performs no I/O.

    Each tool takes the Corfedo JSON Schema and returns the exact JSON text of the Corfedo tool layer.
    ``CorfedoToolError`` messages are returned to the model as the tool's result, except failures that need the
    application (``requires_consumer``: credentials, protocol), which raise ``MiddlewareFailure`` with the
    ``CorfedoToolError`` as its cause and end the run.
    """
    corfedo = CorfedoTools(client, groups=groups, tools=tools, maximum_result_bytes=maximum_result_bytes)
    return [
        FunctionTool(
            name=d.name, description=d.description, func=_function(corfedo, d.name), input_model=d.input_schema
        )
        for d in corfedo.definitions
    ]


ResponseModelT = TypeVar("ResponseModelT", bound=BaseModel | None, default=None)


class CorfedoChatClientOptions(ChatOptions[ResponseModelT], Generic[ResponseModelT], total=False):
    """Options of a Corfedo chat client call, set per run or as an agent's default options.

    ``conversation_id`` continues a conversation; an agent session sets it. ``corfedo_sources``,
    ``corfedo_references``, ``corfedo_limits`` and ``corfedo_tools`` apply to a call that sends a user message; a call
    that sends tool results continues a run whose inputs are fixed. Models may be given as API models or as their JSON
    objects. ``tools`` declares client tools the caller runs and ``response_format`` asks for a structured answer.
    Other options are the profile's and are rejected; the profile an administrator set for API access answers.
    """

    corfedo_sources: AiSources | Mapping[str, Any]
    """The repositories and saved contexts the run reads; absent reads every authorized repository."""
    corfedo_references: Sequence[AiReference | Mapping[str, Any]]
    """What the message is about: repositories, files (optionally lines) or directories."""
    corfedo_limits: AiRunLimits | Mapping[str, Any]
    """Limits lowering the profile's."""
    corfedo_tools: Sequence[str]
    """The core tools the run may use; absent allows the profile's tools."""


_PREFIX = "corfedo_"
# Options the client reads; other options with a value are rejected.
_READ = frozenset({"conversation_id", "tools", "tool_choice", "response_format", "store"})


class CorfedoChatClient(
    FunctionInvocationLayer[CorfedoChatClientOptions],
    ChatMiddlewareLayer[CorfedoChatClientOptions],
    ChatTelemetryLayer[CorfedoChatClientOptions],
    BaseChatClient[CorfedoChatClientOptions],
):
    """Corfedo's agent as a stateful Agent Framework chat client for a consumer-owned client. Creation performs no I/O.

    The conversation lives in Corfedo: a call sends the new user message, or the results of the client tool calls of the
    pending turn. The conversation is named by the ``conversation_id`` option, which an agent session keeps, or by the
    ``corfedo`` additional properties of the history's latest assistant message; without either the input must be one
    user message, which starts a conversation. A history whose latest assistant message came from another model or the
    framework is rejected unless the ``conversation_id`` option names the conversation. Corfedo inputs come from
    ``CorfedoChatClientOptions``.

    Function tools become client tools that the function invocation layer runs; Corfedo's own tool calls run in
    Corfedo and are not returned. ``response_format`` asks for a structured answer, which a stream returns once after
    the run ends. Answers come from the run's completion; streamed text is display output and includes the text of
    steps that end with tool calls. If text already streamed is discarded the stream fails with
    ``CorfedoOutputDiscardedError``; a run without an answer fails with ``CorfedoRunError``. Instructions, system
    messages, generation settings, tool choices other than ``auto``, ``store=False``, content other than text and
    tools other than function tools fail with ``CorfedoUnsupportedInputError`` before anything is sent. Responses carry
    the conversation ID, the run ID as ``response_id`` and, in ``additional_properties["corfedo"]``, the conversation
    and run IDs, the outcome and the citation map. Cancelling a call ends its subscription, not the run.
    """

    OTEL_PROVIDER_NAME: ClassVar[str] = "corfedo"
    STORES_BY_DEFAULT: ClassVar[bool] = True

    def __init__(
        self,
        client: CorfedoClient,
        *,
        middleware: Sequence[ChatAndFunctionMiddlewareTypes] | None = None,
        function_invocation_configuration: FunctionInvocationConfiguration | None = None,
        additional_properties: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            middleware=middleware,
            function_invocation_configuration=function_invocation_configuration,
            additional_properties=additional_properties,
        )
        self._client = client

    def _inner_get_response(
        self,
        *,
        messages: Sequence[Message],
        stream: bool,
        options: Mapping[str, Any],
        **kwargs: Any,
    ) -> Awaitable[ChatResponse] | ResponseStream[ChatResponseUpdate, ChatResponse]:
        response_format = options.get("response_format")
        if stream:
            return self._build_response_stream(self._stream(messages, options), response_format=response_format)
        return self._response(messages, options)

    async def _response(self, messages: Sequence[Message], options: Mapping[str, Any]) -> ChatResponse:
        request = _read(messages, await self._validate_options(options))
        turn = read_turn(request)
        run = open_turn(self._client, turn, request)
        async for _ in follow_turn(run, False, turn.results is not None):
            pass
        contents = [Content.from_text(answer_text(run))] if run.status == "ended" else _calls(run)
        return ChatResponse(
            messages=[Message("assistant", contents, additional_properties=_metadata(run))],
            response_id=str(run.run_id),
            conversation_id=str(run.conversation_id),
            model="corfedo",
            finish_reason=turn_finish(run),
            usage_details=_usage(run),
            response_format=options.get("response_format"),
            additional_properties=_metadata(run),
        )

    async def _stream(
        self, messages: Sequence[Message], options: Mapping[str, Any]
    ) -> AsyncIterable[ChatResponseUpdate]:
        request = _read(messages, await self._validate_options(options))
        turn = read_turn(request)
        run = open_turn(self._client, turn, request)
        try:
            async for update in follow_turn(run, not turn.structured, turn.results is not None):
                if isinstance(update, TextUpdate):
                    yield ChatResponseUpdate(
                        role="assistant",
                        contents=[Content.from_text(update.text)],
                        response_id=str(run.run_id),
                        conversation_id=str(run.conversation_id),
                        model="corfedo",
                    )
            # A run without an answer fails the call; a structured answer is the final update's text.
            contents: list[Content] = []
            if run.status == "ended":
                answer = answer_text(run)
                if turn.structured:
                    contents.append(Content.from_text(answer))
            else:
                contents.extend(_calls(run))
            # Update properties stay on the response; a content carries them into the message's history. An empty text
            # content joins the streamed text.
            if contents:
                contents[-1].additional_properties = {**contents[-1].additional_properties, **_metadata(run)}
            else:
                contents.append(Content.from_text("", additional_properties=_metadata(run)))
            usage = _usage(run)
            if usage is not None:
                contents.append(Content.from_usage(usage))
            yield ChatResponseUpdate(
                role="assistant",
                contents=contents,
                response_id=str(run.run_id),
                conversation_id=str(run.conversation_id),
                model="corfedo",
                finish_reason=turn_finish(run),
                additional_properties=_metadata(run),
            )
        finally:
            await run.aclose()


def _calls(run: AiRunStream) -> list[Content]:
    return [
        Content.from_function_call(str(call.call_id), call.name, arguments=tool_arguments(call))
        for call in run.required_calls
    ]


def _metadata(run: AiRunStream) -> dict[str, Any]:
    return {"corfedo": finish_metadata(run)}


def _usage(run: AiRunStream) -> UsageDetails | None:
    usage = run.usage
    if usage is None:
        return None
    return UsageDetails(
        input_token_count=usage.input_tokens,
        output_token_count=usage.output_tokens,
        total_token_count=usage.input_tokens + usage.output_tokens,
        cache_read_input_token_count=usage.cached_input_tokens,
    )


# Instructions, sampling and generation settings belong to the profile.
def _read(messages: Sequence[Message], options: Mapping[str, Any]) -> ChatRequest:
    corfedo: dict[str, object] = {}
    for key, value in options.items():
        if key.startswith(_PREFIX):
            corfedo[key.removeprefix(_PREFIX)] = value
        elif key not in _READ and value is not None:
            reason = (
                "Instructions are the profile's." if key == "instructions" else "Generation settings are the profile's."
            )
            raise unsupported(key, reason)
    if options.get("store") is False:
        raise unsupported("store", "Corfedo keeps the conversation.")
    choice: object = options.get("tool_choice")
    if isinstance(choice, Mapping):
        mode = cast(Mapping[str, object], choice)
        choice = mode.get("mode") if set(mode) == {"mode"} else "other"
    if choice not in (None, "auto"):
        raise unsupported("tool_choice", "Generation settings are the profile's.")
    if "conversation_id" in corfedo:
        raise unsupported("corfedo_conversation_id", "This option is not a Corfedo option.")
    corfedo_options = read_chat_options(corfedo, "corfedo", "_") or CorfedoOptions()
    conversation = read_id(options.get("conversation_id"), "conversation_id")
    return ChatRequest(
        [item for message in messages for item in _history(message)],
        replace(corfedo_options, conversation_id=conversation),
        [_client_tool(tool) for tool in options.get("tools") or ()],
        _output_schema(options.get("response_format")),
    )


def _client_tool(tool: object) -> AiClientTool:
    if not isinstance(tool, FunctionTool):
        raise unsupported("tool", "Only function tools the caller runs can be declared.")
    return AiClientTool(name=tool.name, description=tool.description, parameters=tool.parameters())


def _output_schema(response_format: object) -> Any:
    if response_format is None:
        return None
    if isinstance(response_format, type) and issubclass(response_format, BaseModel):
        return response_format.model_json_schema()
    if isinstance(response_format, Mapping):
        return dict(cast(Mapping[str, Any], response_format))
    raise unsupported("response_format", "A structured answer is described by a Pydantic model or a JSON schema.")


def _history(message: Message) -> list[HistoryMessage]:
    match message.role:
        case "user":
            return [UserMessage(_text(message.contents))]
        case "assistant":
            marked = [message.additional_properties, *(content.additional_properties for content in message.contents)]
            return [
                AssistantMessage(next(filter(None, (metadata_conversation(m.get("corfedo")) for m in marked)), None))
            ]
        case "tool":
            return [ToolMessage(lambda: [_result(content) for content in message.contents])]
        case "system":
            raise unsupported("system message", "Instructions are the profile's.")
        case _:
            raise unsupported(f"{message.role} message", "Only user, assistant and tool messages can be read.")


def _text(contents: Sequence[Content]) -> str | None:
    joined = ""
    for content in contents:
        if content.type != "text" or content.text is None:
            return None
        joined += content.text
    return joined


# A tool that raised returns the error the model receives.
def _result(content: Content) -> AiToolResult:
    if content.type != "function_result":
        raise unsupported(f"tool message {content.type} content", "A tool message holds function results.")
    identifier = call_id(content.call_id, "function result call_id")
    if not isinstance(content.result, str):
        raise unsupported("function result", "A tool result is text.")
    if content.exception is not None:
        return AiToolResult(call_id=identifier, error=content.result)
    return AiToolResult(call_id=identifier, output=content.result)
