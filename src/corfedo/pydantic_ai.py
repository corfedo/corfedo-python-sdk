"""Corfedo's agent as a Pydantic AI model, and Corfedo tools for Pydantic AI. Requires the ``pydantic-ai`` extra
(``pip install 'corfedo[pydantic-ai]'``)."""

from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Iterable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, cast

try:
    import pydantic_core
    from pydantic_ai import FunctionToolset, ModelRetry, Tool, ToolFailed
    from pydantic_ai.messages import (
        FinishReason,
        ModelMessage,
        ModelResponse,
        ModelResponsePart,
        ModelResponseStreamEvent,
        RetryPromptPart,
        TextContent,
        TextPart,
        ToolCallPart,
        ToolReturnPart,
        UserPromptPart,
    )
    from pydantic_ai.models import Model, ModelRequestParameters, StreamedResponse
    from pydantic_ai.profiles import ModelProfile
    from pydantic_ai.settings import ModelSettings
    from pydantic_ai.tools import RunContext
    from pydantic_ai.usage import RequestUsage
except ImportError as error:  # pragma: no cover
    raise ImportError(
        "corfedo.pydantic_ai requires the 'pydantic-ai' extra: pip install 'corfedo[pydantic-ai]'"
    ) from error

from ._client import CorfedoClient
from .ai import AiRunStream
from .chat import CorfedoOutputDiscardedError, CorfedoRunError, CorfedoUnsupportedInputError
from .chat._turn import (
    AssistantMessage,
    ChatRequest,
    ChatTurn,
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
    read_turn,
    tool_arguments,
    turn_finish,
    unsupported,
)
from .models import AiClientTool, AiReference, AiRunLimits, AiSources, AiToolCall, AiToolResult
from .tools import CorfedoToolError, CorfedoTools, ToolGroup

__all__ = [
    "CorfedoModel",
    "CorfedoModelSettings",
    "CorfedoOutputDiscardedError",
    "CorfedoRunError",
    "CorfedoToolset",
    "CorfedoUnsupportedInputError",
]

# Failures the model can correct by changing the call's arguments.
_RETRY_CODES = frozenset({"InvalidArguments", "repository_not_found", "ambiguous_repository"})


def _function(tools: CorfedoTools, name: str) -> Callable[..., Awaitable[str]]:
    async def call(**arguments: Any) -> str:
        try:
            return await tools.execute(name, arguments)
        except CorfedoToolError as error:
            if error.code in _RETRY_CODES:
                raise ModelRetry(str(error)) from None
            if error.requires_consumer:
                raise
            raise ToolFailed(str(error)) from None

    return call


class CorfedoToolset(FunctionToolset[Any]):
    """Corfedo tools for a consumer-owned client, as a Pydantic AI toolset. Creation performs no I/O.

    Each tool takes the Corfedo JSON Schema and returns the exact JSON text of the Corfedo tool
    layer. ``InvalidArguments``, ``repository_not_found`` and ``ambiguous_repository`` become
    ``ModelRetry`` so the model can correct the call. Failures that need the application
    (``requires_consumer``: credentials, protocol) propagate and end the run; all others become
    ``ToolFailed``, which the model sees without a retry prompt.
    """

    def __init__(
        self,
        client: CorfedoClient,
        *,
        groups: Iterable[ToolGroup] | None = None,
        tools: Iterable[str] = (),
        maximum_result_bytes: int = 512 * 1024,
    ) -> None:
        corfedo = CorfedoTools(client, groups=groups, tools=tools, maximum_result_bytes=maximum_result_bytes)
        super().__init__(
            [
                Tool.from_schema(_function(corfedo, d.name), d.name, d.description, d.input_schema)
                for d in corfedo.definitions
            ]
        )


class CorfedoModelSettings(ModelSettings, total=False):
    """Corfedo inputs of a model request, layered per key by Pydantic AI's settings merge (model, agent, run).

    ``corfedo_sources``, ``corfedo_references``, ``corfedo_limits`` and ``corfedo_tools`` apply to a request that sends
    a user message; a request that sends tool results continues a run whose inputs are fixed. Models may be given as
    API models or as their JSON objects. Other settings are the profile's and are rejected; the profile an
    administrator set for API access answers.
    """

    corfedo_conversation_id: str
    """The conversation to continue, as a UUID or its text; absent continues the conversation named by the
    history, or starts one."""
    corfedo_sources: AiSources | dict[str, Any]
    """The repositories and saved contexts the run reads; absent reads every authorized repository."""
    corfedo_references: Sequence[AiReference | dict[str, Any]]
    """What the message is about: repositories, files (optionally lines) or directories."""
    corfedo_limits: AiRunLimits | dict[str, Any]
    """Limits lowering the profile's."""
    corfedo_tools: Sequence[str]
    """The core tools the run may use; absent allows the profile's tools."""


_PREFIX = "corfedo_"
_PROFILE = ModelProfile(supports_json_schema_output=True, default_structured_output_mode="native")


class CorfedoModel(Model[Any]):
    """Corfedo's agent as a stateful Pydantic AI model for a consumer-owned client. Creation performs no I/O.

    The conversation lives in Corfedo: a request sends the new user prompt, or the results of the client tool calls
    of the pending turn. The conversation is named by the ``corfedo_conversation_id`` setting or by the
    ``provider_details`` of the history's latest response; without either the history must be one user prompt,
    which starts a conversation. A history whose latest response came from another model is rejected unless the
    ``corfedo_conversation_id`` setting names the conversation. Corfedo
    inputs come from ``CorfedoModelSettings``.

    Function tools become client tools the agent runs; Corfedo's own tool calls run in Corfedo and are not
    returned. A structured ``output_type`` uses native output and asks for a structured answer, which a stream
    returns once after the run ends. Answers come from the run's completion; streamed text is display output and
    includes the text of steps that end with tool calls. If text already streamed is discarded the stream fails
    with ``CorfedoOutputDiscardedError``; a run without an answer fails with ``CorfedoRunError``. Instructions,
    system prompts, settings other than Corfedo's, content other than text, native tools and tool or prompted
    output fail with ``CorfedoUnsupportedInputError`` before anything is sent. Responses carry the conversation and
    run IDs, the outcome and the citation map in ``provider_details`` and the run ID as ``provider_response_id``.
    Cancelling a request ends its subscription, not the run.
    """

    def __init__(self, client: CorfedoClient, *, settings: CorfedoModelSettings | None = None) -> None:
        super().__init__(settings=settings, profile=_PROFILE)
        self._client = client

    @property
    def model_name(self) -> str:
        return "corfedo"

    @property
    def system(self) -> str:
        return "corfedo"

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        request, turn = self._read(messages, model_settings, model_request_parameters)
        run = open_turn(self._client, turn, request)
        async for _ in follow_turn(run, False, turn.results is not None):
            pass
        parts: list[ModelResponsePart] = (
            [TextPart(answer_text(run))] if run.status == "ended" else [_tool_call(call) for call in run.required_calls]
        )
        return ModelResponse(
            parts=parts,
            usage=_usage(run),
            model_name="corfedo",
            provider_name="corfedo",
            provider_response_id=str(run.run_id),
            provider_details=finish_metadata(run),
            finish_reason=_finish(run),
        )

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        request, turn = self._read(messages, model_settings, model_request_parameters)
        run = open_turn(self._client, turn, request)
        try:
            yield _CorfedoStreamedResponse(model_request_parameters, run, turn)
        finally:
            await run.aclose()

    def _read(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> tuple[ChatRequest, ChatTurn]:
        settings, parameters = self.prepare_request(model_settings, model_request_parameters)
        corfedo: dict[str, object] = {}
        for key, value in (settings or {}).items():
            if key.startswith(_PREFIX):
                corfedo[key.removeprefix(_PREFIX)] = value
            elif value is not None:
                raise unsupported(key, "Generation settings are the profile's.")
        if parameters.native_tools:
            raise unsupported("native tools", "Only functions the caller runs can be declared.")
        if parameters.output_mode not in ("text", "native"):
            raise unsupported(f"{parameters.output_mode} output", "Structured answers use native output.")
        if parameters.allow_image_output:
            raise unsupported("image output", "Answers are text.")
        output_schema = None
        if parameters.output_mode == "native":
            assert parameters.output_object is not None
            output_schema = parameters.output_object.json_schema
        client_tools = [
            AiClientTool(name=tool.name, description=tool.description or "", parameters=tool.parameters_json_schema)
            for tool in parameters.function_tools
        ]
        request = ChatRequest(
            [item for message in messages for item in _history(message)],
            read_chat_options(corfedo, "corfedo", "_"),
            client_tools,
            output_schema,
        )
        return request, read_turn(request)


@dataclass
class _CorfedoStreamedResponse(StreamedResponse):
    """A streamed response: each step's text as one part, a structured answer once at the end, then the client
    tool calls the run waits for."""

    _run: AiRunStream
    _turn: ChatTurn
    _timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))

    async def _get_event_iterator(self) -> AsyncIterator[ModelResponseStreamEvent]:
        run = self._run
        async for update in follow_turn(run, not self._turn.structured, self._turn.results is not None):
            if isinstance(update, TextUpdate):
                for event in self._parts_manager.handle_text_delta(
                    vendor_part_id=f"step:{update.step}", content=update.text
                ):
                    yield event
                continue
            for call in update.calls:
                yield self._parts_manager.handle_tool_call_part(
                    vendor_part_id=str(call.call_id),
                    tool_name=call.name,
                    args=tool_arguments(call),
                    tool_call_id=str(call.call_id),
                )
        if run.status == "ended":
            answer = answer_text(run)
            if self._turn.structured:
                for event in self._parts_manager.handle_text_delta(vendor_part_id="answer", content=answer):
                    yield event
        self.provider_response_id = str(run.run_id)
        self.provider_details = finish_metadata(run)
        self.finish_reason = _finish(run)
        self._usage = _usage(run)

    async def close_stream(self) -> None:
        await self._run.aclose()

    @property
    def model_name(self) -> str:
        return "corfedo"

    @property
    def provider_name(self) -> str:
        return "corfedo"

    @property
    def provider_url(self) -> None:
        return None

    @property
    def timestamp(self) -> datetime:
        return self._timestamp


def _tool_call(call: AiToolCall) -> ToolCallPart:
    return ToolCallPart(call.name, tool_arguments(call), str(call.call_id))


def _finish(run: AiRunStream) -> FinishReason:
    finish = turn_finish(run)
    return "tool_call" if finish == "tool_calls" else finish


def _usage(run: AiRunStream) -> RequestUsage:
    usage = run.usage
    if usage is None:
        return RequestUsage()
    return RequestUsage(
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cache_read_tokens=usage.cached_input_tokens,
    )


def _history(message: ModelMessage) -> list[HistoryMessage]:
    if isinstance(message, ModelResponse):
        return [AssistantMessage(metadata_conversation(message.provider_details))]
    if message.instructions:
        raise unsupported("instructions", "Instructions are the profile's.")
    items: list[HistoryMessage] = []
    for part in message.parts:
        if isinstance(part, UserPromptPart):
            items.append(UserMessage(_text(part.content)))
        elif isinstance(part, ToolReturnPart):
            items.append(ToolMessage(lambda part=part: [_result(part)]))
        elif isinstance(part, RetryPromptPart):
            if part.tool_name is None:
                raise unsupported("retry prompt", "Only a tool call can be retried.")
            items.append(ToolMessage(lambda part=part: [_retry(part)]))
        else:
            raise unsupported(f"{part.part_kind} part", "Only user prompts and tool results can be read.")
    return items


def _text(content: str | Sequence[object]) -> str | None:
    if isinstance(content, str):
        return content
    joined = ""
    for item in content:
        if isinstance(item, str):
            joined += item
        elif isinstance(item, TextContent):
            joined += item.content
        else:
            return None
    return joined


# A tool that failed, was denied or was interrupted returns the error the model receives.
def _result(part: ToolReturnPart) -> AiToolResult:
    identifier = call_id(part.tool_call_id, "tool return tool_call_id")
    if part.files:
        raise unsupported("tool return files", "A tool result is JSON or text.")
    text = part.model_response_str(wrap_if_error=False)
    if part.outcome != "success":
        return AiToolResult(call_id=identifier, error=text)
    content = cast(object, part.content)
    if content is None or isinstance(content, str):
        return AiToolResult(call_id=identifier, output=text)
    return AiToolResult(call_id=identifier, output=pydantic_core.from_json(text))


def _retry(part: RetryPromptPart) -> AiToolResult:
    return AiToolResult(call_id=call_id(part.tool_call_id, "retry prompt tool_call_id"), error=part.model_response())
