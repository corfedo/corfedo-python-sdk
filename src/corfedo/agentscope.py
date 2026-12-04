"""Corfedo's agent as an AgentScope chat model, and Corfedo tools for AgentScope. Requires the ``agentscope`` extra
(``pip install 'corfedo[agentscope]'``)."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncGenerator, Iterable, Mapping, Sequence
from typing import Any, cast
from uuid import UUID

try:
    from agentscope.credential import CredentialBase
    from agentscope.exception import DeveloperOrientedException
    from agentscope.formatter import FormatterBase
    from agentscope.message import (
        HintBlock,
        Msg,
        TextBlock,
        ThinkingBlock,
        ToolCallBlock,
        ToolResultBlock,
        ToolResultState,
    )
    from agentscope.model import ChatModelBase, ChatResponse, ChatUsage
    from agentscope.permission import PermissionBehavior, PermissionContext, PermissionDecision
    from agentscope.tool import ToolBase, ToolChoice, ToolChunk
except ImportError as error:  # pragma: no cover
    raise ImportError(
        "corfedo.agentscope requires the 'agentscope' extra: pip install 'corfedo[agentscope]'"
    ) from error

from ._client import CorfedoClient
from .ai import AiRunStream
from .chat import CorfedoOutputDiscardedError, CorfedoRunError, CorfedoUnsupportedInputError
from .chat._turn import (
    AssistantMessage,
    ChatRequest,
    ChatTurn,
    CorfedoChatOptions,
    HistoryMessage,
    TextUpdate,
    ToolMessage,
    UnsupportedMessage,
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
    unsupported,
)
from .models import AiClientTool, AiToolResult
from .tools import CorfedoToolError, CorfedoTools, ToolDefinition, ToolGroup

__all__ = [
    "CorfedoChatModel",
    "CorfedoChatOptions",
    "CorfedoOutputDiscardedError",
    "CorfedoRunError",
    "CorfedoToolFailure",
    "CorfedoUnsupportedInputError",
    "get_corfedo_tools",
]

# The ThinkingBlock field that carries Corfedo's run metadata in the agent's context.
_MARKER = "corfedo"
_FAILED = frozenset({ToolResultState.ERROR, ToolResultState.DENIED, ToolResultState.INTERRUPTED})


class CorfedoToolFailure(DeveloperOrientedException):
    """A Corfedo tool failure the application must handle (credentials, protocol); it ends the agent's reply."""

    def __init__(self, error: CorfedoToolError) -> None:
        super().__init__(str(error))
        self.error = error
        """The failure; ``error.requires_consumer`` is true."""


class _CorfedoTool(ToolBase):
    is_read_only = True
    is_concurrency_safe = True

    def __init__(self, tools: CorfedoTools, definition: ToolDefinition) -> None:
        super().__init__()
        self.name = definition.name
        self.description = definition.description
        self.input_schema = definition.input_schema
        self._tools = tools

    async def check_permissions(self, tool_input: dict[str, Any], context: PermissionContext) -> PermissionDecision:
        return PermissionDecision(
            behavior=PermissionBehavior.ALLOW, message=f"{self.name} is a read-only Corfedo tool."
        )

    async def call(self, *args: Any, **kwargs: Any) -> ToolChunk:
        try:
            text = await self._tools.execute(self.name, kwargs)
        except CorfedoToolError as error:
            if error.requires_consumer:
                raise CorfedoToolFailure(error) from error
            return ToolChunk(content=[TextBlock(text=str(error))], state=ToolResultState.ERROR)
        return ToolChunk(content=[TextBlock(text=text)], state=ToolResultState.SUCCESS)


def get_corfedo_tools(
    client: CorfedoClient,
    *,
    groups: Iterable[ToolGroup] | None = None,
    tools: Iterable[str] = (),
    maximum_result_bytes: int = 512 * 1024,
) -> list[ToolBase]:
    """Corfedo tools for a consumer-owned client as AgentScope tools; add each to a ``Toolkit``. Creation performs
    no I/O.

    Each tool takes the Corfedo JSON Schema, returns the exact JSON text of the Corfedo tool layer and is read-only,
    so every permission mode allows it. ``CorfedoToolError`` messages are returned to the model as error results,
    except failures that need the application (``requires_consumer``: credentials, protocol), which raise
    ``CorfedoToolFailure`` holding the ``CorfedoToolError`` and end the reply. The tools run concurrently, so the reply
    raises it inside an ``ExceptionGroup`` (``except* CorfedoToolFailure``).
    """
    corfedo = CorfedoTools(client, groups=groups, tools=tools, maximum_result_bytes=maximum_result_bytes)
    return [_CorfedoTool(corfedo, definition) for definition in corfedo.definitions]


class _TextFormatter(FormatterBase):
    """Accepts text only, so the agent turns other input into a text note; the model reads messages directly."""

    async def format(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        raise NotImplementedError("The Corfedo chat model reads AgentScope messages directly.")


class CorfedoChatModel(ChatModelBase):
    """Corfedo's agent as a stateful AgentScope chat model for a consumer-owned client. Creation performs no I/O.

    The conversation lives in Corfedo: a call sends the new user message, or the results of the client tool calls of
    the pending turn. Every response carries the conversation and run IDs, the outcome and the citation map in an
    empty ``ThinkingBlock`` whose ``corfedo`` field names the conversation in the agent's context; a streamed response
    sends it before its text, so the text an interrupted reply keeps is named too. The conversation is named by the
    ``conversation_id`` option or by that block in the history's latest assistant reply; without either the input must
    be one user message, which starts a conversation. A history whose latest assistant reply came from another model is
    rejected unless the option names the conversation. Only the messages after the latest assistant reply are read.
    ``options`` (``CorfedoChatOptions``) apply to every call. Pass a reply's text, not the reply, to another agent:
    AgentScope rejects input messages that hold thinking blocks.

    Tools the agent declares become client tools that the agent runs; Corfedo's own tool calls run in Corfedo and are
    not returned. Answers come from the run's completion; streamed text is display output and includes the text of
    steps that end with tool calls. If text already streamed is discarded the stream fails with
    ``CorfedoOutputDiscardedError``; a run without an answer fails with ``CorfedoRunError``.

    Instructions belong to the profile: create the agent with ``system_prompt=""`` and
    ``InjectionConfig(inject_runtime_state=False)``. A non-empty system prompt, hints among the messages a call sends
    (runtime state, structured replies, the reply's last iteration), content other than text, tool choices other than
    ``auto`` (the last iteration, context compression) and other call arguments fail with
    ``CorfedoUnsupportedInputError`` before anything is sent. The token count is that of the messages after the latest
    Corfedo response, which is what a call sends, so the agent's context compression does not run on account of the
    history Corfedo keeps. Cancelling a call ends its subscription, not the run.
    """

    def __init__(
        self, client: CorfedoClient, *, options: CorfedoChatOptions | None = None, stream: bool = True
    ) -> None:
        super().__init__(CredentialBase(), "corfedo", ChatModelBase.Parameters(), stream=stream, max_retries=0)
        self.formatter = _TextFormatter()
        self._client = client
        self._options = read_chat_options(options, "options")

    async def count_tokens(self, messages: list[Msg], tools: list[dict[str, Any]] | None) -> int:
        return await super().count_tokens(_unsent(messages), tools)  # pyright: ignore[reportUnknownMemberType]

    async def _call_api(
        self,
        model_name: str,
        messages: list[Msg],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: ToolChoice | None = None,
        **kwargs: Any,
    ) -> ChatResponse | AsyncGenerator[ChatResponse, None]:
        for key in kwargs:
            raise unsupported(key, "Generation settings are the profile's.")
        if tool_choice is not None and (tool_choice.mode != "auto" or tool_choice.tools is not None):
            raise unsupported("tool_choice", "Generation settings are the profile's.")
        request = ChatRequest(_history(messages), self._options, [_client_tool(tool) for tool in tools or ()])
        turn = read_turn(request)
        if self.stream:
            return self._stream(turn, request)
        return await self._response(turn, request)

    async def _response(self, turn: ChatTurn, request: ChatRequest) -> ChatResponse:
        started = time.monotonic()
        run = open_turn(self._client, turn, request)
        try:
            async for _ in follow_turn(run, False, turn.results is not None):
                pass
            content: list[TextBlock | ThinkingBlock | ToolCallBlock] = [_marker(run)]
            content.extend([TextBlock(text=answer_text(run))] if run.status == "ended" else _calls(run))
            return ChatResponse(content=cast(Any, content), is_last=True, usage=_usage(run, started))
        finally:
            await run.aclose()

    async def _stream(self, turn: ChatTurn, request: ChatRequest) -> AsyncGenerator[ChatResponse, None]:
        started = time.monotonic()
        run = open_turn(self._client, turn, request)
        # The marker goes out before any text, so that text an interrupted reply keeps names the conversation; the
        # last chunk completes it under the same block ID.
        marker = _generate_id()
        try:
            blocks: dict[int, str] = {}
            async for update in follow_turn(run, True, turn.results is not None):
                if isinstance(update, TextUpdate):
                    if not blocks:
                        yield ChatResponse(content=[_marker(run, marker)], is_last=False)
                    block = TextBlock(text=update.text)
                    block.id = blocks.setdefault(update.step, block.id)
                    yield ChatResponse(content=[block], is_last=False)
            content: list[TextBlock | ThinkingBlock | ToolCallBlock] = [_marker(run, marker)]
            if run.status == "ended":
                answer = answer_text(run)
                # A reply holding only thinking blocks keeps the agent's loop running.
                if not blocks:
                    content.append(TextBlock(text=answer))
            else:
                content.extend(_calls(run))
            yield ChatResponse(content=cast(Any, content), is_last=False, usage=_usage(run, started))
        finally:
            await run.aclose()


def _marker(run: AiRunStream, block_id: str | None = None) -> ThinkingBlock:
    block = ThinkingBlock.model_validate({"thinking": "", _MARKER: finish_metadata(run)})
    if block_id is not None:
        block.id = block_id
    return block


def _generate_id() -> str:
    return ThinkingBlock(thinking="").id


def _calls(run: AiRunStream) -> list[ToolCallBlock]:
    return [
        ToolCallBlock(id=str(call.call_id), name=call.name, input=json.dumps(tool_arguments(call), ensure_ascii=False))
        for call in run.required_calls
    ]


def _usage(run: AiRunStream, started: float) -> ChatUsage | None:
    usage = run.usage
    if usage is None:
        return None
    return ChatUsage(
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        time=time.monotonic() - started,
        cache_input_tokens=usage.cached_input_tokens,
    )


def _client_tool(tool: Mapping[str, Any]) -> AiClientTool:
    function = tool.get("function")
    if tool.get("type") != "function" or not isinstance(function, Mapping):
        raise unsupported("tool", "Only function tools the agent runs can be declared.")
    declared = cast(Mapping[str, Any], function)
    return AiClientTool(
        name=declared.get("name", ""),
        description=declared.get("description", ""),
        parameters=declared.get("parameters", {"type": "object", "properties": {}}),
    )


# The messages after the latest Corfedo marker: what a call sends, Corfedo holding the rest.
def _unsent(messages: Sequence[Msg]) -> list[Msg]:
    for index in range(len(messages) - 1, -1, -1):
        blocks = messages[index].content
        for position in range(len(blocks) - 1, -1, -1):
            if _conversation([blocks[position]]) is not None:
                rest = messages[index].model_copy(update={"content": blocks[position + 1 :]})
                return [rest, *messages[index + 1 :]]
    return list(messages)


_HINT = UnsupportedMessage("hint", "Instructions are the profile's.")


def _history(messages: Sequence[Msg]) -> list[HistoryMessage]:
    history: list[HistoryMessage] = []
    for message in messages:
        match message.role:
            case "system":
                if any(not isinstance(block, TextBlock) or block.text for block in message.content):
                    raise unsupported("system message", "Instructions are the profile's.")
            case "user":
                history.append(UserMessage(_text(message.content)))
            case "assistant":
                history.extend(_reply(message.content))
    return history


def _text(blocks: Sequence[object]) -> str | None:
    joined = ""
    for block in blocks:
        if not isinstance(block, TextBlock):
            return None
        joined += block.text
    return joined


# A reply holds model responses and the results of their tool calls in order; each run of blocks between results is
# one assistant message, named by the Corfedo marker it holds.
def _reply(blocks: Sequence[object]) -> list[HistoryMessage]:
    history: list[HistoryMessage] = []
    response: list[object] = []
    for block in [*blocks, None]:
        if block is not None and not isinstance(block, ToolResultBlock | HintBlock):
            response.append(block)
            continue
        if response:
            history.append(AssistantMessage(_conversation(response)))
            response = []
        if isinstance(block, HintBlock):
            history.append(_HINT)
        elif block is not None:
            history.append(ToolMessage(lambda result=block: [_result(result)]))
    return history


def _conversation(blocks: Sequence[object]) -> UUID | None:
    for block in blocks:
        if isinstance(block, ThinkingBlock) and block.model_extra is not None and _MARKER in block.model_extra:
            return metadata_conversation(block.model_extra[_MARKER])
    return None


# A tool that failed, was denied or was interrupted returns the error the model receives.
def _result(block: ToolResultBlock) -> AiToolResult:
    identifier = call_id(block.id, "tool result id")
    output = block.output if isinstance(block.output, str) else _text(block.output)
    if output is None:
        raise unsupported("tool result content", "A tool result is text.")
    if block.state in _FAILED:
        return AiToolResult(call_id=identifier, error=output)
    return AiToolResult(call_id=identifier, output=output)
