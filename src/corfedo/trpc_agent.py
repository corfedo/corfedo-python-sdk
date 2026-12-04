"""Corfedo's agent as a tRPC-Agent model, and Corfedo tools for tRPC-Agent. Requires the ``trpc-agent`` extra
(``pip install 'corfedo[trpc-agent]'``), which cannot share an environment with the ``agentscope`` extra."""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator, Iterable, Mapping
from dataclasses import replace
from typing import Any, cast
from uuid import UUID

try:
    from google.genai.types import (
        Content,
        FinishReason,
        FunctionCall,
        FunctionCallingConfigMode,
        FunctionDeclaration,
        GenerateContentConfig,
        Part,
        Schema,
        Tool,
    )
    from pydantic import BaseModel
    from trpc_agent_sdk.context import InvocationContext  # pyright: ignore[reportMissingTypeStubs]
    from trpc_agent_sdk.events import Event  # pyright: ignore[reportMissingTypeStubs]
    from trpc_agent_sdk.models import LLMModel, LlmRequest, LlmResponse  # pyright: ignore[reportMissingTypeStubs]
    from trpc_agent_sdk.tools import BaseTool  # pyright: ignore[reportMissingTypeStubs]
    from trpc_agent_sdk.types import (  # pyright: ignore[reportMissingTypeStubs]
        GenerateContentResponseUsageMetadata,
    )
except ImportError as error:  # pragma: no cover
    raise ImportError(
        "corfedo.trpc_agent requires the 'trpc-agent' extra: pip install 'corfedo[trpc-agent]'"
    ) from error

from ._client import CorfedoClient
from ._errors import CorfedoError
from .ai import AiRunStream
from .chat import CorfedoOutputDiscardedError, CorfedoRunError, CorfedoUnsupportedInputError
from .chat._turn import (
    AssistantMessage,
    ChatOptions,
    ChatRequest,
    ChatTurn,
    CorfedoChatOptions,
    HistoryMessage,
    TextUpdate,
    ToolMessage,
    UserMessage,
    answer_text,
    call_id,
    finish_metadata,
    follow_turn,
    foreign_answer,
    metadata_conversation,
    open_turn,
    read_chat_options,
    read_turn,
    tool_arguments,
    turn_finish,
    unsupported,
)
from .models import AiClientTool, AiToolResult
from .tools import CorfedoToolError, CorfedoTools, ToolDefinition, ToolGroup

__all__ = [
    "CorfedoChatOptions",
    "CorfedoModel",
    "CorfedoOutputDiscardedError",
    "CorfedoRunError",
    "CorfedoUnsupportedInputError",
    "get_corfedo_tools",
]

# The custom_metadata key of Corfedo's run metadata on the model's responses and the session events made from them.
_MARKER = "corfedo"
# Settings the model reads; any other setting with a value is rejected.
_READ = frozenset({"tools", "tool_config", "response_schema", "response_json_schema", "response_mime_type"})


class _CorfedoTool(BaseTool):  # pyright: ignore[reportUntypedBaseClass]
    def __init__(self, tools: CorfedoTools, definition: ToolDefinition) -> None:
        super().__init__(name=definition.name, description=definition.description)
        self._tools = tools
        self._schema = definition.input_schema

    def _get_declaration(self) -> FunctionDeclaration:
        return FunctionDeclaration(name=self.name, description=self.description, parameters_json_schema=self._schema)

    async def _run_async_impl(self, *, tool_context: InvocationContext, args: dict[str, Any]) -> Any:
        try:
            return await self._tools.execute(self.name, args)
        except CorfedoToolError as error:
            if error.requires_consumer:
                # The agent ends the run after this result instead of asking the model again.
                tool_context.event_actions.skip_summarization = True
            return {"error": error.code, "message": str(error), "status": "failed"}


def get_corfedo_tools(
    client: CorfedoClient,
    *,
    groups: Iterable[ToolGroup] | None = None,
    tools: Iterable[str] = (),
    maximum_result_bytes: int = 512 * 1024,
) -> list[BaseTool]:
    """Corfedo tools for a consumer-owned client as tRPC-Agent tools. Creation performs no I/O.

    Each tool declares the Corfedo JSON Schema and returns the exact JSON text of the Corfedo tool layer, which the
    agent passes to the model as ``{"result": text}``. A ``CorfedoToolError`` is returned as tRPC-Agent's error result,
    ``{"error": code, "message": text, "status": "failed"}``; a failure that needs the application
    (``requires_consumer``: credentials, protocol) also ends the run after that result without another model call.
    """
    corfedo = CorfedoTools(client, groups=groups, tools=tools, maximum_result_bytes=maximum_result_bytes)
    return [_CorfedoTool(corfedo, definition) for definition in corfedo.definitions]


class CorfedoModel(LLMModel):  # pyright: ignore[reportUntypedBaseClass]
    """Corfedo's agent as a stateful tRPC-Agent model for a consumer-owned client. Creation performs no I/O.

    The conversation lives in Corfedo: a call sends the new user message, or the results of the client tool calls of the
    pending turn. Each response carries the conversation and run IDs, the outcome and the citation map in
    ``custom_metadata["corfedo"]``, which the session keeps on the agent's event, and the run ID as ``response_id``. The
    model sends the request's contents as the agent's callbacks left them. The conversation is named by the
    ``conversation_id`` option or by the session's latest response, which must be this agent's Corfedo response or
    failed Corfedo run; a session whose latest response came from another model or agent is rejected unless the option
    names the conversation. Without either the session must hold one user message, which starts a conversation.
    ``options`` (``CorfedoChatOptions``) apply to every call.

    Function tools become client tools that the agent runs; Corfedo's own tool calls run in Corfedo and are not
    returned. An agent's ``output_schema`` without tools asks for a structured answer. Answers come from the run's
    completion; streamed partial responses are display output and include the text of steps that end with tool
    calls. Instructions belong to the profile: an agent ``instruction`` or global instruction, generation settings,
    tool modes other than ``AUTO``, tools other than function declarations and content other than text and function
    results are unsupported. tRPC-Agent reports model failures as error responses, so failures arrive as an error
    event: ``error_code`` ``corfedo_unsupported_input``, ``corfedo_run_failed``, ``corfedo_output_discarded`` or
    ``corfedo_error``, with ``custom_metadata["corfedo"]`` holding the run's IDs when the run started. Cancelling a
    call ends its subscription, not the run.
    """

    def __init__(self, client: CorfedoClient, *, options: CorfedoChatOptions | None = None) -> None:
        super().__init__("corfedo")  # pyright: ignore[reportUnknownMemberType]
        self._client = client
        self._options = read_chat_options(options, "options")

    @classmethod
    def supported_models(cls) -> list[str]:
        return []

    async def _generate_async_impl(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, request: LlmRequest, stream: bool = False, ctx: InvocationContext | None = None
    ) -> AsyncGenerator[LlmResponse, None]:
        run: AiRunStream | None = None
        try:
            chat = _read(request, ctx, self._options)
            turn = read_turn(chat)
            run = open_turn(self._client, turn, chat)
            async for response in _follow(run, turn, stream):
                yield response
        except CorfedoUnsupportedInputError as error:
            yield _failure("corfedo_unsupported_input", error, run)
        except CorfedoRunError as error:
            yield _failure("corfedo_run_failed", error, run)
        except CorfedoOutputDiscardedError as error:
            yield _failure("corfedo_output_discarded", error, run)
        except CorfedoError as error:
            yield _failure("corfedo_error", error, run)
        finally:
            if run is not None:
                await run.aclose()


async def _follow(run: AiRunStream, turn: ChatTurn, stream: bool) -> AsyncGenerator[LlmResponse, None]:
    async for update in follow_turn(run, stream and not turn.structured, turn.results is not None):
        if isinstance(update, TextUpdate):
            yield LlmResponse(content=Content(role="model", parts=[Part(text=update.text)]), partial=True)
    if run.status == "ended":
        parts = [Part(text=answer_text(run))]
    else:
        parts = [
            Part(function_call=FunctionCall(id=str(call.call_id), name=call.name, args=tool_arguments(call)))
            for call in run.required_calls
        ]
    yield LlmResponse(
        content=Content(role="model", parts=parts),
        partial=False,
        turn_complete=True,
        finish_reason=FinishReason.MAX_TOKENS if turn_finish(run) == "length" else FinishReason.STOP,
        usage_metadata=_usage(run),
        response_id=str(run.run_id),
        custom_metadata={_MARKER: finish_metadata(run)},
    )


def _failure(code: str, error: Exception, run: AiRunStream | None) -> LlmResponse:
    metadata: dict[str, Any] = {}
    if run is not None and run.run_id is not None:
        metadata[_MARKER] = finish_metadata(run)
    return LlmResponse(error_code=code, error_message=str(error), custom_metadata=metadata or None)


def _usage(run: AiRunStream) -> GenerateContentResponseUsageMetadata | None:
    usage = run.usage
    if usage is None:
        return None
    return GenerateContentResponseUsageMetadata(
        prompt_token_count=usage.input_tokens,
        candidates_token_count=usage.output_tokens,
        total_token_count=usage.input_tokens + usage.output_tokens,
        cached_content_token_count=usage.cached_input_tokens,
    )


def _read(request: LlmRequest, ctx: InvocationContext | None, options: ChatOptions | None) -> ChatRequest:
    config = request.config or GenerateContentConfig()
    for key, value in config:
        if key not in _READ and value is not None:
            reason = "Instructions are the profile's." if key == "system_instruction" else "Settings are the profile's."
            raise unsupported(key, reason)
    tool_config = config.tool_config
    if tool_config is not None and tool_config.function_calling_config is not None:
        mode = tool_config.function_calling_config.mode
        if mode not in (None, FunctionCallingConfigMode.AUTO):
            raise unsupported("tool_config", "Settings are the profile's.")
    clients: list[AiClientTool] = []
    for tool in config.tools or ():
        if (
            not isinstance(tool, Tool)
            or not tool.function_declarations
            or set(tool.model_dump(exclude_none=True)) != {"function_declarations"}
        ):
            raise unsupported("tool", "Only function declarations the agent runs can be declared.")
        clients.extend(_client_tool(declaration) for declaration in tool.function_declarations)
    history: list[HistoryMessage] = [_message(content) for content in request.contents]
    if ctx is not None:
        options = _name_conversation(history, ctx, options)
    return ChatRequest(history, options, clients, _output_schema(config))


# The request's contents are what the model receives, after the agent's callbacks; they carry no metadata, so the
# conversation comes from the session's events. Every model response in the contents is named by the conversation of
# this agent's latest Corfedo response, and the latest one only when it is the session's latest response: another
# model's or agent's response leaves it unnamed. A failed Corfedo run counts as a response.
def _name_conversation(
    history: list[HistoryMessage], ctx: InvocationContext, options: ChatOptions | None
) -> ChatOptions | None:
    known: UUID | None = None
    latest: bool | None = None
    for event in reversed(cast(list[Event], getattr(ctx.session, "events", []))):
        if event.partial or event.author == "user":
            continue
        own = event.author == ctx.agent.name
        conversation = metadata_conversation((event.custom_metadata or {}).get(_MARKER)) if own else None
        responded = event.content is not None and event.content.role == "model"
        if not responded and (event.error_code is None or conversation is None):
            continue
        if latest is None:
            latest = conversation is not None
        if conversation is not None:
            known = conversation
            break
    responses = [index for index, item in enumerate(history) if isinstance(item, AssistantMessage)]
    for index in responses:
        history[index] = AssistantMessage(known)
    if responses and not latest:
        if options is None or options.conversation_id is None:
            raise foreign_answer(known)
        history[responses[-1]] = AssistantMessage(None)
    if latest and not responses and (options is None or options.conversation_id is None):
        # A failed first run named the conversation, and the contents hold no response yet.
        options = replace(options or ChatOptions(), conversation_id=known)
    return options


def _client_tool(declaration: FunctionDeclaration) -> AiClientTool:
    if declaration.parameters_json_schema is not None:
        parameters: Any = declaration.parameters_json_schema
    elif declaration.parameters is not None:
        parameters = declaration.parameters.json_schema.model_dump(mode="json", exclude_none=True)
    else:
        parameters = {"type": "object", "properties": {}}
    return AiClientTool(name=declaration.name or "", description=declaration.description or "", parameters=parameters)


def _output_schema(config: GenerateContentConfig) -> Any:
    schema: object = config.response_json_schema or config.response_schema
    if schema is None:
        return None
    if isinstance(schema, type) and issubclass(schema, BaseModel):
        return schema.model_json_schema()
    if isinstance(schema, Schema):
        return schema.json_schema.model_dump(mode="json", exclude_none=True)
    if isinstance(schema, Mapping):
        return dict(cast(Mapping[str, Any], schema))
    raise unsupported("response_schema", "A structured answer is described by a Pydantic model or a JSON schema.")


def _message(content: Content) -> HistoryMessage:
    parts = content.parts or []
    if content.role == "model":
        return AssistantMessage(None)
    if parts and all(part.function_response is not None for part in parts):
        return ToolMessage(lambda: [_result(part) for part in parts])
    if all(part.text is not None and not part.thought for part in parts):
        # The agent merges adjacent user messages into one content.
        return UserMessage("\n".join(cast(str, part.text) for part in parts))
    return UserMessage(None)


# tRPC-Agent passes a tool's text as {"result": text} and a failed tool as {"error", "message", "status": "failed"}.
def _result(part: Part) -> AiToolResult:
    response = part.function_response
    assert response is not None
    identifier = call_id(response.id, "function_response id")
    value: Mapping[str, Any] = response.response or {}
    if value.get("status") == "failed" and "error" in value:
        return AiToolResult(call_id=identifier, error=str(value.get("message") or value["error"]))
    if set(value) == {"result"}:
        result = value["result"]
        return AiToolResult(call_id=identifier, output=result if isinstance(result, str) else _json(result))
    return AiToolResult(call_id=identifier, output=_json(value))


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)
