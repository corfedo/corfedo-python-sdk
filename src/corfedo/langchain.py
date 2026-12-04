"""Corfedo's agent as a LangChain chat model, and Corfedo tools for LangChain. Requires the ``langchain`` extra
(``pip install 'corfedo[langchain]'``)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping, Sequence
from operator import itemgetter
from typing import Any, NoReturn, cast

try:
    from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
    from langchain_core.language_models import BaseChatModel, LanguageModelInput
    from langchain_core.messages import (
        AIMessage,
        AIMessageChunk,
        BaseMessage,
        ToolCall,
        ToolCallChunk,
        ToolMessage,
        UsageMetadata,
    )
    from langchain_core.output_parsers import JsonOutputParser, PydanticOutputParser
    from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
    from langchain_core.runnables import Runnable, RunnableMap, RunnablePassthrough
    from langchain_core.runnables.config import RunnableConfig, ensure_config
    from langchain_core.tools import BaseTool, StructuredTool, ToolException
    from langchain_core.utils.function_calling import convert_to_json_schema, convert_to_openai_tool
    from pydantic import BaseModel
except ImportError as error:  # pragma: no cover
    raise ImportError("corfedo.langchain requires the 'langchain' extra: pip install 'corfedo[langchain]'") from error

from ._client import CorfedoClient
from .ai import AiRunStream
from .chat import CorfedoChatOptions, CorfedoOutputDiscardedError, CorfedoRunError, CorfedoUnsupportedInputError
from .chat._turn import (
    AssistantMessage,
    ChatRequest,
    HistoryMessage,
    TextUpdate,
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
from .chat._turn import ToolMessage as ToolResults
from .models import AiClientTool, AiToolResult
from .tools import CorfedoToolError, CorfedoTools, ToolGroup

__all__ = [
    "ChatCorfedo",
    "CorfedoChatOptions",
    "CorfedoOutputDiscardedError",
    "CorfedoRunError",
    "CorfedoUnsupportedInputError",
    "get_corfedo_tools",
]


def _synchronous(**_: Any) -> NoReturn:
    raise NotImplementedError("Corfedo tools are asynchronous; call them with ainvoke or from an async agent.")


def _coroutine(tools: CorfedoTools, name: str) -> Callable[..., Awaitable[str]]:
    async def call(**arguments: Any) -> str:
        try:
            return await tools.execute(name, arguments)
        except CorfedoToolError as error:
            if error.requires_consumer:
                raise
            raise ToolException(str(error)) from None

    return call


def get_corfedo_tools(
    client: CorfedoClient,
    *,
    groups: Iterable[ToolGroup] | None = None,
    tools: Iterable[str] = (),
    maximum_result_bytes: int = 512 * 1024,
) -> list[BaseTool]:
    """Corfedo tools for a consumer-owned client as LangChain structured tools. Creation performs no I/O.

    Each tool takes the Corfedo JSON Schema as ``args_schema`` and returns the exact JSON text of
    the Corfedo tool layer. ``CorfedoToolError`` messages are returned to the model as error tool
    messages, except failures that need the application (``requires_consumer``: credentials,
    protocol), which propagate and end the run. The tools are asynchronous only; synchronous
    invocation raises ``NotImplementedError``.
    """
    corfedo = CorfedoTools(client, groups=groups, tools=tools, maximum_result_bytes=maximum_result_bytes)
    return [
        StructuredTool(
            name=d.name,
            description=d.description,
            args_schema=d.input_schema,
            func=_synchronous,
            coroutine=_coroutine(corfedo, d.name),
            handle_tool_error=True,
        )
        for d in corfedo.definitions
    ]


class ChatCorfedo(BaseChatModel):
    """Corfedo's agent as a stateful LangChain chat model for a consumer-owned client. Asynchronous only.

    The conversation lives in Corfedo: a call sends the new user message, or the results of the client tool calls of the
    pending turn. The conversation is named by the ``conversation_id`` Corfedo option or by the
    ``response_metadata["corfedo"]`` of the history's latest AI message; without either the input must be one user
    message, which starts a conversation. A history whose latest AI message came from another model or the framework is
    rejected unless the ``conversation_id`` option names the conversation. Corfedo options (``CorfedoChatOptions``) come
    from the ``corfedo`` call argument and from ``configurable["corfedo"]`` of the run configuration, which reaches
    calls made inside agents and graphs; the call argument takes precedence per field.

    ``bind_tools`` declares client tools the caller runs. Corfedo's own tool calls run in Corfedo and are not
    returned. ``with_structured_output`` asks for a structured answer, which a stream returns once after the run
    ends. Answers come from the run's completion; streamed text is display output, and the message aggregated from a
    stream includes the text of steps that end with tool calls. If text already streamed is discarded the stream
    fails with ``CorfedoOutputDiscardedError``; a run without an answer fails with ``CorfedoRunError``. Stop
    sequences, tool choices other than ``auto``, other call arguments, system messages and content other than text
    fail with ``CorfedoUnsupportedInputError`` before anything is sent. Returned messages carry
    ``response_metadata["corfedo"]`` with the conversation and run IDs, the outcome and the citation map. Cancelling
    a call ends its subscription, not the run.
    """

    client: CorfedoClient
    """The consumer-owned client; closing it is the consumer's."""

    @property
    def _llm_type(self) -> str:
        return "corfedo"

    def bind_tools(  # pyright: ignore[reportIncompatibleMethodOverride]
        self,
        tools: Sequence[Mapping[str, Any] | type | Callable[..., Any] | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        """Declares client tools the caller runs."""
        return self.bind(tools=[convert_to_openai_tool(tool) for tool in tools], tool_choice=tool_choice, **kwargs)

    def with_structured_output(  # pyright: ignore[reportIncompatibleMethodOverride]
        self,
        schema: Mapping[str, Any] | type,
        *,
        include_raw: bool = False,
        method: str | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, Any]:
        """Asks for a structured answer described by a JSON Schema, a Pydantic class or a ``TypedDict``. A Pydantic
        class returns its instance, any other schema a dict."""
        if method not in (None, "json_schema"):
            raise unsupported(f"with_structured_output method {method}", "Structured answers use a JSON schema.")
        for key in kwargs:
            raise unsupported(f"with_structured_output {key}", "This argument is not supported.")
        pydantic = isinstance(schema, type) and issubclass(schema, BaseModel)
        if pydantic:
            output_schema: Any = cast(type[BaseModel], schema).model_json_schema()
        elif isinstance(schema, type):
            output_schema = convert_to_json_schema(cast(Any, schema))
        else:
            output_schema = dict(schema)
        llm = self.bind(output_schema=output_schema)
        parser: Runnable[Any, Any] = (
            PydanticOutputParser(pydantic_object=cast(type[BaseModel], schema)) if pydantic else JsonOutputParser()
        )
        if not include_raw:
            return llm | parser
        parsed = RunnablePassthrough.assign(parsed=itemgetter("raw") | parser, parsing_error=lambda _: None)
        fallback = RunnablePassthrough.assign(parsed=lambda _: None)
        return RunnableMap(raw=llm) | parsed.with_fallbacks([fallback], exception_key="parsing_error")

    # LangChain passes a direct call's run configuration to the model only up to here, so its
    # ``configurable["corfedo"]`` travels as a call argument from here on.
    async def ainvoke(
        self,
        input: LanguageModelInput,
        config: RunnableConfig | None = None,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> AIMessage:
        return await super().ainvoke(input, config, stop=stop, **_configured(config, kwargs))

    async def astream(
        self,
        input: LanguageModelInput,
        config: RunnableConfig | None = None,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[AIMessageChunk]:
        async for chunk in super().astream(input, config, stop=stop, **_configured(config, kwargs)):
            yield chunk

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        raise NotImplementedError("ChatCorfedo is asynchronous; call it with ainvoke or astream.")

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        request = _read(messages, stop, kwargs)
        turn = read_turn(request)
        run = open_turn(self.client, turn, request)
        async for _ in follow_turn(run, False, turn.results is not None):
            pass
        text = answer_text(run) if run.status == "ended" else ""
        message = AIMessage(
            content=text,
            tool_calls=[
                ToolCall(name=call.name, args=tool_arguments(call), id=str(call.call_id), type="tool_call")
                for call in run.required_calls
            ],
            response_metadata=_response_metadata(run),
            usage_metadata=_usage(run),
        )
        return ChatResult(generations=[ChatGeneration(text=text, message=message)])

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        request = _read(messages, stop, kwargs)
        turn = read_turn(request)
        run = open_turn(self.client, turn, request)
        async for update in follow_turn(run, not turn.structured, turn.results is not None):
            if isinstance(update, TextUpdate):
                yield ChatGenerationChunk(text=update.text, message=AIMessageChunk(content=update.text))
        # A run without an answer fails the call; a structured answer is the final chunk's text.
        text = ""
        if run.status == "ended":
            answer = answer_text(run)
            if turn.structured:
                text = answer
        # Metadata merges by concatenating strings, so only the final chunk carries it.
        chunk = AIMessageChunk(
            content=text,
            tool_call_chunks=[
                ToolCallChunk(
                    name=call.name,
                    args=json.dumps(tool_arguments(call)),
                    id=str(call.call_id),
                    index=index,
                    type="tool_call_chunk",
                )
                for index, call in enumerate(run.required_calls)
            ],
            response_metadata=_response_metadata(run),
            usage_metadata=_usage(run),
            chunk_position="last",
        )
        yield ChatGenerationChunk(text=text, message=chunk)


def _configured(config: RunnableConfig | None, kwargs: dict[str, Any]) -> dict[str, Any]:
    configured = ensure_config(config).get("configurable", {}).get("corfedo")
    return kwargs if configured is None else {**kwargs, _CONFIGURED: configured}


_CONFIGURED = "configurable_corfedo"


def _response_metadata(run: AiRunStream) -> dict[str, Any]:
    finish = turn_finish(run)
    return {"corfedo": finish_metadata(run), "finish_reason": finish}


def _usage(run: AiRunStream) -> UsageMetadata | None:
    usage = run.usage
    if usage is None:
        return None
    return UsageMetadata(
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        total_tokens=usage.input_tokens + usage.output_tokens,
        input_token_details={"cache_read": usage.cached_input_tokens},
    )


# Sampling and generation settings belong to the profile.
def _read(messages: list[BaseMessage], stop: list[str] | None, kwargs: dict[str, Any]) -> ChatRequest:
    if stop:
        raise unsupported("stop", "Generation settings are the profile's.")
    configured = read_chat_options(kwargs.pop(_CONFIGURED, None), "configurable.corfedo")
    own = read_chat_options(kwargs.pop("corfedo", None), "corfedo")
    tools: list[Mapping[str, Any]] = kwargs.pop("tools", None) or []
    tool_choice = kwargs.pop("tool_choice", None)
    output_schema = kwargs.pop("output_schema", None)
    kwargs.pop("stream", None)
    if tool_choice not in (None, "auto"):
        raise unsupported("tool_choice", "Generation settings are the profile's.")
    for key, value in kwargs.items():
        if value is not None:
            raise unsupported(key, "Generation settings are the profile's.")
    client_tools: list[AiClientTool] = []
    for tool in tools:
        if tool.get("type") != "function":
            raise unsupported("tool", "Only functions the caller runs can be declared.")
        function = tool["function"]
        client_tools.append(
            AiClientTool(
                name=function["name"],
                description=function.get("description") or "",
                parameters=function.get("parameters") or {"type": "object", "properties": {}},
            )
        )
    options = own.over(configured) if own is not None else configured
    return ChatRequest([_message(message) for message in messages], options, client_tools, output_schema)


def _message(value: BaseMessage) -> HistoryMessage:
    match value.type:
        case "human":
            return UserMessage(_text(value.content))
        case "ai" | "AIMessageChunk":
            return AssistantMessage(metadata_conversation(value.response_metadata.get("corfedo")))
        case "tool":
            return ToolResults(lambda: [_result(cast(ToolMessage, value))])
        case "system":
            raise unsupported("system message", "Instructions are the profile's.")
        case _:
            raise unsupported(f"{value.type} message", "Only user, AI and tool messages can be read.")


def _text(content: str | list[str | dict[str, Any]]) -> str | None:
    if isinstance(content, str):
        return content
    joined = ""
    for block in content:
        if isinstance(block, str):
            joined += block
        elif block.get("type") == "text" and isinstance(block.get("text"), str):
            joined += block["text"]
        else:
            return None
    return joined


# A tool message with the error status is the error the model receives.
def _result(message: ToolMessage) -> AiToolResult:
    identifier = call_id(message.tool_call_id, "tool message tool_call_id")
    content = _text(message.content)
    if content is None:
        raise unsupported("tool message content", "A tool result is text.")
    if message.status == "error":
        return AiToolResult(call_id=identifier, error=content)
    return AiToolResult(call_id=identifier, output=content)
