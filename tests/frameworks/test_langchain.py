import asyncio
from collections.abc import Sequence
from typing import Any

import httpx2
import pytest
from langchain.agents import create_agent  # pyright: ignore[reportUnknownVariableType]
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool
from pydantic import Field

from corfedo.langchain import get_corfedo_tools
from corfedo.tools import CorfedoToolError

from ..client.fixtures import REPOSITORY, Script, failure, response, scripted_client

PREFIX = "/api/v1/"


class ScriptedChatModel(BaseChatModel):
    """A chat model that answers with scripted messages and records what it receives."""

    replies: list[AIMessage]
    received: list[list[BaseMessage]] = Field(default_factory=list[list[BaseMessage]])
    bound: list[str] = Field(default_factory=list[str])

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Sequence[Any], **_: Any) -> "ScriptedChatModel":  # pyright: ignore[reportIncompatibleMethodOverride]
        self.bound = [tool.name for tool in tools]
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **_: Any,
    ) -> ChatResult:
        self.received.append(list(messages))
        return ChatResult(generations=[ChatGeneration(message=self.replies.pop(0))])


def calls(*parts: tuple[str, str, dict[str, Any]]) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"id": i, "name": n, "args": a, "type": "tool_call"} for i, n, a in parts])


def api() -> Script:
    script = Script()
    page = {"repositories": [{"repositoryId": "9007199254740993", "name": REPOSITORY}], "nextCursor": "9"}
    script.route("GET", "acme.corfedo.example", PREFIX + "repositories", lambda _: response(page))
    script.route("POST", "acme.corfedo.example", PREFIX + "search", lambda _: response({"status": "complete"}))
    return script


def model(*replies: AIMessage) -> ScriptedChatModel:
    return ScriptedChatModel(replies=list(replies))


def tool_messages(chat: ScriptedChatModel, index: int) -> list[ToolMessage]:
    return [message for message in chat.received[index] if isinstance(message, ToolMessage)]


async def run(chat: ScriptedChatModel, tools: list[BaseTool]) -> list[BaseMessage]:
    agent: Any = create_agent(chat, tools)  # pyright: ignore[reportUnknownVariableType]
    result = await agent.ainvoke({"messages": [{"role": "user", "content": "q"}]})
    return result["messages"]


def test_tools_carry_the_corfedo_schemas() -> None:
    tools = get_corfedo_tools(scripted_client(api()), groups=(), tools=["read_file", "connection_info"])
    assert [tool.name for tool in tools] == ["read_file", "connection_info"]
    schema = tools[0].args_schema
    assert isinstance(schema, dict) and schema["required"] == ["repo", "path"]


async def test_parallel_calls_return_exact_json_text() -> None:
    script = api()
    chat = model(
        calls(("c1", "list_repositories", {"limit": 5}), ("c2", "search_code", {"query": "retries"})),
        AIMessage(content="done"),
    )
    messages = await run(chat, get_corfedo_tools(scripted_client(script)))
    assert messages[-1].content == "done"
    assert "search_code" in chat.bound
    assert {m.tool_call_id: m.content for m in tool_messages(chat, 1)} == {
        "c1": f'{{"repos":[{{"name":"{REPOSITORY}"}}],"next":"9"}}',
        "c2": '{"status":"complete"}',
    }


async def test_failures_reach_the_model_as_error_messages() -> None:
    script = api()
    chat = model(calls(("c1", "search_code", {"query": "x", "limit": 99})), AIMessage(content="done"))
    messages = await run(chat, get_corfedo_tools(scripted_client(script)))
    assert messages[-1].content == "done"
    [message] = tool_messages(chat, 1)
    assert message.status == "error"
    assert message.content == "InvalidArguments: limit must be between 1 and 50."
    assert script.count("search") == 0


async def test_failures_that_need_the_application_end_the_run() -> None:
    script = Script()
    script.route("POST", "acme.corfedo.example", PREFIX + "search", lambda _: failure("unauthenticated", 401))
    chat = model(calls(("c1", "search_code", {"query": "x"})), AIMessage(content="done"))
    with pytest.raises(CorfedoToolError) as caught:
        await run(chat, get_corfedo_tools(scripted_client(script)))
    assert caught.value.requires_consumer
    assert len(chat.received) == 1


def test_synchronous_invocation_is_unsupported() -> None:
    [tool] = get_corfedo_tools(scripted_client(api()), groups=(), tools=["search_code"])
    with pytest.raises(NotImplementedError, match="asynchronous"):
        tool.invoke({"query": "x"})


async def test_cancellation_propagates() -> None:
    script = Script()
    started = asyncio.Event()

    async def hang(_: httpx2.Request) -> httpx2.Response:
        started.set()
        await asyncio.Event().wait()
        raise AssertionError

    script.route("POST", "acme.corfedo.example", PREFIX + "search", hang)
    chat = model(calls(("c1", "search_code", {"query": "x"})), AIMessage(content="done"))
    task = asyncio.create_task(run(chat, get_corfedo_tools(scripted_client(script))))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(chat.received) == 1
