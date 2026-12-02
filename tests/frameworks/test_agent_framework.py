"""Corfedo tools through Agent Framework's function invocation loop, with a scripted model."""

import asyncio
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

import httpx2
import pytest
from agent_framework import (
    Agent,
    BaseChatClient,
    ChatMiddlewareLayer,
    ChatResponse,
    Content,
    FunctionInvocationLayer,
    FunctionTool,
    Message,
    MiddlewareFailure,
)

from corfedo.agent_framework import get_corfedo_tools
from corfedo.tools import CorfedoToolError

from ..client.fixtures import REPOSITORY, Script, failure, response, scripted_client

PREFIX = "/api/v1/"


class ScriptedChatClient(FunctionInvocationLayer[Any], ChatMiddlewareLayer[Any], BaseChatClient[Any]):
    """A chat client that answers with scripted messages and records what it receives."""

    STORES_BY_DEFAULT: ClassVar[bool] = False

    def __init__(self, *replies: Message) -> None:
        super().__init__()
        self.replies = list(replies)
        self.received: list[list[Message]] = []
        self.declared: list[str] = []

    def _inner_get_response(self, *, messages: Sequence[Message], stream: bool, options: Mapping[str, Any], **_: Any):  # pyright: ignore[reportIncompatibleMethodOverride]
        assert not stream

        async def answer() -> ChatResponse:
            self.received.append(list(messages))
            self.declared = [tool.name for tool in options.get("tools") or ()]
            return ChatResponse(messages=[self.replies.pop(0)])

        return answer()


def calls(*parts: tuple[str, str, dict[str, Any]]) -> Message:
    return Message("assistant", [Content.from_function_call(i, n, arguments=a) for i, n, a in parts])


def done() -> Message:
    return Message("assistant", [Content.from_text("done")])


def api() -> Script:
    script = Script()
    page = {"repositories": [{"repositoryId": "9007199254740993", "name": REPOSITORY}], "nextCursor": "9"}
    script.route("GET", "acme.corfedo.example", PREFIX + "repositories", lambda _: response(page))
    script.route("POST", "acme.corfedo.example", PREFIX + "search", lambda _: response({"status": "complete"}))
    return script


def results(chat: ScriptedChatClient, index: int) -> dict[str, Content]:
    return {
        str(content.call_id): content
        for message in chat.received[index]
        if message.role == "tool"
        for content in message.contents
    }


async def run(chat: ScriptedChatClient, tools: list[FunctionTool]) -> str:
    return (await Agent(client=chat, tools=tools).run("q")).text


def test_tools_carry_the_corfedo_schemas() -> None:
    tools = get_corfedo_tools(scripted_client(api()), groups=(), tools=["read_file", "connection_info"])
    assert [tool.name for tool in tools] == ["read_file", "connection_info"]
    assert tools[0].parameters()["required"] == ["repo", "path"]


async def test_parallel_calls_return_exact_json_text() -> None:
    chat = ScriptedChatClient(
        calls(("c1", "list_repositories", {"limit": 5}), ("c2", "search_code", {"query": "retries"})), done()
    )
    assert await run(chat, get_corfedo_tools(scripted_client(api()))) == "done"
    assert "search_code" in chat.declared
    assert {key: content.result for key, content in results(chat, 1).items()} == {
        "c1": f'{{"repos":[{{"name":"{REPOSITORY}"}}],"next":"9"}}',
        "c2": '{"status":"complete"}',
    }


async def test_failures_reach_the_model_as_the_tool_result() -> None:
    script = api()
    chat = ScriptedChatClient(calls(("c1", "search_code", {"query": "x", "limit": 99})), done())
    assert await run(chat, get_corfedo_tools(scripted_client(script))) == "done"
    assert results(chat, 1)["c1"].result == "InvalidArguments: limit must be between 1 and 50."
    assert script.count("search") == 0


async def test_failures_that_need_the_application_end_the_run() -> None:
    script = Script()
    script.route("POST", "acme.corfedo.example", PREFIX + "search", lambda _: failure("unauthenticated", 401))
    chat = ScriptedChatClient(calls(("c1", "search_code", {"query": "x"})), done())
    with pytest.raises(MiddlewareFailure) as caught:
        await run(chat, get_corfedo_tools(scripted_client(script)))
    cause = caught.value.__cause__
    assert isinstance(cause, CorfedoToolError) and cause.requires_consumer
    assert len(chat.received) == 1


async def test_cancellation_propagates() -> None:
    script = Script()
    started = asyncio.Event()

    async def hang(_: httpx2.Request) -> httpx2.Response:
        started.set()
        await asyncio.Event().wait()
        raise AssertionError

    script.route("POST", "acme.corfedo.example", PREFIX + "search", hang)
    chat = ScriptedChatClient(calls(("c1", "search_code", {"query": "x"})), done())
    task = asyncio.create_task(run(chat, get_corfedo_tools(scripted_client(script))))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(chat.received) == 1
