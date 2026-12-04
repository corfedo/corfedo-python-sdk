"""Corfedo tools through an AgentScope agent's reasoning-acting loop, with a scripted model."""

import asyncio
import json
from typing import Any, Literal

import httpx2
import pytest
from agentscope.agent import Agent, InjectionConfig
from agentscope.credential import CredentialBase
from agentscope.formatter import OpenAIChatFormatter
from agentscope.message import Msg, TextBlock, ToolCallBlock, ToolResultBlock
from agentscope.model import ChatModelBase, ChatResponse
from agentscope.permission import PermissionBehavior, PermissionContext
from agentscope.tool import ToolBase, ToolChoice, Toolkit

from corfedo.agentscope import CorfedoToolFailure, get_corfedo_tools
from corfedo.tools import CorfedoToolError

from ..client.fixtures import REPOSITORY, Script, failure, response, scripted_client

PREFIX = "/api/v1/"


def message(role: Literal["user", "system"], text: str) -> Msg:
    return Msg(name=role, role=role, content=[TextBlock(text=text)])


class ScriptedModel(ChatModelBase):
    """A chat model that answers with scripted content and records what it receives."""

    def __init__(self, *replies: list[Any]) -> None:
        super().__init__(CredentialBase(), "scripted", ChatModelBase.Parameters(), stream=False, max_retries=0)
        self.formatter = OpenAIChatFormatter()
        self.replies = list(replies)
        self.received: list[list[Msg]] = []
        self.declared: list[str] = []

    async def _call_api(
        self,
        model_name: str,
        messages: list[Msg],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: ToolChoice | None = None,
        **kwargs: Any,
    ) -> ChatResponse:
        self.received.append(list(messages))
        self.declared = [tool["function"]["name"] for tool in tools or ()]
        return ChatResponse(content=self.replies.pop(0), is_last=True)


def calls(*parts: tuple[str, str, dict[str, Any]]) -> list[Any]:
    return [ToolCallBlock(id=i, name=n, input=json.dumps(a)) for i, n, a in parts]


def done() -> list[Any]:
    return [TextBlock(text="done")]


def api() -> Script:
    script = Script()
    page = {"repositories": [{"repositoryId": "9007199254740993", "name": REPOSITORY}], "nextCursor": "9"}
    script.route("GET", "acme.corfedo.example", PREFIX + "repositories", lambda _: response(page))
    script.route("POST", "acme.corfedo.example", PREFIX + "search", lambda _: response({"status": "complete"}))
    return script


def results(model: ScriptedModel, index: int) -> dict[str, ToolResultBlock]:
    return {
        block.id: block
        for message in model.received[index]
        for block in message.content
        if isinstance(block, ToolResultBlock)
    }


def text(block: ToolResultBlock) -> str:
    assert isinstance(block.output, list)
    return "".join(item.text for item in block.output if isinstance(item, TextBlock))


async def run(model: ChatModelBase, tools: list[ToolBase]) -> str:
    toolkit = Toolkit()
    for tool in tools:
        await toolkit.add_tool(tool)
    agent = Agent(
        name="a",
        system_prompt="",
        model=model,
        toolkit=toolkit,
        injection_config=InjectionConfig(inject_runtime_state=False),
    )
    return (await agent.reply(message("user", "q"))).get_text_content()


async def test_tools_carry_the_corfedo_schemas_and_are_read_only() -> None:
    tools = get_corfedo_tools(scripted_client(api()), groups=(), tools=["read_file", "connection_info"])
    assert [tool.name for tool in tools] == ["read_file", "connection_info"]
    assert tools[0].input_schema["required"] == ["repo", "path"]
    assert all(tool.is_read_only and tool.is_concurrency_safe for tool in tools)
    decision = await tools[0].check_permissions({}, PermissionContext())
    assert decision.behavior == PermissionBehavior.ALLOW


async def test_parallel_calls_return_exact_json_text() -> None:
    model = ScriptedModel(
        calls(("c1", "list_repositories", {"limit": 5}), ("c2", "search_code", {"query": "retries"})), done()
    )
    assert await run(model, get_corfedo_tools(scripted_client(api()))) == "done"
    assert "search_code" in model.declared
    returned = results(model, 1)
    assert {key: (text(block), block.state) for key, block in returned.items()} == {
        "c1": (f'{{"repos":[{{"name":"{REPOSITORY}"}}],"next":"9"}}', "success"),
        "c2": ('{"status":"complete"}', "success"),
    }


async def test_failures_reach_the_model_as_error_results() -> None:
    script = api()
    model = ScriptedModel(calls(("c1", "search_code", {"query": "x", "limit": 99})), done())
    assert await run(model, get_corfedo_tools(scripted_client(script))) == "done"
    block = results(model, 1)["c1"]
    assert (text(block), block.state) == ("InvalidArguments: limit must be between 1 and 50.", "error")
    assert script.count("search") == 0


async def test_failures_that_need_the_application_end_the_reply() -> None:
    script = Script()
    script.route("POST", "acme.corfedo.example", PREFIX + "search", lambda _: failure("unauthenticated", 401))
    model = ScriptedModel(calls(("c1", "search_code", {"query": "x"})), done())
    with pytest.raises(ExceptionGroup) as caught:
        await run(model, get_corfedo_tools(scripted_client(script)))
    [raised] = caught.value.exceptions
    assert isinstance(raised, CorfedoToolFailure)
    assert isinstance(raised.error, CorfedoToolError) and raised.error.requires_consumer
    assert len(model.received) == 1


async def test_cancelling_a_call_interrupts_the_reply() -> None:
    script = Script()
    started = asyncio.Event()

    async def hang(_: httpx2.Request) -> httpx2.Response:
        started.set()
        await asyncio.Event().wait()
        raise AssertionError

    script.route("POST", "acme.corfedo.example", PREFIX + "search", hang)
    model = ScriptedModel(calls(("c1", "search_code", {"query": "x"})), done())
    task = asyncio.create_task(run(model, get_corfedo_tools(scripted_client(script))))
    async with asyncio.timeout(5):
        await started.wait()
    task.cancel()
    # AgentScope turns the cancelled call into an interrupted result and ends the reply without another model call.
    assert await task
    assert len(model.received) == 1
