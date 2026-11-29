import asyncio
from typing import Any

import httpx2
import pytest
from pydantic_ai import Agent
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from corfedo.pydantic_ai import CorfedoToolset
from corfedo.tools import CorfedoToolError

from ..client.fixtures import CORRELATION, REPOSITORY, Script, failure, response, scripted_client

PREFIX = "/api/v1/"


def api() -> Script:
    script = Script()
    page = {"repositories": [{"repositoryId": "9007199254740993", "name": REPOSITORY}], "nextCursor": "9"}
    script.route("GET", "acme.corfedo.example", PREFIX + "repositories", lambda _: response(page))
    script.route("POST", "acme.corfedo.example", PREFIX + "search", lambda _: response({"status": "complete"}))
    return script


class Scripted:
    """A model function that answers with scripted responses and records what it receives."""

    def __init__(self, *responses: ModelResponse) -> None:
        self.responses = list(responses)
        self.received: list[list[ModelMessage]] = []
        self.tools: list[str] = []

    def __call__(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        self.received.append(list(messages))
        self.tools = [tool.name for tool in info.function_tools]
        return self.responses.pop(0)

    def parts(self, index: int) -> list[Any]:
        last = self.received[index][-1]
        assert isinstance(last, ModelRequest)
        return list(last.parts)


def calls(*parts: tuple[str, str, dict[str, Any]]) -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart(name, arguments, call_id) for call_id, name, arguments in parts])


ANSWER = ModelResponse(parts=[TextPart("done")])


async def test_tools_carry_the_corfedo_schemas() -> None:
    model = Scripted(ANSWER)
    agent = Agent(FunctionModel(model), toolsets=[CorfedoToolset(scripted_client(api()), tools=["connection_info"])])
    await agent.run("q")
    assert len(model.tools) == 10 and "connection_info" in model.tools
    toolset = CorfedoToolset(scripted_client(api()), groups=(), tools=["read_file"])
    assert [name for name in toolset.tools] == ["read_file"]
    schema = toolset.tools["read_file"].tool_def.parameters_json_schema
    assert schema["required"] == ["repo", "path"] and schema["additionalProperties"] is False


async def test_two_calls_return_exact_json_text() -> None:
    script = api()
    model = Scripted(
        calls(("c1", "list_repositories", {"limit": 5}), ("c2", "search_code", {"query": "retries"})), ANSWER
    )
    result = await Agent(FunctionModel(model), toolsets=[CorfedoToolset(scripted_client(script))]).run("q")
    assert result.output == "done"
    returns = {part.tool_call_id: part.content for part in model.parts(1) if isinstance(part, ToolReturnPart)}
    assert returns == {
        "c1": f'{{"repos":[{{"name":"{REPOSITORY}"}}],"next":"9"}}',
        "c2": '{"status":"complete"}',
    }
    assert script.count("repositories") == 1 and script.count("search") == 1


async def test_invalid_arguments_ask_the_model_to_retry() -> None:
    script = api()
    model = Scripted(
        calls(("c1", "search_code", {"query": "x", "limit": 99})),
        calls(("c2", "search_code", {"query": "x"})),
        ANSWER,
    )
    result = await Agent(FunctionModel(model), toolsets=[CorfedoToolset(scripted_client(script))]).run("q")
    assert result.output == "done"
    [retry] = [part for part in model.parts(1) if isinstance(part, RetryPromptPart)]
    assert retry.tool_call_id == "c1"
    assert retry.content == "InvalidArguments: limit must be between 1 and 50."
    assert script.count("search") == 1


async def test_ambiguous_repositories_ask_the_model_to_retry_with_candidates() -> None:
    script = Script()
    script.route(
        "POST",
        "acme.corfedo.example",
        PREFIX + "code/file",
        lambda _: failure("ambiguous_repository", 400, candidates=["github.com/a/x", "gitlab.com/a/x"]),
    )
    model = Scripted(calls(("c1", "read_file", {"repo": "a/x", "path": "p"})), ANSWER)
    await Agent(FunctionModel(model), toolsets=[CorfedoToolset(scripted_client(script))]).run("q")
    [retry] = [part for part in model.parts(1) if isinstance(part, RetryPromptPart)]
    assert isinstance(retry.content, str) and "Candidates: github.com/a/x, gitlab.com/a/x." in retry.content


async def test_other_failures_reach_the_model_without_a_retry_prompt() -> None:
    script = Script()
    script.route("POST", "acme.corfedo.example", PREFIX + "search", lambda _: failure("permission_denied", 403))
    model = Scripted(calls(("c1", "search_code", {"query": "x"})), ANSWER)
    result = await Agent(FunctionModel(model), toolsets=[CorfedoToolset(scripted_client(script))]).run("q")
    assert result.output == "done"
    [part] = [part for part in model.parts(1) if isinstance(part, ToolReturnPart | RetryPromptPart)]
    assert isinstance(part, ToolReturnPart) and part.tool_call_id == "c1" and part.outcome == "failed"
    # Pydantic AI presents failed tool results to the model as {"error": <message>}.
    assert part.content == f"permission_denied: The requested scope is not authorized. Correlation: {CORRELATION}."


async def test_failures_that_need_the_application_end_the_run() -> None:
    script = Script()
    script.route("POST", "acme.corfedo.example", PREFIX + "search", lambda _: failure("unauthenticated", 401))
    model = Scripted(calls(("c1", "search_code", {"query": "x"})), ANSWER)
    agent = Agent(FunctionModel(model), toolsets=[CorfedoToolset(scripted_client(script))])
    with pytest.raises(CorfedoToolError) as caught:
        await agent.run("q")
    assert caught.value.code == "unauthenticated" and caught.value.requires_consumer
    assert len(model.received) == 1


async def test_cancellation_propagates() -> None:
    script = Script()
    started = asyncio.Event()

    async def hang(_: httpx2.Request) -> httpx2.Response:
        started.set()
        await asyncio.Event().wait()
        raise AssertionError

    script.route("POST", "acme.corfedo.example", PREFIX + "search", hang)
    model = Scripted(calls(("c1", "search_code", {"query": "x"})), ANSWER)
    agent = Agent(FunctionModel(model), toolsets=[CorfedoToolset(scripted_client(script))])
    task = asyncio.create_task(agent.run("q"))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(model.received) == 1
