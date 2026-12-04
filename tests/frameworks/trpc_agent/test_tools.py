"""Corfedo tools through a tRPC-Agent agent's tool loop, with a scripted model."""

import asyncio
from typing import Any

import httpx2
import pytest
from trpc_agent_sdk.agents import LlmAgent  # pyright: ignore[reportMissingTypeStubs]
from trpc_agent_sdk.tools import BaseTool  # pyright: ignore[reportMissingTypeStubs]

from corfedo.trpc_agent import get_corfedo_tools

from ...client.fixtures import REPOSITORY, Script, failure, response, scripted_client
from .harness import ScriptedModel, Session, calls, done, text

PREFIX = "/api/v1/"


def api() -> Script:
    script = Script()
    page = {"repositories": [{"repositoryId": "9007199254740993", "name": REPOSITORY}], "nextCursor": "9"}
    script.route("GET", "acme.corfedo.example", PREFIX + "repositories", lambda _: response(page))
    script.route("POST", "acme.corfedo.example", PREFIX + "search", lambda _: response({"status": "complete"}))
    return script


def results(model: ScriptedModel, index: int) -> dict[str, dict[str, Any]]:
    return {
        part.function_response.id or "": part.function_response.response or {}
        for content in model.received[index]
        for part in content.parts or ()
        if part.function_response is not None
    }


def session(model: ScriptedModel, tools: list[BaseTool]) -> Session:
    return Session(LlmAgent(name="a", model=model, tools=[*tools]))


def test_tools_declare_the_corfedo_schemas() -> None:
    tools = get_corfedo_tools(scripted_client(api()), groups=(), tools=["read_file", "connection_info"])
    assert [tool.name for tool in tools] == ["read_file", "connection_info"]
    declaration = tools[0]._get_declaration()  # pyright: ignore[reportPrivateUsage]
    assert declaration is not None and declaration.parameters_json_schema is not None
    assert declaration.parameters_json_schema["required"] == ["repo", "path"]


async def test_parallel_calls_return_exact_json_text() -> None:
    model = ScriptedModel(
        calls(("c1", "list_repositories", {"limit": 5}), ("c2", "search_code", {"query": "retries"})), done()
    )
    assert text(await session(model, get_corfedo_tools(scripted_client(api()))).ask("q")) == "done"
    assert "search_code" in model.declared
    assert results(model, 1) == {
        "c1": {"result": f'{{"repos":[{{"name":"{REPOSITORY}"}}],"next":"9"}}'},
        "c2": {"result": '{"status":"complete"}'},
    }


async def test_failures_reach_the_model_as_error_results() -> None:
    script = api()
    model = ScriptedModel(calls(("c1", "search_code", {"query": "x", "limit": 99})), done())
    assert text(await session(model, get_corfedo_tools(scripted_client(script))).ask("q")) == "done"
    assert results(model, 1)["c1"] == {
        "error": "InvalidArguments",
        "message": "InvalidArguments: limit must be between 1 and 50.",
        "status": "failed",
    }
    assert script.count("search") == 0


async def test_failures_that_need_the_application_end_the_run_and_the_next_turn_runs() -> None:
    script = Script()
    script.route("POST", "acme.corfedo.example", PREFIX + "search", lambda _: failure("unauthenticated", 401))
    model = ScriptedModel(calls(("c1", "search_code", {"query": "x"})), done())
    target = session(model, get_corfedo_tools(scripted_client(script)))
    events = await target.ask("q")
    assert len(model.received) == 1
    content = events[-1].content
    assert content is not None
    [result] = [part.function_response for part in content.parts or ()]
    assert result is not None and (result.response or {})["error"] == "unauthenticated"
    assert text(await target.ask("again")) == "done"
    assert len(model.received) == 2


async def test_cancellation_propagates() -> None:
    script = Script()
    started = asyncio.Event()

    async def hang(_: httpx2.Request) -> httpx2.Response:
        started.set()
        await asyncio.Event().wait()
        raise AssertionError

    script.route("POST", "acme.corfedo.example", PREFIX + "search", hang)
    model = ScriptedModel(calls(("c1", "search_code", {"query": "x"})), done())
    task = asyncio.create_task(session(model, get_corfedo_tools(scripted_client(script))).ask("q"))
    async with asyncio.timeout(5):
        await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(model.received) == 1
