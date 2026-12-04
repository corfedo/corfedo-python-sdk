"""The Corfedo chat model through an AgentScope agent's reasoning-acting loop, against scripted run streams."""

import asyncio
from typing import Any, Literal

import pytest
from agentscope.agent import Agent, InjectionConfig
from agentscope.message import HintBlock, Msg, TextBlock, ThinkingBlock
from agentscope.model import ChatResponse
from agentscope.permission import PermissionBehavior, PermissionDecision
from agentscope.state import AgentState
from agentscope.tool import FunctionTool, ToolChoice, Toolkit

from corfedo import CorfedoClient
from corfedo.agentscope import (
    CorfedoChatModel,
    CorfedoOutputDiscardedError,
    CorfedoRunError,
    CorfedoUnsupportedInputError,
)

from ..client.test_ai import stream
from .ai_fixtures import (
    CALL,
    CONVERSATION,
    FIRST_TURN,
    RUN,
    SECOND_TURN,
    STARTED,
    ai_client,
    body,
    completed,
    delta,
    discarded,
)

PATH_SCHEMA = {
    "additionalProperties": False,
    "properties": {"path": {"type": "string"}},
    "required": ["path"],
    "type": "object",
}
QUESTION = "What does a.txt say?"


def message(role: Literal["user", "system"], text: str) -> Msg:
    return Msg(name=role, role=role, content=[TextBlock(text=text)])


def read_local(calls: list[str], failure: str | None = None) -> FunctionTool:
    async def read(path: str) -> str:
        calls.append(path)
        if failure is not None:
            raise FileNotFoundError(failure)
        return "local content"

    return FunctionTool(
        read,  # pyright: ignore[reportArgumentType]
        name="read_local",
        description="Reads a local file.",
        input_schema=PATH_SCHEMA,
        permission=PermissionDecision(behavior=PermissionBehavior.ALLOW, message="Allowed."),
    )


async def agent(model: CorfedoChatModel, *tools: FunctionTool, state: AgentState | None = None, **config: Any) -> Agent:
    toolkit = Toolkit()
    for tool in tools:
        await toolkit.add_tool(tool)
    config.setdefault("system_prompt", "")
    config.setdefault("injection_config", InjectionConfig(inject_runtime_state=False))
    return Agent(name="a", model=model, toolkit=toolkit, state=state, **config)


def marker(message: Msg) -> dict[str, Any]:
    [block] = [block for block in message.content if isinstance(block, ThinkingBlock)]
    assert block.thinking == "" and block.model_extra is not None
    return block.model_extra["corfedo"]


@pytest.mark.parametrize("streamed", [False, True])
async def test_agent_runs_a_client_tool_and_sends_only_its_result_on_the_next_request(streamed: bool) -> None:
    client, requests = ai_client([stream(FIRST_TURN), stream(SECOND_TURN)])
    calls: list[str] = []
    references = [{"kind": "repository", "repository": "corfedo-search"}]
    model = CorfedoChatModel(client, options={"references": references}, stream=streamed)
    reply = await (await agent(model, read_local(calls))).reply(message("user", QUESTION))
    assert reply.get_text_content().endswith("It says hello.")
    assert calls == ["a.txt"]
    assert [(r.method, r.path) for r in requests] == [
        ("POST", "/api/v1/ai/messages"),
        ("POST", f"/api/v1/ai/conversations/{CONVERSATION}/tool-results"),
    ]
    first = body(requests[0])
    assert first["text"] == QUESTION and first["references"] == references
    assert first["clientTools"] == [
        {"name": "read_local", "description": "Reads a local file.", "parameters": PATH_SCHEMA}
    ]
    assert body(requests[1]) == {"results": [{"callId": str(CALL), "output": "local content"}], "stream": True}
    assert reply.usage is not None and reply.usage.input_tokens > 0


async def test_streamed_text_of_steps_that_end_with_tool_calls_stays_in_the_context() -> None:
    client, _ = ai_client([stream(FIRST_TURN), stream(SECOND_TURN)])
    target = await agent(CorfedoChatModel(client), read_local([]))
    reply = await target.reply(message("user", QUESTION))
    assert reply.get_text_content() == "It says hello."
    texts = [
        block.text for message in target.state.context for block in message.content if isinstance(block, TextBlock)
    ]
    assert texts == [QUESTION, "Reading the file.", "It says hello."]


async def test_the_next_reply_continues_the_conversation_also_from_restored_state() -> None:
    turns = [stream(STARTED + completed(1, answer)) for answer in ("First.", "Second.", "Third.")]
    client, requests = ai_client(turns)
    first = await agent(CorfedoChatModel(client, stream=False))
    reply = await first.reply(message("user", "One?"))
    assert reply.get_text_content() == "First."
    assert marker(reply)["conversation_id"] == str(CONVERSATION)
    assert marker(reply)["citations"]["c1"]["path"] == "p"
    await first.reply(message("user", "Two?"))
    restored = AgentState.model_validate_json(first.state.model_dump_json())
    third = await (await agent(CorfedoChatModel(client), state=restored)).reply(message("user", "Three?"))
    assert third.get_text_content() == "Third."
    assert "conversationId" not in body(requests[0])
    assert [(body(r)["conversationId"], body(r)["text"]) for r in requests[1:]] == [
        (str(CONVERSATION), "Two?"),
        (str(CONVERSATION), "Three?"),
    ]


async def test_tool_failures_are_sent_as_error_results() -> None:
    client, requests = ai_client([stream(FIRST_TURN), stream(SECOND_TURN)])
    model = CorfedoChatModel(client)
    reply = await (await agent(model, read_local([], "a.txt was not found."))).reply(message("user", QUESTION))
    assert reply.get_text_content().endswith("It says hello.")
    [sent] = body(requests[1])["results"]
    assert sent == {"callId": str(CALL), "error": "a.txt was not found."}


async def test_a_stream_whose_streamed_text_is_discarded_fails() -> None:
    client, _ = ai_client(
        [
            stream(STARTED + delta(1, 1, "Draft"), "drop"),
            stream(discarded(2, 1) + delta(3, 1, "Answer.") + completed(4, "Answer.")),
        ]
    )
    with pytest.raises(CorfedoOutputDiscardedError) as caught:
        await (await agent(CorfedoChatModel(client))).reply(message("user", "q"))
    assert (caught.value.run_id, caught.value.conversation_id) == (RUN, CONVERSATION)


async def test_after_a_run_without_an_answer_the_named_conversation_continues() -> None:
    client, requests = ai_client(
        [stream(STARTED + completed(1, None, "costCapReached")), stream(STARTED + completed(1, "Answer."))]
    )
    target = await agent(CorfedoChatModel(client, stream=False))
    with pytest.raises(CorfedoRunError) as caught:
        await target.reply(message("user", "q"))
    assert (caught.value.outcome, caught.value.run_id) == ("costCapReached", RUN)
    # The failed run left no marker, so the history holds two user messages and no conversation.
    with pytest.raises(CorfedoUnsupportedInputError) as rejected:
        await target.reply(message("user", "again"))
    assert rejected.value.input == "messages"
    named = CorfedoChatModel(client, options={"conversation_id": caught.value.conversation_id}, stream=False)
    target.model = named
    assert (await target.reply(message("user", "once more"))).get_text_content() == "Answer."
    sent = body(requests[1])
    assert (sent["conversationId"], sent["text"]) == (str(CONVERSATION), "once more")


async def test_an_interrupted_reply_keeps_the_conversation() -> None:
    client, requests = ai_client(
        [stream(STARTED + delta(1, 1, "Partial"), "hang"), stream(STARTED + completed(1, "Second."))]
    )
    target = await agent(CorfedoChatModel(client))
    task = asyncio.create_task(target.reply(message("user", "One?")))
    # The first chunk arrives well within this; the stream then waits.
    await asyncio.sleep(0.3)
    assert len(requests) == 1
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    assert (await target.reply(message("user", "Two?"))).get_text_content() == "Second."
    sent = body(requests[1])
    assert (sent["conversationId"], sent["text"]) == (str(CONVERSATION), "Two?")


async def test_only_hints_a_call_would_send_are_rejected() -> None:
    client, requests = ai_client([stream(STARTED + completed(1, "Second.")), stream(STARTED + completed(1, "Third."))])
    answer = ThinkingBlock.model_validate({"thinking": "", "corfedo": {"conversation_id": str(CONVERSATION)}})
    history = [
        message("system", ""),
        message("user", "One?"),
        Msg(
            name="a", role="assistant", content=[HintBlock(hint="The time is noon."), TextBlock(text="First."), answer]
        ),
        message("user", "Two?"),
    ]
    response = await CorfedoChatModel(client, stream=False)(history)
    assert isinstance(response, ChatResponse)
    assert [block.text for block in response.content if isinstance(block, TextBlock)] == ["Second."]
    hint = Msg(name="a", role="assistant", content=[HintBlock(hint="x")])
    with pytest.raises(CorfedoUnsupportedInputError) as caught:
        await CorfedoChatModel(client, stream=False)([*history, hint])
    assert caught.value.input == "hint"
    # A reply that failed on its hint does not hold back the next one.
    response = await CorfedoChatModel(client, stream=False)([*history, hint, message("user", "Three?")])
    assert isinstance(response, ChatResponse)
    assert [body(r)["text"] for r in requests] == ["Two?", "Three?"]


async def test_input_it_cannot_send_is_rejected_before_sending_anything() -> None:
    client, requests = ai_client([])
    model = CorfedoChatModel(client)
    cases: list[tuple[str, dict[str, Any]]] = [
        ("system message", {"system_prompt": "Be brief."}),
        ("hint", {"injection_config": InjectionConfig()}),
    ]
    for name, config in cases:
        with pytest.raises(CorfedoUnsupportedInputError) as caught:
            await (await agent(model, **config)).reply(message("user", "q"))
        assert (caught.value.code, caught.value.input) == ("unsupported_input", name)
    direct: list[tuple[str, list[Msg], dict[str, Any]]] = [
        ("messages", [message("user", "a"), message("user", "b")], {}),
        ("tool_choice", [message("user", "q")], {"tool_choice": ToolChoice(mode="required")}),
        ("temperature", [message("user", "q")], {"temperature": 0.2}),
        ("system message", [message("system", "Be brief."), message("user", "q")], {}),
    ]
    for name, messages, kwargs in direct:
        with pytest.raises(CorfedoUnsupportedInputError) as caught:
            await model(messages, **kwargs)
        assert caught.value.input == name
    assert requests == []


async def test_the_token_count_is_that_of_the_messages_after_the_latest_answer() -> None:
    client: CorfedoClient = ai_client([])[0]
    model = CorfedoChatModel(client)
    answer = ThinkingBlock.model_validate({"thinking": "", "corfedo": {"conversation_id": str(CONVERSATION)}})
    history = [
        message("user", "x" * 4000),
        Msg(name="a", role="assistant", content=[TextBlock(text="y" * 4000), answer]),
    ]
    latest = message("user", "short")
    assert await model.count_tokens([*history, latest], None) == await model.count_tokens([latest], None)
