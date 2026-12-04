"""The Corfedo chat model through LangChain's agent loop and runnables, against scripted run streams."""

from typing import Any

import pytest
from langchain.agents import create_agent  # pyright: ignore[reportUnknownVariableType]
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool
from pydantic import BaseModel

from corfedo.langchain import ChatCorfedo, CorfedoOutputDiscardedError, CorfedoRunError, CorfedoUnsupportedInputError

from ..client.test_ai import stream
from .ai_fixtures import (
    CALL,
    CONVERSATION,
    FIRST_TURN,
    PROFILE,
    RUN,
    SECOND_TURN,
    STARTED,
    ai_client,
    body,
    completed,
    delta,
    discarded,
    requires_action,
    step_completed,
)

PATH_SCHEMA = {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}


def read_local(calls: list[dict[str, Any]]) -> StructuredTool:
    async def run(**arguments: Any) -> str:
        calls.append(arguments)
        return "local content"

    return StructuredTool(name="read_local", description="Reads a local file.", args_schema=PATH_SCHEMA, coroutine=run)


def agent(model: ChatCorfedo, calls: list[dict[str, Any]]) -> Any:
    return create_agent(model, [read_local(calls)])  # pyright: ignore[reportUnknownVariableType]


QUESTION = {"messages": [{"role": "user", "content": "What does a.txt say?"}]}


async def test_agent_runs_a_client_tool_and_sends_only_its_result_on_the_next_call() -> None:
    client, requests = ai_client([stream(FIRST_TURN), stream(SECOND_TURN)])
    calls: list[dict[str, Any]] = []
    references = [{"kind": "repository", "repository": "corfedo-search"}]
    state = await agent(ChatCorfedo(client=client), calls).ainvoke(
        QUESTION, {"configurable": {"corfedo": {"references": references}}}
    )
    last: AIMessage = state["messages"][-1]
    assert last.content == "It says hello."
    assert calls == [{"path": "a.txt"}]
    assert [(r.method, r.path) for r in requests] == [
        ("POST", "/api/v1/ai/messages"),
        ("POST", f"/api/v1/ai/conversations/{CONVERSATION}/tool-results"),
    ]
    first = body(requests[0])
    assert first["text"] == "What does a.txt say?" and first["references"] == references
    assert first["clientTools"] == [
        {"name": "read_local", "description": "Reads a local file.", "parameters": PATH_SCHEMA}
    ]
    assert body(requests[1]) == {"results": [{"callId": str(CALL), "output": "local content"}], "stream": True}
    metadata = last.response_metadata
    assert metadata["finish_reason"] == "stop"
    assert metadata["corfedo"]["conversation_id"] == str(CONVERSATION)
    assert metadata["corfedo"]["run_id"] == str(RUN) and metadata["corfedo"]["outcome"] == "completed"
    assert metadata["corfedo"]["citations"]["c1"]["repository"] == {"id": "9007199254740993", "name": "github.com/a/b"}
    assert last.usage_metadata is not None
    assert (last.usage_metadata["input_tokens"], last.usage_metadata["total_tokens"]) == (10, 15)
    assert last.usage_metadata.get("input_token_details") == {"cache_read": 4}


async def test_agent_stream_reconnects_and_does_not_repeat_the_text_of_earlier_calls() -> None:
    client, requests = ai_client(
        [
            stream(FIRST_TURN[: FIRST_TURN.index("event: text.delta")] + delta(3, 1, "Reading "), "drop"),
            stream(delta(4, 1, "the file.") + step_completed(5, 1) + requires_action(6)),
            stream(SECOND_TURN),
        ]
    )
    calls: list[dict[str, Any]] = []
    text: list[str] = []
    async for chunk, _ in agent(ChatCorfedo(client=client), calls).astream(QUESTION, stream_mode="messages"):
        if isinstance(chunk, AIMessageChunk) and isinstance(chunk.content, str):
            text.append(chunk.content)
    assert "".join(text) == "Reading the file.It says hello."
    assert len(calls) == 1
    assert [r.path for r in requests] == [
        "/api/v1/ai/messages",
        f"/api/v1/ai/runs/{RUN}/events?after=3",
        f"/api/v1/ai/conversations/{CONVERSATION}/tool-results",
    ]


async def test_continues_the_conversation_of_the_latest_ai_message() -> None:
    client, requests = ai_client([stream(STARTED + completed(1, "First.")), stream(STARTED + completed(1, "Second."))])
    model = ChatCorfedo(client=client)
    first = await model.ainvoke([HumanMessage("One?")])
    second = await model.ainvoke([HumanMessage("One?"), first, HumanMessage("Two?")])
    assert second.content == "Second."
    assert body(requests[1])["conversationId"] == str(CONVERSATION) and body(requests[1])["text"] == "Two?"


async def test_an_aggregated_stream_continues_its_conversation() -> None:
    first_turn = STARTED + delta(1, 1, "First") + delta(2, 1, ".") + completed(3, "First.")
    client, requests = ai_client([stream(first_turn), stream(STARTED + completed(1, "Second."))])
    model = ChatCorfedo(client=client)
    aggregate: Any = None
    async for chunk in model.astream([HumanMessage("One?")]):
        aggregate = chunk if aggregate is None else aggregate + chunk
    assert aggregate.content == "First."
    assert aggregate.response_metadata["corfedo"]["conversation_id"] == str(CONVERSATION)
    await model.ainvoke([HumanMessage("One?"), aggregate, HumanMessage("Two?")])
    assert body(requests[1])["conversationId"] == str(CONVERSATION)


async def test_call_options_take_precedence_per_field_over_the_run_configuration() -> None:
    client, requests = ai_client([stream(STARTED + completed(1, "A."))])
    model = ChatCorfedo(client=client).bind(corfedo={"tools": ["search_code"]})
    configured = {"corfedo": {"tools": ["read_file"], "limits": {"modelCallBudget": 3}}}
    await model.ainvoke("q", {"configurable": configured})
    sent = body(requests[0])
    assert (sent["tools"], sent["limits"]) == (["search_code"], {"modelCallBudget": 3})
    assert "profileId" not in sent


async def test_returns_the_client_tool_calls_of_a_waiting_run_and_submits_tool_messages() -> None:
    client, requests = ai_client([stream(FIRST_TURN), stream(SECOND_TURN)])
    model = ChatCorfedo(client=client).bind_tools([read_local([])])
    first = await model.ainvoke([HumanMessage("What does a.txt say?")])
    assert first.tool_calls == [{"type": "tool_call", "id": str(CALL), "name": "read_local", "args": {"path": "a.txt"}}]
    assert first.response_metadata["finish_reason"] == "tool_calls"
    failed = ToolMessage(content="not found", tool_call_id=str(CALL), status="error")
    second = await model.ainvoke([HumanMessage("What does a.txt say?"), first, failed])
    assert second.content == "It says hello."
    assert body(requests[1]) == {"results": [{"callId": str(CALL), "error": "not found"}], "stream": True}


async def test_a_stream_whose_streamed_text_is_discarded_fails() -> None:
    client, _ = ai_client(
        [
            stream(STARTED + delta(1, 1, "Draft"), "drop"),
            stream(discarded(2, 1) + delta(3, 1, "Answer.") + completed(4, "Answer.")),
        ]
    )
    with pytest.raises(CorfedoOutputDiscardedError) as caught:
        async for _ in ChatCorfedo(client=client).astream([HumanMessage("q")]):
            pass
    assert (caught.value.run_id, caught.value.conversation_id) == (RUN, CONVERSATION)


class Files(BaseModel):
    files: list[str]


async def test_structured_answer_is_returned_once_after_the_run_ends() -> None:
    answer = {"files": ["a.rs"]}
    client, requests = ai_client(
        [
            stream(STARTED + delta(1, 1, '{"files":') + discarded(2, 1) + completed(3, answer)),
            stream(STARTED + delta(1, 1, '{"files":') + completed(3, answer)),
            stream(STARTED + completed(3, answer)),
        ]
    )
    schema = {"type": "object", "properties": {"files": {"type": "array", "items": {"type": "string"}}}}
    model = ChatCorfedo(client=client).with_structured_output(schema)
    assert await model.ainvoke("Which files?") == answer
    assert body(requests[0])["outputSchema"] == schema
    parts = [part async for part in model.astream("Which files?")]
    assert parts[-1] == answer
    typed = await ChatCorfedo(client=client).with_structured_output(Files).ainvoke("Which files?")
    assert typed == Files(files=["a.rs"])
    assert body(requests[2])["outputSchema"] == Files.model_json_schema()


async def test_a_run_that_ends_without_an_answer_fails_with_its_outcome() -> None:
    client, _ = ai_client([stream(STARTED + completed(1, None, "costCapReached"))])
    with pytest.raises(CorfedoRunError) as caught:
        await ChatCorfedo(client=client).ainvoke("q")
    assert (caught.value.outcome, caught.value.run_id) == ("costCapReached", RUN)


async def test_a_note_the_framework_added_needs_the_conversation_named_to_continue() -> None:
    client, requests = ai_client([stream(STARTED + completed(1, "Second."))])
    model = ChatCorfedo(client=client)
    answer = AIMessage(content="First.", response_metadata={"corfedo": {"conversation_id": str(CONVERSATION)}})
    # As a retry middleware adds after a failed call.
    history = [
        HumanMessage("One?"),
        answer,
        HumanMessage("Two?"),
        AIMessage("Model call failed."),
        HumanMessage("Three?"),
    ]
    with pytest.raises(CorfedoUnsupportedInputError) as caught:
        await model.ainvoke(history)
    assert caught.value.input == "assistant message" and str(CONVERSATION) in str(caught.value)
    named: RunnableConfig = {"configurable": {"corfedo": {"conversation_id": str(CONVERSATION)}}}
    assert (await model.ainvoke(history, named)).content == "Second."
    sent = body(requests[0])
    assert (sent["conversationId"], sent["text"]) == (str(CONVERSATION), "Three?")


async def test_input_it_cannot_send_is_rejected_before_sending_anything() -> None:
    client, requests = ai_client([])
    model = ChatCorfedo(client=client)
    continued = AIMessage(content="b", response_metadata={"corfedo": {"conversation_id": str(CONVERSATION)}})
    image = HumanMessage(content=[{"type": "image_url", "image_url": "https://x/y.png"}])
    cases: list[tuple[str, list[BaseMessage] | str, dict[str, Any]]] = [
        ("system message", [SystemMessage("Be brief."), HumanMessage("q")], {}),
        ("messages", [HumanMessage("a"), HumanMessage("b")], {}),
        ("assistant message", [HumanMessage("a"), AIMessage("b"), HumanMessage("c")], {}),
        ("user message content", [image], {}),
        ("stop", "q", {"stop": ["\n"]}),
        ("tool_choice", "q", {"tool_choice": "any"}),
        ("temperature", "q", {"temperature": 1}),
        ("corfedo.temperature", "q", {"corfedo": {"temperature": 1}}),
        ("corfedo.profile_id", "q", {"corfedo": {"profile_id": "default"}}),
        (
            "conversation_id",
            [HumanMessage("a"), continued, HumanMessage("c")],
            {"corfedo": {"conversation_id": PROFILE}},
        ),
    ]
    for name, messages, kwargs in cases:
        with pytest.raises(CorfedoUnsupportedInputError) as caught:
            await model.ainvoke(messages, **kwargs)
        assert (caught.value.code, caught.value.input) == ("unsupported_input", name)
    with pytest.raises(CorfedoUnsupportedInputError):
        model.with_structured_output({}, method="function_calling")
    with pytest.raises(CorfedoUnsupportedInputError):
        await model.ainvoke("q", {"configurable": {"corfedo": {"conversation_id": 7}}})
    with pytest.raises(NotImplementedError, match="asynchronous"):
        model.invoke("q")
    assert requests == []
