"""The Corfedo chat client through Agent Framework's agent and function invocation loop, against scripted run
streams."""

from typing import Any

import pytest
from agent_framework import Agent, FunctionTool, Message
from pydantic import BaseModel

from corfedo.agent_framework import (
    CorfedoChatClient,
    CorfedoChatClientOptions,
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


def read_local(calls: list[str], failure: str | None = None) -> FunctionTool:
    async def read(path: str) -> str:
        calls.append(path)
        if failure is not None:
            raise FileNotFoundError(failure)
        return "local content"

    return FunctionTool(name="read_local", description="Reads a local file.", func=read, input_model=PATH_SCHEMA)


async def test_agent_runs_a_client_tool_and_sends_only_its_result_on_the_next_request() -> None:
    client, requests = ai_client([stream(FIRST_TURN), stream(SECOND_TURN)])
    calls: list[str] = []
    references = [{"kind": "repository", "repository": "corfedo-search"}]
    agent = Agent(client=CorfedoChatClient(client), tools=[read_local(calls)])
    result = await agent.run(QUESTION, options=CorfedoChatClientOptions(corfedo_references=references))
    assert result.text == "It says hello."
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
    assert result.response_id == str(RUN)
    answer = result.messages[-1]
    assert answer.additional_properties["corfedo"]["conversation_id"] == str(CONVERSATION)
    assert answer.additional_properties["corfedo"]["citations"]["c1"]["path"] == "p"
    assert result.usage_details is not None
    usage = result.usage_details
    assert (usage.get("input_token_count"), usage.get("cache_read_input_token_count")) == (10, 4)


async def test_a_session_continues_the_conversation() -> None:
    client, requests = ai_client([stream(STARTED + completed(1, "First.")), stream(STARTED + completed(1, "Second."))])
    agent = Agent(client=CorfedoChatClient(client))
    session = agent.create_session()
    await agent.run("One?", session=session)
    second = await agent.run("Two?", session=session)
    assert second.text == "Second."
    assert session.service_session_id == str(CONVERSATION)
    assert "conversationId" not in body(requests[0])
    sent = body(requests[1])
    assert (sent["conversationId"], sent["text"]) == (str(CONVERSATION), "Two?")


async def test_the_history_names_the_conversation_without_a_session() -> None:
    client, requests = ai_client([stream(STARTED + completed(1, "First.")), stream(STARTED + completed(1, "Second."))])
    chat = CorfedoChatClient(client)
    first = await chat.get_response([Message("user", ["One?"])])
    second = await chat.get_response([Message("user", ["One?"]), *first.messages, Message("user", ["Two?"])])
    assert second.text == "Second."
    sent = body(requests[1])
    assert (sent["conversationId"], sent["text"]) == (str(CONVERSATION), "Two?")


async def test_a_streamed_answer_names_the_conversation_in_the_history() -> None:
    client, requests = ai_client(
        [stream(STARTED + delta(1, 1, "First.") + completed(2, "First.")), stream(STARTED + completed(1, "Second."))]
    )
    chat = CorfedoChatClient(client)
    first = await chat.get_response([Message("user", ["One?"])], stream=True).get_final_response()
    assert first.text == "First."
    second = await chat.get_response([Message("user", ["One?"]), *first.messages, Message("user", ["Two?"])])
    assert second.text == "Second."
    sent = body(requests[1])
    assert (sent["conversationId"], sent["text"]) == (str(CONVERSATION), "Two?")


async def test_a_streamed_tool_call_message_carries_the_conversation_without_extra_text() -> None:
    client, _ = ai_client([stream(FIRST_TURN), stream(SECOND_TURN)])
    chat = CorfedoChatClient(client)
    response = chat.get_response([Message("user", [QUESTION])], stream=True, options={"tools": [read_local([])]})
    messages = (await response.get_final_response()).messages
    [message] = [m for m in messages if any(content.type == "function_call" for content in m.contents)]
    assert [(content.type, content.text) for content in message.contents if content.type == "text"] == [
        ("text", "Reading the file.")
    ]
    [call] = [content for content in message.contents if content.type == "function_call"]
    assert call.additional_properties["corfedo"]["conversation_id"] == str(CONVERSATION)


async def test_default_options_and_run_options_layer_per_key() -> None:
    client, requests = ai_client([stream(STARTED + completed(1, "A."))])
    agent = Agent(
        client=CorfedoChatClient(client), default_options=CorfedoChatClientOptions(corfedo_tools=["read_file"])
    )
    await agent.run("q", options=CorfedoChatClientOptions(corfedo_limits={"modelCallBudget": 3}))
    sent = body(requests[0])
    assert (sent["tools"], sent["limits"]) == (["read_file"], {"modelCallBudget": 3})


async def test_a_stream_reconnects_and_does_not_repeat_the_text_of_earlier_calls() -> None:
    client, requests = ai_client(
        [
            stream(FIRST_TURN[: FIRST_TURN.index("event: text.delta")] + delta(3, 1, "Reading "), "drop"),
            stream(FIRST_TURN[FIRST_TURN.index("event: text.delta") :].split("\n\n", 1)[1]),
            stream(SECOND_TURN),
        ]
    )
    calls: list[str] = []
    agent = Agent(client=CorfedoChatClient(client), tools=[read_local(calls)])
    response = agent.run(QUESTION, stream=True)
    text = [update.text async for update in response]
    result = await response.get_final_response()
    assert "".join(text) == "Reading the file.It says hello."
    assert result.text.endswith("It says hello.")
    assert calls == ["a.txt"]
    assert [r.path for r in requests] == [
        "/api/v1/ai/messages",
        f"/api/v1/ai/runs/{RUN}/events?after=3",
        f"/api/v1/ai/conversations/{CONVERSATION}/tool-results",
    ]


async def test_tool_failures_are_sent_as_error_results() -> None:
    client, requests = ai_client([stream(FIRST_TURN), stream(SECOND_TURN)])
    calls: list[str] = []
    agent = Agent(client=CorfedoChatClient(client), tools=[read_local(calls, "a.txt was not found.")])
    assert (await agent.run(QUESTION)).text == "It says hello."
    [sent] = body(requests[1])["results"]
    assert sent["callId"] == str(CALL) and sent["error"].startswith("Error: Function failed.")


async def test_a_stream_whose_streamed_text_is_discarded_fails() -> None:
    client, _ = ai_client(
        [
            stream(STARTED + delta(1, 1, "Draft"), "drop"),
            stream(discarded(2, 1) + delta(3, 1, "Answer.") + completed(4, "Answer.")),
        ]
    )
    with pytest.raises(CorfedoOutputDiscardedError) as caught:
        async for _ in Agent(client=CorfedoChatClient(client)).run("q", stream=True):
            pass
    assert (caught.value.run_id, caught.value.conversation_id) == (RUN, CONVERSATION)


class Files(BaseModel):
    files: list[str]


async def test_structured_answers_are_parsed_and_streamed_once_after_the_run_ends() -> None:
    answer = {"files": ["a.rs"]}
    client, requests = ai_client(
        [
            stream(STARTED + completed(3, answer)),
            stream(STARTED + delta(1, 1, '{"files":') + discarded(2, 1) + completed(3, answer)),
        ]
    )
    agent = Agent(client=CorfedoChatClient(client))
    assert (await agent.run("Which files?", options={"response_format": Files})).value == Files(files=["a.rs"])
    schema = body(requests[0])["outputSchema"]
    assert schema["properties"]["files"] == {"type": "array", "items": {"type": "string"}, "title": "Files"}
    response = agent.run("Which files?", stream=True, options={"response_format": Files})
    assert "".join([update.text async for update in response]) == '{"files": ["a.rs"]}'
    assert (await response.get_final_response()).value == Files(files=["a.rs"])


async def test_a_run_that_ends_without_an_answer_fails_with_its_outcome() -> None:
    client, _ = ai_client([stream(STARTED + completed(1, None, "costCapReached"))])
    with pytest.raises(CorfedoRunError) as caught:
        await Agent(client=CorfedoChatClient(client)).run("q")
    assert (caught.value.outcome, caught.value.run_id) == ("costCapReached", RUN)


async def test_input_it_cannot_send_is_rejected_before_sending_anything() -> None:
    client, requests = ai_client([])
    chat = CorfedoChatClient(client)
    cases: list[tuple[str, Agent, Any, dict[str, Any]]] = [
        ("instructions", Agent(client=chat, instructions="Be brief."), "q", {}),
        ("temperature", Agent(client=chat), "q", {"options": {"temperature": 0.2}}),
        ("tool_choice", Agent(client=chat), "q", {"options": {"tool_choice": "required"}}),
        ("store", Agent(client=chat), "q", {"options": {"store": False}}),
        ("corfedo_temperature", Agent(client=chat), "q", {"options": {"corfedo_temperature": 1}}),
        ("system message", Agent(client=chat), [Message("system", ["Be brief."]), Message("user", ["q"])], {}),
        ("messages", Agent(client=chat), [Message("user", ["a"]), Message("user", ["b"])], {}),
        ("conversation_id", Agent(client=chat), "q", {"options": {"conversation_id": "conv-1"}}),
    ]
    for name, target, prompt, options in cases:
        with pytest.raises(CorfedoUnsupportedInputError) as caught:
            await target.run(prompt, **options)
        assert (caught.value.code, caught.value.input) == ("unsupported_input", name)
    assert requests == []
