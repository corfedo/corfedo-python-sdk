"""The Corfedo model through Pydantic AI's agent loop, against scripted run streams."""

from typing import Any

import pytest
from pydantic import BaseModel
from pydantic_ai import Agent, ModelRetry, PromptedOutput, ToolOutput
from pydantic_ai.messages import ImageUrl, ModelMessagesTypeAdapter, ModelResponse

from corfedo.pydantic_ai import (
    CorfedoModel,
    CorfedoModelSettings,
    CorfedoOutputDiscardedError,
    CorfedoRunError,
    CorfedoUnsupportedInputError,
)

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

PATH_SCHEMA = {
    "additionalProperties": False,
    "properties": {"path": {"type": "string"}},
    "required": ["path"],
    "type": "object",
}


def agent(model: CorfedoModel, calls: list[str], **options: Any) -> Agent[None, Any]:
    result: Agent[None, Any] = Agent(model, **options)

    @result.tool_plain
    def read_local(path: str) -> str:  # pyright: ignore[reportUnusedFunction]
        """Reads a local file."""
        calls.append(path)
        return "local content"

    return result


QUESTION = "What does a.txt say?"


async def test_agent_runs_a_client_tool_and_sends_only_its_result_on_the_next_request() -> None:
    client, requests = ai_client([stream(FIRST_TURN), stream(SECOND_TURN)])
    calls: list[str] = []
    references = [{"kind": "repository", "repository": "corfedo-search"}]
    settings = CorfedoModelSettings(corfedo_references=references)
    result = await agent(CorfedoModel(client), calls).run(QUESTION, model_settings=settings)
    assert result.output == "It says hello."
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
    response = result.all_messages()[-1]
    assert isinstance(response, ModelResponse)
    assert response.provider_response_id == str(RUN) and response.finish_reason == "stop"
    assert response.model_name == "corfedo"
    assert response.provider_details is not None
    assert response.provider_details["conversation_id"] == str(CONVERSATION)
    assert response.provider_details["citations"]["c1"]["path"] == "p"
    assert (response.usage.input_tokens, response.usage.output_tokens, response.usage.cache_read_tokens) == (10, 5, 4)


async def test_agent_stream_reconnects_and_does_not_repeat_the_text_of_earlier_requests() -> None:
    client, requests = ai_client(
        [
            stream(FIRST_TURN[: FIRST_TURN.index("event: text.delta")] + delta(3, 1, "Reading "), "drop"),
            stream(delta(4, 1, "the file.") + step_completed(5, 1) + requires_action(6)),
            stream(SECOND_TURN),
        ]
    )
    calls: list[str] = []
    text: list[str] = []
    async with agent(CorfedoModel(client), calls).iter(QUESTION) as run:
        async for node in run:
            if Agent.is_model_request_node(node):
                async with node.stream(run.ctx) as events:
                    text.extend([item async for item in events.stream_text(delta=True)])
    assert run.result is not None and run.result.output == "It says hello."
    assert "".join(text) == "Reading the file.It says hello."
    assert calls == ["a.txt"]
    assert [r.path for r in requests] == [
        "/api/v1/ai/messages",
        f"/api/v1/ai/runs/{RUN}/events?after=3",
        f"/api/v1/ai/conversations/{CONVERSATION}/tool-results",
    ]
    tool_response = run.result.all_messages()[1]
    assert isinstance(tool_response, ModelResponse)
    assert tool_response.finish_reason == "tool_call" and tool_response.text == "Reading the file."
    assert tool_response.provider_details is not None
    assert tool_response.provider_details["run_id"] == str(RUN)


async def test_continues_the_conversation_of_the_history_after_a_json_round_trip() -> None:
    client, requests = ai_client([stream(STARTED + completed(1, "First.")), stream(STARTED + completed(1, "Second."))])
    model = Agent(CorfedoModel(client))
    first = await model.run("One?")
    history = ModelMessagesTypeAdapter.validate_json(first.all_messages_json())
    second = await model.run("Two?", message_history=history)
    assert second.output == "Second."
    sent = body(requests[1])
    assert (sent["conversationId"], sent["text"]) == (str(CONVERSATION), "Two?")


async def test_settings_layer_per_key_from_model_agent_and_run() -> None:
    client, requests = ai_client([stream(STARTED + completed(1, "A."))])
    model = CorfedoModel(client, settings=CorfedoModelSettings(corfedo_tools=["search_code"]))
    configured = Agent(model, model_settings=CorfedoModelSettings(corfedo_tools=["read_file"]))
    await configured.run("q", model_settings=CorfedoModelSettings(corfedo_limits={"modelCallBudget": 3}))
    sent = body(requests[0])
    assert (sent["tools"], sent["limits"]) == (["read_file"], {"modelCallBudget": 3})
    assert "profileId" not in sent


async def test_tool_failures_and_retries_are_sent_as_error_results() -> None:
    client, requests = ai_client([stream(FIRST_TURN), stream(SECOND_TURN)])
    model: Agent[None, str] = Agent(CorfedoModel(client))

    @model.tool_plain
    def read_local(path: str) -> str:  # pyright: ignore[reportUnusedFunction]
        raise ModelRetry(f"{path} was not found.")

    result = await model.run(QUESTION)
    assert result.output == "It says hello."
    [sent] = body(requests[1])["results"]
    assert sent["callId"] == str(CALL) and "a.txt was not found." in sent["error"]


async def test_a_stream_whose_streamed_text_is_discarded_fails() -> None:
    client, _ = ai_client(
        [
            stream(STARTED + delta(1, 1, "Draft"), "drop"),
            stream(discarded(2, 1) + delta(3, 1, "Answer.") + completed(4, "Answer.")),
        ]
    )
    with pytest.raises(CorfedoOutputDiscardedError) as caught:
        async with Agent(CorfedoModel(client)).run_stream("q") as result:
            async for _ in result.stream_text():
                pass
    assert (caught.value.run_id, caught.value.conversation_id) == (RUN, CONVERSATION)


class Files(BaseModel):
    files: list[str]


async def test_structured_output_is_native_and_streamed_once_after_the_run_ends() -> None:
    answer = {"files": ["a.rs"]}
    client, requests = ai_client(
        [
            stream(STARTED + completed(3, answer)),
            stream(STARTED + delta(1, 1, '{"files":') + discarded(2, 1) + completed(3, answer)),
        ]
    )
    model = Agent(CorfedoModel(client), output_type=Files)
    assert (await model.run("Which files?")).output == Files(files=["a.rs"])
    schema = body(requests[0])["outputSchema"]
    assert schema["properties"]["files"] == {"type": "array", "items": {"type": "string"}}
    assert body(requests[0]).get("clientTools") is None
    async with model.run_stream("Which files?") as result:
        outputs = [output async for output in result.stream_output()]
    assert outputs[-1] == Files(files=["a.rs"])


async def test_a_run_that_ends_without_an_answer_fails_with_its_outcome() -> None:
    client, _ = ai_client([stream(STARTED + completed(1, None, "costCapReached"))])
    with pytest.raises(CorfedoRunError) as caught:
        await Agent(CorfedoModel(client)).run("q")
    assert (caught.value.outcome, caught.value.run_id) == ("costCapReached", RUN)


async def test_input_it_cannot_send_is_rejected_before_sending_anything() -> None:
    client, requests = ai_client([])
    model = CorfedoModel(client)
    first = (await Agent(CorfedoModel(ai_client([stream(STARTED + completed(1, "A."))])[0])).run("a")).all_messages()
    cases: list[tuple[str, Agent[None, Any], Any, dict[str, Any]]] = [
        ("instructions", Agent(model, instructions="Be brief."), "q", {}),
        ("system-prompt part", Agent(model, system_prompt="Be brief."), "q", {}),
        ("temperature", Agent(model), "q", {"model_settings": {"temperature": 0.2}}),
        ("corfedo_temperature", Agent(model), "q", {"model_settings": {"corfedo_temperature": 1}}),
        ("corfedo_profile_id", Agent(model), "q", {"model_settings": {"corfedo_profile_id": "default"}}),
        ("user message content", Agent(model), ["q", ImageUrl("https://x/y.png")], {}),
        ("messages", Agent(model), "b", {"message_history": [first[0]]}),
        ("tool output", Agent(model, output_type=ToolOutput(Files)), "q", {}),
        ("prompted output", Agent(model, output_type=PromptedOutput(Files)), "q", {}),
        (
            "conversation_id",
            Agent(model),
            "b",
            {"message_history": first, "model_settings": {"corfedo_conversation_id": str(PROFILE)}},
        ),
    ]
    for name, target, prompt, options in cases:
        with pytest.raises(CorfedoUnsupportedInputError) as caught:
            await target.run(prompt, **options)
        assert (caught.value.code, caught.value.input) == ("unsupported_input", name)
    assert requests == []
