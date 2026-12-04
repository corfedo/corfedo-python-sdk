"""The Corfedo model through a tRPC-Agent agent's tool loop and session, against scripted run streams."""

from collections.abc import Sequence
from typing import Any

import pytest
from google.genai.types import GenerateContentConfig
from pydantic import BaseModel
from trpc_agent_sdk.agents import LlmAgent  # pyright: ignore[reportMissingTypeStubs]
from trpc_agent_sdk.context import InvocationContext  # pyright: ignore[reportMissingTypeStubs]
from trpc_agent_sdk.events import Event  # pyright: ignore[reportMissingTypeStubs]
from trpc_agent_sdk.models import LlmRequest, LlmResponse  # pyright: ignore[reportMissingTypeStubs]
from trpc_agent_sdk.tools import FunctionTool  # pyright: ignore[reportMissingTypeStubs]

from corfedo.trpc_agent import CorfedoModel

from ...client.test_ai import stream
from ..ai_fixtures import (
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
from .harness import ScriptedModel, Session, text

QUESTION = "What does a.txt say?"


def read_local(calls: list[str], failure: str | None = None) -> FunctionTool:
    async def read_local(path: str) -> str:
        """Reads a local file."""
        calls.append(path)
        if failure is not None:
            raise FileNotFoundError(failure)
        return "local content"

    return FunctionTool(read_local)


def final(events: Sequence[Event]) -> Event:
    [event] = [e for e in events if not e.partial and e.content is not None and e.content.role == "model"][-1:]
    return event


def error(events: Sequence[Event]) -> Event:
    [event] = [e for e in events if e.error_code is not None]
    return event


@pytest.mark.parametrize("streaming", [False, True])
async def test_agent_runs_a_client_tool_and_sends_only_its_result_on_the_next_request(streaming: bool) -> None:
    client, requests = ai_client([stream(FIRST_TURN), stream(SECOND_TURN)])
    calls: list[str] = []
    references = [{"kind": "repository", "repository": "corfedo-search"}]
    model = CorfedoModel(client, options={"references": references})
    events = await Session(LlmAgent(name="a", model=model, tools=[read_local(calls)])).ask(
        QUESTION, streaming=streaming
    )
    assert text(events) == "It says hello."
    assert calls == ["a.txt"]
    assert [(r.method, r.path) for r in requests] == [
        ("POST", "/api/v1/ai/messages"),
        ("POST", f"/api/v1/ai/conversations/{CONVERSATION}/tool-results"),
    ]
    first = body(requests[0])
    assert first["text"] == QUESTION and first["references"] == references
    [tool] = first["clientTools"]
    assert (tool["name"], tool["description"]) == ("read_local", "Reads a local file.")
    assert tool["parameters"]["properties"]["path"]["type"] == "string"
    assert body(requests[1]) == {"results": [{"callId": str(CALL), "output": "local content"}], "stream": True}
    answer = final(events)
    assert answer.response_id == str(RUN)
    assert (answer.custom_metadata or {})["corfedo"]["citations"]["c1"]["path"] == "p"
    assert answer.usage_metadata is not None and answer.usage_metadata.cached_content_token_count == 4
    partial = "".join(part.text or "" for e in events if e.partial and e.content for part in e.content.parts or ())
    assert partial == ("Reading the file.It says hello." if streaming else "")


async def test_the_session_continues_the_conversation() -> None:
    client, requests = ai_client([stream(STARTED + completed(1, "First.")), stream(STARTED + completed(1, "Second."))])
    session = Session(LlmAgent(name="a", model=CorfedoModel(client)))
    assert text(await session.ask("One?")) == "First."
    assert text(await session.ask("Two?")) == "Second."
    assert "conversationId" not in body(requests[0])
    sent = body(requests[1])
    assert (sent["conversationId"], sent["text"]) == (str(CONVERSATION), "Two?")


async def test_a_session_whose_latest_response_came_from_another_model_is_rejected() -> None:
    client, requests = ai_client([stream(STARTED + completed(1, "First."))])
    corfedo = CorfedoModel(client)
    agent = LlmAgent(name="a", model=corfedo)
    session = Session(agent)
    await session.ask("One?")
    agent.model = ScriptedModel([*text_parts("Other.")])
    await session.ask("Two?")
    agent.model = corfedo
    failed = error(await session.ask("Three?"))
    assert (failed.error_code, "assistant message" in (failed.error_message or "")) == (
        "corfedo_unsupported_input",
        True,
    )
    assert len(requests) == 1


def text_parts(value: str) -> list[Any]:
    from google.genai.types import Part

    return [Part(text=value)]


async def test_tool_failures_are_sent_as_error_results() -> None:
    client, requests = ai_client([stream(FIRST_TURN), stream(SECOND_TURN)])
    agent = LlmAgent(name="a", model=CorfedoModel(client), tools=[read_local([], "a.txt was not found.")])
    assert text(await Session(agent).ask(QUESTION)) == "It says hello."
    [sent] = body(requests[1])["results"]
    assert sent == {"callId": str(CALL), "error": "a.txt was not found."}


async def test_a_failed_run_is_an_error_event_and_the_next_turn_continues_its_conversation() -> None:
    client, requests = ai_client(
        [stream(STARTED + completed(1, None, "costCapReached")), stream(STARTED + completed(1, "Second."))]
    )
    session = Session(LlmAgent(name="a", model=CorfedoModel(client)))
    failed = error(await session.ask("One?"))
    assert failed.error_code == "corfedo_run_failed"
    assert (failed.custom_metadata or {})["corfedo"]["outcome"] == "costCapReached"
    assert text(await session.ask("Two?")) == "Second."
    sent = body(requests[1])
    # The agent merges the unanswered message with the new one.
    assert (sent["conversationId"], sent["text"]) == (str(CONVERSATION), "One?\nTwo?")


async def test_a_stream_whose_streamed_text_is_discarded_fails() -> None:
    client, _ = ai_client(
        [
            stream(STARTED + delta(1, 1, "Draft"), "drop"),
            stream(discarded(2, 1) + delta(3, 1, "Answer.") + completed(4, "Answer.")),
        ]
    )
    failed = error(await Session(LlmAgent(name="a", model=CorfedoModel(client))).ask("q"))
    assert failed.error_code == "corfedo_output_discarded"
    assert (failed.custom_metadata or {})["corfedo"]["run_id"] == str(RUN)


async def test_the_message_is_sent_as_the_agent_callbacks_left_it() -> None:
    client, requests = ai_client([stream(STARTED + completed(1, "Done."))])

    def redact(context: InvocationContext, request: LlmRequest | LlmResponse) -> LlmResponse | None:
        assert isinstance(request, LlmRequest)
        for content in request.contents:
            for part in content.parts or ():
                if part.text:
                    part.text = part.text.replace("1234", "[redacted]")
        return None

    agent = LlmAgent(name="a", model=CorfedoModel(client), before_model_callback=redact)
    assert text(await Session(agent).ask("my secret 1234")) == "Done."
    assert body(requests[0])["text"] == "my secret [redacted]"


class Files(BaseModel):
    files: list[str]


async def test_an_output_schema_asks_for_a_structured_answer() -> None:
    answer = {"files": ["a.rs"]}
    client, requests = ai_client([stream(STARTED + delta(1, 1, '{"files":') + completed(2, answer))])
    events = await Session(LlmAgent(name="a", model=CorfedoModel(client), output_schema=Files)).ask("Which files?")
    assert text(events) == '{"files": ["a.rs"]}'
    assert not [e for e in events if e.partial]
    assert body(requests[0])["outputSchema"]["properties"]["files"]["items"] == {"type": "string"}


async def test_input_it_cannot_send_is_rejected_before_sending_anything() -> None:
    client, requests = ai_client([])
    model = CorfedoModel(client)
    cases: list[tuple[str, LlmAgent]] = [
        ("system_instruction", LlmAgent(name="a", model=model, instruction="Be brief.")),
        (
            "temperature",
            LlmAgent(name="a", model=model, generate_content_config=GenerateContentConfig(temperature=0.2)),
        ),
    ]
    for name, agent in cases:
        failed = error(await Session(agent).ask("q"))
        assert failed.error_code == "corfedo_unsupported_input"
        assert f"unsupported_input: {name}:" in (failed.error_message or "")
    assert requests == []
