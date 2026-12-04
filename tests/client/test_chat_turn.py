"""The framework-neutral turn rules of the chat models: options, what a call sends and the returned metadata."""

from uuid import UUID

import pytest

from corfedo.chat import CorfedoUnsupportedInputError
from corfedo.chat._turn import (
    AssistantMessage,
    ChatOptions,
    ChatRequest,
    ChatTurn,
    HistoryMessage,
    ToolMessage,
    UnsupportedMessage,
    UserMessage,
    finish_metadata,
    metadata_conversation,
    read_chat_options,
    read_turn,
)
from corfedo.models import AiReference, AiToolResult, SendAiMessage

from .test_ai import CALL, CITATIONS, COMPLETED, CONVERSATION, RUN, STARTED, client, read, stream

OTHER = UUID("aaaaaaaa-0000-0000-0000-000000000009")


def unsupported(action: object) -> str:
    with pytest.raises(CorfedoUnsupportedInputError) as caught:
        action()  # pyright: ignore[reportCallIssue]
    return caught.value.input


def test_options_accept_ids_as_text_and_models_as_json_objects() -> None:
    reference = {"kind": "file", "repository": "corfedo-search", "path": "src/lib.rs"}
    options = read_chat_options(
        {
            "conversation_id": str(CONVERSATION),
            "references": [reference],
            "tools": ["read_file"],
        },
        "corfedo",
    )
    assert options is not None
    assert (options.conversation_id, options.tools) == (CONVERSATION, ["read_file"])
    assert options.references is not None and isinstance(options.references[0], AiReference)
    assert read_chat_options(None, "corfedo") is None


def test_malformed_options_name_the_input() -> None:
    assert unsupported(lambda: read_chat_options({"temperature": 1}, "corfedo")) == "corfedo.temperature"
    assert unsupported(lambda: read_chat_options({"seed": 1}, "corfedo", "_")) == "corfedo_seed"
    assert unsupported(lambda: read_chat_options({"profile_id": "default"}, "c")) == "c.profile_id"
    zero = "00000000-0000-0000-0000-000000000000"
    assert unsupported(lambda: read_chat_options({"conversation_id": zero}, "c")) == "c.conversation_id"
    assert unsupported(lambda: read_chat_options({"tools": "read_file"}, "c")) == "c.tools"
    assert unsupported(lambda: read_chat_options({"references": [{"kind": "x"}]}, "c")) == "c.references"
    assert unsupported(lambda: read_chat_options({"limits": 3}, "c")) == "c.limits"
    assert unsupported(lambda: read_chat_options(["x"], "c")) == "c"


def test_call_options_take_precedence_per_field() -> None:
    base = ChatOptions(conversation_id=CONVERSATION, tools=["read_file"])
    assert ChatOptions(tools=["search_code"]).over(base) == ChatOptions(
        conversation_id=CONVERSATION, tools=["search_code"]
    )


def results(*items: AiToolResult) -> ToolMessage:
    return ToolMessage(lambda: list(items))


def turn(*messages: HistoryMessage, options: ChatOptions | None = None) -> ChatTurn:
    return read_turn(ChatRequest(messages, options))


def test_a_new_conversation_sends_its_only_user_message() -> None:
    sent = turn(UserMessage("q"))
    assert (sent.conversation_id, sent.text, sent.results, sent.structured) == (None, "q", None, False)
    assert turn(UserMessage("q"), options=ChatOptions(conversation_id=CONVERSATION)).conversation_id == CONVERSATION


def test_a_continued_conversation_sends_only_the_new_message_or_the_trailing_tool_results() -> None:
    history = (UserMessage("a"), AssistantMessage(CONVERSATION))
    assert turn(*history, UserMessage("b")).text == "b"
    first, second = AiToolResult(call_id=CALL, output="x"), AiToolResult(call_id=OTHER, error="y")
    unread = ToolMessage(lambda: pytest.fail("Earlier tool results are not read."))
    sent = turn(
        UserMessage("a"),
        AssistantMessage(CONVERSATION),
        unread,
        UserMessage("b"),
        AssistantMessage(CONVERSATION),
        results(first),
        results(second),
    )
    assert (sent.conversation_id, sent.text, sent.results) == (CONVERSATION, None, [first, second])


def test_prompts_that_cannot_be_sent_are_unsupported() -> None:
    assert unsupported(lambda: turn()) == "messages"
    assert unsupported(lambda: turn(UserMessage("a"), UserMessage("b"))) == "messages"
    assert unsupported(lambda: turn(UserMessage("a"), AssistantMessage(None), UserMessage("b"))) == "assistant message"
    assert unsupported(lambda: turn(UserMessage(None))) == "user message content"
    assert unsupported(lambda: turn(UserMessage("a"), AssistantMessage(CONVERSATION))) == "assistant message"
    assert unsupported(lambda: turn(UserMessage("a"), AssistantMessage(CONVERSATION), results())) == "tool message"
    other = ChatOptions(conversation_id=OTHER)
    assert (
        unsupported(lambda: turn(UserMessage("a"), AssistantMessage(CONVERSATION), UserMessage("b"), options=other))
        == "conversation_id"
    )


def test_a_latest_assistant_message_from_another_model_is_unsupported_unless_the_option_names_the_conversation() -> (
    None
):
    switched = (UserMessage("a"), AssistantMessage(CONVERSATION), UserMessage("b"), AssistantMessage(None))
    with pytest.raises(CorfedoUnsupportedInputError) as caught:
        turn(*switched, UserMessage("c"))
    assert caught.value.input == "assistant message" and str(CONVERSATION) in str(caught.value)
    assert unsupported(lambda: turn(*switched, results(AiToolResult(call_id=CALL, output="x")))) == "assistant message"
    assert unsupported(lambda: turn(UserMessage("a"), AssistantMessage(None), UserMessage("b"))) == "assistant message"
    pinned = ChatOptions(conversation_id=OTHER)
    sent = turn(*switched, UserMessage("c"), options=pinned)
    assert (sent.conversation_id, sent.text) == (OTHER, "c")


def test_only_what_a_call_sends_is_checked() -> None:
    hint = UnsupportedMessage("hint", "Instructions are the profile's.")
    answered = (UserMessage("a"), AssistantMessage(CONVERSATION))
    assert turn(UserMessage("a"), hint, AssistantMessage(CONVERSATION), UserMessage("b")).text == "b"
    assert turn(*answered, hint, UserMessage("b")).text == "b"
    assert unsupported(lambda: turn(*answered, UserMessage("b"), hint)) == "hint"
    result = results(AiToolResult(call_id=CALL, output="x"))
    assert unsupported(lambda: turn(*answered, result, hint, result)) == "hint"


def test_metadata_names_the_conversation_and_ignores_malformed_ids() -> None:
    assert metadata_conversation({"conversation_id": str(CONVERSATION).upper()}) == CONVERSATION
    assert metadata_conversation({"conversation_id": "x"}) is None
    assert metadata_conversation("x") is None


async def test_finish_metadata_is_json_with_the_outcome_and_citations() -> None:
    ai, _ = client([stream(STARTED + COMPLETED)])
    run = ai.stream(SendAiMessage(client_message_id=OTHER, text="q"))
    await read(run)
    assert finish_metadata(run) == {
        "conversation_id": str(CONVERSATION),
        "run_id": str(RUN),
        "outcome": "completed",
        # The citation's model dump also names the fields of advisory and finding citations.
        "citations": {key: {**value, "advisory": None, "finding": None} for key, value in CITATIONS.items()},
    }
