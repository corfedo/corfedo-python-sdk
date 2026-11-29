"""Corfedo's agent: messages, client tool results, runs, profiles and API conversations."""

from __future__ import annotations

import time
from urllib.parse import quote
from uuid import UUID, uuid4

from .._errors import CorfedoError, CorfedoFailure
from .._http.transport import ApiTransport, serialize
from ..models import (
    AiConversation,
    AiConversationPage,
    AiProfileList,
    AiRunCancellation,
    AiRunResult,
    AiRunSnapshotEvent,
    SendAiMessage,
    SubmitAiToolResults,
)
from ._recovery import AiTiming, back_off, retryable
from ._run_stream import AiRunStream, Origin

# The server's request bounds: a message of up to 100,000 characters with client tools and an output schema; up to 64
# client tool results of at most 64 KiB each.
_MAXIMUM_MESSAGE_BYTES = 1024 * 1024
_MAXIMUM_TOOL_RESULTS_BYTES = 64 * (64 * 1024 + 1024) + 4096


class AiOperations:
    """Corfedo's agent: messages, client tool results, runs, profiles and API conversations.

    Requires the ``corfedo:ai:invoke`` scope; sending a message also requires the repository read scopes its tools
    use. A credential without them fails with ``AccessDenied``, server code ``missing_scope`` and the missing
    ``scope``.
    """

    def __init__(self, transport: ApiTransport, timing: AiTiming | None = None) -> None:
        self._transport = transport
        self._timing = timing or AiTiming()

    async def send(self, message: SendAiMessage) -> AiRunResult:
        """Sends a message and waits until its run ends or waits for client tool results.

        The wait lasts at most until the credential's admitted lifetime ends; a result with status ``running`` is
        then followed with ``reattach`` after its sequence. A lost response is recovered by sending the same message
        again: its client message ID returns the existing run.

        A message without a client message ID gets a new one for this call, so calling again sends a new message. Set
        the ID to repeat a message across calls or processes.
        """
        body = serialize(_identified(message, None), _MAXIMUM_MESSAGE_BYTES, "sendAiMessage")
        return await self._wait("api/v1/ai/messages", "sendAiMessage", body)

    def stream(self, message: SendAiMessage) -> AiRunStream:
        """Sends a message and streams its run; see ``AiRunStream``. The request is sent when iteration starts.

        A message without a client message ID gets a new one, as with ``send``.
        """
        body = serialize(_identified(message, True), _MAXIMUM_MESSAGE_BYTES, "sendAiMessage")
        return AiRunStream(self._transport, self._timing, Origin.MESSAGE, body, None, None, None)

    async def submit_tool_results(self, conversation_id: UUID, results: SubmitAiToolResults) -> AiRunResult:
        """Submits results of client tool calls of one run of the conversation and waits for its continuation, as
        ``send`` does. A resubmission of identical results after a lost response reports them ``alreadyResolved``."""
        path = f"api/v1/ai/conversations/{_id(conversation_id)}/tool-results"
        body = serialize(
            results.model_copy(update={"stream": None}), _MAXIMUM_TOOL_RESULTS_BYTES, "submitAiToolResults"
        )
        return await self._wait(path, "submitAiToolResults", body)

    def stream_tool_results(self, conversation_id: UUID, results: SubmitAiToolResults) -> AiRunStream:
        """Submits client tool results and streams the run's continuation, starting with the per-call outcomes.

        Without ``after`` the continuation starts with a ``run.snapshot``.
        """
        conversation = _id(conversation_id)
        body = serialize(
            results.model_copy(update={"stream": True}), _MAXIMUM_TOOL_RESULTS_BYTES, "submitAiToolResults"
        )
        return AiRunStream(self._transport, self._timing, Origin.TOOL_RESULTS, body, conversation, None, results.after)

    def reattach(self, run_id: UUID, after: int | None = None) -> AiRunStream:
        """Follows a run as an observer: from after the given sequence while the server still holds those events,
        otherwise and without it from a ``run.snapshot``. Calls the run waits for are reported in ``pending_calls``,
        not as the stream's own calls."""
        if after is not None and (isinstance(after, bool) or not 0 <= after <= 2**64 - 1):
            raise CorfedoError(CorfedoFailure.INVALID_REQUEST, "streamAiRunEvents")
        return AiRunStream(self._transport, self._timing, Origin.REATTACH, None, None, _id(run_id), after)

    async def get_run(self, run_id: UUID) -> AiRunSnapshotEvent:
        """The run's current state as one snapshot, including the calls it waits for."""
        return await self._transport.get(f"api/v1/ai/runs/{_id(run_id)}", "getAiRun", AiRunSnapshotEvent)

    async def cancel(self, run_id: UUID) -> AiRunCancellation:
        """Requests cancellation of the run."""
        return await self._transport.post_empty(
            f"api/v1/ai/runs/{_id(run_id)}/cancel", "cancelAiRun", AiRunCancellation
        )

    async def list_profiles(self) -> AiProfileList:
        """The profile set for API access, which answers every message, marked as the default; empty while Corfedo AI
        is off for the API."""
        return await self._transport.get("api/v1/ai/profiles", "listAiProfiles", AiProfileList)

    async def list_conversations(self, limit: int = 50, cursor: str | None = None) -> AiConversationPage:
        """The conversations the caller started through the API, most recently active first."""
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)  # pyright: ignore[reportUnnecessaryIsInstance]
            or not 1 <= limit <= 100
            or cursor == ""
        ):
            raise CorfedoError(CorfedoFailure.INVALID_REQUEST, "listAiConversations")
        path = f"api/v1/ai/conversations?limit={limit}"
        if cursor is not None:
            path += f"&cursor={quote(cursor, safe='')}"
        return await self._transport.get(path, "listAiConversations", AiConversationPage)

    async def get_conversation(
        self, conversation_id: UUID, limit: int = 20, before_ordinal: int | None = None
    ) -> AiConversation:
        """A conversation's latest messages with their runs, answers and citation maps; earlier messages are read
        with ``before_ordinal`` set to the result's ``earlier_before_ordinal``."""
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)  # pyright: ignore[reportUnnecessaryIsInstance]
            or not 1 <= limit <= 50
            or (
                before_ordinal is not None
                and (isinstance(before_ordinal, bool) or not 2 <= before_ordinal <= 2**31 - 1)
            )
        ):
            raise CorfedoError(CorfedoFailure.INVALID_REQUEST, "getAiConversation")
        path = f"api/v1/ai/conversations/{_id(conversation_id)}?limit={limit}"
        if before_ordinal is not None:
            path += f"&beforeOrdinal={before_ordinal}"
        return await self._transport.get(path, "getAiConversation", AiConversation)

    async def delete_conversation(self, conversation_id: UUID) -> None:
        await self._transport.delete(f"api/v1/ai/conversations/{_id(conversation_id)}", "deleteAiConversation")

    async def _wait(self, path: str, operation: str, body: bytes) -> AiRunResult:
        """A request whose response was lost is sent again; the client message ID or the call IDs make the repeat
        return the same run."""
        since = 0.0
        failures = 0
        while True:
            failures += 1
            try:
                return await self._transport.post_and_wait(path, operation, body, AiRunResult)
            except CorfedoError as error:
                if not retryable(error):
                    raise
                if failures == 1:
                    since = time.monotonic()
                if not await back_off(self._timing, error, failures, since):
                    raise


def _id(value: UUID) -> UUID:
    if not isinstance(value, UUID) or value.int == 0:  # pyright: ignore[reportUnnecessaryIsInstance]
        raise TypeError("A Corfedo ID is required.")
    return value


def _identified(message: SendAiMessage, stream: bool | None) -> SendAiMessage:
    update: dict[str, object] = {"stream": stream}
    if message.client_message_id is None:
        update["client_message_id"] = uuid4()
    return message.model_copy(update=update)
