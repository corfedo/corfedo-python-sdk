"""One logical call that follows an AI run over server-sent events."""

from __future__ import annotations

import time
from collections.abc import AsyncGenerator, AsyncIterator
from enum import Enum
from types import TracebackType
from typing import Any, get_args
from uuid import UUID

import httpx2
from pydantic import JsonValue, TypeAdapter, ValidationError

from .._errors import CorfedoError, CorfedoFailure
from .._http.transport import ApiTransport
from .._validation import InvariantError, validate
from ..models import (
    AiCitation,
    AiRunErrorEvent,
    AiRunEvent,
    AiRunOutcome,
    AiRunStatus,
    AiStepText,
    AiToolCall,
    AiToolResultStatus,
    AiUsage,
)
from ..models._generated import EVENT_STREAMS
from ._event_stream import read_events
from ._recovery import AiTiming, back_off, retryable


class Origin(Enum):
    MESSAGE = "message"
    TOOL_RESULTS = "toolResults"
    REATTACH = "reattach"


_UNION: Any = EVENT_STREAMS["streamAiRunEvents"]
_EVENTS: TypeAdapter[AiRunEvent] = TypeAdapter(_UNION)
_VARIANTS = frozenset(variant.model_fields["type"].default for variant in get_args(get_args(_UNION)[0]))
# Events of the run's journal; one with a sequence at or below the last received was delivered on an earlier connection.
_JOURNALED = frozenset(
    {"text.delta", "text.discarded", "step.completed", "tool.started", "tool.completed", "tool.requested", "run.status"}
)


class AiRunStream:
    """One logical call that follows an AI run: a message, a tool-result submission or a reattach.

    Iterating it sends the request once and yields the run's events until the run ends or waits for client tool
    results. A dropped connection, an idle stream or an expired credential is recovered inside the call: a message
    whose ``run.started`` never arrived is sent again with the same client message ID, and otherwise the call
    reattaches after the last sequence it received. A ``run.snapshot`` replaces the state the call holds. Ending the
    iteration, ``aclose()`` or cancelling the task ends the subscription, never the run.

    The attributes hold the run's state as the events received so far state it. The answer comes from
    ``run.completed`` or a terminal snapshot, never from streamed text, which is provisional. The client tool calls of
    a message or tool-result call are its own (``required_calls``), across reconnects; a reattach only observes open
    calls (``pending_calls``).
    """

    run_id: UUID | None
    conversation_id: UUID | None
    message_id: UUID | None
    """The user message of a message call."""
    profile_id: UUID | None
    """The profile a message call's run uses."""
    sequence: int | None
    """The last journal sequence received; a later reattach continues after it."""
    status: AiRunStatus | str | None
    outcome: AiRunOutcome | str | None
    failure_category: str | None
    answer: JsonValue
    """The answer of an ended run: Markdown text, or the JSON value of an output schema; None when the outcome has
    none or the run has not ended."""
    citations: dict[str, AiCitation] | None
    usage: AiUsage | None
    required_calls: list[AiToolCall]
    """The client tool calls this call returns to its caller to run, when the run waits for them. Empty for a
    reattach."""
    pending_calls: list[AiToolCall]
    """The client tool calls open as last reported, whoever runs them."""
    tool_result_outcomes: list[AiToolResultStatus] | None
    """The per-call outcomes of a tool-result call."""

    def __init__(
        self,
        transport: ApiTransport,
        timing: AiTiming,
        origin: Origin,
        body: bytes | None,
        conversation: UUID | None,
        run: UUID | None,
        after: int | None,
    ) -> None:
        self._transport = transport
        self._timing = timing
        self._origin = origin
        self._body = body
        self._steps: dict[int, tuple[str, bool]] = {}
        self._iterator: AsyncGenerator[AiRunEvent] | None = None
        self._last_failure: CorfedoError | None = None
        self._recovering_since = 0.0
        self.run_id = run
        self.conversation_id = conversation
        self.message_id = None
        self.profile_id = None
        self.sequence = after
        self.status = None
        self.outcome = None
        self.failure_category = None
        self.answer = None
        self.citations = None
        self.usage = None
        self.required_calls = []
        self.pending_calls = []
        self.tool_result_outcomes = None

    @property
    def steps(self) -> list[AiStepText]:
        """The provisional text of the root agent's steps as the events received so far state it."""
        return [
            AiStepText(step=step, text=text, committed=committed)
            for step, (text, committed) in sorted(self._steps.items())
        ]

    def __aiter__(self) -> AsyncIterator[AiRunEvent]:
        if self._iterator is not None:
            raise RuntimeError("An AI run stream is iterated once.")
        self._iterator = self._events()
        return self._iterator

    async def aclose(self) -> None:
        """Ends the subscription; the run continues."""
        if self._iterator is not None:
            await self._iterator.aclose()

    async def __aenter__(self) -> AiRunStream:
        return self

    async def __aexit__(
        self, kind: type[BaseException] | None, error: BaseException | None, traceback: TracebackType | None
    ) -> None:
        await self.aclose()

    async def _events(self) -> AsyncGenerator[AiRunEvent]:
        failures = 0
        while True:
            operation, response = await self._open_next()
            if response is None:
                failures += 1
                await self._retry(failures, None, operation)
                continue
            dropped: CorfedoError | None = None
            try:
                options = self._transport.options
                events = read_events(
                    response.aiter_raw(), options.maximum_response_bytes, self._timing.idle_timeout, operation
                )
                while True:
                    try:
                        sse = await anext(events, None)
                    except CorfedoError as error:
                        if error.failure is not CorfedoFailure.TRANSPORT_FAILURE:
                            raise
                        dropped = error
                        break
                    if sse is None:
                        break
                    item = _parse(sse.event, sse.data, operation)
                    if item is None:
                        continue
                    failures = 0
                    if isinstance(item, AiRunErrorEvent):
                        failure = _stream_failure(item, operation)
                        if not item.retryable:
                            raise failure
                        dropped = failure
                        break
                    if not self._apply(item, operation):
                        continue
                    yield item
                    if item.type in ("run.completed", "run.requires_action") or (
                        item.type == "run.snapshot" and item.status == "ended"
                    ):
                        return
            finally:
                await response.aclose()
            failures += 1
            await self._retry(failures, dropped, operation)

    async def _open_next(self) -> tuple[str, httpx2.Response | None]:
        """Opens the call's next connection: the request itself until it was answered, then a reattach to its run.

        A retryable failure to open returns no response.
        """
        method, body = "GET", None
        if self._origin is Origin.MESSAGE and self.run_id is None:
            method, path, operation, body = "POST", "api/v1/ai/messages", "sendAiMessage", self._body
        elif self._origin is Origin.TOOL_RESULTS and self.tool_result_outcomes is None:
            path = f"api/v1/ai/conversations/{self.conversation_id}/tool-results"
            method, operation, body = "POST", "submitAiToolResults", self._body
        else:
            path = f"api/v1/ai/runs/{self.run_id}/events" + ("" if self.sequence is None else f"?after={self.sequence}")
            operation = "streamAiRunEvents"
        try:
            return operation, await self._transport.open_events(method, path, operation, body)
        except CorfedoError as error:
            if retryable(error):
                self._last_failure = error
                return operation, None
            raise

    async def _retry(self, failures: int, dropped: CorfedoError | None, operation: str) -> None:
        failure = dropped or self._last_failure or CorfedoError(CorfedoFailure.TRANSPORT_FAILURE, operation)
        self._last_failure = None
        if failures == 1:
            self._recovering_since = time.monotonic()
        if not await back_off(self._timing, failure, failures, self._recovering_since):
            raise failure

    def _apply(self, item: AiRunEvent, operation: str) -> bool:
        """Applies an event to the call's state; false for an event already received on an earlier connection."""
        if self.run_id is None and item.type not in ("run.started", "tool_results.outcomes"):
            raise CorfedoError(CorfedoFailure.PROTOCOL_INCOMPATIBLE, operation)
        sequence: int | None = getattr(item, "sequence", None)
        if item.type in _JOURNALED and self.sequence is not None and sequence is not None and sequence <= self.sequence:
            return False
        match item.type:
            case "run.started":
                self._same(item.run_id, operation)
                self.conversation_id = item.conversation_id
                self.message_id = item.message_id
                self.profile_id = item.profile_id
            case "tool_results.outcomes":
                self._same(item.run_id, operation)
                self.tool_result_outcomes = item.outcomes
            case "run.snapshot":
                self._same(item.run_id, operation)
                self.sequence = item.sequence
                self.status = item.status
                self.pending_calls = item.pending_calls
                self._steps = {step.step: (step.text, step.committed) for step in item.steps}
                if item.status == "ended":
                    assert item.outcome is not None
                    self._end(item.outcome, item.failure_category, item.answer, item.citations, item.usage)
            case "run.status":
                self.sequence = item.sequence
                self.status = item.status
            case "text.delta":
                self.sequence = item.sequence
                known = self._steps.get(item.step, ("", False))[0]
                self._steps[item.step] = (known + item.text, False)
            case "text.discarded":
                self.sequence = item.sequence
                self._steps = {step: value for step, value in self._steps.items() if step < item.step}
            case "step.completed":
                self.sequence = item.sequence
                done = self._steps.get(item.step)
                if done is not None:
                    self._steps[item.step] = (done[0], True)
            case "run.requires_action":
                self.sequence = item.sequence
                self.status = "waitingForClient"
                self.pending_calls = item.calls
                if self._origin is not Origin.REATTACH:
                    self.required_calls = item.calls
            case "run.completed":
                self.sequence = item.sequence
                self._end(item.outcome, item.failure_category, item.answer, item.citations, item.usage)
            case "tool.started" | "tool.completed" | "tool.requested":
                self.sequence = item.sequence
            case "error":
                pass
        return True

    def _same(self, run: UUID, operation: str) -> None:
        if self.run_id is not None and self.run_id != run:
            raise CorfedoError(CorfedoFailure.PROTOCOL_INCOMPATIBLE, operation)
        self.run_id = run

    def _end(
        self,
        outcome: AiRunOutcome | str,
        failure_category: str | None,
        answer: JsonValue,
        citations: dict[str, AiCitation] | None,
        usage: AiUsage | None,
    ) -> None:
        self.status = "ended"
        self.outcome = outcome
        self.failure_category = failure_category
        self.answer = answer
        self.citations = citations
        self.usage = usage
        self.pending_calls = []


def _parse(name: str, data: str, operation: str) -> AiRunEvent | None:
    """An event whose name is unknown is skipped; a known event must be valid and carry its name as its type."""
    if name not in _VARIANTS:
        return None
    try:
        item = _EVENTS.validate_json(data)
        validate(item)
    except (ValidationError, InvariantError):
        raise CorfedoError(CorfedoFailure.PROTOCOL_INCOMPATIBLE, operation) from None
    if item.type != name:
        raise CorfedoError(CorfedoFailure.PROTOCOL_INCOMPATIBLE, operation)
    return item


def _stream_failure(error: AiRunErrorEvent, operation: str) -> CorfedoError:
    """Only the stream's public codes are exposed; its message text is never diagnostic output."""
    match error.code:
        case "permission_denied":
            return CorfedoError(CorfedoFailure.ACCESS_DENIED, operation, server_code=error.code)
        case "not_found":
            return CorfedoError(CorfedoFailure.REFERENCE_UNAVAILABLE, operation, server_code=error.code)
        case "credential_expired" | "unavailable" | "internal":
            return CorfedoError(CorfedoFailure.STREAM_FAILED, operation, server_code=error.code)
        case _:
            return CorfedoError(CorfedoFailure.STREAM_FAILED, operation)
