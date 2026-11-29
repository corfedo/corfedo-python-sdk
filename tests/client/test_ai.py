"""AI runs against recorded event streams: recovery, snapshots, discarded text and client tool ownership."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Literal
from uuid import UUID

import httpx2
import pytest

from corfedo import CorfedoClientOptions, CorfedoError, CorfedoFailure
from corfedo._auth.binding import Lease
from corfedo._http.transport import ApiTransport, Credential, create_http_client
from corfedo.ai import AiOperations, AiRunStream
from corfedo.ai._event_stream import ServerSentEvent, read_events
from corfedo.ai._recovery import AiTiming
from corfedo.models import AiToolResult, SendAiMessage, SubmitAiToolResults

from .fixtures import BASE, BINDING, CORRELATION, FixedCredential

RUN = UUID("aaaaaaaa-0000-0000-0000-000000000001")
CONVERSATION = UUID("aaaaaaaa-0000-0000-0000-000000000002")
MESSAGE = UUID("aaaaaaaa-0000-0000-0000-000000000003")
PROFILE = UUID("aaaaaaaa-0000-0000-0000-000000000004")
CALL = UUID("aaaaaaaa-0000-0000-0000-000000000005")
ASK = SendAiMessage(
    client_message_id=UUID("aaaaaaaa-0000-0000-0000-000000000006"), text="How does shard selection work?"
)


def event(kind: str, data: dict[str, Any], identifier: int | None = None) -> str:
    line = "" if identifier is None else f"id: {identifier}\n"
    return f"event: {kind}\n{line}data: {json.dumps({'type': kind, **data})}\n\n"


STARTED = event(
    "run.started",
    {"runId": str(RUN), "conversationId": str(CONVERSATION), "messageId": str(MESSAGE), "profileId": str(PROFILE)},
)
USAGE = {
    "inputTokens": "10",
    "outputTokens": "5",
    "cachedInputTokens": "0",
    "modelCalls": 1,
    "cost": {"amount": 0.25, "currency": "USD", "reported": 0.25, "estimated": 0},
}
CITATIONS = {
    "c1": {
        "kind": "file",
        "repository": {"id": "7", "name": "github.com/corfedo/corfedo-search"},
        "revision": "abc1234",
        "path": "src/lib.rs",
    }
}
COMPLETED = event(
    "run.completed",
    {
        "sequence": "9",
        "outcome": "completed",
        "answer": "Shards are chosen by [rank](cite:c1).",
        "citations": CITATIONS,
        "usage": USAGE,
    },
    9,
)
TOOL_CALL = {
    "callId": str(CALL),
    "name": "read_local",
    "arguments": {"path": "a.txt"},
    "deadline": "2026-10-27T12:00:00Z",
}
REQUIRES = event("run.requires_action", {"sequence": "6", "calls": [TOOL_CALL]}, 6)


def delta(sequence: int, step: int, text: str) -> str:
    return event("text.delta", {"sequence": str(sequence), "step": step, "text": text}, sequence)


def status(sequence: int, value: str) -> str:
    return event("run.status", {"sequence": str(sequence), "status": value}, sequence)


def snapshot(
    sequence: int,
    value: str,
    steps: list[dict[str, Any]],
    extra: dict[str, Any] | None = None,
    pending: list[dict[str, Any]] | None = None,
) -> str:
    data = {
        "runId": str(RUN),
        "sequence": str(sequence),
        "status": value,
        "steps": steps,
        "pendingCalls": pending or [],
    }
    return event("run.snapshot", {**data, **(extra or {})}, sequence)


def stream_error(code: str, retryable: bool) -> str:
    return event("error", {"code": code, "message": "secret detail", "retryable": retryable})


class Body(httpx2.AsyncByteStream):
    """An event stream that ends, fails as a dropped connection, or never sends anything more."""

    def __init__(self, chunks: list[bytes], end: Literal["close", "drop", "hang"]) -> None:
        self._chunks = chunks
        self._end = end

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield chunk
        if self._end == "drop":
            raise httpx2.ReadError("terminated")
        if self._end == "hang":
            await asyncio.sleep(3600)


Reply = Callable[[], httpx2.Response]


def stream(text: str, end: Literal["close", "drop", "hang"] = "close") -> Reply:
    chunks = [text.encode()] if text else []
    return lambda: httpx2.Response(200, headers={"Content-Type": "text/event-stream"}, stream=Body(chunks, end))


def reply(body: Any, status_code: int = 200, headers: dict[str, str] | None = None) -> Reply:
    content = json.dumps(body).encode()
    merged = {"Content-Type": "application/json", **(headers or {})}
    return lambda: httpx2.Response(status_code, headers=merged, stream=httpx2.ByteStream(content))


def failure(code: str, status_code: int, **extra: Any) -> Reply:
    body = {"code": code, "message": "m", "correlationId": CORRELATION, **extra}
    return reply(body, status_code, {"X-Correlation-ID": CORRELATION})


def page(status_code: int, retry_after: int | None = None) -> Reply:
    headers = {"Content-Type": "text/html"}
    if retry_after is not None:
        headers["Retry-After"] = str(retry_after)
    return lambda: httpx2.Response(
        status_code, headers=headers, stream=httpx2.ByteStream(b"<html><body>502 Bad Gateway</body></html>")
    )


@dataclass(frozen=True)
class Sent:
    method: str
    path: str
    accept: str
    authorization: str
    body: str


def no_delay(_: int) -> float:
    return 0.0


def client(
    replies: list[Reply],
    credential: Credential | None = None,
    timing: AiTiming | None = None,
    **options: Any,
) -> tuple[AiOperations, list[Sent]]:
    """Each request receives the next scripted reply."""
    requests: list[Sent] = []

    async def handle(request: httpx2.Request) -> httpx2.Response:
        await request.aread()
        target = request.url.raw_path.decode()
        requests.append(
            Sent(
                request.method,
                target,
                request.headers.get("Accept", ""),
                request.headers.get("Authorization", ""),
                request.content.decode(),
            )
        )
        if len(requests) > len(replies):
            raise AssertionError(f"Unexpected request {request.url}")
        return replies[len(requests) - 1]()

    http = create_http_client(httpx2.MockTransport(handle))
    transport = ApiTransport(BASE, credential or FixedCredential(), CorfedoClientOptions(**options), http)
    return AiOperations(transport, timing or AiTiming(retry_delay=no_delay)), requests


async def read(run: AiRunStream) -> list[str]:
    return [item.type async for item in run]


async def raised(action: Any) -> CorfedoError:
    with pytest.raises(CorfedoError) as error:
        await action
    return error.value


async def test_streamed_message_yields_typed_events_and_takes_the_answer_from_run_completed() -> None:
    finish = event("step.completed", {"sequence": "4", "step": 1, "finish": "stop"}, 4)
    text = f"{STARTED}: heartbeat\n\n{status(1, 'running')}{delta(2, 1, 'Shards ')}{delta(3, 1, 'are ranked')}"
    ai, requests = client([stream(text + event("step.future", {}) + finish + COMPLETED)])
    run = ai.stream(ASK)
    assert await read(run) == [
        "run.started",
        "run.status",
        "text.delta",
        "text.delta",
        "step.completed",
        "run.completed",
    ]
    assert [(r.method, r.path, r.accept) for r in requests] == [("POST", "/api/v1/ai/messages", "text/event-stream")]
    body = json.loads(requests[0].body)
    assert body["stream"] is True and body["clientMessageId"] == str(ASK.client_message_id)
    assert (run.run_id, run.conversation_id, run.message_id, run.profile_id) == (RUN, CONVERSATION, MESSAGE, PROFILE)
    assert (run.status, run.outcome, run.sequence) == ("ended", "completed", 9)
    assert run.answer == "Shards are chosen by [rank](cite:c1)."
    assert (
        run.citations is not None and (repository := run.citations["c1"].repository) is not None and repository.id == 7
    )
    assert run.usage is not None and (run.usage.cost.reported, run.usage.cost.estimated) == (0.25, 0.0)
    assert [(s.step, s.text, s.committed) for s in run.steps] == [(1, "Shards are ranked", True)]
    with pytest.raises(RuntimeError):
        run.__aiter__()


async def test_lost_start_is_sent_again_and_a_dropped_stream_reattaches_after_its_last_sequence() -> None:
    ai, requests = client(
        [
            stream("", "drop"),
            stream(STARTED + delta(1, 1, "Shards "), "drop"),
            failure("unavailable", 503),
            stream(delta(1, 1, "Shards ") + delta(2, 1, "are ranked") + COMPLETED),
        ]
    )
    run = ai.stream(ASK)
    assert await read(run) == ["run.started", "text.delta", "text.delta", "run.completed"]
    assert [r.path for r in requests] == [
        "/api/v1/ai/messages",
        "/api/v1/ai/messages",
        f"/api/v1/ai/runs/{RUN}/events?after=1",
        f"/api/v1/ai/runs/{RUN}/events?after=1",
    ]
    assert requests[1].body == requests[0].body
    assert [s.text for s in run.steps] == ["Shards are ranked"]


async def test_snapshot_replaces_the_text_after_a_reset_and_a_terminal_snapshot_ends_the_call() -> None:
    discarded = event("text.discarded", {"sequence": "3", "step": 2}, 3)
    terminal = {"outcome": "completedTruncated", "answer": "Shards are", "citations": {}, "usage": USAGE}
    ai, requests = client(
        [
            stream(
                STARTED
                + delta(1, 1, "Shards ")
                + delta(2, 2, "draft")
                + discarded
                + stream_error("credential_expired", True)
            ),
            stream(snapshot(20, "ended", [{"step": 1, "text": "Shards are", "committed": True}], terminal)),
        ]
    )
    run = ai.stream(ASK)
    assert await read(run) == ["run.started", "text.delta", "text.delta", "text.discarded", "run.snapshot"]
    assert requests[1].path == f"/api/v1/ai/runs/{RUN}/events?after=3"
    assert (run.status, run.outcome, run.answer) == ("ended", "completedTruncated", "Shards are")
    assert [s.text for s in run.steps] == ["Shards are"]


async def test_discard_voids_the_step_and_later_steps() -> None:
    ai, _ = client(
        [
            stream(
                STARTED
                + delta(1, 1, "kept")
                + event("step.completed", {"sequence": "2", "step": 1, "finish": "toolCalls"}, 2)
                + delta(3, 2, "draft")
                + delta(4, 3, "later")
                + event("text.discarded", {"sequence": "5", "step": 2}, 5)
                + COMPLETED
            )
        ]
    )
    run = ai.stream(ASK)
    await read(run)
    assert [(s.step, s.text, s.committed) for s in run.steps] == [(1, "kept", True)]


async def test_message_call_owns_its_tool_calls_while_a_reattach_only_observes_them() -> None:
    ai, requests = client(
        [
            stream(STARTED + status(5, "waitingForClient") + REQUIRES),
            stream(snapshot(6, "waitingForClient", [], pending=[TOOL_CALL]) + REQUIRES),
        ]
    )
    send = ai.stream(ASK)
    await read(send)
    assert [(c.call_id, c.name, c.arguments) for c in send.required_calls] == [(CALL, "read_local", {"path": "a.txt"})]
    assert send.status == "waitingForClient"

    observer = ai.reattach(RUN)
    await read(observer)
    assert observer.required_calls == []
    assert [c.call_id for c in observer.pending_calls] == [CALL]
    assert requests[1].path == f"/api/v1/ai/runs/{RUN}/events"


async def test_turn_calls_are_returned_once_when_a_reattach_of_the_same_call_delivers_them() -> None:
    requested = event("tool.requested", {"sequence": "5", **TOOL_CALL}, 5)
    ai, requests = client([stream(STARTED + status(5, "waitingForClient"), "drop"), stream(requested + REQUIRES)])
    run = ai.stream(ASK)
    assert await read(run) == ["run.started", "run.status", "run.requires_action"]
    assert requests[1].path == f"/api/v1/ai/runs/{RUN}/events?after=5"
    assert [c.call_id for c in run.required_calls] == [CALL]


async def test_tool_result_outcomes_stream_then_the_call_reattaches_from_a_snapshot() -> None:
    outcomes = event(
        "tool_results.outcomes", {"runId": str(RUN), "outcomes": [{"callId": str(CALL), "outcome": "accepted"}]}
    )
    ai, requests = client(
        [
            stream(outcomes, "drop"),
            stream(
                snapshot(6, "running", [{"step": 1, "text": "Reading", "committed": True}])
                + delta(7, 2, "Done")
                + COMPLETED
            ),
        ]
    )
    results = SubmitAiToolResults(results=[AiToolResult(call_id=CALL, output={"text": "hi"})])
    run = ai.stream_tool_results(CONVERSATION, results)
    await read(run)
    assert requests[0].path == f"/api/v1/ai/conversations/{CONVERSATION}/tool-results"
    assert json.loads(requests[0].body) == {
        "results": [{"callId": str(CALL), "output": {"text": "hi"}}],
        "stream": True,
    }
    assert requests[1].path == f"/api/v1/ai/runs/{RUN}/events"
    assert run.tool_result_outcomes is not None
    assert [(o.call_id, o.outcome) for o in run.tool_result_outcomes] == [(CALL, "accepted")]
    assert (run.run_id, run.conversation_id, run.outcome) == (RUN, CONVERSATION, "completed")
    assert [s.text for s in run.steps] == ["Reading", "Done"]


async def test_idle_stream_reconnects_and_failures_without_progress_end_after_the_recovery_budget() -> None:
    ai, requests = client(
        [stream(STARTED + delta(1, 1, "a"), "hang"), stream(COMPLETED)],
        timing=AiTiming(idle_timeout=0.05, retry_delay=no_delay),
    )
    run = ai.stream(ASK)
    await read(run)
    assert requests[1].path == f"/api/v1/ai/runs/{RUN}/events?after=1"
    assert run.outcome == "completed"

    ai, requests = client([stream("", "drop")] * 100, timing=AiTiming(recovery_budget=0.15, retry_delay=lambda _: 0.02))
    started = time.monotonic()
    error = await raised(read(ai.stream(ASK)))
    assert error.failure is CorfedoFailure.TRANSPORT_FAILURE
    assert time.monotonic() - started >= 0.14
    assert 2 <= len(requests) < 100


async def test_proxy_error_pages_are_retried_and_a_longer_retry_after_ends_the_call() -> None:
    ai, requests = client(
        [
            stream(STARTED + delta(1, 1, "Shards "), "drop"),
            page(502),
            page(503),
            page(504),
            stream(delta(2, 1, "are ranked") + COMPLETED),
        ]
    )
    run = ai.stream(ASK)
    await read(run)
    assert run.outcome == "completed"
    assert len(requests) == 5

    ai, requests = client([page(502, 60)])
    error = await raised(ai.send(ASK))
    assert (error.failure, error.server_code, error.retry_after) == (CorfedoFailure.SERVICE_UNAVAILABLE, None, 60.0)
    assert len(requests) == 1


async def test_stream_errors_oversized_events_and_events_before_the_start_fail_with_typed_failures() -> None:
    ai, _ = client([stream(STARTED + stream_error("permission_denied", False))])
    denied = await raised(read(ai.stream(ASK)))
    assert (denied.failure, denied.server_code) == (CorfedoFailure.ACCESS_DENIED, "permission_denied")
    assert "secret" not in str(denied)

    ai, _ = client([stream(STARTED + delta(1, 1, "x" * 2048))], maximum_response_bytes=1024)
    assert (await raised(read(ai.stream(ASK)))).failure is CorfedoFailure.RESPONSE_TOO_LARGE

    ai, _ = client([stream(delta(1, 1, "x"))])
    assert (await raised(read(ai.stream(ASK)))).failure is CorfedoFailure.PROTOCOL_INCOMPATIBLE

    ai, _ = client([stream(STARTED + 'event: text.delta\ndata: {"type":"run.status"}\n\n')])
    assert (await raised(read(ai.stream(ASK)))).failure is CorfedoFailure.PROTOCOL_INCOMPATIBLE


async def test_start_refusals_keep_their_code_scope_and_spending_limit() -> None:
    ai, requests = client(
        [
            failure("missing_scope", 403, scope="corfedo:ai:invoke"),
            failure("conversation_busy", 409),
            failure("limit_exceeded", 409, limit={"scope": "tenant", "resetsAt": "2026-11-01T00:00:00Z"}),
        ]
    )
    scope = await raised(read(ai.stream(ASK)))
    assert (scope.failure, scope.server_code, scope.scope) == (
        CorfedoFailure.ACCESS_DENIED,
        "missing_scope",
        "corfedo:ai:invoke",
    )
    busy = await raised(ai.send(ASK))
    assert (busy.failure, busy.server_code) == (CorfedoFailure.CONFLICT, "conversation_busy")
    limit = await raised(ai.send(ASK))
    assert limit.failure is CorfedoFailure.SPENDING_LIMIT_REACHED
    assert limit.spending_limit is not None and limit.spending_limit.scope == "tenant"
    assert len(requests) == 3


async def test_lost_waiting_request_is_sent_again_and_returns_the_run_result() -> None:
    result = {
        "runId": str(RUN),
        "conversationId": str(CONVERSATION),
        "messageId": str(MESSAGE),
        "status": "waitingForClient",
        "requiredCalls": [TOOL_CALL],
        "sequence": "6",
    }
    ai, requests = client([failure("unavailable", 503), reply(result)])
    waited = await ai.send(ASK.model_copy(update={"stream": True}))
    assert (waited.status, waited.required_calls[0].call_id, waited.sequence) == ("waitingForClient", CALL, 6)
    assert requests[1].body == requests[0].body
    assert "stream" not in requests[1].body
    assert requests[1].accept == "application/json"


async def test_message_without_a_client_message_id_gets_one_per_call_that_its_resends_keep() -> None:
    result: dict[str, Any] = {
        "runId": str(RUN),
        "conversationId": str(CONVERSATION),
        "messageId": str(MESSAGE),
        "status": "ended",
        "outcome": "completed",
        "answer": "a",
        "requiredCalls": [],
        "sequence": "9",
    }
    ai, requests = client([stream("", "drop"), stream(STARTED + COMPLETED), failure("unavailable", 503), reply(result)])
    message = SendAiMessage(text="q")
    await read(ai.stream(message))
    await ai.send(message)
    ids = [UUID(json.loads(r.body)["clientMessageId"]) for r in requests]
    assert (ids[0], ids[2]) == (ids[1], ids[3])
    assert ids[0] != ids[2]
    assert message.client_message_id is None


async def test_expired_credential_is_renewed_and_the_call_reattaches() -> None:
    class Renewing:
        def __init__(self) -> None:
            self.count = 0

        async def acquire(self) -> Lease:
            self.count += 1
            return Lease(f"token-{self.count}", BINDING, datetime.now(UTC) + timedelta(hours=1), None)

    ai, requests = client(
        [
            stream(STARTED + delta(1, 1, "a") + stream_error("credential_expired", True)),
            stream(delta(2, 1, "b") + COMPLETED),
        ],
        Renewing(),
    )
    run = ai.stream(ASK)
    await read(run)
    assert [(r.path, r.authorization) for r in requests] == [
        ("/api/v1/ai/messages", "Bearer token-1"),
        (f"/api/v1/ai/runs/{RUN}/events?after=1", "Bearer token-2"),
    ]
    assert [s.text for s in run.steps] == ["ab"]


async def test_run_profile_and_conversation_operations_use_their_routes() -> None:
    conversation: dict[str, Any] = {
        "conversationId": str(CONVERSATION),
        "title": "t",
        "createdAt": "2026-10-27T10:00:00Z",
        "lastActivityAt": "2026-10-27T10:00:00Z",
        "running": False,
        "messages": [],
    }
    profile = {
        "profileId": str(PROFILE),
        "name": "Default",
        "description": "",
        "model": "m",
        "default": True,
        "usable": True,
    }
    ai, requests = client(
        [
            reply(
                {
                    "type": "run.snapshot",
                    "runId": str(RUN),
                    "sequence": "6",
                    "status": "running",
                    "steps": [],
                    "pendingCalls": [],
                }
            ),
            reply({"outcome": "requested"}),
            reply({"profiles": [profile]}),
            reply({"conversations": [], "nextCursor": "n"}),
            reply(conversation),
            lambda: httpx2.Response(204),
        ]
    )
    assert (await ai.get_run(RUN)).sequence == 6
    assert (await ai.cancel(RUN)).outcome == "requested"
    assert (await ai.list_profiles()).profiles[0].default is True
    assert (await ai.list_conversations(limit=10, cursor="a b")).next_cursor == "n"
    assert (await ai.get_conversation(CONVERSATION, limit=5, before_ordinal=9)).title == "t"
    await ai.delete_conversation(CONVERSATION)
    assert [(r.method, r.path) for r in requests] == [
        ("GET", f"/api/v1/ai/runs/{RUN}"),
        ("POST", f"/api/v1/ai/runs/{RUN}/cancel"),
        ("GET", "/api/v1/ai/profiles"),
        ("GET", "/api/v1/ai/conversations?limit=10&cursor=a%20b"),
        ("GET", f"/api/v1/ai/conversations/{CONVERSATION}?limit=5&beforeOrdinal=9"),
        ("DELETE", f"/api/v1/ai/conversations/{CONVERSATION}"),
    ]
    assert requests[1].body == ""


async def test_requests_outside_the_server_bounds_are_rejected_before_sending() -> None:
    ai, requests = client([])

    def invalid(action: Callable[[], object]) -> CorfedoFailure:
        with pytest.raises(CorfedoError) as error:
            action()
        return error.value.failure

    large = SubmitAiToolResults(results=[AiToolResult(call_id=CALL, output="x" * 64 * 1024)])
    empty = SubmitAiToolResults(results=[AiToolResult(call_id=CALL)])
    assert invalid(lambda: ai.stream_tool_results(CONVERSATION, large)) is CorfedoFailure.INVALID_REQUEST
    assert invalid(lambda: ai.stream_tool_results(CONVERSATION, empty)) is CorfedoFailure.INVALID_REQUEST
    assert invalid(lambda: ai.stream(ASK.model_copy(update={"text": " "}))) is CorfedoFailure.INVALID_REQUEST
    # The server counts UTF-16 code units: 50,001 characters outside the BMP exceed 100,000.
    assert invalid(lambda: ai.stream(ASK.model_copy(update={"text": "😀" * 50_001}))) is CorfedoFailure.INVALID_REQUEST
    empty_id = ASK.model_copy(update={"client_message_id": UUID(int=0)})
    assert (await raised(ai.send(empty_id))).failure is CorfedoFailure.INVALID_REQUEST
    with pytest.raises(TypeError):
        ai.reattach("run")  # pyright: ignore[reportArgumentType]
    assert requests == []


async def test_cancelling_the_reading_task_ends_the_subscription() -> None:
    ai, _ = client([stream(STARTED + delta(1, 1, "a"), "hang")])
    seen: list[str] = []
    delivered = asyncio.Event()

    async def consume() -> None:
        async with ai.stream(ASK) as run:
            async for item in run:
                seen.append(item.type)
                if item.type == "text.delta":
                    delivered.set()

    task = asyncio.create_task(consume())
    await delivered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert seen == ["run.started", "text.delta"]


async def test_events_are_read_across_chunk_boundaries_with_any_line_ending() -> None:
    text = "event: a\r\ndata: 1\r\ndata:2\r\n\r\n: comment\rid: 3\revent: b\rdata: ü\r\revent: c\n\ndata: x\n\n"

    async def bytewise() -> AsyncIterator[bytes]:
        # One byte per chunk splits CRLF pairs and multi-byte characters.
        for byte in text.encode():
            yield bytes([byte])

    events = [item async for item in read_events(bytewise(), 1024, 1.0, "test")]
    assert events == [ServerSentEvent("a", "1\n2"), ServerSentEvent("b", "ü"), ServerSentEvent("message", "x")]
