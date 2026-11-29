"""Scripted AI run streams for the chat models: each request receives the next scripted reply."""

from __future__ import annotations

import json
from typing import Any
from uuid import UUID

from corfedo import CorfedoClient

from ..client.fixtures import Script, scripted_client
from ..client.test_ai import CALL, CONVERSATION, PROFILE, RUN, USAGE, Reply, Sent, client, delta, event, snapshot

__all__ = ["CALL", "CONVERSATION", "PROFILE", "RUN", "delta", "snapshot"]

CORE_CALL = UUID("aaaaaaaa-0000-0000-0000-000000000007")

STARTED = event(
    "run.started",
    {
        "runId": str(RUN),
        "conversationId": str(CONVERSATION),
        "messageId": "aaaaaaaa-0000-0000-0000-000000000003",
        "profileId": str(PROFILE),
    },
)
CITATIONS = {
    "c1": {
        "kind": "file",
        "repository": {"id": "9007199254740993", "name": "github.com/a/b"},
        "revision": "r",
        "path": "p",
    }
}


def completed(sequence: int, answer: Any, outcome: str = "completed") -> str:
    data = {
        "sequence": str(sequence),
        "outcome": outcome,
        "failureCategory": "model" if answer is None else None,
        "answer": answer,
        "citations": CITATIONS,
        "usage": {**USAGE, "cachedInputTokens": "4"},
    }
    return event("run.completed", data, sequence)


def discarded(sequence: int, step: int) -> str:
    return event("text.discarded", {"sequence": str(sequence), "step": step}, sequence)


def step_completed(sequence: int, step: int) -> str:
    return event("step.completed", {"sequence": str(sequence), "step": step, "finish": "toolCalls"}, sequence)


def tool_started(sequence: int) -> str:
    data = {
        "sequence": str(sequence),
        "callId": str(CORE_CALL),
        "name": "search_code",
        "arguments": "{}",
        "subagent": False,
    }
    return event("tool.started", data, sequence)


def tool_completed(sequence: int) -> str:
    data = {"sequence": str(sequence), "callId": str(CORE_CALL), "subagent": False, "errorCode": None, "resultCount": 3}
    return event("tool.completed", data, sequence)


def requires_action(sequence: int) -> str:
    call = {
        "callId": str(CALL),
        "name": "read_local",
        "arguments": {"path": "a.txt"},
        "deadline": "2026-10-27T12:00:00Z",
    }
    return event("run.requires_action", {"sequence": str(sequence), "calls": [call]}, sequence)


OUTCOMES = event(
    "tool_results.outcomes", {"runId": str(RUN), "outcomes": [{"callId": str(CALL), "outcome": "accepted"}]}
)

# A turn that runs a core tool, streams a step and waits for the read_local client tool; then its continuation.
FIRST_TURN = (
    STARTED
    + tool_started(1)
    + tool_completed(2)
    + delta(3, 1, "Reading ")
    + delta(4, 1, "the file.")
    + step_completed(5, 1)
    + requires_action(6)
)
SECOND_TURN = (
    OUTCOMES
    + snapshot(6, "running", [{"step": 1, "text": "Reading the file.", "committed": True}])
    + delta(7, 2, "It says ")
    + delta(8, 2, "hello.")
    + completed(9, "It says hello.")
)


def ai_client(replies: list[Reply]) -> tuple[CorfedoClient, list[Sent]]:
    """A client whose AI requests receive the scripted replies in order, without retry delays."""
    corfedo = scripted_client(Script())
    corfedo.ai, requests = client(replies)
    return corfedo, requests


def body(sent: Sent) -> dict[str, Any]:
    return json.loads(sent.body)
