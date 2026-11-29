"""Typed failures of Corfedo chat models."""

from __future__ import annotations

from uuid import UUID

from ..models import AiRunOutcome


class CorfedoUnsupportedInputError(ValueError):
    """Code ``unsupported_input``: the call carries input a Corfedo chat model cannot send. Nothing was sent."""

    code = "unsupported_input"
    input: str
    """The input that is not supported, such as ``temperature`` or ``system message``."""

    def __init__(self, input: str, reason: str) -> None:
        super().__init__(f"unsupported_input: {input}: {reason}")
        self.input = input


class CorfedoOutputDiscardedError(Exception):
    """Text the streaming call already returned was discarded by the run, for example after a crash before its step
    committed. The run continues; its answer can be read with the run ID."""

    run_id: UUID
    conversation_id: UUID

    def __init__(self, run_id: UUID, conversation_id: UUID) -> None:
        super().__init__(
            f"Text already returned for run {run_id} was discarded. The run continues and its answer can be read."
        )
        self.run_id = run_id
        self.conversation_id = conversation_id


class CorfedoRunError(Exception):
    """The run ended without an answer: its outcome is a failure, a limit, an invalid structured answer or a
    cancellation."""

    run_id: UUID
    conversation_id: UUID
    outcome: AiRunOutcome | str
    failure_category: str | None

    def __init__(
        self, run_id: UUID, conversation_id: UUID, outcome: AiRunOutcome | str, failure_category: str | None
    ) -> None:
        suffix = "." if failure_category is None else f" ({failure_category})."
        super().__init__(f"Run {run_id} ended {outcome} without an answer{suffix}")
        self.run_id = run_id
        self.conversation_id = conversation_id
        self.outcome = outcome
        self.failure_category = failure_category
