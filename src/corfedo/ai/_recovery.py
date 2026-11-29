"""Recovery inside one AI call: which failures are retried, backoff and the recovery budget."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass

from .._errors import CorfedoError, CorfedoFailure


def _retry_delay(failures: int) -> float:
    return min(8.0, 0.25 * 2 ** min(failures, 5))


@dataclass(frozen=True, slots=True)
class AiTiming:
    """Recovery and stream timing; tests shorten it."""

    idle_timeout: float = 30.0
    """Seconds without data, heartbeats included, after which a stream reconnects: twice the contract's 15-second
    heartbeat maximum."""
    recovery_budget: float = 30.0
    """Seconds recovery inside one call keeps retrying after its first consecutive failure."""
    retry_delay: Callable[[int], float] = _retry_delay
    """The delay in seconds before the given consecutive retry."""


_RETRYABLE = frozenset(
    {
        CorfedoFailure.TRANSPORT_FAILURE,
        CorfedoFailure.SERVICE_UNAVAILABLE,
        CorfedoFailure.DEADLINE_EXCEEDED,
        CorfedoFailure.RATE_LIMITED,
    }
)


def retryable(failure: CorfedoError) -> bool:
    """Failures recovery inside one AI call retries."""
    return failure.failure in _RETRYABLE


async def back_off(timing: AiTiming, failure: CorfedoError, failures: int, since: float) -> bool:
    """Waits before the next attempt of a recovery whose first failure was at ``since`` (a ``time.monotonic()``
    time); false once the recovery budget is spent or the server asks to wait beyond it."""
    remaining = timing.recovery_budget - (time.monotonic() - since)
    if remaining <= 0:
        return False
    delay = failure.retry_after if failure.retry_after is not None else min(timing.retry_delay(failures), remaining)
    if delay > remaining:
        return False
    if delay > 0:
        await asyncio.sleep(delay)
    return True
