"""Server-sent event reader over a streamed response: event size bound, idle timeout and strict UTF-8."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass

import httpx2

from .._errors import CorfedoError, CorfedoFailure


@dataclass(frozen=True, slots=True)
class ServerSentEvent:
    event: str
    data: str


async def read_events(
    chunks: AsyncIterator[bytes], maximum_event_bytes: int, idle_timeout: float, operation: str
) -> AsyncIterator[ServerSentEvent]:
    """Yields the events of a ``text/event-stream`` body.

    Reading fails with ``TransportFailure`` when nothing arrives, heartbeats included, within ``idle_timeout``
    seconds or when the body breaks, and with ``ResponseTooLarge`` when one event, its comment lines included,
    exceeds ``maximum_event_bytes``.
    """
    line = bytearray()
    event_bytes = 0
    after_carriage_return = False
    event = ""
    data: list[str] | None = None
    while True:
        try:
            async with asyncio.timeout(idle_timeout):
                chunk = await anext(chunks, None)
        except (TimeoutError, httpx2.TransportError):
            raise CorfedoError(CorfedoFailure.TRANSPORT_FAILURE, operation) from None
        if chunk is None:
            return
        start = 0
        size = len(chunk)
        while start < size:
            end = _line_end(chunk, start)
            if end < 0:
                after_carriage_return = False
                line += chunk[start:]
                if event_bytes + len(line) > maximum_event_bytes:
                    raise CorfedoError(CorfedoFailure.RESPONSE_TOO_LARGE, operation)
                break
            terminator = chunk[end]
            # The LF of a CRLF split across chunks or directly after its CR ends no line.
            if terminator == 0x0A and after_carriage_return and end == start and not line:
                after_carriage_return = False
                start = end + 1
                continue
            after_carriage_return = terminator == 0x0D
            line += chunk[start:end]
            start = end + 1
            event_bytes += len(line)
            if event_bytes > maximum_event_bytes:
                raise CorfedoError(CorfedoFailure.RESPONSE_TOO_LARGE, operation)
            try:
                text = line.decode("utf-8")
            except UnicodeDecodeError:
                raise CorfedoError(CorfedoFailure.PROTOCOL_INCOMPATIBLE, operation) from None
            line.clear()
            if text == "":
                # A blank line ends an event; one without data is not dispatched.
                if data is not None:
                    yield ServerSentEvent(event or "message", "\n".join(data))
                event, data, event_bytes = "", None, 0
                continue
            if text.startswith(":"):
                continue
            field, colon, value = text.partition(":")
            if colon and value.startswith(" "):
                value = value[1:]
            if field == "event":
                event = value
            elif field == "data":
                if data is None:
                    data = []
                data.append(value)


def _line_end(chunk: bytes, start: int) -> int:
    lf = chunk.find(b"\n", start)
    cr = chunk.find(b"\r", start)
    if lf < 0:
        return cr
    if cr < 0:
        return lf
    return min(lf, cr)
