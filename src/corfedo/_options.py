"""Client bounds."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CorfedoClientOptions:
    """Request deadline and body size bounds of a client."""

    request_timeout: float = 30.0
    """Seconds for one operation, including credential acquisition and body reading; at most 300."""
    maximum_request_bytes: int = 256 * 1024
    maximum_response_bytes: int = 16 * 1024 * 1024
    maximum_error_bytes: int = 64 * 1024

    def validate(self) -> None:
        if (
            not 0 < self.request_timeout <= 300
            or not 1 <= self.maximum_request_bytes <= 256 * 1024
            or not 1 <= self.maximum_response_bytes <= 64 * 1024 * 1024
            or not 1 <= self.maximum_error_bytes <= 64 * 1024
        ):
            raise ValueError("Client bounds are outside the supported range.")
