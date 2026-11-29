"""Typed failures of Corfedo operations."""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum
from typing import TYPE_CHECKING
from uuid import UUID

if TYPE_CHECKING:
    from .models import ApiSpendingLimit


class CorfedoFailure(StrEnum):
    """Failure categories of Corfedo operations."""

    AUTHENTICATION_REQUIRED = "AuthenticationRequired"
    REAUTHORIZATION_REQUIRED = "ReauthorizationRequired"
    CONNECTION_MISMATCH = "ConnectionMismatch"
    ACCESS_DENIED = "AccessDenied"
    INVALID_REQUEST = "InvalidRequest"
    REFERENCE_UNAVAILABLE = "ReferenceUnavailable"
    CONTINUATION_INVALID = "ContinuationInvalid"
    CONTINUATION_EXPIRED = "ContinuationExpired"
    RATE_LIMITED = "RateLimited"
    SERVICE_UNAVAILABLE = "ServiceUnavailable"
    TRANSPORT_FAILURE = "TransportFailure"
    DEADLINE_EXCEEDED = "DeadlineExceeded"
    PROTOCOL_INCOMPATIBLE = "ProtocolIncompatible"
    RESPONSE_TOO_LARGE = "ResponseTooLarge"
    REQUEST_TOO_LARGE = "RequestTooLarge"
    PAGINATION_LIMIT_REACHED = "PaginationLimitReached"
    CONFLICT = "Conflict"
    """The request conflicts with the conversation's or the workspace's current state; ``server_code`` names it:
    ``conversation_busy``, ``client_message_conflict``, ``other_source`` or ``profile_unavailable``."""
    SPENDING_LIMIT_REACHED = "SpendingLimitReached"
    """A monthly AI spending limit is reached; ``spending_limit`` says which and when it resets."""
    STREAM_FAILED = "StreamFailed"
    """An AI run's stream failed; ``server_code`` carries the stream's error code."""


class CorfedoError(Exception):
    """A failed Corfedo operation.

    The message is fixed text; server messages, request bodies and credentials are never included.
    """

    failure: CorfedoFailure
    operation_id: str
    status_code: int | None
    server_code: str | None
    """A recognized public error code returned by the server."""
    correlation_id: UUID | None
    retry_after: float | None
    """Seconds to wait before retrying, from Retry-After or the error body."""
    candidates: tuple[str, ...] | None
    """For ``ambiguous_repository``, the authorized canonical repository names the request may refer to.

    For ``repository_not_found``, readable repository names that contain the requested name's last segment, possibly
    none.
    """
    scope: str | None
    """For ``missing_scope``, the scope the credential lacks: sign in again with it, or use an API key that has it."""
    spending_limit: ApiSpendingLimit | None
    """For ``SpendingLimitReached``, the limit that is reached and when it resets."""

    def __init__(
        self,
        failure: CorfedoFailure,
        operation_id: str,
        *,
        status_code: int | None = None,
        server_code: str | None = None,
        correlation_id: UUID | None = None,
        retry_after: float | None = None,
        candidates: Sequence[str] | None = None,
        scope: str | None = None,
        spending_limit: ApiSpendingLimit | None = None,
    ) -> None:
        super().__init__(f"Corfedo operation failed: {failure.value}.")
        self.failure = failure
        self.operation_id = operation_id
        self.status_code = status_code
        self.server_code = server_code
        self.correlation_id = correlation_id
        self.retry_after = retry_after
        self.candidates = None if candidates is None else tuple(candidates)
        self.scope = scope
        self.spending_limit = spending_limit
