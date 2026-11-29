"""Safe tool failures."""

from __future__ import annotations

from collections.abc import Sequence
from uuid import UUID

from .._errors import CorfedoError, CorfedoFailure

_GUIDANCE = {
    CorfedoFailure.AUTHENTICATION_REQUIRED: "The consumer must reopen a verified client with valid credentials.",
    CorfedoFailure.REAUTHORIZATION_REQUIRED: "The consumer must reopen a verified client with valid credentials.",
    CorfedoFailure.CONNECTION_MISMATCH: "The consumer must reopen a verified client with valid credentials.",
    CorfedoFailure.ACCESS_DENIED: "The requested scope is not authorized.",
    CorfedoFailure.CONTINUATION_EXPIRED: "Restart the traversal; repeat identical arguments when continuing.",
    CorfedoFailure.CONTINUATION_INVALID: "Restart the traversal; repeat identical arguments when continuing.",
    CorfedoFailure.REFERENCE_UNAVAILABLE: (
        "The addressed resource is unavailable; use a repo and path returned by a current search or listing."
    ),
    CorfedoFailure.INVALID_REQUEST: "Check the tool arguments and their documented bounds.",
    CorfedoFailure.RATE_LIMITED: "Retry only after the indicated delay.",
}
_SERVER_GUIDANCE = {
    "repository_not_found": (
        "No repository with this name is available; use a name from list_repositories or a search result."
    ),
    "ambiguous_repository": "Several repositories have this name; use one of the canonical names.",
}
_CANDIDATE_GUIDANCE = (
    "No repository with this name is available; use one of the candidate names if it is the intended repository, "
    "or a name from list_repositories or a search result."
)
_DEFAULT_GUIDANCE = "The read did not complete. The consumer may retry or investigate using the correlation ID."
# Failures the model cannot work around: the application must restore credentials or update the SDK.
_CONSUMER_FAILURES = frozenset(
    {
        CorfedoFailure.AUTHENTICATION_REQUIRED,
        CorfedoFailure.REAUTHORIZATION_REQUIRED,
        CorfedoFailure.CONNECTION_MISMATCH,
        CorfedoFailure.PROTOCOL_INCOMPATIBLE,
    }
)


def _seconds(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else repr(float(value))


class CorfedoToolError(Exception):
    """A safe tool failure for the model.

    The message is ``"<code>: <guidance>"`` with optional candidates, correlation ID and retry
    delay. It never contains arguments, credentials, raw response bodies or inner exceptions.
    """

    code: str
    guidance: str
    correlation_id: UUID | None
    retry_after: float | None
    """Seconds to wait before retrying."""
    candidates: tuple[str, ...] | None
    """For ``ambiguous_repository``, the canonical repository names the repo argument may refer to; for
    ``repository_not_found``, readable repository names that contain its last segment, possibly none."""
    requires_consumer: bool
    """The application must act (credentials or protocol); the model cannot work around the failure.

    Framework adapters let these failures end the agent run where the framework allows it and
    report all others to the model.
    """

    def __init__(
        self,
        code: str,
        guidance: str,
        *,
        correlation_id: UUID | None = None,
        retry_after: float | None = None,
        candidates: Sequence[str] | None = None,
        requires_consumer: bool = False,
    ) -> None:
        message = f"{code}: {guidance}"
        if candidates:
            message += f" Candidates: {', '.join(candidates)}."
        if correlation_id is not None:
            message += f" Correlation: {correlation_id}."
        if retry_after is not None:
            message += f" Retry after {_seconds(retry_after)} seconds."
        super().__init__(message)
        self.code = code
        self.guidance = guidance
        self.correlation_id = correlation_id
        self.retry_after = retry_after
        self.candidates = None if candidates is None else tuple(candidates)
        self.requires_consumer = requires_consumer

    @classmethod
    def from_error(cls, error: CorfedoError) -> CorfedoToolError:
        """Maps an SDK failure to its code and fixed guidance."""
        if error.server_code == "repository_not_found" and error.candidates:
            guidance = _CANDIDATE_GUIDANCE
        else:
            guidance = _SERVER_GUIDANCE.get(error.server_code or "") or _GUIDANCE.get(error.failure, _DEFAULT_GUIDANCE)
        return cls(
            error.server_code or error.failure.value,
            guidance,
            correlation_id=error.correlation_id,
            retry_after=error.retry_after,
            candidates=error.candidates,
            requires_consumer=error.failure in _CONSUMER_FAILURES,
        )


def invalid(guidance: str) -> CorfedoToolError:
    return CorfedoToolError("InvalidArguments", guidance)
