"""Credentials supplied or retained by the consumer."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from .._http.endpoint_policy import validate_base, validate_identity
from .binding import ConnectionBinding
from .dpop import ProofKey


@dataclass(frozen=True, slots=True, repr=False)
class CorfedoCredentials:
    """A verified human session. The SDK does not persist it; the consumer owns its storage."""

    binding: ConnectionBinding
    access_token: str
    expires_at: datetime
    refresh_token: str | None = None
    proof_key: ProofKey | None = field(default=None, compare=False)
    """The DPoP proof key the tokens are bound to; keep it with the session."""

    def __repr__(self) -> str:
        return "[credentials redacted]"

    __str__ = __repr__


def validate_session(credentials: CorfedoCredentials) -> None:
    """Requires a complete fixed session binding and an access token."""
    binding = credentials.binding
    validate_base(binding.api_base_uri)
    validate_identity(binding.issuer)
    validate_identity(binding.resource)
    if (
        not binding.client_id.strip()
        or 0 in (binding.tenant_id.int, binding.actor_id.int, binding.client_connection_id.int)
        or not credentials.access_token
        or credentials.expires_at.tzinfo is None
    ):
        raise ValueError("A complete fixed session binding is required.")
