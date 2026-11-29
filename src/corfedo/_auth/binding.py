"""Fixed connection bindings and credential leases."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from uuid import UUID

from ..models import ConnectionInfo
from .dpop import ProofKey


@dataclass(frozen=True, slots=True)
class ConnectionBinding:
    """The API deployment, identities and connection a credential is fixed to."""

    api_base_uri: str
    issuer: str
    resource: str
    client_id: str
    tenant_id: UUID
    actor_id: UUID
    client_connection_id: UUID

    def matches(self, info: ConnectionInfo) -> bool:
        return (
            info.tenant_id == self.tenant_id
            and info.actor_id == self.actor_id
            and info.client_connection_id == self.client_connection_id
            and info.client_id == self.client_id
            and info.resource == self.resource
        )


@dataclass(frozen=True, slots=True, repr=False)
class Lease:
    """An access token for one request, with its pinned binding."""

    token: str
    binding: ConnectionBinding
    expires_at: datetime
    proof_key: ProofKey | None

    def __repr__(self) -> str:
        return "[credential redacted]"
