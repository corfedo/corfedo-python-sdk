"""Connection inspection that verifies acquired tokens against their binding."""

from __future__ import annotations

from datetime import UTC, datetime

import httpx2

from .._errors import CorfedoError, CorfedoFailure
from .._http.transport import ApiTransport
from .._options import CorfedoClientOptions
from ..models import ConnectionInfo
from .binding import ConnectionBinding, Lease
from .oauth import TokenSet


class _FixedCredential:
    def __init__(self, binding: ConnectionBinding, tokens: TokenSet) -> None:
        self._lease = Lease(tokens.access_token, binding, tokens.expires_at, tokens.proof_key)

    async def acquire(self) -> Lease:
        return self._lease


async def inspect(
    binding: ConnectionBinding, tokens: TokenSet, options: CorfedoClientOptions, http: httpx2.AsyncClient
) -> ConnectionInfo:
    """GET api/v1/connection with the tokens; DPoP binding must match the proof key."""
    transport = ApiTransport(binding.api_base_uri, _FixedCredential(binding, tokens), options, http)
    info = await transport.get("api/v1/connection", "getConnection", ConnectionInfo)
    if info.dpop_bound != (tokens.proof_key is not None):
        raise CorfedoError(CorfedoFailure.CONNECTION_MISMATCH, "getConnection")
    return info


def verified(tokens: TokenSet, info: ConnectionInfo) -> TokenSet:
    """Bounds token expiry by the server connection's expiry."""
    if info.expires_at <= datetime.now(UTC):
        raise CorfedoError(CorfedoFailure.AUTHENTICATION_REQUIRED, "getConnection")
    expires = min(tokens.expires_at, info.expires_at)
    return TokenSet(tokens.access_token, tokens.refresh_token, expires, tokens.proof_key)
