"""Lazy API-key acquisition, connection verification, renewal and quarantine."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from uuid import UUID

import httpx2

from .._errors import CorfedoError, CorfedoFailure
from .._http.endpoint_policy import validate_base
from .._options import CorfedoClientOptions
from .api_key import CorfedoApiKey, private_jwk
from .binding import ConnectionBinding, Lease
from .connection import inspect, verified
from .discovery import discover
from .dpop import InMemoryProofKey
from .oauth import OAuthClient, TokenSet

_OPERATION = "authenticateApiKey"
_RENEWAL = timedelta(seconds=30)


class ApiKeyCredential:
    """Acquires DPoP-bound tokens for one API key.

    The first acquisition discovers issuer and resource, obtains a token with a client
    assertion and verifies the connection against the key file. Concurrent callers share
    one attempt; a failed or cancelled attempt caches nothing. Renewal keeps the pinned
    issuer and resource; a changed binding quarantines the credential.
    """

    def __init__(
        self,
        key: CorfedoApiKey,
        options: CorfedoClientOptions,
        http: httpx2.AsyncClient,
        oauth_transport: httpx2.AsyncBaseTransport | None = None,
    ) -> None:
        validate_base(key.api_base_uri)
        options.validate()
        self._key = key
        self._options = options
        self._http = http
        self._oauth_transport = oauth_transport
        self._proof_key = InMemoryProofKey()
        self._lock = asyncio.Lock()
        self._oauth: OAuthClient | None = None
        self._binding: ConnectionBinding | None = None
        self._tokens: TokenSet | None = None
        self._quarantined = False

    async def acquire(self) -> Lease:
        async with self._lock:
            if self._quarantined:
                raise CorfedoError(CorfedoFailure.REAUTHORIZATION_REQUIRED, _OPERATION)
            try:
                async with asyncio.timeout(self._options.request_timeout):
                    if self._binding is None:
                        await self._connect()
                    elif self._tokens is not None and self._tokens.expires_at <= datetime.now(UTC) + _RENEWAL:
                        await self._renew()
            except TimeoutError:
                raise CorfedoError(CorfedoFailure.DEADLINE_EXCEEDED, _OPERATION) from None
            assert self._binding is not None and self._tokens is not None
            return Lease(self._tokens.access_token, self._binding, self._tokens.expires_at, self._proof_key)

    async def _connect(self) -> None:
        key = self._key
        identity = await discover(key.api_base_uri, self._http, self._options.request_timeout)
        candidate = OAuthClient(
            identity.issuer,
            key.client_id,
            identity.resource,
            assertion_key=private_jwk(key),
            proof_key=self._proof_key,
            transport=self._oauth_transport,
        )
        try:
            acquired = await candidate.client_credentials()
            empty = UUID(int=0)
            provisional = ConnectionBinding(
                key.api_base_uri, identity.issuer, identity.resource, key.client_id, empty, empty, empty
            )
            info = await inspect(provisional, acquired, self._options, self._http)
            if (
                info.kind != "apiKey"
                or not info.dpop_bound
                or info.client_id != key.client_id
                or info.resource != identity.resource
                or info.client_connection_id != key.client_connection_id
                or info.tenant_id != key.tenant_id
                or info.actor_id != key.actor_id
            ):
                raise CorfedoError(CorfedoFailure.CONNECTION_MISMATCH, "getConnection")
            tokens = verified(acquired, info)
        except BaseException:
            await candidate.aclose()
            raise
        self._tokens = tokens
        self._binding = ConnectionBinding(
            key.api_base_uri,
            identity.issuer,
            identity.resource,
            key.client_id,
            info.tenant_id,
            info.actor_id,
            info.client_connection_id,
        )
        self._oauth = candidate

    async def _renew(self) -> None:
        assert self._oauth is not None and self._binding is not None
        replacement = await self._oauth.client_credentials()
        info = await inspect(self._binding, replacement, self._options, self._http)
        if not self._binding.matches(info):
            self._quarantined = True
            raise CorfedoError(CorfedoFailure.CONNECTION_MISMATCH, _OPERATION)
        self._tokens = verified(replacement, info)

    async def aclose(self) -> None:
        if self._oauth is not None:
            await self._oauth.aclose()
