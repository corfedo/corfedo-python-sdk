"""Human-session verification and consumer-owned renewal."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import httpx2

from .._errors import CorfedoError, CorfedoFailure
from .._options import CorfedoClientOptions
from .binding import Lease
from .connection import inspect, verified
from .credentials import CorfedoCredentials, validate_session
from .oauth import TokenSet

CorfedoSessionRenewal = Callable[[CorfedoCredentials], Awaitable[CorfedoCredentials]]
"""Replaces a human session's credentials shortly before its access token expires.

It receives the credentials the client uses now. The consumer owns the session: under its own lock it
returns a replacement another process already stored, or refreshes with ``CorfedoAuthentication.refresh``,
stores the replacement and returns it. A refresh rotates the refresh token, so an interrupted one must not
be repeated blindly. The client invokes it once at a time; if it raises, the client fails that and every
later operation with ``ReauthorizationRequired`` whose ``__cause__`` is the raised exception.
"""

_RENEWAL = timedelta(seconds=30)


class SessionCredential:
    """Verifies a supplied session on first use and pins its binding.

    Without a renewal callback the session ends at the access token's expiry. A failed renewal fails the
    client, so no retry replays a refresh whose outcome is unknown.
    """

    def __init__(
        self,
        session: CorfedoCredentials,
        options: CorfedoClientOptions,
        http: httpx2.AsyncClient,
        renew: CorfedoSessionRenewal | None = None,
    ) -> None:
        validate_session(session)
        options.validate()
        self._session = session
        self._options = options
        self._http = http
        self._renew = renew
        self._lock = asyncio.Lock()
        self._tokens: TokenSet | None = None
        self._failure: CorfedoError | None = None

    async def acquire(self) -> Lease:
        async with self._lock:
            if self._failure is not None:
                raise self._failure
            expires = self._tokens.expires_at if self._tokens is not None else self._session.expires_at
            if self._renew is not None and expires <= datetime.now(UTC) + _RENEWAL:
                await self._renew_session()
            elif self._tokens is None:
                self._tokens = await self._verify(self._session)
            tokens = self._tokens
            assert tokens is not None
            if tokens.expires_at <= datetime.now(UTC):
                raise CorfedoError(CorfedoFailure.AUTHENTICATION_REQUIRED, "getConnection")
            return Lease(tokens.access_token, self._session.binding, tokens.expires_at, self._session.proof_key)

    async def _renew_session(self) -> None:
        assert self._renew is not None
        tokens = self._tokens
        current = (
            self._session
            if tokens is None
            else replace(self._session, access_token=tokens.access_token, expires_at=tokens.expires_at)
        )
        try:
            replacement = await self._renew(current)
            if not isinstance(replacement, CorfedoCredentials):  # pyright: ignore[reportUnnecessaryIsInstance]
                raise TypeError("A session renewal returns CorfedoCredentials.")
            validate_session(replacement)
        except Exception as error:
            self._failure = CorfedoError(CorfedoFailure.REAUTHORIZATION_REQUIRED, "renewSession")
            raise self._failure from error
        if replacement.binding != self._session.binding:
            self._failure = CorfedoError(CorfedoFailure.CONNECTION_MISMATCH, "renewSession")
            raise self._failure
        # A verification that fails transiently is repeated on the next acquisition without renewing again.
        self._session, self._tokens = replacement, None
        self._tokens = await self._verify(replacement)

    async def _verify(self, session: CorfedoCredentials) -> TokenSet:
        supplied = TokenSet(session.access_token, session.refresh_token, session.expires_at, session.proof_key)
        info = await inspect(session.binding, supplied, self._options, self._http)
        if not session.binding.matches(info):
            self._failure = CorfedoError(CorfedoFailure.CONNECTION_MISMATCH, "getConnection")
            raise self._failure
        return verified(supplied, info)
