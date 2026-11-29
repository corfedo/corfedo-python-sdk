"""Human sign-in, refresh and verification of consumer-held credentials."""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import inspect as inspection
import ipaddress
import secrets
import socket
import unicodedata
import webbrowser
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from types import NoneType
from urllib.parse import parse_qsl, urlsplit
from uuid import UUID

import httpx2

from .._errors import CorfedoError, CorfedoFailure
from .._http.endpoint_policy import validate_base
from .._http.transport import create_http_client
from .._options import CorfedoClientOptions
from .binding import ConnectionBinding
from .connection import inspect, verified
from .credentials import CorfedoCredentials, validate_session
from .discovery import AuthenticationDiscovery, discover
from .dpop import InMemoryProofKey, ProofKey
from .oauth import OAuthClient, TokenSet

DEFAULT_CLIENT_ID = "https://clients.corfedo.ai/sdk.json"
"""Corfedo SDK's Client ID Metadata Document URL, the default public client."""
DEFAULT_SCOPES = ("corfedo:repositories:code:read", "corfedo:repositories:dependencies:read", "offline_access")
# corfedo:repositories:security:read reads security findings, and corfedo:ai:invoke lets the application send messages
# to Corfedo's agent and spend the workspace's AI budget, so both are accepted only when requested. The saved-context
# scopes read contexts, manage the caller's own and manage the workspace's; they are also requested only when asked.
_ACCEPTED_SCOPES = (
    *DEFAULT_SCOPES,
    "corfedo:repositories:security:read",
    "corfedo:ai:invoke",
    "corfedo:tenant:contexts:read",
    "corfedo:tenant:contexts:write",
    "corfedo:tenant:workspace-contexts:write",
)
_SIGN_IN_SECONDS = 300.0
_EMPTY = UUID(int=0)
_CLOSED_PAGE = (
    b"<!doctype html><meta charset=utf-8><title>Corfedo</title><p>Sign-in is complete. You can close this window.</p>"
)

BrowserOpener = Callable[[str], Awaitable[None] | None]


def _system_browser(url: str) -> Awaitable[None]:
    async def open_url() -> None:
        if not await asyncio.to_thread(webbrowser.open, url):
            raise RuntimeError("No browser is available; supply open_browser.")

    return open_url()


@dataclass(frozen=True, slots=True)
class HumanAuthenticationOptions:
    """Sign-in settings. Only ``api_base_uri`` is required."""

    api_base_uri: str
    proof_key: ProofKey | None = field(default=None, compare=False)
    """DPoP key for the session; an in-memory key is created when absent."""
    client_id: str = DEFAULT_CLIENT_ID
    """OAuth client ID, normally a Client ID Metadata Document URL; the Corfedo SDK document by default."""
    tenant_id: UUID | None = None
    actor_id: UUID | None = None
    redirect_uri: str = "http://localhost/corfedo/callback"
    """Registered loopback callback, without a port. Sign-in adds an available dynamic port."""
    scopes: tuple[str, ...] = DEFAULT_SCOPES
    """Scopes from the default set, plus ``corfedo:ai:invoke`` to send messages to Corfedo's agent, which spends the
    workspace's AI budget; ``offline_access`` and at least one Corfedo scope are required."""
    open_browser: BrowserOpener | None = field(default=None, compare=False)
    """Opens the authorization URL; ``webbrowser.open`` when absent."""

    def validate(self) -> None:
        """Raises ``TypeError`` for a field of the wrong type and ``ValueError`` for an unsupported value."""
        for name, kind in _FIELD_TYPES.items():
            if not isinstance(getattr(self, name), kind):
                raise TypeError(f"HumanAuthenticationOptions.{name} has the wrong type.")
        if not all(isinstance(scope, str) for scope in self.scopes):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise TypeError("HumanAuthenticationOptions.scopes must contain only strings.")
        if self.open_browser is not None and not callable(self.open_browser):
            raise TypeError("HumanAuthenticationOptions.open_browser must be callable.")
        validate_base(self.api_base_uri)
        try:
            redirect = urlsplit(self.redirect_uri)
            port = redirect.port
        except ValueError:
            redirect, port = None, None
        if (
            (self.tenant_id is not None and self.tenant_id.int == 0)
            or (self.actor_id is not None and self.actor_id.int == 0)
            or not self.client_id.strip()
            or any(unicodedata.category(c) == "Cc" for c in self.client_id)
            or redirect is None
            or redirect.scheme != "http"
            or redirect.netloc != "localhost"
            or port is not None
            or redirect.path in ("", "/")
            or redirect.query
            or redirect.fragment
            or "%" in self.redirect_uri
            or "offline_access" not in self.scopes
            or len(self.scopes) < 2
            or any(scope not in _ACCEPTED_SCOPES for scope in self.scopes)
        ):
            raise ValueError("Specify valid optional identity constraints and the registered loopback callback path.")


_FIELD_TYPES: dict[str, type | tuple[type, ...]] = {
    "api_base_uri": str,
    "proof_key": (ProofKey, NoneType),
    "client_id": str,
    "tenant_id": (UUID, NoneType),
    "actor_id": (UUID, NoneType),
    "redirect_uri": str,
    "scopes": tuple,
}


class _Loopback:
    """A one-shot HTTP listener on every loopback address of ``localhost``, sharing one dynamic port.

    Only a GET of the callback path whose ``state`` matches completes it; other requests are
    answered and ignored.
    """

    def __init__(self, path: str) -> None:
        self._path = path
        self._servers: list[asyncio.Server] = []
        self._state: str | None = None
        self._result: asyncio.Future[dict[str, str]] = asyncio.get_running_loop().create_future()

    async def start(self) -> int:
        loop = asyncio.get_running_loop()
        try:
            infos = await loop.getaddrinfo("localhost", None, type=socket.SOCK_STREAM)
        except OSError:
            infos = []
        addresses = list(dict.fromkeys(str(info[4][0]) for info in infos))
        if not addresses or not all(ipaddress.ip_address(address.split("%")[0]).is_loopback for address in addresses):
            raise CorfedoError(CorfedoFailure.PROTOCOL_INCOMPATIBLE, "loopbackCallback")
        for _ in range(5):
            try:
                first = await asyncio.start_server(self._handle, addresses[0], 0, limit=8192)
                self._servers.append(first)
                port: int = first.sockets[0].getsockname()[1]
                for address in addresses[1:]:
                    self._servers.append(await asyncio.start_server(self._handle, address, port, limit=8192))
                return port
            except OSError:
                await self.close()
        raise CorfedoError(CorfedoFailure.TRANSPORT_FAILURE, "loopbackCallback")

    def expect(self, state: str) -> None:
        self._state = state

    async def result(self) -> dict[str, str]:
        return await asyncio.shield(self._result)

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        status, body = 404, b""
        try:
            async with asyncio.timeout(10):
                head = await reader.readuntil(b"\r\n\r\n")
            method, target, _ = head.split(b"\r\n", 1)[0].decode("ascii").split(" ")
            parts = urlsplit(target)
            if method == "GET" and parts.path == self._path:
                pairs = parse_qsl(parts.query, keep_blank_values=True, strict_parsing=bool(parts.query))
                parameters = dict(pairs)
                state = parameters.get("state", "")
                status = 400
                if (
                    len(parameters) == len(pairs)
                    and self._state is not None
                    and hmac.compare_digest(state.encode(), self._state.encode())
                    and not self._result.done()
                ):
                    self._result.set_result(parameters)
                    status, body = 200, _CLOSED_PAGE
        except (OSError, ValueError, UnicodeDecodeError, TimeoutError, asyncio.IncompleteReadError):
            status = 400
        except asyncio.LimitOverrunError:
            status = 431
        reason = {200: "OK", 400: "Bad Request", 404: "Not Found", 431: "Request Header Fields Too Large"}[status]
        with contextlib.suppress(OSError):
            writer.write(
                f"HTTP/1.1 {status} {reason}\r\nContent-Type: text/html; charset=utf-8\r\n"
                f"Content-Length: {len(body)}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n".encode("ascii")
                + body
            )
            await writer.drain()
            writer.close()

    async def close(self) -> None:
        servers, self._servers = self._servers, []
        for server in servers:
            server.close()
        for server in servers:
            await server.wait_closed()


async def _open(opener: BrowserOpener, url: str) -> None:
    result = opener(url)
    if inspection.isawaitable(result):
        await result


async def _sign_in(
    options: HumanAuthenticationOptions,
    client_options: CorfedoClientOptions | None,
    transport: httpx2.AsyncBaseTransport | None = None,
    deadline: float = _SIGN_IN_SECONDS,
) -> CorfedoCredentials:
    options.validate()
    bounds = client_options or CorfedoClientOptions()
    bounds.validate()
    proof_key = options.proof_key or InMemoryProofKey()
    path = urlsplit(options.redirect_uri).path
    http = create_http_client(transport)
    try:
        async with asyncio.timeout(deadline):
            identity = await discover(options.api_base_uri, http, bounds.request_timeout)
            client_id = options.client_id
            loopback = _Loopback(path)
            try:
                port = await loopback.start()
                oauth = OAuthClient(
                    identity.issuer,
                    client_id,
                    identity.resource,
                    proof_key=proof_key,
                    redirect_uri=f"http://localhost:{port}{path}",
                    transport=transport,
                )
                try:
                    verifier = secrets.token_urlsafe(48)
                    state = secrets.token_urlsafe(32)
                    url = await oauth.authorization_url(list(options.scopes), verifier, state)
                    loopback.expect(state)
                    await _open(options.open_browser or _system_browser, url)
                    tokens = await oauth.authorization_code(await loopback.result(), verifier)
                finally:
                    await oauth.aclose()
            finally:
                await loopback.close()
            provisional = ConnectionBinding(
                options.api_base_uri,
                identity.issuer,
                identity.resource,
                client_id,
                options.tenant_id or _EMPTY,
                _EMPTY,
                _EMPTY,
            )
            info = await inspect(provisional, tokens, bounds, http)
            if (
                (options.tenant_id is not None and info.tenant_id != options.tenant_id)
                or (options.actor_id is not None and info.actor_id != options.actor_id)
                or info.client_id != client_id
                or info.resource != identity.resource
            ):
                raise CorfedoError(CorfedoFailure.CONNECTION_MISMATCH, "signIn")
            tokens = verified(tokens, info)
    except TimeoutError:
        raise CorfedoError(CorfedoFailure.DEADLINE_EXCEEDED, "signIn") from None
    finally:
        await http.aclose()
    binding = replace(
        provisional, tenant_id=info.tenant_id, actor_id=info.actor_id, client_connection_id=info.client_connection_id
    )
    return CorfedoCredentials(binding, tokens.access_token, tokens.expires_at, tokens.refresh_token, proof_key)


async def _refresh(
    credentials: CorfedoCredentials,
    client_options: CorfedoClientOptions | None,
    transport: httpx2.AsyncBaseTransport | None = None,
) -> CorfedoCredentials:
    validate_session(credentials)
    if not credentials.refresh_token:
        raise CorfedoError(CorfedoFailure.REAUTHORIZATION_REQUIRED, "refresh")
    bounds = client_options or CorfedoClientOptions()
    bounds.validate()
    binding = credentials.binding
    oauth = OAuthClient(
        binding.issuer, binding.client_id, binding.resource, proof_key=credentials.proof_key, transport=transport
    )
    try:
        async with asyncio.timeout(bounds.request_timeout):
            tokens = await oauth.refresh(credentials.refresh_token)
    except TimeoutError:
        raise CorfedoError(CorfedoFailure.DEADLINE_EXCEEDED, "refresh") from None
    finally:
        await oauth.aclose()
    return replace(
        credentials, access_token=tokens.access_token, refresh_token=tokens.refresh_token, expires_at=tokens.expires_at
    )


async def _verify(
    credentials: CorfedoCredentials,
    client_options: CorfedoClientOptions | None,
    transport: httpx2.AsyncBaseTransport | None = None,
) -> CorfedoCredentials:
    validate_session(credentials)
    bounds = client_options or CorfedoClientOptions()
    bounds.validate()
    supplied = TokenSet(
        credentials.access_token, credentials.refresh_token, credentials.expires_at, credentials.proof_key
    )
    http = create_http_client(transport)
    try:
        info = await inspect(credentials.binding, supplied, bounds, http)
    finally:
        await http.aclose()
    if not credentials.binding.matches(info):
        raise CorfedoError(CorfedoFailure.CONNECTION_MISMATCH, "getConnection")
    return replace(credentials, expires_at=verified(supplied, info).expires_at)


class CorfedoAuthentication:
    """Discovery, human sign-in, refresh and verification. Nothing is persisted."""

    def __init__(self) -> None:
        raise TypeError("CorfedoAuthentication has only static methods.")

    @staticmethod
    async def discover(
        api_base_uri: str, client_options: CorfedoClientOptions | None = None
    ) -> AuthenticationDiscovery:
        """Discovers issuer and resource from the API, without credentials."""
        bounds = client_options or CorfedoClientOptions()
        bounds.validate()
        async with create_http_client(None) as http:
            return await discover(api_base_uri, http, bounds.request_timeout)

    @staticmethod
    async def sign_in(
        options: HumanAuthenticationOptions, client_options: CorfedoClientOptions | None = None
    ) -> CorfedoCredentials:
        """Signs in through the system browser and returns verified, DPoP-bound credentials.

        Uses the authorization code flow with PKCE (S256) and a loopback callback on
        ``localhost`` with a dynamic port, within five minutes. A refresh token is required.
        """
        return await _sign_in(options, client_options)

    @staticmethod
    async def refresh(
        credentials: CorfedoCredentials, client_options: CorfedoClientOptions | None = None
    ) -> CorfedoCredentials:
        """Performs one refresh and returns replacement credentials without API inspection.

        Retain the replacement before calling ``verify`` or opening a client; do not replay an
        ambiguous refresh.
        """
        return await _refresh(credentials, client_options)

    @staticmethod
    async def verify(
        credentials: CorfedoCredentials, client_options: CorfedoClientOptions | None = None
    ) -> CorfedoCredentials:
        """Verifies credentials against the server connection and bounds their expiry by it."""
        return await _verify(credentials, client_options)
