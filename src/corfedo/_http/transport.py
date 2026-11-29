"""Bounded API transport: fixed base URL, credential leases, typed failures and no retries."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from http.cookiejar import CookieJar, DefaultCookiePolicy
from typing import NamedTuple, Protocol, TypeVar
from uuid import UUID

import httpx2
from pydantic import ValidationError

from .._auth.binding import ConnectionBinding, Lease
from .._auth.dpop import create_proof
from .._errors import CorfedoError, CorfedoFailure
from .._options import CorfedoClientOptions
from .._validation import InvariantError
from ..models import ApiFailure, ApiModel
from ..wire import read_json, write_json
from .endpoint_policy import validate_base

T = TypeVar("T", bound=ApiModel)

_GUID = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
_TOKEN = re.compile(r"[\x21-\x7e]+")
_DIGITS = re.compile(r"[0-9]+")
_MAXIMUM_RETRY_SECONDS = 86400.0

_FAILURES: dict[tuple[int, str], CorfedoFailure] = {
    (401, "unauthenticated"): CorfedoFailure.AUTHENTICATION_REQUIRED,
    (403, "permission_denied"): CorfedoFailure.ACCESS_DENIED,
    (404, "not_found"): CorfedoFailure.REFERENCE_UNAVAILABLE,
    (404, "repository_not_found"): CorfedoFailure.REFERENCE_UNAVAILABLE,
    (410, "continuation_expired"): CorfedoFailure.CONTINUATION_EXPIRED,
    (409, "conflict"): CorfedoFailure.INVALID_REQUEST,
    (409, "revision_changed"): CorfedoFailure.INVALID_REQUEST,
    (409, "already_exists"): CorfedoFailure.INVALID_REQUEST,
    (429, "resource_exhausted"): CorfedoFailure.RATE_LIMITED,
    (503, "unavailable"): CorfedoFailure.SERVICE_UNAVAILABLE,
    (504, "deadline_exceeded"): CorfedoFailure.DEADLINE_EXCEEDED,
    (400, "ambiguous_repository"): CorfedoFailure.INVALID_REQUEST,
    (500, "internal"): CorfedoFailure.SERVICE_UNAVAILABLE,
    (403, "missing_scope"): CorfedoFailure.ACCESS_DENIED,
    (409, "limit_exceeded"): CorfedoFailure.SPENDING_LIMIT_REACHED,
}
for _code in ("conversation_busy", "client_message_conflict", "other_source", "profile_unavailable"):
    _FAILURES[(409, _code)] = CorfedoFailure.CONFLICT
for _status in (400, 413, 415):
    for _code in ("invalid_argument", "invalid_host", "https_required"):
        _FAILURES[(_status, _code)] = CorfedoFailure.INVALID_REQUEST
_GATEWAY_STATUSES = frozenset({502, 503, 504})
# Failures for a repository name the platform cannot resolve uniquely carry the names it suggests.
_REPOSITORY_NAME_CODES = frozenset({"ambiguous_repository", "repository_not_found"})
# The server ends a wait at the credential's expiry, at most after the maximum stream lifetime.
_MAXIMUM_WAIT_SECONDS = 8 * 3600.0
_WAIT_MARGIN_SECONDS = 30.0


class Credential(Protocol):
    """Each transport request obtains a lease for its fixed, verified connection."""

    async def acquire(self) -> Lease: ...


def create_http_client(transport: httpx2.AsyncBaseTransport | None) -> httpx2.AsyncClient:
    """An HTTP client without redirects, cookies, decompression or retries."""
    return httpx2.AsyncClient(
        transport=transport or httpx2.AsyncHTTPTransport(retries=0),
        follow_redirects=False,
        cookies=CookieJar(policy=DefaultCookiePolicy(allowed_domains=[])),
        timeout=httpx2.Timeout(None, connect=10.0),
    )


def serialize(request: ApiModel, limit: int, operation: str) -> bytes:
    """Serializes a request body within ``limit`` bytes; failures are typed."""
    try:
        body = write_json(request)
    except (ValidationError, InvariantError, ValueError):
        raise CorfedoError(CorfedoFailure.INVALID_REQUEST, operation) from None
    if len(body) > limit:
        raise CorfedoError(CorfedoFailure.REQUEST_TOO_LARGE, operation)
    return body


async def read_bounded(response: httpx2.Response, limit: int, operation: str) -> bytes:
    """Reads the raw body with a byte cap; a Content-Length mismatch is protocol-incompatible."""
    declared_text = response.headers.get("Content-Length")
    declared = None
    if declared_text is not None:
        if not _DIGITS.fullmatch(declared_text):
            raise CorfedoError(CorfedoFailure.PROTOCOL_INCOMPATIBLE, operation)
        declared = int(declared_text)
        if declared > limit:
            raise CorfedoError(CorfedoFailure.RESPONSE_TOO_LARGE, operation)
    body = bytearray()
    async for chunk in response.aiter_raw():
        if len(body) + len(chunk) > limit:
            raise CorfedoError(CorfedoFailure.RESPONSE_TOO_LARGE, operation)
        body += chunk
    if declared is not None and declared != len(body):
        raise CorfedoError(CorfedoFailure.PROTOCOL_INCOMPATIBLE, operation)
    return bytes(body)


def _media_type(response: httpx2.Response) -> str:
    return response.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()


def _charset(response: httpx2.Response) -> str | None:
    for parameter in response.headers.get("Content-Type", "").split(";")[1:]:
        name, _, value = parameter.partition("=")
        if name.strip().lower() == "charset":
            return value.strip().strip('"').lower()
    return None


def _correlation(response: httpx2.Response) -> UUID | None:
    values = response.headers.get_list("X-Correlation-ID")
    return UUID(values[0]) if len(values) == 1 and _GUID.fullmatch(values[0]) else None


def _retry_after(response: httpx2.Response) -> float | None:
    value = response.headers.get("Retry-After")
    if value is None:
        return None
    value = value.strip()
    if _DIGITS.fullmatch(value):
        delay = float(value)
    else:
        try:
            date = parsedate_to_datetime(value)
        except (TypeError, ValueError):
            return None
        if date.tzinfo is None:
            date = date.replace(tzinfo=UTC)
        delay = (date - datetime.now(UTC)).total_seconds()
    return min(max(delay, 0.0), _MAXIMUM_RETRY_SECONDS)


COVERAGE_HEADER = "X-Corfedo-Coverage"


class ApiText(NamedTuple):
    """An operation's text form and the coverage state sent with it, when the operation has one."""

    text: str
    coverage: str | None


class ApiTransport:
    """Sends API requests for one client. Each lease must carry the binding pinned by the first request."""

    def __init__(
        self, api_base_uri: str, credential: Credential, options: CorfedoClientOptions, http: httpx2.AsyncClient
    ) -> None:
        validate_base(api_base_uri)
        options.validate()
        self._base = api_base_uri
        self._credential = credential
        self._options = options
        self._http = http
        self._binding: ConnectionBinding | None = None
        self._closed = False

    @property
    def options(self) -> CorfedoClientOptions:
        """The client's request bounds."""
        return self._options

    def close(self) -> None:
        """Rejects later requests; requests already sent complete normally."""
        self._closed = True

    async def get(self, path: str, operation: str, model: type[T], validate: Callable[[T], None] | None = None) -> T:
        return await self._call("GET", path, operation, None, model, validate, wait=False)

    async def post(
        self, path: str, operation: str, request: ApiModel, model: type[T], validate: Callable[[T], None] | None = None
    ) -> T:
        body = serialize(request, self._options.maximum_request_bytes, operation)
        return await self._call("POST", path, operation, body, model, validate, wait=False)

    async def send(
        self, method: str, path: str, operation: str, request: ApiModel, model: type[T], *, status: int = 200
    ) -> T:
        """Sends a JSON request and reads the JSON response of the operation's success ``status``."""
        body = serialize(request, self._options.maximum_request_bytes, operation)
        return await self._call(method, path, operation, body, model, None, wait=False, status=status)

    async def text(self, method: str, path: str, operation: str, request: ApiModel | None = None) -> ApiText:
        """Asks for the operation's text form: UTF-8 ``text/plain``, with the coverage state the server sends with it.
        Failures stay typed because the server answers them as JSON."""
        body = None if request is None else serialize(request, self._options.maximum_request_bytes, operation)
        try:
            async with asyncio.timeout(self._options.request_timeout):
                response = await self._open(method, path, operation, body, "text/plain", None)
                try:
                    coverage = response.headers.get_list(COVERAGE_HEADER)
                    if response.status_code != 200 or _charset(response) not in (None, "utf-8") or len(coverage) > 1:
                        raise CorfedoError(
                            CorfedoFailure.PROTOCOL_INCOMPATIBLE, operation, status_code=response.status_code
                        )
                    data = await read_bounded(response, self._options.maximum_response_bytes, operation)
                    return ApiText(data.decode("utf-8"), coverage[0] if coverage else None)
                except UnicodeDecodeError:
                    raise CorfedoError(CorfedoFailure.PROTOCOL_INCOMPATIBLE, operation) from None
                except httpx2.TransportError:
                    raise CorfedoError(CorfedoFailure.TRANSPORT_FAILURE, operation) from None
                finally:
                    await response.aclose()
        except TimeoutError:
            raise CorfedoError(CorfedoFailure.DEADLINE_EXCEEDED, operation) from None

    async def post_and_wait(self, path: str, operation: str, body: bytes, model: type[T]) -> T:
        """Posts a request the server answers when its wait ends: when the work ends, or at the latest when the
        credential's admitted lifetime ends. The deadline is therefore that lifetime plus a margin instead of the
        request timeout."""
        return await self._call("POST", path, operation, body, model, None, wait=True)

    async def post_empty(self, path: str, operation: str, model: type[T]) -> T:
        """Posts a request without a body."""
        return await self._call("POST", path, operation, None, model, None, wait=False)

    async def delete(self, path: str, operation: str) -> None:
        """Sends a DELETE that the server answers with 204."""
        try:
            async with asyncio.timeout(self._options.request_timeout):
                response = await self._open("DELETE", path, operation, None, "application/json", None)
                await response.aclose()
        except TimeoutError:
            raise CorfedoError(CorfedoFailure.DEADLINE_EXCEEDED, operation) from None

    async def open_events(self, method: str, path: str, operation: str, body: bytes | None) -> httpx2.Response:
        """Opens a server-sent event stream within the request timeout; the caller reads and closes it.

        Reading it is bounded only by the caller's cancellation and the reader's idle timeout.
        """
        try:
            async with asyncio.timeout(self._options.request_timeout):
                return await self._open(method, path, operation, body, "text/event-stream", None)
        except TimeoutError:
            raise CorfedoError(CorfedoFailure.DEADLINE_EXCEEDED, operation) from None

    async def _call(
        self,
        method: str,
        path: str,
        operation: str,
        body: bytes | None,
        model: type[T],
        validate: Callable[[T], None] | None,
        *,
        wait: bool,
        status: int = 200,
    ) -> T:
        try:
            async with asyncio.timeout(self._options.request_timeout) as deadline:
                response = await self._open(
                    method, path, operation, body, "application/json", deadline if wait else None
                )
                try:
                    if response.status_code != status:
                        raise CorfedoError(
                            CorfedoFailure.PROTOCOL_INCOMPATIBLE, operation, status_code=response.status_code
                        )
                    data = await read_bounded(response, self._options.maximum_response_bytes, operation)
                    result = read_json(model, data)
                    if validate is not None:
                        validate(result)
                    return result
                except (ValidationError, InvariantError):
                    raise CorfedoError(CorfedoFailure.PROTOCOL_INCOMPATIBLE, operation) from None
                except httpx2.TransportError:
                    raise CorfedoError(CorfedoFailure.TRANSPORT_FAILURE, operation) from None
                finally:
                    await response.aclose()
        except TimeoutError:
            raise CorfedoError(CorfedoFailure.DEADLINE_EXCEEDED, operation) from None

    async def _open(
        self, method: str, path: str, operation: str, body: bytes | None, accept: str, wait: asyncio.Timeout | None
    ) -> httpx2.Response:
        """Sends the request and returns a successful response; a failure response raises its typed error.

        A wait's deadline moves to the credential's remaining lifetime once the credential is known.
        """
        if self._closed:
            raise RuntimeError("The Corfedo client is closed.")
        target = self._base + path
        lease = await self._credential.acquire()
        if lease.expires_at <= datetime.now(UTC) or not _TOKEN.fullmatch(lease.token):
            raise CorfedoError(CorfedoFailure.AUTHENTICATION_REQUIRED, operation)
        if self._binding is None:
            self._binding = lease.binding
        if lease.binding.api_base_uri != self._base or lease.binding != self._binding:
            raise CorfedoError(CorfedoFailure.CONNECTION_MISMATCH, operation)
        if wait is not None:
            remaining = (lease.expires_at - datetime.now(UTC)).total_seconds()
            limit = min(max(remaining, self._options.request_timeout), _MAXIMUM_WAIT_SECONDS) + _WAIT_MARGIN_SECONDS
            wait.reschedule(asyncio.get_running_loop().time() + limit)
        headers = {"Accept": accept, "Accept-Encoding": "identity"}
        if lease.proof_key is None:
            headers["Authorization"] = f"Bearer {lease.token}"
        else:
            headers["Authorization"] = f"DPoP {lease.token}"
            headers["DPoP"] = create_proof(lease.proof_key, method, target, lease.token)
        if body is not None:
            headers["Content-Type"] = "application/json"
        try:
            request = self._http.build_request(method, target, headers=headers, content=body)
            response = await self._http.send(request, stream=True)
        except httpx2.TransportError:
            raise CorfedoError(CorfedoFailure.TRANSPORT_FAILURE, operation) from None
        try:
            await self._check(response, method, operation, accept)
        except BaseException:
            await response.aclose()
            raise
        return response

    async def _check(self, response: httpx2.Response, method: str, operation: str, accept: str) -> None:
        """Accepts 200 or 201 with the requested media type, or 204 for a DELETE; anything else raises its typed
        failure."""
        status = response.status_code
        if 300 <= status < 400:
            raise CorfedoError(CorfedoFailure.PROTOCOL_INCOMPATIBLE, operation, status_code=status)
        correlation = _correlation(response)
        retry = _retry_after(response)
        # A gateway status without a valid Corfedo error comes from a proxy in front of the API, for example while a
        # replica restarts.
        gateway = status in _GATEWAY_STATUSES

        def unrecognized() -> CorfedoError:
            if gateway:
                return CorfedoError(
                    CorfedoFailure.SERVICE_UNAVAILABLE,
                    operation,
                    status_code=status,
                    correlation_id=correlation,
                    retry_after=retry,
                )
            return CorfedoError(
                CorfedoFailure.PROTOCOL_INCOMPATIBLE, operation, status_code=status, correlation_id=correlation
            )

        if status == 204 and method == "DELETE":
            return
        if status in (200, 201):
            if _media_type(response) != accept or "Content-Encoding" in response.headers:
                raise CorfedoError(
                    CorfedoFailure.PROTOCOL_INCOMPATIBLE, operation, status_code=status, correlation_id=correlation
                )
            return
        if _media_type(response) != "application/json" or "Content-Encoding" in response.headers:
            raise unrecognized()
        try:
            data = await read_bounded(response, self._options.maximum_error_bytes, operation)
        except httpx2.TransportError:
            raise CorfedoError(CorfedoFailure.TRANSPORT_FAILURE, operation) from None
        try:
            error = read_json(ApiFailure, data)
        except (ValidationError, InvariantError):
            if gateway:
                raise unrecognized() from None
            raise CorfedoError(CorfedoFailure.PROTOCOL_INCOMPATIBLE, operation) from None
        failure = _FAILURES.get((status, error.code), CorfedoFailure.PROTOCOL_INCOMPATIBLE)
        if (
            not _GUID.fullmatch(error.correlation_id)
            or (correlation is not None and correlation != UUID(error.correlation_id))
            or (error.retry_after_seconds is not None and error.retry_after_seconds < 0)
            or (failure is CorfedoFailure.SPENDING_LIMIT_REACHED and error.limit is None)
        ):
            if gateway:
                raise unrecognized()
            raise CorfedoError(CorfedoFailure.PROTOCOL_INCOMPATIBLE, operation, status_code=status)
        if retry is None and error.retry_after_seconds is not None:
            retry = float(min(error.retry_after_seconds, _MAXIMUM_RETRY_SECONDS))
        # Only recognized public codes are exposed; server message text is never surfaced.
        raise CorfedoError(
            failure,
            operation,
            status_code=status,
            server_code=None if failure is CorfedoFailure.PROTOCOL_INCOMPATIBLE else error.code,
            correlation_id=UUID(error.correlation_id),
            retry_after=retry,
            candidates=(error.candidates or []) if error.code in _REPOSITORY_NAME_CODES else None,
            scope=error.scope if error.code == "missing_scope" else None,
            spending_limit=error.limit if failure is CorfedoFailure.SPENDING_LIMIT_REACHED else None,
        )
