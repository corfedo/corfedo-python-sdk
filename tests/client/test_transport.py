import asyncio
import hashlib
import json
from collections.abc import AsyncIterator, Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from typing import Any
from uuid import UUID

import httpx2
import pytest

from corfedo import CorfedoClient, CorfedoClientOptions, CorfedoError, CorfedoFailure, InMemoryProofKey
from corfedo._auth.binding import Lease
from corfedo._http.transport import ApiTransport, create_http_client
from corfedo.models import ConnectionInfo, SearchCode

from .fixtures import (
    BASE,
    BINDING,
    CORRELATION,
    FixedCredential,
    Handler,
    Script,
    b64url,
    connection,
    failure,
    jwk_public,
    response,
    scripted_client,
    verify_es256,
)

CONNECTION_ROUTE = "/api/v1/connection"


def connection_client(script: Script, handler: Handler, **options: Any) -> CorfedoClient:
    script.route("GET", "acme.corfedo.example", CONNECTION_ROUTE, handler)
    return scripted_client(script, **options)


async def fail(client: CorfedoClient) -> CorfedoError:
    async with client:
        with pytest.raises(CorfedoError) as caught:
            await client.connection.get()
    return caught.value


@pytest.mark.parametrize(
    ("status", "code", "expected"),
    [
        (401, "unauthenticated", CorfedoFailure.AUTHENTICATION_REQUIRED),
        (403, "permission_denied", CorfedoFailure.ACCESS_DENIED),
        (404, "not_found", CorfedoFailure.REFERENCE_UNAVAILABLE),
        (404, "repository_not_found", CorfedoFailure.REFERENCE_UNAVAILABLE),
        (410, "continuation_expired", CorfedoFailure.CONTINUATION_EXPIRED),
        (409, "conflict", CorfedoFailure.INVALID_REQUEST),
        (409, "revision_changed", CorfedoFailure.INVALID_REQUEST),
        (409, "already_exists", CorfedoFailure.INVALID_REQUEST),
        (429, "resource_exhausted", CorfedoFailure.RATE_LIMITED),
        (503, "unavailable", CorfedoFailure.SERVICE_UNAVAILABLE),
        (500, "internal", CorfedoFailure.SERVICE_UNAVAILABLE),
        (504, "deadline_exceeded", CorfedoFailure.DEADLINE_EXCEEDED),
        (400, "invalid_argument", CorfedoFailure.INVALID_REQUEST),
        (413, "invalid_argument", CorfedoFailure.INVALID_REQUEST),
        (415, "invalid_argument", CorfedoFailure.INVALID_REQUEST),
        (400, "invalid_host", CorfedoFailure.INVALID_REQUEST),
        (400, "https_required", CorfedoFailure.INVALID_REQUEST),
        (400, "ambiguous_repository", CorfedoFailure.INVALID_REQUEST),
    ],
)
async def test_recognized_errors_map_to_failures_without_server_text(
    status: int, code: str, expected: CorfedoFailure
) -> None:
    script = Script()
    error = await fail(connection_client(script, lambda _: failure(code, status)))
    assert error.failure is expected
    assert error.operation_id == "getConnection"
    assert error.status_code == status
    assert error.server_code == code
    assert error.correlation_id == UUID(CORRELATION)
    assert error.retry_after is None
    assert error.candidates == (() if code in ("ambiguous_repository", "repository_not_found") else None)
    assert str(error) == f"Corfedo operation failed: {expected.value}."
    assert "secret" not in repr(error) and error.__cause__ is None and error.__context__ is None
    assert script.count("/connection") == 1


@pytest.mark.parametrize(
    ("status", "code"),
    [(400, "unauthenticated"), (418, "teapot"), (500, "unavailable"), (404, "conflict"), (502, "unavailable")],
)
async def test_unrecognized_status_and_code_pairs_hide_the_server_code(status: int, code: str) -> None:
    error = await fail(connection_client(Script(), lambda _: failure(code, status)))
    assert error.failure is CorfedoFailure.PROTOCOL_INCOMPATIBLE
    assert error.status_code == status
    assert error.server_code is None
    assert error.correlation_id == UUID(CORRELATION)


async def test_repository_name_failures_keep_candidates_and_other_codes_drop_them() -> None:
    candidates = ["github.com/a/x", "gitlab.com/a/x"]
    error = await fail(
        connection_client(Script(), lambda _: failure("ambiguous_repository", 400, candidates=candidates))
    )
    assert error.candidates == tuple(candidates)
    error = await fail(
        connection_client(Script(), lambda _: failure("repository_not_found", 404, candidates=candidates))
    )
    assert error.failure is CorfedoFailure.REFERENCE_UNAVAILABLE and error.candidates == tuple(candidates)
    error = await fail(connection_client(Script(), lambda _: failure("not_found", 404, candidates=candidates)))
    assert error.candidates is None


def unavailable(headers: dict[str, str], **body: object) -> httpx2.Response:
    document = {"code": "unavailable", "message": "m", "correlationId": CORRELATION, **body}
    return response(document, 503, headers)


@pytest.mark.parametrize(
    ("headers", "body", "expected"),
    [
        ({"Retry-After": "5"}, {"retryAfterSeconds": 3}, 5.0),
        ({}, {"retryAfterSeconds": 3}, 3.0),
        ({"Retry-After": "999999"}, {}, 86400.0),
        ({}, {"retryAfterSeconds": 999999}, 86400.0),
        ({"Retry-After": "soon"}, {"retryAfterSeconds": 7}, 7.0),
        ({"Retry-After": "-5"}, {}, None),
        ({"Retry-After": format_datetime(datetime(2000, 1, 1, tzinfo=UTC), usegmt=True)}, {}, 0.0),
    ],
)
async def test_retry_after_uses_header_then_body_and_clamps(
    headers: dict[str, str], body: dict[str, object], expected: float | None
) -> None:
    error = await fail(connection_client(Script(), lambda _: unavailable(headers, **body)))
    assert error.failure is CorfedoFailure.SERVICE_UNAVAILABLE
    assert error.retry_after == expected


async def test_non_ascii_digits_are_not_numbers() -> None:
    body = json.dumps({"code": "unavailable", "message": "m", "correlationId": CORRELATION}).encode()

    def handler(length: bytes, retry: bytes) -> httpx2.Response:
        headers = [(b"Content-Type", b"application/json"), (b"Content-Length", length), (b"Retry-After", retry)]
        return httpx2.Response(503, headers=headers, stream=httpx2.ByteStream(body))

    error = await fail(connection_client(Script(), lambda _: handler(b"%d" % len(body), "³".encode("latin-1"))))
    assert error.failure is CorfedoFailure.SERVICE_UNAVAILABLE and error.retry_after is None
    error = await fail(connection_client(Script(), lambda _: handler("³".encode("latin-1"), b"1")))
    assert error.failure is CorfedoFailure.PROTOCOL_INCOMPATIBLE


async def test_retry_after_dates_are_relative_to_now() -> None:
    date = format_datetime(datetime.now(UTC) + timedelta(seconds=120), usegmt=True)
    error = await fail(connection_client(Script(), lambda _: unavailable({"Retry-After": date})))
    assert error.retry_after is not None and 110 <= error.retry_after <= 120


@pytest.mark.parametrize(
    "build",
    [
        lambda: response(
            {"code": "resource_exhausted", "message": "m", "correlationId": CORRELATION},
            429,
            {"X-Correlation-ID": "55555555-5555-5555-5555-555555555555"},
        ),
        lambda: response({"code": "resource_exhausted", "message": "m", "correlationId": "not-a-guid"}, 429),
        lambda: response({"code": "resource_exhausted", "message": "m", "correlationId": "{" + CORRELATION + "}"}, 429),
        lambda: response(
            {"code": "resource_exhausted", "message": "m", "correlationId": CORRELATION, "retryAfterSeconds": -1}, 429
        ),
    ],
)
async def test_invalid_correlation_or_retry_body_is_incompatible(build: Callable[[], httpx2.Response]) -> None:
    error = await fail(connection_client(Script(), lambda _: build()))
    assert error.failure is CorfedoFailure.PROTOCOL_INCOMPATIBLE
    assert error.status_code == 429 and error.server_code is None and error.correlation_id is None


@pytest.mark.parametrize(
    ("status", "headers", "body"),
    [
        (502, {"Content-Type": "text/html"}, b"<html>502 Bad Gateway</html>"),
        (503, {"Content-Type": "text/plain"}, b"busy"),
        (504, {"Content-Type": "text/html"}, b"<html>504 Gateway Time-out</html>"),
        (503, {}, b'{"code":'),
        (502, {}, b"[]"),
        (503, {"Content-Encoding": "identity"}, b"{}"),
        (
            504,
            {"X-Correlation-ID": "55555555-5555-5555-5555-555555555555"},
            json.dumps({"code": "unavailable", "message": "m", "correlationId": CORRELATION}).encode(),
        ),
    ],
)
async def test_gateway_status_without_a_corfedo_error_is_unavailable(
    status: int, headers: dict[str, str], body: bytes
) -> None:
    script = Script()
    error = await fail(
        connection_client(script, lambda _: response(raw=body, status=status, headers={"Retry-After": "2", **headers}))
    )
    assert error.failure is CorfedoFailure.SERVICE_UNAVAILABLE
    assert error.status_code == status and error.server_code is None
    assert error.retry_after == 2
    assert script.count("/connection") == 1


async def test_duplicate_correlation_headers_are_ignored() -> None:
    def handler(_: httpx2.Request) -> httpx2.Response:
        document = {"code": "unavailable", "message": "m", "correlationId": CORRELATION}
        headers = [
            ("Content-Type", "application/json"),
            ("X-Correlation-ID", CORRELATION),
            ("X-Correlation-ID", "55555555-5555-5555-5555-555555555555"),
        ]
        return httpx2.Response(503, headers=headers, stream=httpx2.ByteStream(json.dumps(document).encode()))

    error = await fail(connection_client(Script(), handler))
    assert error.failure is CorfedoFailure.SERVICE_UNAVAILABLE
    assert error.correlation_id == UUID(CORRELATION)


@pytest.mark.parametrize(
    ("status", "body"),
    [(500, b'{"code":'), (429, b"[]"), (400, b'{"code":"invalid_argument"}'), (200, b'{"actorId":'), (200, b"{}")],
)
async def test_unparseable_bodies_are_incompatible_without_status(status: int, body: bytes) -> None:
    error = await fail(connection_client(Script(), lambda _: response(raw=body, status=status)))
    assert error.failure is CorfedoFailure.PROTOCOL_INCOMPATIBLE
    assert error.status_code is None and error.server_code is None


@pytest.mark.parametrize(
    ("status", "headers"),
    [
        (302, {"Location": "https://elsewhere.example/"}),
        (307, {"Location": "https://acme.corfedo.example/api/v1/connection"}),
        (200, {"Content-Type": "text/html"}),
        (200, {"Content-Type": "application/problem+json"}),
        (200, {"Content-Encoding": "gzip"}),
        (500, {"Content-Encoding": "identity"}),
    ],
)
async def test_redirects_media_types_and_encodings_are_incompatible(status: int, headers: dict[str, str]) -> None:
    script = Script()
    error = await fail(connection_client(script, lambda _: response(connection(), status, headers)))
    assert error.failure is CorfedoFailure.PROTOCOL_INCOMPATIBLE
    assert error.status_code == status
    assert script.count("/connection") == 1


async def test_media_type_parameters_are_accepted() -> None:
    script = Script()
    client = connection_client(
        script, lambda _: response(connection(), headers={"Content-Type": "Application/JSON; charset=utf-8"})
    )
    async with client:
        assert (await client.connection.get()).client_id == "sdk-test"


async def chunks(*parts: bytes, delay: float = 0) -> AsyncIterator[bytes]:
    for part in parts:
        if delay:
            await asyncio.sleep(delay)
        yield part


@pytest.mark.parametrize("declared", [True, False])
async def test_success_and_error_bodies_are_bounded(declared: bool) -> None:
    big = json.dumps(connection(label="x" * 2000)).encode()

    def handler(_: httpx2.Request) -> httpx2.Response:
        if declared:
            return response(raw=big)
        return httpx2.Response(
            200, headers={"Content-Type": "application/json"}, content=chunks(big[:1000], big[1000:])
        )

    error = await fail(connection_client(Script(), handler, maximum_response_bytes=1024))
    assert error.failure is CorfedoFailure.RESPONSE_TOO_LARGE

    padded = {"code": "unavailable", "message": "x" * 2000, "correlationId": CORRELATION}
    error = await fail(connection_client(Script(), lambda _: response(padded, 503), maximum_error_bytes=1024))
    assert error.failure is CorfedoFailure.RESPONSE_TOO_LARGE


async def test_body_bytes_are_counted_despite_a_small_declared_length() -> None:
    body = json.dumps(connection(label="x" * 2000)).encode()

    def handler(_: httpx2.Request) -> httpx2.Response:
        stream = chunks(body[:500], body[500:])
        return httpx2.Response(
            200, headers={"Content-Type": "application/json", "Content-Length": "10"}, content=stream
        )

    error = await fail(connection_client(Script(), handler, maximum_response_bytes=1024))
    assert error.failure is CorfedoFailure.RESPONSE_TOO_LARGE


@pytest.mark.parametrize("length", ["5000", "1", "+1", "1e3", " 1"])
async def test_content_length_mismatch_is_incompatible(length: str) -> None:
    body = json.dumps(connection()).encode()

    def handler(_: httpx2.Request) -> httpx2.Response:
        headers = {"Content-Type": "application/json", "Content-Length": length}
        return httpx2.Response(200, headers=headers, content=chunks(body))

    error = await fail(connection_client(Script(), handler))
    assert error.failure is CorfedoFailure.PROTOCOL_INCOMPATIBLE


async def test_requests_are_bounded_before_sending() -> None:
    script = Script()
    async with scripted_client(script, maximum_request_bytes=100) as client:
        with pytest.raises(CorfedoError) as caught:
            await client.search.search(SearchCode(query="x" * 200))
    assert caught.value.failure is CorfedoFailure.REQUEST_TOO_LARGE
    assert caught.value.operation_id == "searchCode"
    assert script.requests == []


async def test_transport_errors_are_typed() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("refused", request=request)

    error = await fail(connection_client(Script(), handler))
    assert error.failure is CorfedoFailure.TRANSPORT_FAILURE and error.__cause__ is None


@pytest.mark.parametrize("slow_body", [False, True])
async def test_the_deadline_covers_sending_and_body_reading(slow_body: bool) -> None:
    body = json.dumps(connection()).encode()

    async def handler(_: httpx2.Request) -> httpx2.Response:
        if not slow_body:
            await asyncio.sleep(5)
        return httpx2.Response(200, headers={"Content-Type": "application/json"}, content=chunks(b"", body, delay=1))

    error = await fail(connection_client(Script(), handler, request_timeout=0.05))
    assert error.failure is CorfedoFailure.DEADLINE_EXCEEDED
    assert error.operation_id == "getConnection"


@pytest.mark.parametrize("slow_body", [False, True])
async def test_caller_cancellation_is_not_a_deadline(slow_body: bool) -> None:
    started = asyncio.Event()
    body = json.dumps(connection()).encode()

    async def handler(_: httpx2.Request) -> httpx2.Response:
        started.set()
        if not slow_body:
            await asyncio.sleep(5)
        return httpx2.Response(200, headers={"Content-Type": "application/json"}, content=chunks(b"", body, delay=5))

    async with connection_client(Script(), handler) as client:
        task = asyncio.create_task(client.connection.get())
        await started.wait()
        await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


async def test_requests_carry_the_bearer_lease_and_refuse_cookies() -> None:
    script = Script()
    seen: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return response(connection(), headers={"Set-Cookie": "session=abc; Path=/; Secure"})

    async with connection_client(script, handler) as client:
        await client.connection.get()
        await client.connection.get()
    first, second = seen
    assert first.headers["Authorization"] == "Bearer opaque-test-credential"
    assert first.headers["Accept"] == "application/json"
    assert first.headers["Accept-Encoding"] == "identity"
    assert "DPoP" not in first.headers
    assert "Cookie" not in second.headers


async def test_dpop_leases_send_a_fresh_bound_proof_per_request() -> None:
    key = InMemoryProofKey()
    seen: list[httpx2.Request] = []
    script = Script()

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return response(connection(dpop_bound=True))

    script.route("GET", "acme.corfedo.example", CONNECTION_ROUTE, handler)
    http = create_http_client(script.transport())
    transport = ApiTransport(BASE, FixedCredential("bound-token", proof_key=key), CorfedoClientOptions(), http)
    for _ in range(2):
        await transport.get("api/v1/connection", "getConnection", ConnectionInfo)
    await http.aclose()
    payloads: list[dict[str, Any]] = []
    for request in seen:
        assert request.headers["Authorization"] == "DPoP bound-token"
        _, payload = verify_es256(jwk_public(key.public_jwk), request.headers["DPoP"])
        assert payload["htm"] == "GET"
        assert payload["htu"] == BASE + "api/v1/connection"
        assert payload["ath"] == b64url(hashlib.sha256(b"bound-token").digest())
        payloads.append(payload)
    assert payloads[0]["jti"] != payloads[1]["jti"]


class ChangingCredential:
    def __init__(self) -> None:
        self.calls = 0

    async def acquire(self) -> Lease:
        self.calls += 1
        binding = BINDING if self.calls == 1 else replace(BINDING, tenant_id=UUID(int=9))
        return Lease("opaque", binding, datetime.now(UTC) + timedelta(hours=1), None)


async def test_a_changed_lease_binding_is_rejected_before_sending() -> None:
    script = Script()
    script.route("GET", "acme.corfedo.example", CONNECTION_ROUTE, lambda _: response(connection()))
    http = create_http_client(script.transport())
    transport = ApiTransport(BASE, ChangingCredential(), CorfedoClientOptions(), http)
    await transport.get("api/v1/connection", "getConnection", ConnectionInfo)
    with pytest.raises(CorfedoError) as caught:
        await transport.get("api/v1/connection", "getConnection", ConnectionInfo)
    await http.aclose()
    assert caught.value.failure is CorfedoFailure.CONNECTION_MISMATCH
    assert script.count("/connection") == 1


@pytest.mark.parametrize("token", ["", "has space", "line\nbreak"])
async def test_expired_or_malformed_leases_require_authentication(token: str) -> None:
    script = Script()
    http = create_http_client(script.transport())
    transport = ApiTransport(BASE, FixedCredential(token), CorfedoClientOptions(), http)
    with pytest.raises(CorfedoError) as caught:
        await transport.get("api/v1/connection", "getConnection", ConnectionInfo)
    await http.aclose()
    assert caught.value.failure is CorfedoFailure.AUTHENTICATION_REQUIRED
    assert script.requests == []


def test_options_are_bounded() -> None:
    for options in (
        CorfedoClientOptions(request_timeout=0),
        CorfedoClientOptions(request_timeout=301),
        CorfedoClientOptions(maximum_request_bytes=256 * 1024 + 1),
        CorfedoClientOptions(maximum_response_bytes=64 * 1024 * 1024 + 1),
        CorfedoClientOptions(maximum_error_bytes=64 * 1024 + 1),
    ):
        with pytest.raises(ValueError):
            options.validate()
