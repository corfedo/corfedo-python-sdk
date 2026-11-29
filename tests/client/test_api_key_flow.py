import asyncio
import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any, cast

import httpx2
import pytest

from corfedo import CorfedoError, CorfedoFailure

from .fixtures import (
    CLIENT_ID,
    CONNECTION,
    DISCOVERY,
    ISSUER,
    RESOURCE,
    TOKEN_ENDPOINT,
    Script,
    api_key_client,
    connection,
    form,
    jwk_public,
    jwt_parts,
    key_json,
    response,
    verify_es256,
)
from .fixtures import (
    METADATA as METADATA_DOCUMENT,
)

AUTHENTICATION = "/api/v1/authentication"
CONNECTION_PATH = "/api/v1/connection"
REPOSITORIES = "/api/v1/repositories"
METADATA = "/.well-known/openid-configuration"


def token(**overrides: Any) -> dict[str, Any]:
    return {"access_token": "service-token", "expires_in": 3600, "token_type": "DPoP", **overrides}


def service_api(script: Script, info: Callable[[], dict[str, Any]] | None = None) -> None:
    """API routes for an API-key connection: verification and an empty repository page."""
    script.route(
        "GET",
        "acme.corfedo.example",
        CONNECTION_PATH,
        lambda _: response((info or (lambda: connection(kind="apiKey", dpop_bound=True)))()),
    )
    script.route("GET", "acme.corfedo.example", REPOSITORIES, lambda _: response({"repositories": []}))


def issuer(script: Script, handler: Callable[[httpx2.Request], Any] | None = None) -> None:
    script.route("POST", "acme.corfedo.example", "/connect/token", handler or (lambda _: response(token())))


def order(script: Script) -> list[str]:
    return [request.url.path.rsplit("/", 1)[-1] for request in script.requests]


async def test_first_use_discovers_authenticates_with_an_assertion_and_verifies_the_connection() -> None:
    text, key = key_json()
    script = Script()
    service_api(script)
    issuer(script)
    client = api_key_client(script, text)
    assert script.requests == []
    async with client:
        info = await client.connection.get()
        await client.repositories.list()
    assert info.client_connection_id == CONNECTION
    assert order(script) == [
        "authentication",
        "openid-configuration",
        "token",
        "connection",
        "connection",
        "repositories",
    ]
    discovery, metadata, token_request, verification, _, listing = script.requests
    assert "Authorization" not in discovery.headers and "Authorization" not in metadata.headers

    body = form(token_request)
    assert body["grant_type"] == "client_credentials"
    assert body["resource"] == RESOURCE
    assert body["client_id"] == CLIENT_ID
    assert body["client_assertion_type"] == "urn:ietf:params:oauth:client-assertion-type:jwt-bearer"
    assert set(body) == {"grant_type", "resource", "client_id", "client_assertion_type", "client_assertion"}
    assert "Authorization" not in token_request.headers
    header, claims = verify_es256(key.public_key(), body["client_assertion"])
    assert header["typ"] == "client-authentication+jwt" and header["alg"] == "ES256"
    assert header["kid"] == json.loads(text)["key"]["kid"]
    assert claims["iss"] == claims["sub"] == CLIENT_ID
    assert claims["aud"] == ISSUER
    assert claims["exp"] - claims["iat"] == 60 and len(claims["jti"]) >= 16

    proof_header, proof = verify_es256(
        jwk_public(jwt_parts(token_request.headers["DPoP"])[0]["jwk"]), token_request.headers["DPoP"]
    )
    assert proof_header["typ"] == "dpop+jwt"
    assert proof["htm"] == "POST" and proof["htu"] == TOKEN_ENDPOINT and "ath" not in proof
    assert proof_header["jwk"]["x"] != json.loads(text)["key"]["x"]

    for request in (verification, listing):
        assert request.headers["Authorization"] == "DPoP service-token"
        api_proof_header, api_proof = jwt_parts(request.headers["DPoP"])[:2]
        assert api_proof_header["jwk"] == proof_header["jwk"]
        assert "ath" in api_proof
    assert listing.url.query == b"limit=25"


async def test_every_client_signs_a_fresh_assertion() -> None:
    text, _ = key_json()
    identifiers: set[str] = set()

    def handler(request: httpx2.Request) -> httpx2.Response:
        identifiers.add(jwt_parts(form(request)["client_assertion"])[1]["jti"])
        return response(token())

    for _ in range(3):
        script = Script()
        service_api(script)
        issuer(script, handler)
        async with api_key_client(script, text) as client:
            await client.repositories.list()
    assert len(identifiers) == 3


@pytest.mark.parametrize(
    "document",
    [
        token(token_type="Bearer"),
        token(token_type=None),
        token(refresh_token="unexpected"),
        token(expires_in=None),
        token(access_token=""),
        token(access_token=None),
        [token()],
    ],
)
async def test_token_responses_must_be_dpop_bound_without_refresh(document: Any) -> None:
    script = Script()
    service_api(script)
    if isinstance(document, dict):
        document = {name: value for name, value in cast(dict[str, Any], document).items() if value is not None}
    issuer(script, lambda _: response(document))
    async with api_key_client(script) as client:
        with pytest.raises(CorfedoError) as caught:
            await client.repositories.list()
    assert caught.value.failure is CorfedoFailure.PROTOCOL_INCOMPATIBLE
    assert script.count("/connection") == 0


@pytest.mark.parametrize(
    "overrides",
    [
        {"kind": "interactive"},
        {"kind": "interactive", "dpopBound": False},
        {"clientId": "another-client"},
        {"resource": "https://acme.corfedo.example/another-resource"},
        {"clientConnectionId": "55555555-5555-5555-5555-555555555555"},
        {"tenantId": "55555555-5555-5555-5555-555555555555"},
        {"actorId": "55555555-5555-5555-5555-555555555555"},
    ],
)
async def test_every_connection_field_must_match_the_key_file(overrides: dict[str, Any]) -> None:
    script = Script()
    service_api(script, lambda: connection(kind="apiKey", dpop_bound=True) | overrides)
    issuer(script)
    async with api_key_client(script) as client:
        with pytest.raises(CorfedoError) as caught:
            await client.repositories.list()
    assert caught.value.failure is CorfedoFailure.CONNECTION_MISMATCH
    assert script.count("/repositories") == 0


async def test_concurrent_first_operations_share_one_attempt() -> None:
    script = Script()
    service_api(script)
    issuer(script)
    started = asyncio.Event()
    release = asyncio.Event()

    async def blocked(_: httpx2.Request) -> httpx2.Response:
        started.set()
        await release.wait()
        return response(DISCOVERY)

    script.route("GET", "acme.corfedo.example", AUTHENTICATION, blocked)
    async with api_key_client(script) as client:
        first = asyncio.create_task(client.repositories.list())
        await started.wait()
        second = asyncio.create_task(client.repositories.list())
        await asyncio.sleep(0.01)
        release.set()
        await asyncio.gather(first, second)
        await client.repositories.list()
    assert order(script) == [
        "authentication",
        "openid-configuration",
        "token",
        "connection",
        "repositories",
        "repositories",
        "repositories",
    ]


@pytest.mark.parametrize(
    ("fault", "expected"),
    [
        ("discovery", CorfedoFailure.SERVICE_UNAVAILABLE),
        ("metadata", CorfedoFailure.PROTOCOL_INCOMPATIBLE),
        ("invalid_client", CorfedoFailure.AUTHENTICATION_REQUIRED),
        ("client", CorfedoFailure.CONNECTION_MISMATCH),
        ("resource", CorfedoFailure.CONNECTION_MISMATCH),
        ("expired", CorfedoFailure.AUTHENTICATION_REQUIRED),
    ],
)
async def test_a_failed_first_attempt_caches_nothing(fault: str, expected: CorfedoFailure) -> None:
    failed = False

    def once(faulty: Callable[[], httpx2.Response], normal: Callable[[], httpx2.Response]) -> Any:
        def handler(_: httpx2.Request) -> httpx2.Response:
            nonlocal failed
            if not failed:
                failed = True
                return faulty()
            return normal()

        return handler

    script = Script()
    service_api(script)
    issuer(script)
    healthy = connection(kind="apiKey", dpop_bound=True)
    if fault == "discovery":
        script.route(
            "GET", "acme.corfedo.example", AUTHENTICATION, once(lambda: response({}, 503), lambda: response(DISCOVERY))
        )
    elif fault == "metadata":
        faulty = response({"issuer": "https://other.example/"})
        script.route("GET", "acme.corfedo.example", METADATA, once(lambda: faulty, lambda: response(METADATA_DOCUMENT)))
    elif fault == "invalid_client":
        issuer(script, once(lambda: response({"error": "invalid_client"}, 400), lambda: response(token())))
    else:
        changed = {
            "client": {"clientId": "wrong"},
            "resource": {"resource": "https://wrong.example/"},
            "expired": {"expiresAt": (datetime.now(UTC) - timedelta(minutes=1)).isoformat().replace("+00:00", "Z")},
        }[fault]
        script.route(
            "GET",
            "acme.corfedo.example",
            CONNECTION_PATH,
            once(lambda: response(healthy | changed), lambda: response(healthy)),
        )

    async with api_key_client(script) as client:
        with pytest.raises(CorfedoError) as caught:
            await client.repositories.list()
        assert caught.value.failure is expected
        await client.repositories.list()
    assert failed
    assert script.count("/authentication") == 2
    assert script.count("/token") == (1 if fault in ("discovery", "metadata") else 2)
    assert script.count("/repositories") == 1


async def test_renewal_keeps_the_pinned_issuer_and_reverifies() -> None:
    script = Script()
    service_api(script)
    issuer(script, lambda _: response(token(expires_in=10)))
    async with api_key_client(script) as client:
        await client.repositories.list()
        await client.repositories.list()
        await client.repositories.list()
    assert script.count("/authentication") == 1
    assert script.count("/openid-configuration") == 1
    assert script.count("/token") == 3
    assert script.count("/connection") == 3


async def test_tokens_are_reused_until_thirty_seconds_before_expiry() -> None:
    script = Script()
    service_api(script)
    issuer(script, lambda _: response(token(expires_in=31)))
    async with api_key_client(script) as client:
        await client.repositories.list()
        await client.repositories.list()
    assert script.count("/token") == 1


async def test_connection_expiry_bounds_the_token() -> None:
    script = Script()
    service_api(
        script, lambda: connection(kind="apiKey", dpop_bound=True, expires_at=datetime.now(UTC) + timedelta(seconds=20))
    )
    issuer(script)
    async with api_key_client(script) as client:
        await client.repositories.list()
        await client.repositories.list()
    assert script.count("/token") == 2


async def test_a_changed_binding_on_renewal_quarantines_the_client() -> None:
    script = Script()
    inspections = 0

    def info() -> dict[str, Any]:
        nonlocal inspections
        inspections += 1
        changed = {"clientConnectionId": "55555555-5555-5555-5555-555555555555"} if inspections > 1 else {}
        return connection(kind="apiKey", dpop_bound=True) | changed

    service_api(script, info)
    issuer(script, lambda _: response(token(expires_in=1)))
    async with api_key_client(script) as client:
        await client.repositories.list()
        with pytest.raises(CorfedoError) as caught:
            await client.repositories.list()
        assert caught.value.failure is CorfedoFailure.CONNECTION_MISMATCH
        sent = len(script.requests)
        for _ in range(2):
            with pytest.raises(CorfedoError) as caught:
                await client.repositories.list()
            assert caught.value.failure is CorfedoFailure.REAUTHORIZATION_REQUIRED
        assert len(script.requests) == sent


@pytest.mark.parametrize(
    "metadata",
    [
        {"issuer": ISSUER, "token_endpoint": "https://elsewhere.example/connect/token"},
        {"issuer": ISSUER, "token_endpoint": "http://acme.corfedo.example/connect/token"},
        {"issuer": ISSUER, "token_endpoint": "https://acme.corfedo.example:8443/connect/token"},
        {"issuer": ISSUER, "token_endpoint": "https://user@acme.corfedo.example/connect/token"},
        {"issuer": "https://acme.corfedo.example", "token_endpoint": TOKEN_ENDPOINT},
        {"issuer": ISSUER},
    ],
)
async def test_oauth_traffic_stays_on_the_issuer_origin(metadata: dict[str, Any]) -> None:
    script = Script()
    service_api(script)
    issuer(script)
    script.route("GET", "acme.corfedo.example", METADATA, lambda _: response(metadata))
    async with api_key_client(script) as client:
        with pytest.raises(CorfedoError) as caught:
            await client.repositories.list()
    assert caught.value.failure is CorfedoFailure.PROTOCOL_INCOMPATIBLE
    assert script.count("/token") == 0


@pytest.mark.parametrize(
    "discovered",
    [
        {"issuer": "http://acme.corfedo.example/", "resource": RESOURCE},
        {"issuer": ISSUER, "resource": "https://acme.corfedo.example/r?x=1"},
        {"issuer": ISSUER},
        {"issuer": ISSUER, "resource": 5},
    ],
)
async def test_discovery_rejects_insecure_or_incomplete_metadata(discovered: dict[str, Any]) -> None:
    script = Script()
    script.route("GET", "acme.corfedo.example", AUTHENTICATION, lambda _: response(discovered))
    async with api_key_client(script) as client:
        with pytest.raises(CorfedoError) as caught:
            await client.repositories.list()
    assert caught.value.failure is CorfedoFailure.PROTOCOL_INCOMPATIBLE
    assert caught.value.operation_id == "discoverAuthentication"
    assert script.count("/openid-configuration") == 0


@pytest.mark.parametrize(
    ("status", "headers", "expected"),
    [
        (404, {}, CorfedoFailure.PROTOCOL_INCOMPATIBLE),
        (502, {}, CorfedoFailure.SERVICE_UNAVAILABLE),
        (302, {"Location": "https://elsewhere.example/"}, CorfedoFailure.PROTOCOL_INCOMPATIBLE),
        (200, {"Content-Type": "text/html"}, CorfedoFailure.PROTOCOL_INCOMPATIBLE),
        (200, {"Content-Encoding": "gzip"}, CorfedoFailure.PROTOCOL_INCOMPATIBLE),
    ],
)
async def test_discovery_responses_are_checked(status: int, headers: dict[str, str], expected: CorfedoFailure) -> None:
    script = Script()
    document = {"issuer": ISSUER, "resource": RESOURCE}
    script.route("GET", "acme.corfedo.example", AUTHENTICATION, lambda _: response(document, status, headers))
    async with api_key_client(script) as client:
        with pytest.raises(CorfedoError) as caught:
            await client.repositories.list()
    assert caught.value.failure is expected


@pytest.mark.parametrize(
    ("build", "expected"),
    [
        (
            lambda: response(token(), 302, {"Location": "https://acme.corfedo.example/elsewhere"}),
            CorfedoFailure.PROTOCOL_INCOMPATIBLE,
        ),
        (lambda: response(token(), headers={"Content-Encoding": "gzip"}), CorfedoFailure.PROTOCOL_INCOMPATIBLE),
        (lambda: response(token(padding="x" * (256 * 1024))), CorfedoFailure.RESPONSE_TOO_LARGE),
        (lambda: response({"error": "invalid_grant"}, 400), CorfedoFailure.REAUTHORIZATION_REQUIRED),
        (lambda: response({"error": "invalid_target"}, 400), CorfedoFailure.INVALID_REQUEST),
        (lambda: response({"error": "unknown"}, 400), CorfedoFailure.PROTOCOL_INCOMPATIBLE),
        (lambda: response({"error": "temporarily_unavailable"}, 503), CorfedoFailure.SERVICE_UNAVAILABLE),
        (lambda: response(raw=b"<html>", status=500), CorfedoFailure.SERVICE_UNAVAILABLE),
        (lambda: response(raw=b"<html>", status=429), CorfedoFailure.PROTOCOL_INCOMPATIBLE),
        (lambda: response(raw=b"not json"), CorfedoFailure.PROTOCOL_INCOMPATIBLE),
    ],
)
async def test_token_endpoint_responses_are_bounded_and_typed(
    build: Callable[[], httpx2.Response], expected: CorfedoFailure
) -> None:
    script = Script()
    service_api(script)
    issuer(script, lambda _: build())
    async with api_key_client(script) as client:
        with pytest.raises(CorfedoError) as caught:
            await client.repositories.list()
    assert caught.value.failure is expected
    assert script.count("/token") == 1 and script.count("/connection") == 0


async def test_token_responses_accept_padding_up_to_the_bound() -> None:
    script = Script()
    service_api(script)
    issuer(script, lambda _: response(token(padding="x" * (255 * 1024))))
    async with api_key_client(script) as client:
        await client.repositories.list()


async def test_oauth_transport_failures_are_typed() -> None:
    def refuse(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("refused", request=request)

    script = Script()
    service_api(script)
    issuer(script, refuse)
    async with api_key_client(script) as client:
        with pytest.raises(CorfedoError) as caught:
            await client.repositories.list()
    assert caught.value.failure is CorfedoFailure.TRANSPORT_FAILURE


@pytest.mark.parametrize("stage", ["discovery", "metadata", "token", "connection"])
async def test_one_deadline_covers_the_acquisition(stage: str) -> None:
    script = Script()
    service_api(script)
    issuer(script)

    async def blocked(_: httpx2.Request) -> httpx2.Response:
        await asyncio.sleep(5)
        raise AssertionError

    method, host, path = {
        "discovery": ("GET", "acme.corfedo.example", AUTHENTICATION),
        "metadata": ("GET", "acme.corfedo.example", METADATA),
        "token": ("POST", "acme.corfedo.example", "/connect/token"),
        "connection": ("GET", "acme.corfedo.example", CONNECTION_PATH),
    }[stage]
    script.route(method, host, path, blocked)
    async with api_key_client(script, request_timeout=0.1) as client:
        with pytest.raises(CorfedoError) as caught:
            await client.repositories.list()
    assert caught.value.failure is CorfedoFailure.DEADLINE_EXCEEDED


async def test_a_cancelled_attempt_does_not_cancel_the_waiter() -> None:
    script = Script()
    service_api(script)
    issuer(script)
    started = asyncio.Event()
    discoveries = 0

    async def first_blocks(_: httpx2.Request) -> httpx2.Response:
        nonlocal discoveries
        discoveries += 1
        if discoveries == 1:
            started.set()
            await asyncio.sleep(5)
        return response(DISCOVERY)

    script.route("GET", "acme.corfedo.example", AUTHENTICATION, first_blocks)
    async with api_key_client(script) as client:
        first = asyncio.create_task(client.repositories.list())
        await started.wait()
        waiter = asyncio.create_task(client.repositories.list())
        await asyncio.sleep(0.01)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        await waiter
    assert discoveries == 2
    assert script.count("/token") == 1


def test_client_construction_validates_the_key_and_options() -> None:
    from corfedo import CorfedoApiKey, CorfedoClient, CorfedoClientOptions

    key = CorfedoApiKey.from_json(key_json()[0])
    with pytest.raises(ValueError):
        CorfedoClient(key, CorfedoClientOptions(request_timeout=0))


async def test_discovery_warns_when_the_workspace_has_moved() -> None:
    moved = "https://renamed.corfedo.example/"
    script = Script()
    script.route("GET", "acme.corfedo.example", AUTHENTICATION, lambda _: response(DISCOVERY | {"issuer": moved}))
    script.route(
        "GET",
        "renamed.corfedo.example",
        METADATA,
        lambda _: response({"issuer": moved, "token_endpoint": moved + "connect/token"}),
    )
    script.route("POST", "renamed.corfedo.example", "/connect/token", lambda _: response(token()))
    service_api(script)
    with pytest.warns(UserWarning, match=f"now at {moved}"):
        async with api_key_client(script) as client:
            await client.repositories.list()
    assert script.count("/repositories") == 1
