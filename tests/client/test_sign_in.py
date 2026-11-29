import asyncio
import base64
import hashlib
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit
from uuid import UUID

import httpx2
import pytest

from corfedo import (
    CorfedoAuthentication,
    CorfedoClientOptions,
    CorfedoCredentials,
    CorfedoError,
    CorfedoFailure,
    HumanAuthenticationOptions,
    InMemoryProofKey,
)
from corfedo._auth.sign_in import DEFAULT_SCOPES, _refresh, _sign_in, _verify  # pyright: ignore[reportPrivateUsage]

from .fixtures import (
    ACTOR,
    AUTHORIZATION_ENDPOINT,
    BASE,
    BINDING,
    CLIENT_ID,
    ISSUER,
    METADATA,
    RESOURCE,
    TENANT,
    TOKEN_ENDPOINT,
    Script,
    connection,
    form,
    jwk_public,
    jwt_parts,
    response,
    verify_es256,
)

OTHER = "55555555-5555-5555-5555-555555555555"

Callback = Callable[[dict[str, str]], dict[str, str]]


def granted(request: dict[str, str]) -> dict[str, str]:
    return {"code": "synthetic-code", "state": request["state"], "iss": ISSUER}


def denied(request: dict[str, str]) -> dict[str, str]:
    return {"error": "access_denied", "state": request["state"]}


def server_error(request: dict[str, str]) -> dict[str, str]:
    return {"error": "server_error", "state": request["state"]}


def unknown_error(request: dict[str, str]) -> dict[str, str]:
    return {"error": "unknown", "state": request["state"]}


def missing_code(request: dict[str, str]) -> dict[str, str]:
    return {"state": request["state"], "iss": ISSUER}


def other_issuer(request: dict[str, str]) -> dict[str, str]:
    return {"code": "c", "state": request["state"], "iss": "https://other.example/"}


CALLBACK_ERRORS: list[tuple[Callback, CorfedoFailure]] = [
    (denied, CorfedoFailure.ACCESS_DENIED),
    (server_error, CorfedoFailure.SERVICE_UNAVAILABLE),
    (unknown_error, CorfedoFailure.PROTOCOL_INCOMPATIBLE),
    (missing_code, CorfedoFailure.PROTOCOL_INCOMPATIBLE),
    (other_issuer, CorfedoFailure.PROTOCOL_INCOMPATIBLE),
]


def human_tokens(**overrides: Any) -> dict[str, Any]:
    return {
        "access_token": "opaque-human",
        "refresh_token": "synthetic-refresh",
        "expires_in": 3600,
        "token_type": "DPoP",
        **overrides,
    }


class Browser:
    """Plays the system browser: checks the authorization request and calls the loopback callback."""

    def __init__(self, callback: Callback = granted) -> None:
        self.authorization: dict[str, str] = {}
        self.statuses: list[int] = []
        self._callback = callback

    async def __call__(self, url: str) -> None:
        parts = urlsplit(url)
        assert f"{parts.scheme}://{parts.netloc}{parts.path}" == AUTHORIZATION_ENDPOINT
        pairs = parse_qsl(parts.query)
        self.authorization = dict(pairs)
        assert len(pairs) == len(self.authorization)
        async with httpx2.AsyncClient(trust_env=False) as http:
            redirect = self.authorization["redirect_uri"]
            for parameters in self.extra_requests():
                self.statuses.append((await http.get(f"{redirect}?{urlencode(parameters)}")).status_code)
            result = await http.get(f"{redirect}?{urlencode(self._callback(self.authorization))}")
            self.statuses.append(result.status_code)

    def extra_requests(self) -> list[dict[str, str]]:
        return []


def peer(
    script: Script,
    token: Callable[[httpx2.Request], httpx2.Response] | None = None,
    info: dict[str, Any] | None = None,
) -> list[httpx2.Request]:
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return token(request) if token else response(human_tokens())

    script.route("POST", "acme.corfedo.example", "/connect/token", handler)
    script.route(
        "GET",
        "acme.corfedo.example",
        "/api/v1/connection",
        lambda _: response(info or connection(dpop_bound=True)),
    )
    return requests


def options(browser: Browser, **overrides: Any) -> HumanAuthenticationOptions:
    values: dict[str, Any] = {"client_id": CLIENT_ID, "tenant_id": TENANT, "open_browser": browser}
    return HumanAuthenticationOptions(BASE, **(values | overrides))


def challenge(verifier: str) -> str:
    return base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()


async def test_sign_in_uses_pkce_dpop_and_a_dynamic_loopback_port() -> None:
    script = Script()
    tokens = peer(script)
    browser = Browser()
    credentials = await _sign_in(options(browser), None, script.transport())
    assert credentials.binding == BINDING
    assert credentials.access_token == "opaque-human"
    assert credentials.refresh_token == "synthetic-refresh"
    assert isinstance(credentials.proof_key, InMemoryProofKey)
    assert browser.statuses == [200]

    request = browser.authorization
    assert request["response_type"] == "code"
    assert request["client_id"] == CLIENT_ID
    assert request["code_challenge_method"] == "S256"
    assert request["resource"] == RESOURCE
    assert request["scope"].split() == [
        "corfedo:repositories:code:read",
        "corfedo:repositories:dependencies:read",
        "offline_access",
    ]
    redirect = urlsplit(request["redirect_uri"])
    assert (redirect.scheme, redirect.hostname, redirect.path) == ("http", "localhost", "/corfedo/callback")
    assert redirect.port is not None and redirect.port > 0
    assert len(request["state"]) >= 32

    (token_request,) = tokens
    body = form(token_request)
    assert body["grant_type"] == "authorization_code"
    assert body["code"] == "synthetic-code"
    assert body["redirect_uri"] == request["redirect_uri"]
    assert body["resource"] == RESOURCE
    assert body["client_id"] == CLIENT_ID
    assert "client_secret" not in body and "client_assertion" not in body
    assert challenge(body["code_verifier"]) == request["code_challenge"]
    assert 43 <= len(body["code_verifier"]) <= 128
    proof = token_request.headers["DPoP"]
    _, claims = verify_es256(jwk_public(jwt_parts(proof)[0]["jwk"]), proof)
    assert claims["htm"] == "POST" and claims["htu"] == TOKEN_ENDPOINT and "ath" not in claims
    assert jwt_parts(proof)[0]["jwk"] == {"kty": "EC", "crv": "P-256", **credentials.proof_key.public_jwk} | {
        "kty": "EC"
    }
    verification = script.requests[-1]
    assert verification.headers["Authorization"] == "DPoP opaque-human"


async def test_sign_in_defaults_to_the_corfedo_sdk_document_and_uses_a_supplied_proof_key() -> None:
    script = Script()
    peer(script, info=connection(dpop_bound=True, clientId="https://clients.corfedo.ai/sdk.json"))
    key = InMemoryProofKey()
    browser = Browser()
    credentials = await _sign_in(
        HumanAuthenticationOptions(BASE, proof_key=key, open_browser=browser), None, script.transport()
    )
    assert browser.authorization["client_id"] == "https://clients.corfedo.ai/sdk.json"
    assert credentials.binding.client_id == "https://clients.corfedo.ai/sdk.json"
    assert credentials.proof_key is key


async def test_security_ai_and_context_scopes_are_requested_only_when_given() -> None:
    script = Script()
    peer(script)
    browser = Browser()
    scopes = (
        "corfedo:repositories:security:read",
        "corfedo:ai:invoke",
        "corfedo:tenant:contexts:read",
        "corfedo:tenant:contexts:write",
        "corfedo:tenant:workspace-contexts:write",
        "offline_access",
    )
    await _sign_in(options(browser, scopes=scopes), None, script.transport())
    assert browser.authorization["scope"].split() == list(scopes)


async def test_requests_with_another_state_are_ignored() -> None:
    class Probing(Browser):
        def extra_requests(self) -> list[dict[str, str]]:
            return [
                {"code": "stolen", "state": "wrong"},
                {"error": "access_denied"},
            ]

    script = Script()
    tokens = peer(script)
    browser = Probing()
    await _sign_in(options(browser), None, script.transport())
    assert browser.statuses[:2] == [400, 400]
    assert browser.statuses[-1] == 200
    assert form(tokens[0])["code"] == "synthetic-code"


async def test_other_paths_and_methods_are_not_found() -> None:
    script = Script()
    peer(script)
    statuses: list[int] = []

    async def browser(url: str) -> None:
        request = dict(parse_qsl(urlsplit(url).query))
        redirect = urlsplit(request["redirect_uri"])
        async with httpx2.AsyncClient(trust_env=False) as http:
            statuses.append((await http.get(f"http://localhost:{redirect.port}/other")).status_code)
            statuses.append((await http.post(request["redirect_uri"], content=b"x")).status_code)
            query = urlencode({"code": "c", "state": request["state"], "iss": ISSUER})
            statuses.append((await http.get(f"{request['redirect_uri']}?{query}")).status_code)

    await _sign_in(options(Browser(), open_browser=browser), None, script.transport())
    assert statuses == [404, 404, 200]


@pytest.mark.parametrize(("callback", "expected"), CALLBACK_ERRORS)
async def test_callback_errors_are_typed_and_send_no_token_request(
    callback: Callback, expected: CorfedoFailure
) -> None:
    script = Script()
    tokens = peer(script)
    with pytest.raises(CorfedoError) as caught:
        await _sign_in(options(Browser(callback)), None, script.transport())
    assert caught.value.failure is expected
    assert caught.value.operation_id == "signIn"
    assert tokens == []


async def test_issuers_that_advertise_iss_require_it() -> None:
    script = Script()
    tokens = peer(script)
    script.route(
        "GET",
        "acme.corfedo.example",
        "/.well-known/openid-configuration",
        lambda _: response(METADATA | {"authorization_response_iss_parameter_supported": True}),
    )
    with pytest.raises(CorfedoError) as caught:
        await _sign_in(options(Browser(lambda r: {"code": "c", "state": r["state"]})), None, script.transport())
    assert caught.value.failure is CorfedoFailure.PROTOCOL_INCOMPATIBLE
    assert tokens == []


@pytest.mark.parametrize(
    ("token", "expected"),
    [
        (human_tokens(refresh_token=None), CorfedoFailure.PROTOCOL_INCOMPATIBLE),
        (human_tokens(token_type="Bearer"), CorfedoFailure.PROTOCOL_INCOMPATIBLE),
        ({"error": "invalid_grant"}, CorfedoFailure.REAUTHORIZATION_REQUIRED),
    ],
)
async def test_token_responses_need_a_dpop_refreshable_session(token: dict[str, Any], expected: CorfedoFailure) -> None:
    script = Script()
    body = {name: value for name, value in token.items() if value is not None}
    peer(script, lambda _: response(body, 400 if "error" in body else 200))
    with pytest.raises(CorfedoError) as caught:
        await _sign_in(options(Browser()), None, script.transport())
    assert caught.value.failure is expected


@pytest.mark.parametrize(
    ("constraints", "info"),
    [
        ({"tenant_id": UUID(OTHER)}, {}),
        ({"actor_id": UUID(OTHER)}, {}),
        ({}, {"clientId": "another"}),
        ({}, {"resource": "https://acme.corfedo.example/other"}),
    ],
)
async def test_sign_in_checks_identity_constraints(constraints: dict[str, Any], info: dict[str, Any]) -> None:
    script = Script()
    peer(script, info=connection(dpop_bound=True) | info)
    with pytest.raises(CorfedoError) as caught:
        await _sign_in(options(Browser(), **constraints), None, script.transport())
    assert caught.value.failure is CorfedoFailure.CONNECTION_MISMATCH


async def test_sign_in_with_an_expected_actor_succeeds() -> None:
    script = Script()
    peer(script)
    credentials = await _sign_in(options(Browser(), actor_id=ACTOR), None, script.transport())
    assert credentials.binding.actor_id == ACTOR


async def test_sign_in_has_one_deadline_and_honors_cancellation() -> None:
    script = Script()
    peer(script)

    async def never(_: str) -> None:
        return None

    with pytest.raises(CorfedoError) as caught:
        await _sign_in(options(Browser(), open_browser=never), None, script.transport(), deadline=0.2)
    assert caught.value.failure is CorfedoFailure.DEADLINE_EXCEEDED

    task = asyncio.create_task(_sign_in(options(Browser(), open_browser=never), None, script.transport()))
    await asyncio.sleep(0.1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_the_loopback_listener_is_closed_after_sign_in() -> None:
    script = Script()
    peer(script)
    browser = Browser()
    await _sign_in(options(browser), None, script.transport())
    async with httpx2.AsyncClient(trust_env=False) as http:
        with pytest.raises(httpx2.ConnectError):
            await http.get(browser.authorization["redirect_uri"])


@pytest.mark.parametrize(
    "overrides",
    [
        {"redirect_uri": "http://localhost:8080/corfedo/callback"},
        {"redirect_uri": "https://localhost/corfedo/callback"},
        {"redirect_uri": "http://127.0.0.1/corfedo/callback"},
        {"redirect_uri": "http://localhost/"},
        {"redirect_uri": "http://localhost/corfedo/callback?x=1"},
        {"redirect_uri": "http://localhost/corfedo%2Fcallback"},
        {"redirect_uri": "http://user@localhost/corfedo/callback"},
        {"scopes": ("corfedo:repositories:code:read",)},
        {"scopes": ("offline_access",)},
        {"scopes": ("openid", "offline_access", "corfedo:repositories:code:read")},
        {"scopes": ("corfedo:repositories:metadata:read", "offline_access", "corfedo:repositories:code:read")},
        {"tenant_id": UUID(int=0)},
        {"actor_id": UUID(int=0)},
        {"client_id": " "},
        {"client_id": "https://clients.example/app.json\n"},
        {"client_id": "https://clients.example/\x85app.json"},
        {"api_base_uri": "http://acme.corfedo.example/"},
    ],
)
async def test_sign_in_options_are_validated_before_io(overrides: dict[str, Any]) -> None:
    script = Script()
    values: dict[str, Any] = {"api_base_uri": BASE} | overrides
    with pytest.raises(ValueError):
        await _sign_in(HumanAuthenticationOptions(**values), None, script.transport())
    assert script.requests == []


@pytest.mark.parametrize(
    "overrides",
    [
        {"api_base_uri": None},
        {"api_base_uri": b"https://acme.corfedo.example/"},
        {"client_id": None},
        {"client_id": 7},
        {"redirect_uri": None},
        {"tenant_id": str(UUID(int=1))},
        {"actor_id": 1},
        {"scopes": list(DEFAULT_SCOPES)},
        {"scopes": (*DEFAULT_SCOPES, None)},
        {"proof_key": object()},
        {"open_browser": "firefox"},
    ],
)
async def test_sign_in_option_types_are_checked_before_io(overrides: dict[str, Any]) -> None:
    script = Script()
    values: dict[str, Any] = {"api_base_uri": BASE} | overrides
    with pytest.raises(TypeError):
        await _sign_in(HumanAuthenticationOptions(**values), None, script.transport())
    assert script.requests == []


def stored(**overrides: Any) -> CorfedoCredentials:
    values: dict[str, Any] = {
        "binding": BINDING,
        "access_token": "expired-access",
        "expires_at": datetime.now(UTC) - timedelta(minutes=1),
        "refresh_token": "old-refresh",
    }
    return CorfedoCredentials(**(values | overrides))


@pytest.mark.parametrize("bound", [False, True])
async def test_refresh_returns_replacements_without_api_inspection(bound: bool) -> None:
    script = Script()
    key = InMemoryProofKey() if bound else None
    initial = stored(proof_key=key)

    def token(request: httpx2.Request) -> httpx2.Response:
        body = form(request)
        assert body == {
            "grant_type": "refresh_token",
            "refresh_token": "old-refresh",
            "resource": RESOURCE,
            "client_id": CLIENT_ID,
        }
        assert ("DPoP" in request.headers) == bound
        return response(
            human_tokens(
                access_token="replacement-access",
                refresh_token="replacement-refresh",
                token_type="DPoP" if bound else "Bearer",
            )
        )

    requests = peer(script, token)
    replacement = await _refresh(initial, None, script.transport())
    assert replacement.binding == initial.binding
    assert (replacement.access_token, replacement.refresh_token) == ("replacement-access", "replacement-refresh")
    assert replacement.expires_at > datetime.now(UTC) + timedelta(minutes=59)
    assert replacement.proof_key is key
    assert initial.refresh_token == "old-refresh"
    assert len(requests) == 1 and script.count("/connection") == 0


@pytest.mark.parametrize(
    ("build", "expected"),
    [
        (lambda: response(human_tokens(refresh_token=None, token_type="Bearer")), CorfedoFailure.PROTOCOL_INCOMPATIBLE),
        (lambda: response({"error": "invalid_grant"}, 400), CorfedoFailure.REAUTHORIZATION_REQUIRED),
        (lambda: response({"error": "temporarily_unavailable"}, 503), CorfedoFailure.SERVICE_UNAVAILABLE),
    ],
)
async def test_failed_refreshes_are_typed_and_not_retried(
    build: Callable[[], httpx2.Response], expected: CorfedoFailure
) -> None:
    script = Script()
    requests = peer(script, lambda _: build())
    with pytest.raises(CorfedoError) as caught:
        await _refresh(stored(), None, script.transport())
    assert caught.value.failure is expected
    assert len(requests) == 1


async def test_refresh_without_a_refresh_token_requires_reauthorization() -> None:
    script = Script()
    with pytest.raises(CorfedoError) as caught:
        await _refresh(stored(refresh_token=None), None, script.transport())
    assert caught.value.failure is CorfedoFailure.REAUTHORIZATION_REQUIRED
    assert script.requests == []


async def test_verify_bounds_expiry_and_rejects_every_mismatch() -> None:
    script = Script()
    expires = datetime.now(UTC) + timedelta(minutes=30)
    script.route(
        "GET", "acme.corfedo.example", "/api/v1/connection", lambda _: response(connection(expires_at=expires))
    )
    supplied = stored(access_token="consumer-token", expires_at=datetime.now(UTC) + timedelta(days=1))
    result = await _verify(supplied, None, script.transport())
    assert result.binding == BINDING
    assert abs((result.expires_at - expires).total_seconds()) < 1
    assert script.requests[0].headers["Authorization"] == "Bearer consumer-token"
    for changed in (
        {"tenantId": OTHER},
        {"actorId": OTHER},
        {"clientConnectionId": OTHER},
        {"clientId": "another-client"},
        {"resource": "https://acme.corfedo.example/another-resource"},
    ):
        script = Script()
        script.route(
            "GET", "acme.corfedo.example", "/api/v1/connection", lambda _, c=changed: response(connection() | c)
        )
        with pytest.raises(CorfedoError) as caught:
            await _verify(supplied, None, script.transport())
        assert caught.value.failure is CorfedoFailure.CONNECTION_MISMATCH


async def test_verify_and_refresh_require_complete_bindings() -> None:
    for binding in (replace(BINDING, tenant_id=UUID(int=0)), replace(BINDING, client_id="")):
        with pytest.raises(ValueError):
            await CorfedoAuthentication.verify(stored(binding=binding))
        with pytest.raises(ValueError):
            await CorfedoAuthentication.refresh(stored(binding=binding), CorfedoClientOptions())


def test_authentication_has_only_static_methods() -> None:
    with pytest.raises(TypeError):
        CorfedoAuthentication()
