"""Scripted API and issuer peers for client tests. Test keys only."""

from __future__ import annotations

import base64
import hashlib
import json
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import parse_qsl
from uuid import UUID

import httpx2
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature

from corfedo import ConnectionBinding, CorfedoApiKey, CorfedoClient, CorfedoCredentials
from corfedo._auth.binding import Lease

BASE = "https://acme.corfedo.example/"
ISSUER = BASE
TOKEN_ENDPOINT = BASE + "connect/token"
AUTHORIZATION_ENDPOINT = BASE + "connect/authorize"
RESOURCE = "https://acme.corfedo.example/api"
CLIENT_ID = "sdk-test"
ACTOR = UUID("11111111-1111-1111-1111-111111111111")
TENANT = UUID("22222222-2222-2222-2222-222222222222")
CONNECTION = UUID("33333333-3333-3333-3333-333333333333")
REPOSITORY = "github.com/corfedo/corfedo-platform"
PATH = "src/Search.cs"
REVISION = "0123456789abcdef0123456789abcdef01234567"
CORRELATION = "44444444-4444-4444-4444-444444444444"

DISCOVERY = {"issuer": ISSUER, "resource": RESOURCE, "dpop": {"algs": ["ES256"]}}
METADATA = {"issuer": ISSUER, "token_endpoint": TOKEN_ENDPOINT, "authorization_endpoint": AUTHORIZATION_ENDPOINT}

BINDING = ConnectionBinding(BASE, ISSUER, RESOURCE, CLIENT_ID, TENANT, ACTOR, CONNECTION)

Handler = Callable[[httpx2.Request], Awaitable[httpx2.Response] | httpx2.Response]


def b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def b64url_decode(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def key_json(key: ec.EllipticCurvePrivateKey | None = None, **overrides: Any) -> tuple[str, ec.EllipticCurvePrivateKey]:
    key = key or ec.generate_private_key(ec.SECP256R1())
    numbers = key.private_numbers()
    x = b64url(numbers.public_numbers.x.to_bytes(32, "big"))
    y = b64url(numbers.public_numbers.y.to_bytes(32, "big"))
    kid = b64url(hashlib.sha256(f'{{"crv":"P-256","kty":"EC","x":"{x}","y":"{y}"}}'.encode()).digest())
    document: dict[str, Any] = {
        "type": "corfedo_api_key",
        "apiBaseUri": BASE,
        "clientId": CLIENT_ID,
        "clientConnectionId": str(CONNECTION),
        "tenantId": str(TENANT),
        "actorId": str(ACTOR),
        "key": {
            "kty": "EC",
            "crv": "P-256",
            "kid": kid,
            "x": x,
            "y": y,
            "d": b64url(numbers.private_value.to_bytes(32, "big")),
        },
    }
    document.update(overrides)
    return json.dumps(document), key


def connection(
    *, kind: str = "interactive", dpop_bound: bool = False, expires_at: datetime | None = None, **overrides: Any
) -> dict[str, Any]:
    info: dict[str, Any] = {
        "tenantId": str(TENANT),
        "actorId": str(ACTOR),
        "clientConnectionId": str(CONNECTION),
        "clientId": CLIENT_ID,
        "resource": RESOURCE,
        "kind": kind,
        "actorKind": "serviceAccount" if kind == "apiKey" else "user",
        "dpopBound": dpop_bound,
        "permissions": {"repository": ["codeRead"], "tenant": []},
        "repositorySelection": {"mode": "all", "count": 0},
        "expiresAt": (expires_at or datetime.now(UTC) + timedelta(hours=1)).isoformat().replace("+00:00", "Z"),
    }
    info.update(overrides)
    return info


def response(
    body: Any = None, status: int = 200, headers: dict[str, str] | None = None, raw: bytes | None = None
) -> httpx2.Response:
    """An unread response, as a network transport returns it."""
    content = raw if raw is not None else json.dumps(body).encode()
    merged = {"Content-Type": "application/json", "Content-Length": str(len(content))}
    merged.update(headers or {})
    return httpx2.Response(status, headers=merged, stream=httpx2.ByteStream(content))


def failure(code: str, status: int, **extra: Any) -> httpx2.Response:
    body = {"code": code, "message": "opaque-test-token raw secret body", "correlationId": CORRELATION, **extra}
    return response(body, status, {"X-Correlation-ID": CORRELATION})


def jwt_parts(token: str) -> tuple[dict[str, Any], dict[str, Any], bytes, str]:
    header, payload, signature = token.split(".")
    return (
        json.loads(b64url_decode(header)),
        json.loads(b64url_decode(payload)),
        b64url_decode(signature),
        f"{header}.{payload}",
    )


def verify_es256(public: ec.EllipticCurvePublicKey, token: str) -> tuple[dict[str, Any], dict[str, Any]]:
    header, payload, signature, signing_input = jwt_parts(token)
    assert len(signature) == 64
    der = encode_dss_signature(int.from_bytes(signature[:32], "big"), int.from_bytes(signature[32:], "big"))
    public.verify(der, signing_input.encode("ascii"), ec.ECDSA(hashes.SHA256()))
    return header, payload


def jwk_public(jwk: dict[str, str]) -> ec.EllipticCurvePublicKey:
    x = int.from_bytes(b64url_decode(jwk["x"]), "big")
    y = int.from_bytes(b64url_decode(jwk["y"]), "big")
    return ec.EllipticCurvePublicNumbers(x, y, ec.SECP256R1()).public_key()


def form(request: httpx2.Request) -> dict[str, str]:
    return dict(parse_qsl(request.content.decode()))


class Script:
    """Routes requests by host and path to handlers and records them."""

    def __init__(self) -> None:
        self.requests: list[httpx2.Request] = []
        self.routes: dict[str, Handler] = {}
        self.routes["GET acme.corfedo.example /api/v1/authentication"] = lambda _: response(DISCOVERY)
        self.routes["GET acme.corfedo.example /.well-known/openid-configuration"] = lambda _: response(METADATA)

    def route(self, method: str, host: str, path: str, handler: Handler) -> None:
        self.routes[f"{method} {host} {path}"] = handler

    def count(self, path: str) -> int:
        return sum(1 for request in self.requests if request.url.path.endswith(path))

    async def __call__(self, request: httpx2.Request) -> httpx2.Response:
        await request.aread()
        self.requests.append(request)
        handler = self.routes.get(f"{request.method} {request.url.host} {request.url.path}")
        if handler is None:
            raise AssertionError(f"Unexpected request {request.method} {request.url}")
        result = handler(request)
        return await result if isinstance(result, Awaitable) else result

    def transport(self) -> httpx2.MockTransport:
        return httpx2.MockTransport(self)


class FixedCredential:
    def __init__(
        self, token: str = "opaque-test-credential", binding: ConnectionBinding = BINDING, proof_key: Any = None
    ) -> None:
        self.lease = Lease(token, binding, datetime.now(UTC) + timedelta(hours=1), proof_key)

    async def acquire(self) -> Lease:
        return self.lease


def session(binding: ConnectionBinding = BINDING) -> CorfedoCredentials:
    return CorfedoCredentials(binding, "opaque-test-credential", datetime.now(UTC) + timedelta(hours=1))


def scripted_client(script: Script, **options: Any) -> CorfedoClient:
    """A client with a fixed bearer credential against the scripted API."""
    from corfedo import CorfedoClientOptions

    return CorfedoClient._create(  # pyright: ignore[reportPrivateUsage]
        session(), CorfedoClientOptions(**options), script.transport(), FixedCredential()
    )


def api_key_client(script: Script, key: str | None = None, **options: Any) -> CorfedoClient:
    from corfedo import CorfedoClientOptions

    text = key or key_json()[0]
    return CorfedoClient._create(  # pyright: ignore[reportPrivateUsage]
        CorfedoApiKey.from_json(text), CorfedoClientOptions(**options), script.transport()
    )
