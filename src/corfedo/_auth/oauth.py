"""OAuth requests through Authlib with the Corfedo HTTP policy.

Token requests use issuer-origin HTTPS only, no redirects, cookies or decompression,
responses bounded to 256 KiB and no retries. Callers bound the whole acquisition with
one deadline.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime
from http.cookiejar import CookieJar, DefaultCookiePolicy
from typing import Any, cast
from urllib.parse import urlsplit

import httpx2
from authlib.common.urls import add_params_to_qs  # pyright: ignore[reportUnknownVariableType]
from authlib.integrations.httpx_client import AsyncOAuth2Client, OAuthError
from authlib.oauth2.rfc7523 import private_key_jwt_sign  # pyright: ignore[reportUnknownVariableType]

from .._errors import CorfedoError, CorfedoFailure
from .._http.transport import read_bounded
from .dpop import ProofKey, create_proof

_MAXIMUM_OAUTH_BYTES = 256 * 1024
_ASSERTION_TYPE = "urn:ietf:params:oauth:client-assertion-type:jwt-bearer"

_OAUTH_FAILURES = {
    "invalid_grant": CorfedoFailure.REAUTHORIZATION_REQUIRED,
    "server_error": CorfedoFailure.SERVICE_UNAVAILABLE,
    "temporarily_unavailable": CorfedoFailure.SERVICE_UNAVAILABLE,
    "access_denied": CorfedoFailure.ACCESS_DENIED,
    "invalid_client": CorfedoFailure.AUTHENTICATION_REQUIRED,
    "unauthorized_client": CorfedoFailure.AUTHENTICATION_REQUIRED,
    "invalid_scope": CorfedoFailure.INVALID_REQUEST,
    "invalid_target": CorfedoFailure.INVALID_REQUEST,
}


class TokenSet:
    """Tokens from one token response; expiry is a UTC datetime."""

    __slots__ = ("access_token", "expires_at", "proof_key", "refresh_token")

    def __init__(
        self, access_token: str, refresh_token: str | None, expires_at: datetime, proof_key: ProofKey | None
    ) -> None:
        self.access_token = access_token
        self.refresh_token = refresh_token
        self.expires_at = expires_at
        self.proof_key = proof_key

    def __repr__(self) -> str:
        return "[credentials redacted]"


def _origin(url: str) -> tuple[str, str, int]:
    parts = urlsplit(url)
    return parts.scheme, (parts.hostname or "").lower(), parts.port or 443


class _IssuerPolicy(httpx2.AsyncBaseTransport):
    """Restricts OAuth traffic to the issuer origin and bounds undecoded responses."""

    def __init__(self, issuer: str, inner: httpx2.AsyncBaseTransport) -> None:
        self._origin = _origin(issuer)
        self._inner = inner

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        url = request.url
        if (url.scheme, url.host.lower(), url.port or 443) != self._origin or url.userinfo or url.fragment:
            raise CorfedoError(CorfedoFailure.PROTOCOL_INCOMPATIBLE, "oauthEndpoint")
        request.headers["Accept-Encoding"] = "identity"
        response = await self._inner.handle_async_request(request)
        try:
            if 300 <= response.status_code < 400 or "Content-Encoding" in response.headers:
                raise CorfedoError(CorfedoFailure.PROTOCOL_INCOMPATIBLE, "oauthResponse")
            body = await read_bounded(response, _MAXIMUM_OAUTH_BYTES, "oauthResponse")
        finally:
            await response.aclose()
        return httpx2.Response(response.status_code, headers=response.headers, content=body, request=request)

    async def aclose(self) -> None:
        await self._inner.aclose()


class _ClientAssertion:
    """private_key_jwt client authentication (RFC 7523) with the API-key assertion key.

    Assertions are ES256 with header typ ``client-authentication+jwt`` and the key's kid,
    the issuer URL as audience, a fresh jti and a 60-second lifetime.
    """

    name = "corfedo_private_key_jwt"

    def __init__(self, issuer: str, key: dict[str, str]) -> None:
        self._issuer = issuer
        self._key = key

    def __call__(self, auth: Any, method: str, uri: str, headers: Any, body: Any) -> tuple[str, Any, str]:
        # Authlib is untyped; private_key_jwt_sign returns the compact JWS as text.
        assertion: Any = private_key_jwt_sign(
            self._key,
            client_id=auth.client_id,
            token_endpoint=self._issuer,
            alg="ES256",
            header={"typ": "client-authentication+jwt", "kid": self._key["kid"]},
            expires_in=60,
        )
        parameters = {
            "client_id": auth.client_id,
            "client_assertion_type": _ASSERTION_TYPE,
            "client_assertion": assertion,
        }
        return uri, headers, add_params_to_qs(body or "", parameters)

    def __repr__(self) -> str:
        return "[client assertion redacted]"


class OAuthClient:
    """OAuth client for one issuer, client and resource."""

    def __init__(
        self,
        issuer: str,
        client_id: str,
        resource: str,
        *,
        assertion_key: dict[str, str] | None = None,
        proof_key: ProofKey | None = None,
        redirect_uri: str | None = None,
        transport: httpx2.AsyncBaseTransport | None = None,
    ) -> None:
        self.issuer = issuer
        self.resource = resource
        self._proof_key = proof_key
        method = _ClientAssertion.name if assertion_key is not None else "none"
        # Authlib is untyped; its client is used through the documented methods below.
        self._client: Any = AsyncOAuth2Client(
            client_id=client_id,
            token_endpoint_auth_method=method,
            redirect_uri=redirect_uri,
            code_challenge_method="S256",
            transport=_IssuerPolicy(issuer, transport or httpx2.AsyncHTTPTransport(retries=0)),
            follow_redirects=False,
            cookies=CookieJar(policy=DefaultCookiePolicy(allowed_domains=[])),
            timeout=httpx2.Timeout(None, connect=10.0),
            trust_env=False,
        )
        if assertion_key is not None:
            self._client.register_client_auth_method(_ClientAssertion(issuer, assertion_key))
        self._metadata: dict[str, Any] | None = None

    async def metadata(self) -> dict[str, Any]:
        """The issuer's discovery metadata; its issuer must equal the discovered issuer."""
        if self._metadata is None:
            url = self.issuer.rstrip("/") + "/.well-known/openid-configuration"
            try:
                response: httpx2.Response = await self._client.request(
                    "GET", url, headers={"Accept": "application/json"}, withhold_token=True
                )
            except httpx2.TransportError:
                raise CorfedoError(CorfedoFailure.TRANSPORT_FAILURE, "oauthMetadata") from None
            if response.status_code in (502, 503, 504):
                raise CorfedoError(
                    CorfedoFailure.SERVICE_UNAVAILABLE, "oauthMetadata", status_code=response.status_code
                )
            try:
                document: Any = response.json() if response.status_code == 200 else None
            except ValueError:
                document = None
            if not isinstance(document, dict):
                raise CorfedoError(CorfedoFailure.PROTOCOL_INCOMPATIBLE, "oauthMetadata")
            document = cast(dict[str, Any], document)
            if document.get("issuer") != self.issuer or not isinstance(document.get("token_endpoint"), str):
                raise CorfedoError(CorfedoFailure.PROTOCOL_INCOMPATIBLE, "oauthMetadata")
            self._metadata = document
            return document
        return self._metadata

    async def _token(self, operation: str, **parameters: Any) -> TokenSet:
        metadata = await self.metadata()
        endpoint: str = metadata["token_endpoint"]
        headers = {"Accept": "application/json", "Content-Type": "application/x-www-form-urlencoded;charset=UTF-8"}
        if self._proof_key is not None:
            headers["DPoP"] = create_proof(self._proof_key, "POST", endpoint)
        try:
            token: dict[str, Any] = await self._client.fetch_token(
                endpoint, headers=headers, resource=self.resource, **parameters
            )
        except OAuthError as error:
            raise CorfedoError(
                _OAUTH_FAILURES.get(error.error or "", CorfedoFailure.PROTOCOL_INCOMPATIBLE), operation
            ) from None
        except httpx2.HTTPStatusError as error:
            failure = (
                CorfedoFailure.SERVICE_UNAVAILABLE
                if error.response.status_code >= 500
                else CorfedoFailure.PROTOCOL_INCOMPATIBLE
            )
            raise CorfedoError(failure, operation, status_code=error.response.status_code) from None
        except httpx2.TransportError:
            raise CorfedoError(CorfedoFailure.TRANSPORT_FAILURE, operation) from None
        except ValueError:
            raise CorfedoError(CorfedoFailure.PROTOCOL_INCOMPATIBLE, operation) from None
        expected = "bearer" if self._proof_key is None else "dpop"
        access = token.get("access_token")
        expires = token.get("expires_at")
        refresh = token.get("refresh_token")
        if (
            str(token.get("token_type", "")).lower() != expected
            or not isinstance(access, str)
            or not access
            or not isinstance(expires, int)
            or expires <= time.time()
            or (refresh is not None and not isinstance(refresh, str))
        ):
            raise CorfedoError(CorfedoFailure.PROTOCOL_INCOMPATIBLE, "tokenResponse")
        return TokenSet(access, refresh or None, datetime.fromtimestamp(expires, UTC), self._proof_key)

    async def client_credentials(self) -> TokenSet:
        """API-key acquisition: no scope parameter and no refresh token."""
        tokens = await self._token("authenticateApiKey", grant_type="client_credentials")
        if tokens.refresh_token is not None:
            raise CorfedoError(CorfedoFailure.PROTOCOL_INCOMPATIBLE, "authenticateApiKey")
        return tokens

    async def authorization_url(self, scopes: list[str], code_verifier: str, state: str) -> str:
        """The PKCE S256 authorization request URL for the loopback redirect URI."""
        metadata = await self.metadata()
        endpoint = metadata.get("authorization_endpoint")
        if not isinstance(endpoint, str) or urlsplit(endpoint).scheme != "https":
            raise CorfedoError(CorfedoFailure.PROTOCOL_INCOMPATIBLE, "oauthMetadata")
        url: str
        url, _ = self._client.create_authorization_url(
            endpoint, state=state, code_verifier=code_verifier, scope=" ".join(scopes), resource=self.resource
        )
        return url

    async def authorization_code(self, callback: dict[str, str], code_verifier: str) -> TokenSet:
        """Exchanges the code of a loopback callback whose state was already checked.

        Error responses are typed; an ``iss`` parameter must name the issuer, and is required
        when the issuer advertises it. A refresh token is required.
        """
        metadata = await self.metadata()
        error = callback.get("error")
        if error is not None:
            raise CorfedoError(_OAUTH_FAILURES.get(error, CorfedoFailure.PROTOCOL_INCOMPATIBLE), "signIn")
        issuer = callback.get("iss")
        code = callback.get("code")
        if (
            (issuer is None and metadata.get("authorization_response_iss_parameter_supported") is True)
            or (issuer is not None and issuer != self.issuer)
            or not code
        ):
            raise CorfedoError(CorfedoFailure.PROTOCOL_INCOMPATIBLE, "signIn")
        tokens = await self._token("signIn", grant_type="authorization_code", code=code, code_verifier=code_verifier)
        if tokens.refresh_token is None:
            raise CorfedoError(CorfedoFailure.PROTOCOL_INCOMPATIBLE, "signIn")
        return tokens

    async def refresh(self, refresh_token: str) -> TokenSet:
        """One refresh-token grant; the response must carry a refresh token."""
        tokens = await self._token("refresh", grant_type="refresh_token", refresh_token=refresh_token)
        if tokens.refresh_token is None:
            raise CorfedoError(CorfedoFailure.PROTOCOL_INCOMPATIBLE, "refresh")
        return tokens

    async def aclose(self) -> None:
        await self._client.aclose()
