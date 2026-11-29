"""Anonymous authentication discovery from the selected workspace."""

from __future__ import annotations

import asyncio
import json
import warnings
from dataclasses import dataclass

import httpx2

from .._errors import CorfedoError, CorfedoFailure
from .._http.endpoint_policy import validate_base, validate_identity
from .._http.transport import read_bounded

_OPERATION = "discoverAuthentication"


@dataclass(frozen=True, slots=True)
class AuthenticationDiscovery:
    """Public authentication configuration advertised by the selected workspace."""

    issuer: str
    resource: str


async def discover(api_base_uri: str, http: httpx2.AsyncClient, deadline: float) -> AuthenticationDiscovery:
    """GET api/v1/authentication without credentials; metadata is bounded to 16 KiB."""
    validate_base(api_base_uri)
    try:
        async with asyncio.timeout(deadline):
            request = http.build_request(
                "GET",
                api_base_uri + "api/v1/authentication",
                headers={"Accept": "application/json", "Accept-Encoding": "identity"},
            )
            response = await http.send(request, stream=True)
            try:
                status = response.status_code
                if status == 404:
                    raise CorfedoError(CorfedoFailure.PROTOCOL_INCOMPATIBLE, _OPERATION, status_code=status)
                if status in (502, 503, 504):
                    raise CorfedoError(CorfedoFailure.SERVICE_UNAVAILABLE, _OPERATION, status_code=status)
                media = response.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
                if status != 200 or media != "application/json" or "Content-Encoding" in response.headers:
                    raise CorfedoError(CorfedoFailure.PROTOCOL_INCOMPATIBLE, _OPERATION, status_code=status)
                body = await read_bounded(response, 16 * 1024, _OPERATION)
            finally:
                await response.aclose()
    except TimeoutError:
        raise CorfedoError(CorfedoFailure.DEADLINE_EXCEEDED, _OPERATION) from None
    except httpx2.TransportError:
        raise CorfedoError(CorfedoFailure.TRANSPORT_FAILURE, _OPERATION) from None
    try:
        document = json.loads(body.decode("utf-8", "strict"))
        issuer, resource = document["issuer"], document["resource"]
        if not all(isinstance(value, str) for value in (issuer, resource)):
            raise ValueError
        validate_identity(issuer)
        validate_identity(resource)
    except (ValueError, TypeError, KeyError, UnicodeDecodeError):
        raise CorfedoError(CorfedoFailure.PROTOCOL_INCOMPATIBLE, _OPERATION) from None
    # The issuer is the workspace's current address; a previous address keeps working but should be replaced.
    if issuer != api_base_uri:
        warnings.warn(
            f"The Corfedo workspace at {api_base_uri} is now at {issuer}; update the configured address.",
            UserWarning,
            stacklevel=2,
        )
    return AuthenticationDiscovery(issuer, resource)
