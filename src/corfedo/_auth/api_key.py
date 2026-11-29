"""API-key files: strict parsing and validation."""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any
from uuid import UUID

from cryptography.hazmat.primitives.asymmetric import ec

from .._http.endpoint_policy import validate_base
from .dpop import coordinate, thumbprint

_INVALID = "The API-key file is invalid."
_GUID = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
_FILE_MEMBERS = {"type", "apiBaseUri", "clientId", "clientConnectionId", "tenantId", "actorId", "key"}
_KEY_MEMBERS = {"kty", "crv", "kid", "x", "y", "d"}


class _Invalid(Exception):
    pass


def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name, value in pairs:
        if name in result:
            raise _Invalid
        result[name] = value
    return result


def _guid(value: object) -> UUID:
    if not isinstance(value, str) or not _GUID.fullmatch(value):
        raise _Invalid
    parsed = UUID(value)
    if parsed.int == 0:
        raise _Invalid
    return parsed


def _members(value: object, names: set[str]) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != names:  # pyright: ignore[reportUnknownArgumentType]
        raise _Invalid
    return value  # pyright: ignore[reportUnknownVariableType]


class CorfedoApiKey:
    """Immutable API-key material and fixed connection binding. Each client derives its own signing key."""

    __slots__ = ("_jwk", "actor_id", "api_base_uri", "client_connection_id", "client_id", "key_id", "tenant_id")

    api_base_uri: str
    client_id: str
    key_id: str
    client_connection_id: UUID
    tenant_id: UUID
    actor_id: UUID

    def __init__(self) -> None:
        raise TypeError("Use CorfedoApiKey.from_json or CorfedoApiKey.from_file.")

    @classmethod
    def from_json(cls, text: str) -> CorfedoApiKey:
        """Parses and validates API-key JSON; every failure is the same generic ValueError."""
        try:
            document = _members(json.loads(text, object_pairs_hook=_reject_duplicates), _FILE_MEMBERS)
            key = _members(document["key"], _KEY_MEMBERS)
            base = document["apiBaseUri"]
            client_id = document["clientId"]
            if document["type"] != "corfedo_api_key" or not isinstance(base, str) or not isinstance(client_id, str):
                raise _Invalid
            validate_base(base)
            if not 1 <= len(client_id) <= 100 or any(c.isspace() or unicodedata.category(c) == "Cc" for c in client_id):
                raise _Invalid
            if key["kty"] != "EC" or key["crv"] != "P-256":
                raise _Invalid
            x, y, d = coordinate(key["x"]), coordinate(key["y"]), coordinate(key["d"])
            if key["kid"] != thumbprint(key["x"], key["y"]):
                raise _Invalid
            derived = ec.derive_private_key(int.from_bytes(d, "big"), ec.SECP256R1()).public_key().public_numbers()
            if derived.x.to_bytes(32, "big") != x or derived.y.to_bytes(32, "big") != y:
                raise _Invalid
            result = object.__new__(cls)
            result.api_base_uri = base
            result.client_id = client_id
            result.key_id = key["kid"]
            result.client_connection_id = _guid(document["clientConnectionId"])
            result.tenant_id = _guid(document["tenantId"])
            result.actor_id = _guid(document["actorId"])
            result._jwk = {"kty": "EC", "crv": "P-256", "kid": key["kid"], "x": key["x"], "y": key["y"], "d": key["d"]}
            return result
        except (_Invalid, ValueError, TypeError, KeyError, RecursionError):
            raise ValueError(_INVALID) from None

    @classmethod
    def from_file(cls, path: str | Path) -> CorfedoApiKey:
        """Reads a strict UTF-8 API-key file of 1 byte to 64 KiB."""
        with open(path, "rb") as file:
            data = file.read(65537)
        if not 1 <= len(data) <= 65536:
            raise ValueError(_INVALID)
        try:
            text = data.decode("utf-8", "strict")
        except UnicodeDecodeError:
            raise ValueError(_INVALID) from None
        return cls.from_json(text)

    def __repr__(self) -> str:
        return f"[API key {self.client_id}/{self.key_id}]"

    __str__ = __repr__


def private_jwk(key: CorfedoApiKey) -> dict[str, str]:
    """The private assertion key as a JWK, for signing client assertions; internal to the SDK."""
    return dict(key._jwk)  # pyright: ignore[reportPrivateUsage]
