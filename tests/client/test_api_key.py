import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from cryptography.hazmat.primitives.asymmetric import ec

from corfedo import CorfedoApiKey, CorfedoClient
from corfedo._auth.api_key import private_jwk

from .fixtures import ACTOR, BASE, CLIENT_ID, CONNECTION, TENANT, b64url, key_json

Defect = Callable[[dict[str, Any]], None]


def test_valid_keys_are_parsed_and_redacted() -> None:
    text, key = key_json()
    parsed = CorfedoApiKey.from_json(text)
    assert (parsed.api_base_uri, parsed.client_id) == (BASE, CLIENT_ID)
    assert (parsed.client_connection_id, parsed.tenant_id, parsed.actor_id) == (CONNECTION, TENANT, ACTOR)
    assert parsed.key_id == json.loads(text)["key"]["kid"]
    assert repr(parsed) == f"[API key {CLIENT_ID}/{parsed.key_id}]"
    assert str(parsed) == repr(parsed)
    d = json.loads(text)["key"]["d"]
    assert d not in repr(parsed)
    numbers = key.private_numbers()
    assert private_jwk(parsed)["d"] == b64url(numbers.private_value.to_bytes(32, "big"))


def _set(path: list[str], value: Any) -> Defect:
    def apply(document: dict[str, Any]) -> None:
        target = document
        for name in path[:-1]:
            target = target[name]
        target[path[-1]] = value

    return apply


def _remove(path: list[str]) -> Defect:
    def apply(document: dict[str, Any]) -> None:
        target = document
        for name in path[:-1]:
            target = target[name]
        del target[path[-1]]

    return apply


OTHER = ec.generate_private_key(ec.SECP256R1())

DEFECTS: list[tuple[str, Defect]] = [
    ("type", _set(["type"], "secret-type")),
    ("unknown root member", _set(["version"], 1)),
    ("unknown root member text", _set(["unknown"], "secret-unknown")),
    ("whitespace client ID", _set(["clientId"], " ")),
    ("long client ID", _set(["clientId"], "a" * 101)),
    ("empty client ID", _set(["clientId"], "")),
    ("control character in client ID", _set(["clientId"], "a\u0001")),
    ("unknown key member", _set(["key", "unknown"], True)),
    ("missing kid", _remove(["key", "kid"])),
    ("empty kid", _set(["key", "kid"], "")),
    ("wrong kid", _set(["key", "kid"], "a" * 43)),
    ("curve", _set(["key", "crv"], "P-384")),
    ("key type", _set(["key", "kty"], "RSA")),
    ("invalid base64 scalar", _set(["key", "d"], "secret-invalid-base64!")),
    ("short coordinate", _set(["key", "x"], "AQ")),
    ("padded coordinate", _set(["key", "x"], "AQ==")),
    ("alg member", _set(["key", "alg"], "RS256")),
    ("use member", _set(["key", "use"], "enc")),
    ("key_ops member", _set(["key", "key_ops"], ["decrypt"])),
    ("other private scalar", _set(["key", "d"], b64url(OTHER.private_numbers().private_value.to_bytes(32, "big")))),
    ("null key", _set(["key"], None)),
    ("non-string client ID", _set(["clientId"], 5)),
    ("HTTP base", _set(["apiBaseUri"], "http://acme.corfedo.example/")),
    ("user info", _set(["apiBaseUri"], "https://user:secret@acme.corfedo.example/")),
    ("base without slash", _set(["apiBaseUri"], "https://acme.corfedo.example/deployment")),
    ("base with query", _set(["apiBaseUri"], "https://acme.corfedo.example/?a=1")),
    ("base with fragment", _set(["apiBaseUri"], "https://acme.corfedo.example/#a")),
    ("base with percent", _set(["apiBaseUri"], "https://acme.corfedo.example/a%20b/")),
    ("base with dot segment", _set(["apiBaseUri"], "https://acme.corfedo.example/a/../")),
    ("base with backslash", _set(["apiBaseUri"], "https://acme.corfedo.example/a\\b/")),
    ("empty connection ID", _set(["clientConnectionId"], "00000000-0000-0000-0000-000000000000")),
    ("empty tenant ID", _set(["tenantId"], "00000000-0000-0000-0000-000000000000")),
    ("empty actor ID", _set(["actorId"], "00000000-0000-0000-0000-000000000000")),
    ("malformed actor ID", _set(["actorId"], "{11111111-1111-1111-1111-111111111111}")),
]


@pytest.mark.parametrize("defect", [d for _, d in DEFECTS], ids=[name for name, _ in DEFECTS])
def test_malformed_keys_never_echo_input(defect: Defect) -> None:
    document = json.loads(key_json()[0])
    defect(document)
    with pytest.raises(ValueError) as raised:
        CorfedoApiKey.from_json(json.dumps(document))
    assert str(raised.value) == "The API-key file is invalid."
    assert raised.value.__cause__ is None and raised.value.__suppress_context__
    assert "secret" not in str(raised.value)


@pytest.mark.parametrize(
    "member", ["type", "apiBaseUri", "clientId", "clientConnectionId", "tenantId", "actorId", "key"]
)
def test_missing_members_are_rejected(member: str) -> None:
    document = json.loads(key_json()[0])
    del document[member]
    with pytest.raises(ValueError, match=r"The API-key file is invalid\."):
        CorfedoApiKey.from_json(json.dumps(document))


@pytest.mark.parametrize("text", ["{}", "null", "{", "[]"])
def test_non_objects_are_rejected(text: str) -> None:
    with pytest.raises(ValueError, match=r"The API-key file is invalid\."):
        CorfedoApiKey.from_json(text)


def test_duplicate_members_are_rejected() -> None:
    text = key_json()[0]
    with pytest.raises(ValueError, match=r"The API-key file is invalid\."):
        CorfedoApiKey.from_json(text.replace('"kty": "EC"', '"kty": "EC", "kty": "EC"'))
    with pytest.raises(ValueError, match=r"The API-key file is invalid\."):
        CorfedoApiKey.from_json(text.replace('"type": ', '"type": "corfedo_api_key", "type": '))


def test_the_constructor_is_not_public() -> None:
    with pytest.raises(TypeError):
        CorfedoApiKey()


async def test_file_loading_bounds_the_file_and_rejects_invalid_utf8(tmp_path: Path) -> None:
    path = tmp_path / "key.json"
    path.write_text(key_json()[0], encoding="utf-8")
    assert (CorfedoApiKey.from_file(path)).client_id == CLIENT_ID
    client = CorfedoClient.from_api_key_file(path)
    await client.aclose()
    for content in (b"\xff", b"", b" " * 65537):
        path.write_bytes(content)
        with pytest.raises(ValueError, match=r"The API-key file is invalid\."):
            CorfedoApiKey.from_file(path)
    path.write_bytes(key_json()[0].encode().ljust(65536))
    assert (CorfedoApiKey.from_file(path)).client_id == CLIENT_ID
