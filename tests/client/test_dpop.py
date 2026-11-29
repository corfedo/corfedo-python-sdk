import hashlib
import time

import pytest

from corfedo import InMemoryProofKey
from corfedo._auth.dpop import create_proof, target_uri, thumbprint

from .fixtures import b64url, jwk_public, verify_es256


def test_api_proofs_bind_method_target_and_token() -> None:
    key = InMemoryProofKey()
    before = int(time.time())
    proof = create_proof(key, "POST", "https://API.example:443/deployment/api/v1/search?x=1#f", "token-value")
    header, payload = verify_es256(jwk_public(key.public_jwk), proof)
    assert header == {
        "typ": "dpop+jwt",
        "alg": "ES256",
        "jwk": {"kty": "EC", "crv": "P-256", **{k: key.public_jwk[k] for k in ("x", "y")}},
    }
    assert list(header) == ["typ", "alg", "jwk"]
    assert list(payload) == ["jti", "htm", "htu", "iat", "ath"]
    assert payload["htm"] == "POST"
    assert payload["htu"] == "https://api.example/deployment/api/v1/search"
    assert before <= payload["iat"] <= int(time.time())
    assert payload["ath"] == b64url(hashlib.sha256(b"token-value").digest())
    assert len(payload["jti"]) == 22


def test_token_request_proofs_have_no_token_hash_and_fresh_ids() -> None:
    key = InMemoryProofKey()
    first = verify_es256(jwk_public(key.public_jwk), create_proof(key, "POST", "https://issuer.example/connect/token"))[
        1
    ]
    second = verify_es256(
        jwk_public(key.public_jwk), create_proof(key, "POST", "https://issuer.example/connect/token")
    )[1]
    assert "ath" not in first
    assert first["jti"] != second["jti"]


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://api.example/a?b=c", "https://api.example/a"),
        ("https://api.example:8443/a", "https://api.example:8443/a"),
        ("HTTPS://Api.Example/A", "https://api.example/A"),
        ("https://api.example", "https://api.example/"),
    ],
)
def test_htu_excludes_query_and_fragment(url: str, expected: str) -> None:
    assert target_uri(url) == expected


def test_public_jwk_and_proof_key_reject_private_material() -> None:
    key = InMemoryProofKey()
    assert set(key.public_jwk) == {"kty", "crv", "x", "y"}
    assert repr(key) == "[proof key redacted]"

    class Leaky:
        @property
        def public_jwk(self) -> dict[str, str]:
            return {**key.public_jwk, "d": "AAAA"}

        def sign(self, message: bytes) -> bytes:
            return key.sign(message)

    with pytest.raises(ValueError):
        create_proof(Leaky(), "GET", "https://api.example/")


def test_thumbprint_is_rfc7638() -> None:
    x, y = "f83OJ3D2xF1Bg8vub9tLe1gHMzV76e8Tus9uPHvRVEU", "x_FEzRu9m36HLN_tue659LNpXW6pCyStikYjKIWI5a0"
    canonical = f'{{"crv":"P-256","kty":"EC","x":"{x}","y":"{y}"}}'.encode()
    assert thumbprint(x, y) == b64url(hashlib.sha256(canonical).digest())
