"""DPoP proof keys and proofs (RFC 9449) and RFC 7638 thumbprints."""

from __future__ import annotations

import base64
import hashlib
import json
import re
import secrets
import time
from typing import Protocol, runtime_checkable
from urllib.parse import urlsplit

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature

_BASE64URL = re.compile(r"[A-Za-z0-9_-]+")


def b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def coordinate(text: object) -> bytes:
    """Decodes a canonical unpadded base64url P-256 coordinate or scalar of exactly 32 bytes."""
    if not isinstance(text, str) or not _BASE64URL.fullmatch(text):
        raise ValueError("A canonical P-256 coordinate is required.")
    data = base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))
    if len(data) != 32 or b64url(data) != text:
        raise ValueError("A canonical P-256 coordinate is required.")
    return data


def thumbprint(x: str, y: str) -> str:
    """RFC 7638 thumbprint of a P-256 public key."""
    canonical = f'{{"crv":"P-256","kty":"EC","x":"{x}","y":"{y}"}}'
    return b64url(hashlib.sha256(canonical.encode("utf-8")).digest())


@runtime_checkable
class ProofKey(Protocol):
    """Signs ES256 DPoP proofs without requiring export of private key material."""

    @property
    def public_jwk(self) -> dict[str, str]:
        """The public P-256 JWK: ``kty``, ``crv``, ``x`` and ``y``."""
        ...

    def sign(self, message: bytes) -> bytes:
        """Returns a 64-byte IEEE P1363 ES256 signature over the message."""
        ...


def p1363_signature(key: ec.EllipticCurvePrivateKey, message: bytes) -> bytes:
    r, s = decode_dss_signature(key.sign(message, ec.ECDSA(hashes.SHA256())))
    return r.to_bytes(32, "big") + s.to_bytes(32, "big")


def public_jwk(key: ec.EllipticCurvePublicKey) -> dict[str, str]:
    numbers = key.public_numbers()
    return {
        "kty": "EC",
        "crv": "P-256",
        "x": b64url(numbers.x.to_bytes(32, "big")),
        "y": b64url(numbers.y.to_bytes(32, "big")),
    }


class InMemoryProofKey:
    """A P-256 proof key generated in process memory."""

    def __init__(self) -> None:
        self._key = ec.generate_private_key(ec.SECP256R1())
        self._public = public_jwk(self._key.public_key())

    @property
    def public_jwk(self) -> dict[str, str]:
        return dict(self._public)

    def sign(self, message: bytes) -> bytes:
        return p1363_signature(self._key, message)

    def __repr__(self) -> str:
        return "[proof key redacted]"


def _compact(value: object) -> bytes:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def target_uri(url: str) -> str:
    """The URL without query and fragment, with a lowercase scheme and host."""
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    if ":" in host:
        host = f"[{host}]"
    port = parts.port
    authority = (
        host if port is None or port == {"https": 443, "http": 80}.get(parts.scheme.lower()) else f"{host}:{port}"
    )
    return f"{parts.scheme.lower()}://{authority}{parts.path or '/'}"


def create_proof(key: ProofKey, method: str, url: str, token: str | None = None) -> str:
    """Creates a fresh DPoP proof; ``ath`` binds the access token on API requests."""
    jwk = key.public_jwk
    if jwk.get("kty") != "EC" or jwk.get("crv") != "P-256" or "d" in jwk:
        raise ValueError("A public P-256 proof key is required.")
    coordinate(jwk.get("x"))
    coordinate(jwk.get("y"))
    header = {"typ": "dpop+jwt", "alg": "ES256", "jwk": {"kty": "EC", "crv": "P-256", "x": jwk["x"], "y": jwk["y"]}}
    payload: dict[str, object] = {
        "jti": b64url(secrets.token_bytes(16)),
        "htm": method,
        "htu": target_uri(url),
        "iat": int(time.time()),
    }
    if token is not None:
        payload["ath"] = b64url(hashlib.sha256(token.encode("ascii")).digest())
    signing_input = b64url(_compact(header)) + "." + b64url(_compact(payload))
    signature = key.sign(signing_input.encode("ascii"))
    if len(signature) != 64:
        raise ValueError("An ES256 proof signature must have 64 bytes.")
    return signing_input + "." + b64url(signature)
