"""Validation of the API base URL and the discovered issuer and resource identities."""

from __future__ import annotations

import unicodedata
from urllib.parse import urlsplit


def validate_base(value: str) -> None:
    """Requires an HTTPS deployment prefix ending in a slash, without user info, query or fragment."""
    try:
        parts = urlsplit(value)
        host = parts.hostname
        port = parts.port
    except ValueError:
        host, port, parts = None, None, None
    del port
    if (
        parts is None
        or parts.scheme != "https"
        or not host
        or "@" in parts.netloc
        or "?" in value
        or "#" in value
        or not parts.path.endswith("/")
        or "\\" in value
        or "%" in value
        or any(segment in (".", "..") for segment in value.split("/"))
        or any(unicodedata.category(c) == "Cc" or c.isspace() for c in value)
    ):
        raise ValueError("API base must be an HTTPS deployment prefix ending in slash.")


def validate_identity(value: str) -> None:
    """Requires an explicit HTTPS issuer or resource identifier."""
    try:
        parts = urlsplit(value)
        host = parts.hostname
    except ValueError:
        parts, host = None, None
    if (
        parts is None
        or parts.scheme != "https"
        or not host
        or "@" in parts.netloc
        or "?" in value
        or "#" in value
        or "\\" in value
        or any(unicodedata.category(c) == "Cc" for c in value)
    ):
        raise ValueError("Issuer and resource must be explicit HTTPS identifiers.")
