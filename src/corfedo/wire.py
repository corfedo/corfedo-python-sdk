"""Typed parsing and serialization of public API JSON, for example request files.

Requests reject unknown members; responses ignore additive members. Both apply the API's
semantic checks.
"""

from __future__ import annotations

from typing import TypeVar

from pydantic import ValidationError

from ._errors import CorfedoError, CorfedoFailure
from ._validation import InvariantError, validate
from .models._generated import REQUEST_MODELS
from .models._types import ApiModel

T = TypeVar("T", bound=ApiModel)

_MAXIMUM_REQUEST_BYTES = 256 * 1024
_MAXIMUM_RESPONSE_BYTES = 16 * 1024 * 1024


def read_json(model: type[T], data: bytes) -> T:
    """Parses UTF-8 JSON; raises ValidationError or InvariantError."""
    value = model.model_validate_json(data)
    validate(value)
    return value


def write_json(value: ApiModel) -> bytes:
    """Serializes after checking types and invariants; raises ValidationError or InvariantError."""
    data = value.model_dump_json(exclude_none=True).encode("utf-8")
    validate(type(value).model_validate_json(data))
    return data


def _is_request(model: type[ApiModel]) -> bool:
    return model in REQUEST_MODELS


def _failure(model: type[ApiModel]) -> CorfedoFailure:
    return CorfedoFailure.INVALID_REQUEST if _is_request(model) else CorfedoFailure.PROTOCOL_INCOMPATIBLE


def parse(model: type[T], data: bytes | str) -> T:
    """Parses JSON of a public API model."""
    raw = data.encode("utf-8") if isinstance(data, str) else data
    request = _is_request(model)
    if len(raw) > (_MAXIMUM_REQUEST_BYTES if request else _MAXIMUM_RESPONSE_BYTES):
        raise CorfedoError(
            CorfedoFailure.REQUEST_TOO_LARGE if request else CorfedoFailure.RESPONSE_TOO_LARGE, "parse"
        ) from None
    try:
        return read_json(model, raw)
    except (ValidationError, InvariantError):
        raise CorfedoError(_failure(model), "parse") from None


def serialize(value: ApiModel) -> bytes:
    """Serializes a public API model as UTF-8 JSON in schema member order, omitting null members."""
    model = type(value)
    try:
        data = write_json(value)
    except (ValidationError, InvariantError, ValueError):
        raise CorfedoError(_failure(model), "serialize") from None
    request = _is_request(model)
    if len(data) > (_MAXIMUM_REQUEST_BYTES if request else _MAXIMUM_RESPONSE_BYTES):
        raise CorfedoError(
            CorfedoFailure.REQUEST_TOO_LARGE if request else CorfedoFailure.RESPONSE_TOO_LARGE, "serialize"
        ) from None
    return data
