"""Base model and wire value types of the public API models."""

from __future__ import annotations

import base64
import binascii
import math
import re
from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Annotated, Any, cast

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PlainSerializer,
    ValidationInfo,
)
from pydantic import JsonValue as JsonValue

_UINT64_MAX = 2**64 - 1
_INT64_MAX = 2**63 - 1
_UINT64 = re.compile(r"(?:0|[1-9][0-9]{0,19})")
_POSITIVE_INT64 = re.compile(r"[1-9][0-9]{0,18}")
_BASE64 = re.compile(r"(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?")
_DECIMAL = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?")


class ApiModel(BaseModel):
    """Public API model: strict types, camelCase wire names and snake_case attributes.

    Models reject unknown members; response models ignore additive members.
    """

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        validate_by_name=True,
        validate_by_alias=True,
        serialize_by_alias=True,
        regex_engine="python-re",
    )


def _decimal(pattern: re.Pattern[str], minimum: int, maximum: int):
    def validate(value: Any, info: ValidationInfo) -> Any:
        # JSON carries canonical decimal strings; Python callers supply integers.
        if info.mode == "json":
            if not isinstance(value, str) or not pattern.fullmatch(value):
                raise ValueError("A canonical decimal string is required.")
            value = int(value)
        if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
            raise ValueError("The integer is outside the supported range.")
        return value

    return validate


def _base64(value: Any, info: ValidationInfo) -> Any:
    if info.mode != "json":
        return value
    if not isinstance(value, str) or not _BASE64.fullmatch(value):
        raise ValueError("Standard base64 is required.")
    try:
        return base64.b64decode(value, validate=True)
    except binascii.Error as error:
        raise ValueError("Standard base64 is required.") from error


def _decimal_number(value: Any, info: ValidationInfo) -> Any:
    # JSON carries a number; the contract also allows its decimal string form.
    if info.mode == "json" and isinstance(value, str):
        if not _DECIMAL.fullmatch(value):
            raise ValueError("A decimal number is required.")
        return float(value)
    return value


def _finite(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError("A finite number is required.")
    return value


def _utc(value: datetime) -> datetime:
    if value.utcoffset() != timedelta(0):
        raise ValueError("Public API timestamps are UTC.")
    return value


UInt64 = Annotated[
    int,
    BeforeValidator(_decimal(_UINT64, 0, _UINT64_MAX)),
    PlainSerializer(str, return_type=str, when_used="json"),
]
"""A 64-bit unsigned integer, carried as a canonical decimal string."""

RepositoryId = Annotated[
    int,
    BeforeValidator(_decimal(_POSITIVE_INT64, 1, _INT64_MAX)),
    PlainSerializer(str, return_type=str, when_used="json"),
]
"""A positive 64-bit repository identity, carried as a canonical decimal string."""

Int32 = Annotated[int, Field(ge=-(2**31), le=2**31 - 1)]
UInt32 = Annotated[int, Field(ge=0, le=2**32 - 1)]

Base64Bytes = Annotated[
    bytes,
    BeforeValidator(_base64),
    PlainSerializer(lambda value: base64.b64encode(value).decode("ascii"), return_type=str, when_used="json"),
]
"""Bytes carried as standard base64."""

DecimalNumber = Annotated[float, BeforeValidator(_decimal_number), AfterValidator(_finite)]
"""A decimal amount, such as a cost, carried as a JSON number."""

Timestamp = Annotated[datetime, AfterValidator(_utc)]
"""A UTC timestamp."""


# The tag of a response union's variant for a kind this version does not know.
UNKNOWN_VARIANT = "?"


def variant_tag(member: str, known: frozenset[str]) -> Callable[[object], str]:
    """The discriminator of an open response union: the value's kind when it is known, otherwise UNKNOWN_VARIANT."""

    def tag(value: object) -> str:
        kind = cast(dict[str, object], value).get(member) if isinstance(value, dict) else getattr(value, member, None)
        return kind if isinstance(kind, str) and kind in known else UNKNOWN_VARIANT

    return tag
