"""Argument binding against the tool schemas and the extra argument rules of the .NET tools."""

from __future__ import annotations

import unicodedata
from collections.abc import Mapping, Sequence
from typing import Any, cast

from ..models import RepositoryGlobSelector, RepositoryNameSelector, RepositorySelector, SearchScope
from ._errors import invalid

_DECLARED = "Use only declared arguments with the documented types."
_TYPED = "Supply all required arguments with the declared types and bounds."
_INT32 = (-(2**31), 2**31 - 1)
_UINT32 = (0, 2**32 - 1)
_UINT64 = (0, 2**64 - 1)

# Integer arguments that are not 32-bit signed, by tool and argument; array items by argument.
_RANGES: dict[tuple[str, str], tuple[int, int]] = {
    ("read_file", "startLine"): _UINT32,
    ("read_file", "endLine"): _UINT32,
    ("read_chunks", "spans"): _UINT64,
}


def _types(schema: Mapping[str, Any]) -> tuple[str, ...]:
    kind = schema["type"]
    return (kind,) if isinstance(kind, str) else tuple(kind)


def _value(schema: Mapping[str, Any], value: Any, bounds: tuple[int, int]) -> Any:
    types = _types(schema)
    if value is None:
        if "null" not in types:
            raise invalid(_TYPED)
        return None
    if "enum" in schema and value not in schema["enum"]:
        raise invalid(_TYPED)
    if "string" in types and isinstance(value, str):
        return value
    if "boolean" in types and isinstance(value, bool):
        return value
    if "integer" in types and isinstance(value, int) and not isinstance(value, bool):
        if not bounds[0] <= value <= bounds[1]:
            raise invalid(_TYPED)
        return value
    if "array" in types and isinstance(value, list | tuple):
        items = cast(Sequence[object], value)
        return [_value(schema["items"], item, bounds) for item in items]
    raise invalid(_TYPED)


def bind(tool: str, schema: Mapping[str, Any], arguments: Mapping[str, Any]) -> dict[str, Any]:
    """Checks arguments against a closed tool schema and fills in defaults.

    Unknown or missing required arguments and values of other types are ``InvalidArguments``.
    """
    if not isinstance(arguments, Mapping):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise invalid(_DECLARED)
    properties: Mapping[str, Any] = schema["properties"]
    required: Sequence[str] = schema.get("required", ())
    if any(name not in properties for name in arguments) or any(name not in arguments for name in required):
        raise invalid(_DECLARED)
    values: dict[str, Any] = {}
    for name, definition in properties.items():
        if name not in arguments:
            values[name] = definition.get("default")
        else:
            values[name] = _value(definition, arguments[name], _RANGES.get((tool, name), _INT32))
            if values[name] is None:
                values[name] = definition.get("default")
    return values


def require(condition: bool, guidance: str) -> None:
    if not condition:
        raise invalid(guidance)


def limit(value: int, maximum: int) -> int:
    require(1 <= value <= maximum, f"limit must be between 1 and {maximum}.")
    return value


def _blank(value: str) -> bool:
    # String.IsNullOrWhiteSpace: control whitespace, NEL, NBSP and the Unicode space separators.
    return all(
        character in "\t\n\v\f\r \x85\xa0" or unicodedata.category(character) in ("Zs", "Zl", "Zp")
        for character in value
    )


def text(value: str | None, name: str) -> str:
    if value is None or _blank(value):
        raise invalid(f"{name} must be nonempty text.")
    return value


def scope(repos: list[str | None] | None) -> SearchScope | None:
    if repos is None:
        return None
    names = [repo for repo in repos if repo is not None and not _blank(repo)]
    require(len(names) == len(repos), "repos must contain nonempty names or globs.")
    selectors: list[RepositorySelector] = [
        RepositoryGlobSelector(pattern=name) if "*" in name or "?" in name else RepositoryNameSelector(name=name)
        for name in names
    ]
    return SearchScope(repositories=selectors)
