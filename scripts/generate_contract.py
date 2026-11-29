"""Generates src/corfedo/models/_generated.py from the pinned public API contract.

Run with `python scripts/generate_contract.py`; `--check` compares instead of writing.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

root = Path(__file__).resolve().parents[1]
target = root / "src/corfedo/models/_generated.py"

contract: dict[str, Any] = json.loads((root / "contracts/api-v1.json").read_text(encoding="utf-8"))
schemas: dict[str, dict[str, Any]] = contract["components"]["schemas"]

# Defaults that differ from the type default; they equal the .NET SDK's model defaults.
EXPLICIT_DEFAULTS: dict[tuple[str, str], str] = {
    ("CompleteCode", "caseSensitive"): "True",
    ("LookupCodeSymbols", "caseSensitive"): "True",
    ("LookupScopeNames", "limit"): "20",
    # The export omits the server's page limits of the dependency and security reads.
    ("ListDependencies", "limit"): "50",
    ("CompletePackages", "limit"): "10",
    ("ListPackageUses", "limit"): "50",
    ("ListSecurityFindings", "limit"): "50",
    ("ListAdvisories", "limit"): "50",
}


def ref_name(ref: str) -> str:
    return ref.rsplit("/", 1)[1]


def is_json(name: str) -> bool:
    """An empty schema is any JSON value."""
    return schemas[name] == {}


parents: dict[str, str] = {}
tags: dict[str, str] = {}
# The member that names a union variant, for variants of a discriminated union.
tag_properties: dict[str, str] = {}
names = {name: name for name in schemas}
for name, schema in schemas.items():
    discriminator = schema.get("discriminator", {})
    for tag, ref in discriminator.get("mapping", {}).items():
        child = ref_name(ref)
        parents[child] = name
        tags[child] = tag
        tag_properties[child] = discriminator["propertyName"]
        names[child] = child[len(name) :]
        declared = schemas[child].get("properties", {}).get(discriminator["propertyName"], {}).get("const")
        if declared is not None and declared != tag:
            raise ValueError(f"{child} fixes {discriminator['propertyName']} to another value than its mapping")


def references(value: Any, found: set[str]) -> None:
    if isinstance(value, list):
        for item in value:  # pyright: ignore[reportUnknownVariableType]
            references(item, found)
    elif isinstance(value, dict):
        for key, item in value.items():  # pyright: ignore[reportUnknownVariableType]
            if key == "$ref":
                found.add(ref_name(item))  # pyright: ignore[reportUnknownArgumentType]
            else:
                references(item, found)


def closure(roots: set[str]) -> set[str]:
    seen: set[str] = set()
    stack = list(roots)
    while stack:
        name = stack.pop()
        if name in seen:
            continue
        seen.add(name)
        found: set[str] = set()
        references(schemas[name], found)
        stack.extend(found)
    return seen


request_roots: set[str] = set()
response_roots: set[str] = set()
for item in contract["paths"].values():
    for operation in item.values():
        references(operation.get("requestBody"), request_roots)
        references(operation.get("responses"), response_roots)
request_schemas = closure(request_roots)
response_schemas = closure(response_roots)
# Shared schemas are closed for requests; responses use open subclasses that ignore additive members.
shared = request_schemas & response_schemas
# Event streams skip an event whose name they do not know before decoding it, so their event unions stay closed.
event_unions = {
    ref_name(content["x-corfedo-events"]["$ref"])
    for item in contract["paths"].values()
    for operation in item.values()
    for content in operation.get("responses", {}).get("200", {}).get("content", {}).values()
    if "x-corfedo-events" in content
}
# Responses are open sets: an enum field in a response reads any label (`Literal[...] | str`), and a response union
# reads a kind it does not know as its Unknown variant. Requests stay closed, so a schema both sides use must not carry
# an enum.
for _name in shared:
    if "properties" in schemas[_name] and _name not in parents:
        _found: set[str] = set()
        references(schemas[_name]["properties"], _found)
        if any("enum" in schemas[n] for n in _found):
            raise ValueError(f"{_name} is used by requests and responses and has an enum field")


def snake(name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


def unwrap(schema: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    if "oneOf" in schema:
        options = schema["oneOf"]
        return next(o for o in options if o.get("type") != "null"), any(o.get("type") == "null" for o in options)
    if isinstance(schema.get("type"), list):
        types = [t for t in schema["type"] if t != "null"]
        return {**schema, "type": types[0]}, "null" in schema["type"]
    return schema, False


def type_name(schema_name: str, response: bool) -> str:
    name = names[schema_name]
    if response and schema_name in shared and "enum" not in schemas[schema_name]:
        return f"_Open{name}"
    return name


def python_type(schema: dict[str, Any], response: bool) -> str:
    if "$ref" in schema:
        if is_json(ref_name(schema["$ref"])):
            return "JsonValue"
        if response and "enum" in schemas[ref_name(schema["$ref"])]:
            return f"{names[ref_name(schema['$ref'])]} | str"
        return type_name(ref_name(schema["$ref"]), response)
    if "pattern" in schema:
        if schema["pattern"] == "^(0|[1-9][0-9]*)$":
            return "UInt64"
        if schema["pattern"] == "^[1-9][0-9]*$":
            return "RepositoryId"
        # Decimal amounts are JSON numbers; the export also allows their decimal string form.
        if schema["pattern"] == r"^-?(?:0|[1-9]\d*)(?:\.\d+)?$" and schema.get("format") == "double":
            return "DecimalNumber"
        raise ValueError(schema)
    kind = schema.get("type")
    if kind == "string":
        return {None: "str", "uuid": "UUID", "date-time": "Timestamp", "byte": "Base64Bytes"}[schema.get("format")]
    if kind == "boolean":
        return "bool"
    if kind == "integer":
        return {"int32": "Int32", "uint32": "UInt32"}[schema["format"]]
    if kind == "array":
        return f"list[{python_type(unwrap(schema['items'])[0], response)}]"
    if kind == "object" and isinstance(schema.get("additionalProperties"), dict) and "properties" not in schema:
        return f"dict[str, {python_type(unwrap(schema['additionalProperties'])[0], response)}]"
    raise ValueError(schema)


def default(schema_name: str, prop: str, inner: dict[str, Any], annotation: str) -> str:
    explicit = EXPLICIT_DEFAULTS.get((schema_name, prop))
    if explicit is not None:
        return explicit
    if annotation.startswith("list["):
        return "Field(default_factory=list)"
    if annotation.startswith("dict["):
        return "Field(default_factory=dict)"
    simple = {"str": '""', "bool": "False", "Int32": "0", "UInt32": "0", "UInt64": "0", "Base64Bytes": 'b""'}
    if annotation in simple:
        return simple[annotation]
    referenced = schemas[ref_name(inner["$ref"])]
    if "enum" in referenced:
        return json.dumps(referenced["enum"][0])
    return f"Field(default_factory=lambda: {annotation}())"


def field_line(schema_name: str, prop: str, value: dict[str, Any], required: bool, response: bool) -> str:
    inner, nullable = unwrap(value)
    # The SDK sends a new client message ID when the caller sets none; see AiOperations.
    if (schema_name, prop) == ("SendAiMessage", "clientMessageId"):
        nullable, required = True, False
    annotation = python_type(inner, response)
    attribute = snake(prop)
    alias = f'validation_alias="{prop}", serialization_alias="{prop}"' if attribute != prop else ""
    if nullable:
        annotation += " | None"
    if required:
        value_text = f"Field({alias})" if alias else ""
    elif nullable:
        value_text = f"Field(default=None, {alias})" if alias else "None"
    else:
        fallback = default(schema_name, prop, inner, python_type(inner, response))
        if fallback.startswith("Field("):
            value_text = fallback[:-1] + (f", {alias})" if alias else ")")
        else:
            value_text = f"Field(default={fallback}, {alias})" if alias else fallback
    return f"    {attribute}: {annotation}" + (f" = {value_text}" if value_text else "")


def class_block(schema_name: str, schema: dict[str, Any], base: str, response: bool, open_variant: bool) -> list[str]:
    name = type_name(schema_name, response) if open_variant else names[schema_name]
    bases = names[schema_name] if open_variant else base
    lines = [f"class {name}({bases}):"]
    if open_variant:
        lines += [f'    """{names[schema_name]} in a response; additive members are ignored."""', ""]
        lines.append('    model_config = ConfigDict(extra="ignore")')
        overrides = [
            field_line(schema_name, prop, value, prop in schema.get("required", []), True)
            for prop, value in schema.get("properties", {}).items()
            if prop != tag_properties.get(schema_name) and "$ref" in json.dumps(value)
        ]
        lines += overrides
        return [*lines, "", ""]
    if "description" in schema:
        lines += [f'    """{schema["description"]}"""', ""]
    if schema_name in tags:
        lines.append(f'    {tag_properties[schema_name]}: Literal["{tags[schema_name]}"] = "{tags[schema_name]}"')
    required = set(schema.get("required", []))
    for prop, value in schema.get("properties", {}).items():
        if prop == tag_properties.get(schema_name):
            continue
        lines.append(field_line(schema_name, prop, value, prop in required, response))
    if len(lines) == 1:
        lines.append("    pass")
    return [*lines, "", ""]


def open_union(schema_name: str, schema: dict[str, Any], alias: str, response: bool) -> list[str]:
    """A response union whose Unknown variant keeps a kind this version does not know and the value's other members."""
    prop = schema["discriminator"]["propertyName"]
    mapping = schema["discriminator"]["mapping"]
    unknown = f"Unknown{names[schema_name]}"
    variants = [f'Annotated[{type_name(ref_name(ref), response)}, Tag("{tag}")]' for tag, ref in mapping.items()]
    variants.append(f"Annotated[{unknown}, Tag(UNKNOWN_VARIANT)]")
    known = ", ".join(json.dumps(tag) for tag in mapping) + ("," if len(mapping) == 1 else "")
    return [
        f"class {unknown}(_ResponseModel):",
        f'    """A {names[schema_name]} value whose {prop} this version does not know, with its other members as'
        ' received."""',
        "",
        '    model_config = ConfigDict(extra="allow")',
        f"    {snake(prop)}: str",
        "",
        "",
        f'{alias} = Annotated[{" | ".join(variants)}, Discriminator(variant_tag("{prop}", frozenset(({known}))))]',
        "",
    ]


header = [
    "# Generated by scripts/generate_contract.py from contracts/api-v1.json (Apache-2.0); see contracts/NOTICE.",
    "# ruff: noqa: E501",
    "# pyright: reportUnknownVariableType=false",
    "from __future__ import annotations",
    "",
    "from typing import Annotated, Literal",
    "from uuid import UUID",
    "",
    "from pydantic import ConfigDict, Discriminator, Field, Tag",
    "",
    "from ._types import (",
    "    UNKNOWN_VARIANT,",
    "    ApiModel,",
    "    Base64Bytes,",
    "    DecimalNumber,",
    "    Int32,",
    "    JsonValue,",
    "    RepositoryId,",
    "    Timestamp,",
    "    UInt32,",
    "    UInt64,",
    "    variant_tag,",
    ")",
    "",
    "",
]
body: list[str] = []
unions: list[str] = []
exports: list[str] = []
models: list[str] = []
for schema_name, schema in schemas.items():
    name = names[schema_name]
    response = schema_name not in request_schemas
    if is_json(schema_name):
        continue
    if "enum" in schema:
        values = ", ".join(json.dumps(v) for v in schema["enum"])
        body += [f"{name} = Literal[{values}]", ""]
        exports.append(name)
        continue
    if "discriminator" in schema:
        if schema_name in response_schemas and schema_name not in shared and schema_name not in event_unions:
            unions += open_union(schema_name, schema, name, False)
            exports += [name, f"Unknown{name}"]
            continue
        variants = [names[ref_name(ref)] for ref in schema["discriminator"]["mapping"].values()]
        prop = schema["discriminator"]["propertyName"]
        unions += [f'{name} = Annotated[{" | ".join(variants)}, Field(discriminator="{prop}")]', ""]
        exports.append(name)
        continue
    exports.append(name)
    models.append(name)
    base = "ApiModel" if schema_name in request_schemas else "_ResponseModel"
    body += class_block(schema_name, schema, base, response, False)

open_blocks: list[str] = []
open_unions: list[str] = []
for schema_name in sorted(shared):
    schema = schemas[schema_name]
    if "enum" in schema or is_json(schema_name):
        continue
    if "discriminator" in schema:
        open_unions += open_union(schema_name, schema, f"_Open{names[schema_name]}", True)
        exports.append(f"Unknown{names[schema_name]}")
        continue
    open_blocks += class_block(schema_name, schema, "", True, True)
    models.append(type_name(schema_name, True))

response_base = [
    "class _ResponseModel(ApiModel):",
    '    model_config = ConfigDict(extra="ignore")',
    "",
    "",
]
request_names = sorted(names[n] for n in request_roots if not is_json(n))

# x-corfedo-events names the event union of an operation's text/event-stream response.
# Each event's SSE name is its type.
event_streams: list[tuple[str, str]] = []
for item in contract["paths"].values():
    for operation in item.values():
        stream = operation.get("responses", {}).get("200", {}).get("content", {}).get("text/event-stream")
        if stream is None or "x-corfedo-events" not in stream:
            continue
        union = ref_name(stream["x-corfedo-events"]["$ref"])
        if schemas[union].get("discriminator", {}).get("propertyName") != "type":
            raise ValueError(f"{union} is not an event union discriminated by type")
        event_streams.append((operation["operationId"], type_name(union, True)))
footer = [
    f"REQUEST_MODELS: tuple[type[ApiModel], ...] = ({', '.join(request_names)},)",
    "",
    "# The event union of each operation that streams server-sent events, from x-corfedo-events.",
    "EVENT_STREAMS: dict[str, object] = {",
    *[f'    "{operation_id}": {union},' for operation_id, union in event_streams],
    "}",
    "",
    "for _model in (" + ", ".join(models) + "):",
    "    _model.model_rebuild()",
    "",
    "__all__ = [",
    *[f'    "{n}",' for n in sorted(exports)],
    "]",
    "",
]
text = "\n".join([*header, *response_base, *body, *unions, "", *open_blocks, *open_unions, "", *footer])

if "--check" in sys.argv:
    if not target.exists() or target.read_text(encoding="utf-8") != text:
        print(
            "src/corfedo/models/_generated.py is not current; run python scripts/generate_contract.py.", file=sys.stderr
        )
        sys.exit(1)
else:
    target.write_text(text, encoding="utf-8")
