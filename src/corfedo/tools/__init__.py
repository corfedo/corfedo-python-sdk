"""Framework-neutral Corfedo tools: definitions, argument validation, dispatch and result mapping.

The tools own no model, conversation or loop. Framework adapters build native tools from
``definitions`` and call ``execute``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from .._client import CorfedoClient
from .._errors import CorfedoError
from ._arguments import bind
from ._catalog import INSTRUCTIONS, ToolDefinition, ToolGroup, select
from ._errors import CorfedoToolError
from ._execute import EXECUTORS
from ._json import dumps

__all__ = ["INSTRUCTIONS", "CorfedoToolError", "CorfedoTools", "ToolDefinition", "ToolGroup"]

_MINIMUM_RESULT_BYTES = 1024
_MAXIMUM_RESULT_BYTES = 2 * 1024 * 1024


class CorfedoTools:
    """Read-only tools bound to a consumer-owned client. Creation performs no I/O.

    ``groups`` defaults to search, code and catalog; diagnostics is opt-in. ``tools``
    adds exact tool names to the groups; with an empty ``groups`` only the named tools are
    selected. Unknown names fail at creation.
    """

    def __init__(
        self,
        client: CorfedoClient,
        *,
        groups: Iterable[ToolGroup] | None = None,
        tools: Iterable[str] = (),
        maximum_result_bytes: int = 512 * 1024,
    ) -> None:
        bound = maximum_result_bytes
        if (
            isinstance(bound, bool)
            or not isinstance(bound, int)  # pyright: ignore[reportUnnecessaryIsInstance]
            or not _MINIMUM_RESULT_BYTES <= bound <= _MAXIMUM_RESULT_BYTES
        ):
            raise ValueError("maximum_result_bytes must be 1024–2097152.")
        self._client = client
        self._maximum = maximum_result_bytes
        self._definitions = select(groups, tools)
        self._schemas = {definition.name: definition.input_schema for definition in self._definitions}

    @property
    def definitions(self) -> tuple[ToolDefinition, ...]:
        """The selected tools in catalog order."""
        return self._definitions

    async def execute(self, name: str, arguments: Mapping[str, Any]) -> str:
        """Validates the arguments, calls the API and returns the result as compact JSON text.

        Failures raise ``CorfedoToolError``; cancellation propagates unchanged.
        """
        schema = self._schemas.get(name)
        if schema is None:
            raise ValueError("Unknown or unselected Corfedo tool.")
        values = bind(name, schema, arguments)
        try:
            result = await EXECUTORS[name](self._client, values)
        except CorfedoError as error:
            raise CorfedoToolError.from_error(error) from None
        text = dumps(result)
        if len(text.encode()) > self._maximum:
            raise CorfedoToolError(
                "OutputTooLarge",
                "Narrow the query or lower limit/maxBytes. No page entries or continuation were delivered.",
            )
        return text
