"""Dispatch of bound tool arguments to public client operations."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from .. import models as m
from .._client import CorfedoClient
from . import _mapping as mapping
from ._arguments import limit, require, scope, text

Arguments = dict[str, Any]
Executor = Callable[[CorfedoClient, Arguments], Awaitable[mapping.Json]]


async def _list_repositories(client: CorfedoClient, a: Arguments) -> mapping.Json:
    size = limit(a["limit"], 100)
    return mapping.repositories(await client.repositories.list(size, a["next"]))


async def _lookup_scope(client: CorfedoClient, a: Arguments) -> mapping.Json:
    request = m.LookupScopeNames(prefix=a["prefix"], target=a["target"], limit=limit(a["limit"], 50))
    return mapping.scope(await client.scope.lookup(request))


async def _search_code(client: CorfedoClient, a: Arguments) -> mapping.Json:
    request = m.SearchCode(
        query=text(a["query"], "query"),
        options=m.SearchCodeOptions(page_size=limit(a["limit"], 50)),
        continuation=a["next"],
    )
    return mapping.search(await client.search.search(request))


async def _read_file(client: CorfedoClient, a: Arguments) -> mapping.Json:
    start = 1 if a["startLine"] is None else a["startLine"]
    end = a["endLine"]
    require(
        start >= 1 and (end is None or end + 1 >= start),
        "startLine must be at least 1 and endLine at least startLine - 1.",
    )
    request = m.ReadCodeFile(
        repository=text(a["repo"], "repo"),
        path=text(a["path"], "path"),
        lines=m.CodeLineSelection(start=start, end=end),
        maximum_bytes=limit(a["maxBytes"], 262144),
    )
    return mapping.file(await client.code.read_file(request))


async def _list_tree(client: CorfedoClient, a: Arguments) -> mapping.Json:
    request = m.ListCodeTree(
        repository=text(a["repo"], "repo"),
        directory=a["dir"],
        page_size=limit(a["limit"], 200),
        continuation=a["next"],
    )
    return mapping.tree(await client.code.list_tree(request), a["dir"])


async def _list_file_symbols(client: CorfedoClient, a: Arguments) -> mapping.Json:
    request = m.ListCodeSymbols(
        repository=text(a["repo"], "repo"),
        path=text(a["path"], "path"),
        page_size=limit(a["limit"], 200),
        continuation=a["next"],
    )
    return mapping.symbols(await client.code.list_symbols(request))


async def _read_chunks(client: CorfedoClient, a: Arguments) -> mapping.Json:
    context: int = a["contextLines"]
    spans: list[list[int] | None] | None = a["spans"]
    require(0 <= context <= 20, "contextLines must be 0–20.")
    require(
        spans is None or (len(spans) <= 50 and all(s is not None and len(s) == 2 and s[1] >= s[0] for s in spans)),
        "spans must contain at most 50 [start,end] ranges.",
    )
    request = m.ReadCodeChunks(
        repository=text(a["repo"], "repo"),
        path=text(a["path"], "path"),
        context_lines=context,
        spans=[m.CodeByteRange(start=s[0], end=s[1]) for s in spans or [] if s is not None],
    )
    return mapping.chunks(await client.code.read_chunks(request))


async def _lookup_symbols(client: CorfedoClient, a: Arguments) -> mapping.Json:
    request = m.LookupCodeSymbols(
        name=a["name"],
        match=a["match"],
        kind=a["kind"],
        case_sensitive=a["caseSensitive"],
        scope=scope(a["repos"]),
        options=m.CodeSearchOptions(page_size=limit(a["limit"], 50)),
    )
    return mapping.lookup(await client.symbols.lookup(request))


async def _complete_code(client: CorfedoClient, a: Arguments) -> mapping.Json:
    request = m.CompleteCode(
        field=a["field"],
        prefix=a["prefix"],
        case_sensitive=a["caseSensitive"],
        scope=scope(a["repos"]),
        limit=limit(a["limit"], 50),
    )
    return mapping.completions(await client.completions.get(request))


async def _connection_info(client: CorfedoClient, a: Arguments) -> mapping.Json:
    return mapping.connection(await client.connection.get())


EXECUTORS: dict[str, Executor] = {
    "list_repositories": _list_repositories,
    "lookup_scope": _lookup_scope,
    "search_code": _search_code,
    "read_file": _read_file,
    "list_tree": _list_tree,
    "list_file_symbols": _list_file_symbols,
    "read_chunks": _read_chunks,
    "lookup_symbols": _lookup_symbols,
    "complete_code": _complete_code,
    "connection_info": _connection_info,
}
