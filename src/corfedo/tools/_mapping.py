"""Maps API results to the platform MCP tool result shapes.

Results are plain JSON values with the member order of the .NET tool results. ``None``, ``False``
and empty collections are omitted, except members that are always present; ``status`` comes last.
"""

from __future__ import annotations

import json as _json
from collections.abc import Iterable, Sequence
from datetime import datetime
from typing import Any

from .. import models as m
from ._errors import CorfedoToolError

Json = dict[str, Any]


def _object(*members: tuple[str, Any]) -> Json:
    return {name: value for name, value in members if value is not None and value is not False and value != []}


def _distinct(values: Iterable[Any]) -> list[Any]:
    return list(dict.fromkeys(values))


def reasons(execution: m.CodeSearchExecution | None, coverage: Sequence[m.CodeSearchCoverage] = ()) -> list[str]:
    combined = list(execution.partial_reasons if execution else [])
    for entry in coverage:
        combined.extend(entry.partial_reasons)
    return _distinct(combined)


def _coverage(coverage: Sequence[m.CodeSearchCoverage]) -> list[Json]:
    entries: list[Json] = []
    for entry in coverage:
        # A state this version does not know is reported with its label.
        if entry.state in ("complete", "continuable"):
            continue
        entries.append(
            {
                "repo": entry.repository,
                "state": entry.state,
                **_object(
                    ("failure", None if entry.failure == "none" else entry.failure),
                    ("reasons", _distinct(entry.partial_reasons)),
                ),
            }
        )
    return entries


def _ignored(scope: m.ResolvedSearchScope | None) -> list[Json]:
    entries: list[Json] = []
    for entry in scope.ignored if scope else []:
        if isinstance(entry, m.IgnoredContextSelection):
            value = entry.name if entry.name is not None else str(entry.context_id) if entry.context_id else ""
            entries.append({"kind": "context", "value": value})
            continue
        if isinstance(entry, m.IgnoredOrganizationSelection):
            entries.append({"kind": "org", "value": entry.namespace, **_object(("excluded", entry.excluded))})
            continue
        if isinstance(entry, m.UnknownIgnoredScopeEntry):
            # An entry of a kind this version does not know keeps its kind, with its JSON as the value.
            raw = entry.model_dump(mode="json", by_alias=True)
            value = _json.dumps(raw, separators=(",", ":"))
            entries.append({"kind": entry.kind, "value": value, **_object(("excluded", raw.get("excluded") is True))})
            continue
        selector = entry.selector
        if isinstance(selector, m.RepositoryNameSelector):
            value = selector.name
        elif isinstance(selector, m.RepositoryGlobSelector | m.RepositoryRegexSelector):
            value = selector.pattern
        elif isinstance(selector, m.UnknownRepositorySelector):
            value = _json.dumps(selector.model_dump(mode="json", by_alias=True), separators=(",", ":"))
        else:
            value = str(selector.repository_id)
        entries.append({"kind": "repo", "value": value, **_object(("excluded", entry.excluded))})
    return entries


def repositories(page: m.RepositoryPage) -> Json:
    return _object(
        ("repos", [_object(("name", r.name), ("revision", r.revision)) for r in page.repositories]),
        ("next", page.next_cursor),
    )


def scope(result: m.ScopeNameSuggestions) -> Json:
    return _object(
        ("repos", [{"name": s.name} for s in result.matches if isinstance(s, m.RepositoryNameSuggestion)]),
        ("contexts", [{"name": s.name} for s in result.matches if isinstance(s, m.ContextNameSuggestion)]),
        (
            "owners",
            [
                {"name": s.name, "repositoryCount": s.repository_count}
                for s in result.matches
                if isinstance(s, m.OwnerNameSuggestion)
            ],
        ),
    )


def _symbol(symbol: m.CodeSymbol, snippet: str | None) -> Json:
    return _object(
        ("name", symbol.name),
        ("kind", symbol.kind),
        ("lines", [symbol.lines.start, symbol.lines.end]),
        ("parent", symbol.parent_id),
        ("snippet", snippet),
    )


def _match_lines(chunk: m.CodeSourceChunk) -> Iterable[list[int]]:
    # A highlight's lines are the chunk's first line plus the line breaks in the chunk before the
    # highlight's first and last byte.
    content = chunk.content.encode()
    for highlight in chunk.highlights:
        if highlight.end > len(content) or highlight.start > highlight.end:
            raise CorfedoToolError(
                "ProtocolIncompatible", "A highlight lies outside its chunk.", requires_consumer=True
            )
        start = highlight.start
        last = max(start, highlight.end - 1)
        first = chunk.lines.start + content.count(b"\n", 0, start)
        yield [first, first + content.count(b"\n", start, last)]


def _file(path: str | None, items: list[m.CodeSearchResult]) -> Json:
    matches = [item for item in items if isinstance(item, m.CodeFileSearchResult)]
    chunks = [chunk for match in matches if match.content_match for chunk in match.content_match.chunks]
    lines = _distinct(tuple(pair) for chunk in chunks for pair in _match_lines(chunk))
    symbols = [
        _symbol(item.symbol, item.snippet)
        for item in items
        if isinstance(item, m.CodeSymbolSearchResult) and item.symbol is not None
    ]
    return _object(
        ("path", path),
        ("lines", [list(pair) for pair in lines]),
        ("snippet", chunks[0].content if chunks else None),
        ("symbols", symbols),
    )


def _group(results: Sequence[m.CodeSearchResult]) -> list[Json]:
    # Repository revisions and their files keep the order of their first result; results within a
    # file keep theirs. Symbols whose declaration could not be read are left out; their repository
    # is reported in incomplete.
    repositories: dict[tuple[str, str | None], dict[str | None, list[m.CodeSearchResult]]] = {}
    for result in results:
        # Results of a kind this version does not know have no repository and path to group by, so the tool leaves
        # them out.
        if isinstance(result, m.UnknownCodeSearchResult):
            continue
        if isinstance(result, m.CodeSymbolSearchResult) and result.status != "found":
            continue
        if isinstance(result, m.CodeRepositorySearchResult):
            repositories.setdefault((result.repository, None), {})
            continue
        files = repositories.setdefault((result.repository, result.revision), {})
        files.setdefault(result.path, []).append(result)
    return [
        _object(
            ("repo", repo), ("revision", revision), ("files", [_file(path, items) for path, items in files.items()])
        )
        for (repo, revision), files in repositories.items()
    ]


def _exclusion(entry: m.ScopeExclusion) -> Json:
    return _object(
        ("qualifier", entry.qualifier),
        ("value", entry.value),
        ("negated", entry.negated),
        ("reason", entry.reason),
        ("repos", entry.repositories),
    )


def search(page: m.CodeSearchPage) -> Json:
    return _object(
        ("repos", _group(page.results)),
        ("incomplete", _coverage(page.repositories)),
        ("reasons", reasons(page.execution, page.repositories)),
        ("ignored", _ignored(page.scope)),
        ("exclusions", [_exclusion(x) for x in page.scope.exclusions] if page.scope else []),
        ("scopeReduced", page.scope_reduced),
        ("truncated", page.output_truncated),
        ("notSearched", page.unsearched_texts),
        ("next", page.continuation),
        ("status", page.status),
    )


def lookup(page: m.CodeSymbolLookupPage) -> Json:
    # Matches whose declaration could not be read are left out; their repository is reported in incomplete.
    groups: dict[tuple[str, str], dict[str | None, list[Json]]] = {}
    for match in page.matches:
        if match.status != "found" or match.symbol is None:
            continue
        files = groups.setdefault((match.repository, match.revision), {})
        files.setdefault(match.path, []).append(_symbol(match.symbol, match.snippet))
    return _object(
        (
            "repos",
            [
                _object(
                    ("repo", repo),
                    ("revision", revision),
                    ("files", [_object(("path", path), ("symbols", symbols)) for path, symbols in files.items()]),
                )
                for (repo, revision), files in groups.items()
            ],
        ),
        ("incomplete", _coverage(page.repositories)),
        ("reasons", reasons(page.execution, page.repositories)),
        ("ignored", _ignored(page.scope)),
        ("scopeReduced", page.scope_reduced),
        ("truncated", page.output_truncated),
        ("more", page.has_more),
        ("status", page.status),
    )


def completions(result: m.CodeCompletions) -> Json:
    return _object(
        ("suggestions", list(result.suggestions)),
        ("more", result.has_more),
        ("scopeReduced", result.scope_reduced),
        ("truncated", result.output_truncated),
        ("reasons", reasons(result.execution)),
        ("status", result.status),
    )


def _decode(content: bytes, may_continue: bool) -> tuple[int, bool, bool]:
    """Strict UTF-8 without NUL: (bytes decoded before the end or first failure, trimmed tail, supported)."""
    failure: int | None = None
    try:
        text = content.decode()
    except UnicodeDecodeError as error:
        text = content[: error.start].decode()
        failure = error.start
        # A code point cut at the end of the returned bytes is deferred when the file continues.
        if error.reason == "unexpected end of data" and may_continue and "\0" not in text:
            return error.start, True, True
    nul = text.find("\0")
    if nul >= 0:
        return len(text[:nul].encode()), False, False
    if failure is not None:
        return failure, False, False
    return len(content), False, True


def file(value: m.CodeFileResult) -> Json:
    head = (("repo", value.repository), ("path", value.path), ("revision", value.revision))
    lines, span = value.lines, value.bytes
    if value.status != "found" or lines is None or span is None:
        return _object(*head, ("currentRevision", value.current_revision), ("status", value.status))
    content = value.content
    decoded, trimmed, supported = _decode(content, span.end < value.file_size_bytes)
    # Trimmed bytes belong to one character on the last line, or start a new line after a kept line break.
    line_break = decoded > 0 and content[decoded - 1] == 0x0A
    end_line = (
        lines.end if not trimmed else lines.start - 1 if decoded == 0 else lines.end - 1 if line_break else lines.end
    )
    partial = not line_break if trimmed else value.last_line_partial
    truncated = value.truncated or trimmed
    # A cut line is not continued: the next read starts after it, also when none of its characters fit.
    last = lines.start if partial and decoded == 0 else end_line
    return _object(
        *head,
        ("language", value.language),
        ("lines", [lines.start, end_line]),
        ("lineCount", value.line_count),
        ("encoding", "utf-8" if supported else "unsupported"),
        ("text", content[:decoded].decode() if supported else None),
        ("truncated", truncated),
        ("lastLinePartial", partial),
        ("nextLine", last + 1 if truncated and last < value.line_count else None),
        ("status", value.status),
    )


def _relative(path: str, directory: str) -> str:
    prefix = directory + "/"
    return path[len(prefix) :] if directory and path.startswith(prefix) else path


def tree(page: m.CodeTreePage, directory: str) -> Json:
    return {
        **_object(("revision", page.revision), ("currentRevision", page.current_revision)),
        "dir": directory,
        **_object(
            ("dirs", [_relative(e.path, directory) for e in page.entries if e.directory]),
            (
                "files",
                [{"name": _relative(e.path, directory), "size": e.size_bytes} for e in page.entries if not e.directory],
            ),
            ("reasons", reasons(page.execution)),
            ("next", page.continuation),
            ("status", page.status),
        ),
    }


def symbols(page: m.CodeSymbolPage) -> Json:
    return _object(
        ("revision", page.revision),
        ("currentRevision", page.current_revision),
        (
            "symbols",
            [
                {
                    "id": s.id,
                    **_object(
                        ("name", s.name),
                        ("kind", s.kind),
                        ("lines", [s.lines.start, s.lines.end]),
                        ("parent", s.parent_id),
                    ),
                }
                for s in page.symbols
            ],
        ),
        ("reasons", reasons(page.execution)),
        ("next", page.continuation),
        ("status", page.status),
    )


def chunks(result: m.CodeChunkResult) -> Json:
    return _object(
        ("revision", result.revision),
        ("currentRevision", result.current_revision),
        (
            "chunks",
            [
                {"lines": [c.lines.start, c.lines.end], "bytes": [c.bytes.start, c.bytes.end], "text": c.content}
                for c in result.chunks
            ],
        ),
        ("truncated", result.truncated),
        ("reasons", reasons(result.execution)),
        ("status", result.status),
    )


def _timestamp(value: datetime) -> str:
    # ISO 8601 with the shortest fraction and an explicit UTC offset.
    fraction = f".{value.microsecond:06d}".rstrip("0") if value.microsecond else ""
    return value.strftime("%Y-%m-%dT%H:%M:%S") + fraction + "+00:00"


def connection(info: m.ConnectionInfo) -> Json:
    selection = info.repository_selection
    return {
        "tenant": str(info.tenant_id),
        "actor": str(info.actor_id),
        "connection": str(info.client_connection_id),
        "client": info.client_id,
        "resource": info.resource,
        "expires": _timestamp(info.expires_at),
        "permissions": _object(
            ("repository", list(info.permissions.repository)), ("tenant", list(info.permissions.tenant))
        ),
        "repos": {"mode": selection.mode, **_object(("count", selection.count or None))},
        "status": "complete",
    }
