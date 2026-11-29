"""Code-search invariants of the public API beyond JSON structure and types."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any
from uuid import UUID

from . import models as m

_REVISION = re.compile(r"[0-9a-fA-F]{7,64}")
_EMPTY = UUID(int=0)


class InvariantError(ValueError):
    """A model violates a public API invariant."""


def _require(condition: bool) -> None:
    if not condition:
        raise InvariantError("The model violates a public API invariant.")


def _bounds(value: int | None, minimum: int, maximum: int) -> None:
    _require(value is None or minimum <= value <= maximum)


def _deadline(value: int | None) -> None:
    _bounds(value, 1, 2**31 - 1)


# A repository name and an optional full or prefix commit SHA (7–64 hexadecimal characters).
def _address(repository: str, revision: str | None) -> None:
    _require(repository.strip() != "")
    _require(revision is None or _REVISION.fullmatch(revision) is not None)


def _byte_range(value: m.CodeByteRange) -> None:
    _require(value.end >= value.start)


# One-based inclusive; an empty range ends one line before it starts.
def _line_range(value: m.CodeLineRange) -> None:
    _require(value.start >= 1 and value.end + 1 >= value.start)


def _revision(value: str) -> None:
    _require(value != "")


def _search_options(options: m.CodeSearchOptions | m.SearchCodeOptions) -> None:
    _bounds(options.page_size, 1, 1000)
    _bounds(options.max_ranges_per_hit, 1, 256)
    _bounds(options.snippet_bytes, 0, 16384)
    _bounds(options.maximum_file_bytes, 1, 32 * 1024 * 1024)
    _deadline(options.deadline_milliseconds)


def _scope(scope: m.SearchScope | None) -> None:
    if scope is None:
        return
    # Regex selectors only report ignored repo: filters in responses.
    for selector in [*(scope.repositories or []), *scope.excluded_repositories]:
        _require(selector.kind != "regex")


def _search_code(request: m.SearchCode) -> None:
    _require(request.query.strip() != "")
    _search_options(request.options)
    _scope(request.scope)


def _lookup_scope_names(request: m.LookupScopeNames) -> None:
    _bounds(request.limit, 1, 50)


def _read_code_file(request: m.ReadCodeFile) -> None:
    _address(request.repository, request.revision)
    _require(request.path != "")
    _require(request.lines is None or request.bytes is None)
    if request.lines is not None:
        end = request.lines.end
        _require(request.lines.start >= 1 and (end is None or end + 1 >= request.lines.start))
    if request.bytes is not None:
        _byte_range(request.bytes)
    _bounds(request.maximum_bytes, 1, 1024 * 1024)
    _deadline(request.deadline_milliseconds)


def _list_code_tree(request: m.ListCodeTree) -> None:
    _address(request.repository, request.revision)
    _require(not request.directory.endswith("/"))
    _bounds(request.page_size, 1, 1000)
    _deadline(request.deadline_milliseconds)


def _list_code_symbols(request: m.ListCodeSymbols) -> None:
    _address(request.repository, request.revision)
    _require(request.path != "")
    _bounds(request.page_size, 1, 1000)
    _deadline(request.deadline_milliseconds)


def _read_code_chunks(request: m.ReadCodeChunks) -> None:
    _address(request.repository, request.revision)
    _require(request.path != "")
    _require(len(request.spans) <= 1000)
    for span in request.spans:
        _byte_range(span)
    _bounds(request.context_lines, 0, 1000)
    _bounds(request.maximum_chunks, 1, 100)
    _bounds(request.maximum_bytes, 1, 1024 * 1024)
    _deadline(request.deadline_milliseconds)


def _lookup_code_symbols(request: m.LookupCodeSymbols) -> None:
    _require(request.name != "")
    _search_options(request.options)
    _scope(request.scope)


def _complete_code(request: m.CompleteCode) -> None:
    _scope(request.scope)
    _bounds(request.limit, 1, 1000)
    _deadline(request.deadline_milliseconds)


def _id(value: UUID | None) -> None:
    _require(value != _EMPTY)


def _utf16_length(value: str) -> int:
    return len(value.encode("utf-16-le")) // 2


# The server's bounds of a message: 1–100,000 characters of text, at most 32 references and 16 client tools with
# distinct names.
def _send_ai_message(message: m.SendAiMessage) -> None:
    _require(message.client_message_id is not None)
    _id(message.client_message_id)
    _id(message.conversation_id)
    _require(message.text.strip() != "" and _utf16_length(message.text) <= 100_000)
    _require(len(message.references or []) <= 32)
    tools = message.client_tools or []
    _require(len(tools) <= 16 and all(tool.name != "" for tool in tools))
    _require(len({tool.name for tool in tools}) == len(tools))
    _require(all(tool != "" for tool in message.tools or []))


# 1–64 results for distinct calls, each exactly one of output and error of at most 64 KiB of JSON.
def _submit_ai_tool_results(request: m.SubmitAiToolResults) -> None:
    _require(1 <= len(request.results) <= 64)
    _require(len({result.call_id for result in request.results}) == len(request.results))
    for result in request.results:
        _id(result.call_id)
        _require((result.output is None) != (result.error is None))
        value = result.output if result.output is not None else result.error
        _require(len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) <= 64 * 1024)


def _ai_run_result(result: m.AiRunResult | m.AiRunSnapshotEvent) -> None:
    _require(result.status != "ended" or result.outcome is not None)


def _symbol(symbol: m.CodeSymbol) -> None:
    _byte_range(symbol.bytes)
    _line_range(symbol.lines)


def _connection_info(info: m.ConnectionInfo) -> None:
    _require(_EMPTY not in (info.actor_id, info.tenant_id, info.client_connection_id))
    _require(info.client_id != "" and info.resource != "")
    _require(info.kind in ("interactive", "apiKey") and info.actor_kind in ("user", "serviceAccount"))
    _require(info.kind != "apiKey" or info.dpop_bound)
    _require(info.repository_selection.count >= 0)


def _repository_page(page: m.RepositoryPage) -> None:
    for repository in page.repositories:
        _require(repository.name != "")


# A result type this version does not know names no rule for its results; a result of an unknown kind is kept as
# received.
_RESULT_TYPES = ("file", "path", "repository", "symbol")


def _code_search_page(page: m.CodeSearchPage) -> None:
    known = page.result_type in _RESULT_TYPES
    for result in page.results:
        if isinstance(result, m.UnknownCodeSearchResult):
            continue
        if isinstance(result, m.CodeFileSearchResult):
            _require(not known or page.result_type in ("file", "path"))
            _require(result.repository != "" and result.path != "")
            _revision(result.revision)
            if page.result_type == "path":
                _require(result.content_match is None)
            match = result.content_match
            if match is not None:
                _require(len(match.ranges) <= 256)
                end = 0
                for span in match.ranges:
                    _byte_range(span)
                    _require(span.end > span.start and span.start >= end)
                    end = span.end
                for chunk in match.chunks:
                    _byte_range(chunk.bytes)
                    _line_range(chunk.lines)
                    length = len(chunk.content.encode("utf-8"))
                    _require(chunk.bytes.end - chunk.bytes.start == length)
                    for highlight in chunk.highlights:
                        _byte_range(highlight)
                        _require(highlight.end <= length)
        elif isinstance(result, m.CodeRepositorySearchResult):
            _require((not known or page.result_type == "repository") and result.repository != "")
        else:
            _require((not known or page.result_type == "symbol") and result.repository != "")
            _revision(result.revision)
            if result.symbol is not None:
                _symbol(result.symbol)
    totals = page.coverage
    _require(min(totals.total, totals.complete, totals.partial, totals.unavailable) >= 0)


def _code_file_result(result: m.CodeFileResult) -> None:
    _require(result.repository != "" and result.path != "")
    if result.bytes is not None:
        _byte_range(result.bytes)
        _require(result.bytes.end <= result.file_size_bytes)
        _require(result.bytes.end - result.bytes.start == len(result.content))
    if result.lines is not None:
        _line_range(result.lines)


def _code_tree_page(page: m.CodeTreePage) -> None:
    _require(page.repository != "")
    for entry in page.entries:
        _require(entry.path != "")


def _code_symbol_page(page: m.CodeSymbolPage) -> None:
    _require(page.repository != "" and page.path != "")
    for symbol in page.symbols:
        _symbol(symbol)


def _code_chunk_result(result: m.CodeChunkResult) -> None:
    _require(result.repository != "" and result.path != "")
    for chunk in result.chunks:
        _byte_range(chunk.bytes)
        _line_range(chunk.lines)
        for highlight in chunk.highlights:
            _byte_range(highlight)


def _code_symbol_lookup_page(page: m.CodeSymbolLookupPage) -> None:
    for match in page.matches:
        _revision(match.revision)
        if match.symbol is not None:
            _symbol(match.symbol)


# Context membership is a static list, so repositories are selected by ID or exact name only.
def _context_repositories(selectors: list[m.RepositorySelector] | None) -> None:
    for selector in selectors or []:
        _require(
            isinstance(selector, m.RepositoryIdSelector)
            or (isinstance(selector, m.RepositoryNameSelector) and selector.name != "")
        )


def _create_saved_context(request: m.CreateSavedContext) -> None:
    _require(request.name.strip() != "")
    _context_repositories(request.repositories)


def _change_saved_context(request: m.ChangeSavedContext) -> None:
    _require(request.revision > 0 and (request.name is None or request.name.strip() != ""))
    _context_repositories(request.add)
    _context_repositories(request.remove)


def _saved_context(context: m.SavedContext) -> None:
    _require(context.context_id != _EMPTY and context.name != "" and context.revision > 0)
    _require(context.repository_count >= 0 and (context.inaccessible_count is None or context.inaccessible_count >= 0))


def _saved_context_list(page: m.SavedContextList) -> None:
    for context in page.contexts:
        _saved_context(context)


def _saved_context_detail(detail: m.SavedContextDetail) -> None:
    _saved_context(detail.context)
    for repository in detail.repositories:
        _require(repository.name != "")


# Dependency and security reads: the server's page limits, and a cursor or revision only as a previous page returned it.
def _cursor(value: str | None) -> None:
    _require(value != "")


def _list_dependencies(request: m.ListDependencies) -> None:
    _require(request.repository.strip() != "")
    _bounds(request.limit, 1, 100)
    _cursor(request.cursor)


def _complete_packages(request: m.CompletePackages) -> None:
    _bounds(request.limit, 1, 20)


def _package(request: m.GetPackageUsage | m.ListPackageFindings) -> None:
    _require(request.name != "")


# One version is an origin and its version text together.
def _list_package_uses(request: m.ListPackageUses) -> None:
    _require(request.name != "" and (request.origin is None) == (request.version is None))
    _bounds(request.limit, 1, 100)
    _cursor(request.cursor)
    _cursor(request.revision)


def _list_security_findings(request: m.ListSecurityFindings) -> None:
    _bounds(request.limit, 1, 100)
    _cursor(request.cursor)


# Finding IDs are positive decimal numbers, unique within their repository.
def _get_security_finding(request: m.GetSecurityFinding) -> None:
    _require(request.repository.strip() != "" and re.fullmatch(r"[1-9][0-9]{0,18}", request.finding_id) is not None)
    _require(int(request.finding_id) <= 2**63 - 1)


def _list_advisories(request: m.ListAdvisories) -> None:
    _bounds(request.limit, 1, 100)
    _cursor(request.cursor)


def _dependency_page(page: m.DependencyPage) -> None:
    _require(page.repository != "")


def _package_use_page(page: m.PackageUsePage) -> None:
    _require(page.revision != "")


_VALIDATORS: dict[type[Any], Callable[[Any], None]] = {
    m.SearchCode: _search_code,
    m.LookupScopeNames: _lookup_scope_names,
    m.ReadCodeFile: _read_code_file,
    m.ListCodeTree: _list_code_tree,
    m.ListCodeSymbols: _list_code_symbols,
    m.SendAiMessage: _send_ai_message,
    m.SubmitAiToolResults: _submit_ai_tool_results,
    m.AiRunResult: _ai_run_result,
    m.AiRunSnapshotEvent: _ai_run_result,
    m.ReadCodeChunks: _read_code_chunks,
    m.LookupCodeSymbols: _lookup_code_symbols,
    m.CompleteCode: _complete_code,
    m.CreateSavedContext: _create_saved_context,
    m.ChangeSavedContext: _change_saved_context,
    m.SavedContext: _saved_context,
    m.SavedContextList: _saved_context_list,
    m.SavedContextDetail: _saved_context_detail,
    m.ListDependencies: _list_dependencies,
    m.CompletePackages: _complete_packages,
    m.GetPackageUsage: _package,
    m.ListPackageUses: _list_package_uses,
    m.ListSecurityFindings: _list_security_findings,
    m.GetSecurityFinding: _get_security_finding,
    m.ListPackageFindings: _package,
    m.ListAdvisories: _list_advisories,
    m.DependencyPage: _dependency_page,
    m.PackageUsePage: _package_use_page,
    m.ConnectionInfo: _connection_info,
    m.RepositoryPage: _repository_page,
    m.CodeSearchPage: _code_search_page,
    m.CodeFileResult: _code_file_result,
    m.CodeTreePage: _code_tree_page,
    m.CodeSymbolPage: _code_symbol_page,
    m.CodeChunkResult: _code_chunk_result,
    m.CodeSymbolLookupPage: _code_symbol_lookup_page,
}


def validate(value: object) -> None:
    """Applies the semantic checks of a request or response model, if it has any."""
    validator = _VALIDATORS.get(type(value))
    if validator is not None:
        validator(value)
