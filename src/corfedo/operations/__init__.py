"""Operation groups of the public read API."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar
from urllib.parse import quote
from uuid import UUID

from .._errors import CorfedoError, CorfedoFailure
from .._http.transport import ApiTransport
from ..models import (
    Advisory,
    AdvisoryPage,
    ApiModel,
    ChangeSavedContext,
    CodeChunkResult,
    CodeCompletions,
    CodeFileResult,
    CodeSearchPage,
    CodeSymbolLookupPage,
    CodeSymbolPage,
    CodeTreePage,
    CompleteCode,
    CompletePackages,
    ConnectionInfo,
    CreateSavedContext,
    DependencyCoverageState,
    DependencyPage,
    GetPackageUsage,
    GetSecurityFinding,
    ListAdvisories,
    ListCodeSymbols,
    ListCodeTree,
    ListDependencies,
    ListPackageFindings,
    ListPackageUses,
    ListSecurityFindings,
    LookupCodeSymbols,
    LookupScopeNames,
    PackageCompletions,
    PackageFindings,
    PackageUsage,
    PackageUsePage,
    ReadCodeChunks,
    ReadCodeFile,
    RepositoryPage,
    RepositorySecurityState,
    SavedContext,
    SavedContextDetail,
    SavedContextList,
    ScopeNameSuggestions,
    SearchCode,
    SecurityFindingDetail,
    SecurityFindingPage,
)

T = TypeVar("T", bound=ApiModel)


def _echoes(path: str, operation: str) -> Callable[[CodeFileResult | CodeSymbolPage | CodeChunkResult], None]:
    # File operations echo the requested path; the repository may come back as its canonical name.
    def check(result: CodeFileResult | CodeSymbolPage | CodeChunkResult) -> None:
        if result.path != path:
            raise CorfedoError(CorfedoFailure.PROTOCOL_INCOMPATIBLE, operation)

    return check


class _Group:
    def __init__(self, transport: ApiTransport) -> None:
        self._transport = transport


class ConnectionOperations(_Group):
    async def get(self) -> ConnectionInfo:
        """The fixed connection: tenant, actor, client, permissions, repository selection and expiry."""
        return await self._transport.get("api/v1/connection", "getConnection", ConnectionInfo)


class RepositoryOperations(_Group):
    async def list(self, limit: int = 25, cursor: str | None = None) -> RepositoryPage:
        """One page of the repositories this connection can read; ``cursor`` is the previous page's ``next_cursor``."""
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)  # pyright: ignore[reportUnnecessaryIsInstance]
            or not 1 <= limit <= 100
            or cursor == ""
        ):
            raise CorfedoError(CorfedoFailure.INVALID_REQUEST, "listRepositories")
        path = f"api/v1/repositories?limit={limit}"
        if cursor is not None:
            path += "&cursor=" + quote(cursor, safe="")
        return await self._transport.get(path, "listRepositories", RepositoryPage)


class ContextOperations(_Group):
    """Saved contexts: named repository lists of the caller or of the workspace.

    A member's personal context wins over a workspace context of the same name. Changes and deletes name the revision
    they were based on; a stale revision or a duplicate name fails with the server code ``conflict``.
    """

    async def list(self) -> SavedContextList:
        """The caller's personal contexts, then the workspace contexts, each ordered by name."""
        return await self._transport.get("api/v1/contexts", "listContexts", SavedContextList)

    async def get(self, context_id: UUID) -> SavedContextDetail:
        """A context with the repositories the caller can read."""
        return await self._transport.get(_context_path(context_id, "getContext"), "getContext", SavedContextDetail)

    async def create(self, request: CreateSavedContext) -> SavedContext:
        """Creates a context. Repositories are selected by ID or by exact name."""
        return await self._transport.send("POST", "api/v1/contexts", "createContext", request, SavedContext, status=201)

    async def change(self, context_id: UUID, request: ChangeSavedContext) -> SavedContext:
        """Renames, describes, adds or removes repositories at ``request.revision``. An empty description removes it."""
        path = _context_path(context_id, "changeContext")
        return await self._transport.send("PATCH", path, "changeContext", request, SavedContext)

    async def delete(self, context_id: UUID, revision: int) -> None:
        """Deletes a context at ``revision``."""
        path = _context_path(context_id, "deleteContext")
        if isinstance(revision, bool) or not isinstance(revision, int) or not 1 <= revision <= 2**64 - 1:  # pyright: ignore[reportUnnecessaryIsInstance]
            raise CorfedoError(CorfedoFailure.INVALID_REQUEST, "deleteContext")
        await self._transport.delete(f"{path}?revision={revision}", "deleteContext")


def _context_path(context_id: UUID, operation: str) -> str:
    if not isinstance(context_id, UUID) or context_id.int == 0:  # pyright: ignore[reportUnnecessaryIsInstance]
        raise CorfedoError(CorfedoFailure.INVALID_REQUEST, operation)
    return f"api/v1/contexts/{context_id}"


@dataclass(frozen=True)
class DependencyText:
    """The text form of a repository's dependency list and its dependency coverage, ``DependencyPage.state``."""

    text: str
    state: DependencyCoverageState | str


@dataclass(frozen=True)
class SecurityFindingText:
    """The text form of a security finding and its repository's coverage, ``SecurityFindingDetail.coverage_state``."""

    text: str
    coverage_state: RepositorySecurityState | str


def _coverage(value: str | None, operation: str) -> str:
    # The X-Corfedo-Coverage header carries the label the JSON body would, known or not; a missing or malformed one is a
    # mismatch.
    if value is None or not value.isascii() or not value.isalpha():
        raise CorfedoError(CorfedoFailure.PROTOCOL_INCOMPATIBLE, operation)
    return value


class DependencyOperations(_Group):
    """A repository's packages at its serving build. Needs ``corfedo:repositories:dependencies:read``."""

    async def list(self, request: ListDependencies) -> DependencyPage:
        """One row per package version and kind of use, with its uses by file; ``limit`` counts rows.

        A use's ``contexts`` name the lockfile target frameworks or configurations, workflow job or Dockerfile stage it
        is limited to, and are empty when the use is in every context of its file.
        """
        return await self._transport.post("api/v1/dependencies", "listDependencies", request, DependencyPage)

    async def list_text(self, request: ListDependencies) -> DependencyText:
        """The text form of ``list``: the record text the read tools return, with the dependency coverage."""
        result = await self._transport.text("POST", "api/v1/dependencies", "listDependencies", request)
        state = _coverage(result.coverage, "listDependencies")
        return DependencyText(result.text, state)  # pyright: ignore[reportArgumentType]


class PackageOperations(_Group):
    """Package names, versions and where packages are used. Needs ``corfedo:repositories:dependencies:read``."""

    async def complete(self, request: CompletePackages) -> PackageCompletions:
        """Package names by prefix, an ecosystem's most used packages, or with ``name`` that package's versions by
        ``version_prefix`` (empty for all of them)."""
        return await self._transport.post("api/v1/packages/complete", "completePackages", request, PackageCompletions)

    async def complete_text(self, request: CompletePackages) -> str:
        """The text form of ``complete``: the record text the read tools return."""
        return (await self._transport.text("POST", "api/v1/packages/complete", "completePackages", request)).text

    async def get_usage(self, request: GetPackageUsage) -> PackageUsage:
        """How many repositories use a package, per version."""
        return await self._transport.post("api/v1/packages/usage", "getPackageUsage", request, PackageUsage)

    async def list_uses(self, request: ListPackageUses) -> PackageUsePage:
        """Which repositories use a package, and where: one use per repository, version and kind of use (origin and
        directness) with its files, their uses' locations and contexts, and their findings. ``limit`` counts uses.
        Later pages name the first page's ``revision``."""
        return await self._transport.post("api/v1/packages/uses", "listPackageUses", request, PackageUsePage)

    async def list_uses_text(self, request: ListPackageUses) -> str:
        """The text form of ``list_uses``: the record text the read tools return."""
        return (await self._transport.text("POST", "api/v1/packages/uses", "listPackageUses", request)).text


class SecurityOperations(_Group):
    """Security findings in the caller's repositories and the advisories behind them. Needs
    ``corfedo:repositories:security:read``. A finding ID is unique within its repository."""

    async def list_findings(self, request: ListSecurityFindings) -> SecurityFindingPage:
        return await self._transport.post(
            "api/v1/security/findings", "listSecurityFindings", request, SecurityFindingPage
        )

    async def list_findings_text(self, request: ListSecurityFindings) -> str:
        """The text form of ``list_findings``: the record text the read tools return."""
        return (await self._transport.text("POST", "api/v1/security/findings", "listSecurityFindings", request)).text

    async def get_finding(self, request: GetSecurityFinding) -> SecurityFindingDetail:
        """A finding with its evidence."""
        return await self._transport.post(
            "api/v1/security/finding", "getSecurityFinding", request, SecurityFindingDetail
        )

    async def get_finding_text(self, request: GetSecurityFinding) -> SecurityFindingText:
        """The text form of ``get_finding``: the record text the read tools return, with the repository's coverage."""
        result = await self._transport.text("POST", "api/v1/security/finding", "getSecurityFinding", request)
        state = _coverage(result.coverage, "getSecurityFinding")
        return SecurityFindingText(result.text, state)  # pyright: ignore[reportArgumentType]

    async def list_package_findings(self, request: ListPackageFindings) -> PackageFindings:
        """A package's findings per version."""
        path = "api/v1/security/package-findings"
        return await self._transport.post(path, "listPackageFindings", request, PackageFindings)

    async def list_advisories(self, request: ListAdvisories) -> AdvisoryPage:
        return await self._transport.post("api/v1/security/advisories", "listAdvisories", request, AdvisoryPage)

    async def list_advisories_text(self, request: ListAdvisories) -> str:
        """The text form of ``list_advisories``: the record text the read tools return."""
        return (await self._transport.text("POST", "api/v1/security/advisories", "listAdvisories", request)).text

    async def get_advisory(self, advisory_id: str) -> Advisory:
        """An advisory by ID or alias, with its affected packages and the caller's affected repositories."""
        return await self._transport.get(_advisory_path(advisory_id), "getAdvisory", Advisory)

    async def get_advisory_text(self, advisory_id: str) -> str:
        """The text form of ``get_advisory``: the record text the read tools return."""
        return (await self._transport.text("GET", _advisory_path(advisory_id), "getAdvisory")).text


def _advisory_path(advisory_id: str) -> str:
    if not isinstance(advisory_id, str) or advisory_id.strip() == "":  # pyright: ignore[reportUnnecessaryIsInstance]
        raise CorfedoError(CorfedoFailure.INVALID_REQUEST, "getAdvisory")
    return "api/v1/security/advisories/" + quote(advisory_id, safe="")


class ScopeOperations(_Group):
    async def lookup(self, request: LookupScopeNames) -> ScopeNameSuggestions:
        return await self._transport.post("api/v1/scope/lookup", "lookupScope", request, ScopeNameSuggestions)


class SearchOperations(_Group):
    async def search(self, request: SearchCode) -> CodeSearchPage:
        """One page of results, the most relevant first. Bare words are ranked by the files that contain them;
        ``"…"`` is an exact phrase, ``/…/`` a regular expression, and uppercase ``AND``, ``OR`` and ``NOT`` combine
        them."""
        return await self._transport.post("api/v1/search", "searchCode", request, CodeSearchPage)


class CodeOperations(_Group):
    async def read_file(self, request: ReadCodeFile) -> CodeFileResult:
        return await self._transport.post(
            "api/v1/code/file", "readFile", request, CodeFileResult, _echoes(request.path, "readFile")
        )

    async def list_tree(self, request: ListCodeTree) -> CodeTreePage:
        return await self._transport.post("api/v1/code/tree", "listTree", request, CodeTreePage)

    async def list_symbols(self, request: ListCodeSymbols) -> CodeSymbolPage:
        return await self._transport.post(
            "api/v1/code/symbols", "listFileSymbols", request, CodeSymbolPage, _echoes(request.path, "listFileSymbols")
        )

    async def read_chunks(self, request: ReadCodeChunks) -> CodeChunkResult:
        return await self._transport.post(
            "api/v1/code/chunks", "readChunks", request, CodeChunkResult, _echoes(request.path, "readChunks")
        )


class SymbolsOperations(_Group):
    async def lookup(self, request: LookupCodeSymbols) -> CodeSymbolLookupPage:
        return await self._transport.post("api/v1/symbols/lookup", "lookupSymbols", request, CodeSymbolLookupPage)


class CompletionsOperations(_Group):
    async def get(self, request: CompleteCode) -> CodeCompletions:
        return await self._transport.post("api/v1/completions", "completeCode", request, CodeCompletions)


__all__ = [
    "CodeOperations",
    "CompletionsOperations",
    "ConnectionOperations",
    "ContextOperations",
    "DependencyOperations",
    "DependencyText",
    "PackageOperations",
    "RepositoryOperations",
    "ScopeOperations",
    "SearchOperations",
    "SecurityFindingText",
    "SecurityOperations",
    "SymbolsOperations",
]
