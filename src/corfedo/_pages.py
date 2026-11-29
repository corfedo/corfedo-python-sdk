"""Bounded, single-use page traversals."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import TYPE_CHECKING, Generic, TypeVar

from ._errors import CorfedoError, CorfedoFailure
from .models import (
    AdvisoryPage,
    ApiModel,
    CodeSearchPage,
    CodeSymbolPage,
    CodeTreePage,
    DependencyPage,
    ListAdvisories,
    ListCodeSymbols,
    ListCodeTree,
    ListDependencies,
    ListPackageUses,
    ListSecurityFindings,
    PackageUsePage,
    RepositoryPage,
    SearchCode,
    SecurityFindingPage,
)
from .wire import read_json, write_json

if TYPE_CHECKING:
    from ._client import CorfedoClient

P = TypeVar("P")
R = TypeVar("R", bound=ApiModel)


class PageTraversal(Generic[P]):
    """A single-use async iteration over pages.

    Each page keeps its status, coverage and partial-result metadata. The continuation is
    captured before a page is yielded; a repeated cursor is ``ContinuationInvalid``.
    """

    def __init__(
        self,
        fetch: Callable[[str | None], Awaitable[P]],
        next_cursor: Callable[[P], str | None],
        initial: str | None,
        maximum_pages: int,
        timeout: float,
    ) -> None:
        if not 1 <= maximum_pages <= 10000 or not 0 < timeout <= 1800:
            raise ValueError("Specify a bounded page count and traversal timeout.")
        self._fetch = fetch
        self._next = next_cursor
        self._initial = initial
        self._maximum_pages = maximum_pages
        self._timeout = timeout
        self._started = False

    def __aiter__(self) -> AsyncIterator[P]:
        if self._started:
            raise RuntimeError("Create a new traversal for each iteration.")
        self._started = True
        return self._iterate()

    async def _iterate(self) -> AsyncIterator[P]:
        deadline = asyncio.get_running_loop().time() + self._timeout
        cursor = self._initial
        seen = {cursor} if cursor is not None else set[str]()
        count = 0
        while True:
            try:
                async with asyncio.timeout_at(deadline):
                    page = await self._fetch(cursor)
            except TimeoutError:
                raise CorfedoError(CorfedoFailure.DEADLINE_EXCEEDED, "pageTraversal") from None
            # Capture the continuation before yielding: consumer changes to a page cannot retarget the traversal.
            cursor = self._next(page)
            yield page
            count += 1
            if cursor is None:
                return
            if cursor in seen:
                raise CorfedoError(CorfedoFailure.CONTINUATION_INVALID, "pageTraversal")
            seen.add(cursor)
            if count >= self._maximum_pages:
                raise CorfedoError(CorfedoFailure.PAGINATION_LIMIT_REACHED, "pageTraversal")


def _snapshot(request: R) -> R:
    try:
        return read_json(type(request), write_json(request))
    except ValueError:
        raise CorfedoError(CorfedoFailure.INVALID_REQUEST, "pageTraversal") from None


class CorfedoPages:
    """Bounded page traversals. Requests are deep-copied when a traversal is created."""

    def __init__(self, client: CorfedoClient) -> None:
        self._client = client

    def search(
        self, request: SearchCode, *, maximum_pages: int = 100, timeout: float = 120.0
    ) -> PageTraversal[CodeSearchPage]:
        snapshot = _snapshot(request)
        search = self._client.search.search

        async def fetch(cursor: str | None) -> CodeSearchPage:
            return await search(snapshot.model_copy(update={"continuation": cursor}))

        return PageTraversal(fetch, lambda page: page.continuation, snapshot.continuation, maximum_pages, timeout)

    def tree(
        self, request: ListCodeTree, *, maximum_pages: int = 100, timeout: float = 120.0
    ) -> PageTraversal[CodeTreePage]:
        snapshot = _snapshot(request)
        list_tree = self._client.code.list_tree

        async def fetch(cursor: str | None) -> CodeTreePage:
            return await list_tree(snapshot.model_copy(update={"continuation": cursor}))

        return PageTraversal(fetch, lambda page: page.continuation, snapshot.continuation, maximum_pages, timeout)

    def file_symbols(
        self, request: ListCodeSymbols, *, maximum_pages: int = 100, timeout: float = 120.0
    ) -> PageTraversal[CodeSymbolPage]:
        snapshot = _snapshot(request)
        list_symbols = self._client.code.list_symbols

        async def fetch(cursor: str | None) -> CodeSymbolPage:
            return await list_symbols(snapshot.model_copy(update={"continuation": cursor}))

        return PageTraversal(fetch, lambda page: page.continuation, snapshot.continuation, maximum_pages, timeout)

    def dependencies(
        self, request: ListDependencies, *, maximum_pages: int = 100, timeout: float = 120.0
    ) -> PageTraversal[DependencyPage]:
        snapshot = _snapshot(request)
        list_dependencies = self._client.dependencies.list

        async def fetch(cursor: str | None) -> DependencyPage:
            return await list_dependencies(snapshot.model_copy(update={"cursor": cursor}))

        return PageTraversal(fetch, lambda page: page.next_cursor, snapshot.cursor, maximum_pages, timeout)

    def package_uses(
        self, request: ListPackageUses, *, maximum_pages: int = 100, timeout: float = 120.0
    ) -> PageTraversal[PackageUsePage]:
        """Later pages keep to the usage revision of the first; a changed revision fails with the server code
        ``conflict``."""
        snapshot = _snapshot(request)
        list_uses = self._client.packages.list_uses
        revision: list[str | None] = [snapshot.revision]

        async def fetch(cursor: str | None) -> PackageUsePage:
            return await list_uses(snapshot.model_copy(update={"cursor": cursor, "revision": revision[0]}))

        def next_cursor(page: PackageUsePage) -> str | None:
            if revision[0] is None:
                revision[0] = page.revision
            return page.next_cursor

        return PageTraversal(fetch, next_cursor, snapshot.cursor, maximum_pages, timeout)

    def security_findings(
        self, request: ListSecurityFindings, *, maximum_pages: int = 100, timeout: float = 120.0
    ) -> PageTraversal[SecurityFindingPage]:
        snapshot = _snapshot(request)
        list_findings = self._client.security.list_findings

        async def fetch(cursor: str | None) -> SecurityFindingPage:
            return await list_findings(snapshot.model_copy(update={"cursor": cursor}))

        return PageTraversal(fetch, lambda page: page.next_cursor, snapshot.cursor, maximum_pages, timeout)

    def advisories(
        self, request: ListAdvisories, *, maximum_pages: int = 100, timeout: float = 120.0
    ) -> PageTraversal[AdvisoryPage]:
        snapshot = _snapshot(request)
        list_advisories = self._client.security.list_advisories

        async def fetch(cursor: str | None) -> AdvisoryPage:
            return await list_advisories(snapshot.model_copy(update={"cursor": cursor}))

        return PageTraversal(fetch, lambda page: page.next_cursor, snapshot.cursor, maximum_pages, timeout)

    def repositories(
        self,
        limit: int = 25,
        cursor: str | None = None,
        *,
        maximum_pages: int = 100,
        timeout: float = 120.0,
    ) -> PageTraversal[RepositoryPage]:
        """Repository pages, from ``cursor`` when given."""
        if not 1 <= limit <= 100:
            raise CorfedoError(CorfedoFailure.INVALID_REQUEST, "listRepositories")
        list_repositories = self._client.repositories.list

        async def fetch(cursor: str | None) -> RepositoryPage:
            return await list_repositories(limit, cursor)

        return PageTraversal(fetch, lambda page: page.next_cursor, cursor, maximum_pages, timeout)
