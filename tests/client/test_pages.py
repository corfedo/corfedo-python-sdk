import asyncio
import json
from collections.abc import Callable
from typing import Any

import httpx2
import pytest

from corfedo import CorfedoClient, CorfedoError, CorfedoFailure, PageTraversal
from corfedo.models import (
    ListCodeSymbols,
    ListCodeTree,
    RepositoryIdSelector,
    SearchCode,
    SearchCodeOptions,
    SearchScope,
)

from .fixtures import PATH, REPOSITORY, REVISION, Script, response, scripted_client

PREFIX = "/api/v1/"


def scripted(
    script: Script, route: str, pages: Callable[[int, dict[str, Any]], Any], method: str = "POST"
) -> list[Any]:
    sent: list[Any] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content) if request.content else dict(request.url.params)
        sent.append(body)
        return response(pages(len(sent), body))

    script.route(method, "acme.corfedo.example", PREFIX + route, handler)
    return sent


async def test_search_traversal_snapshots_the_request_and_keeps_partial_pages() -> None:
    script = Script()
    sent = scripted(
        script,
        "search",
        lambda count, _: {
            "status": "partial",
            "continuation": "next" if count == 1 else None,
            "scopeReduced": True,
            "outputTruncated": True,
        },
    )
    request = SearchCode(
        query='"original"',
        scope=SearchScope(repositories=[RepositoryIdSelector(repository_id=7)]),
        options=SearchCodeOptions(page_size=3),
    )
    async with scripted_client(script) as client:
        pages = client.pages.search(request)
        request.query = '"changed"'
        assert request.scope is not None and request.scope.repositories is not None
        request.scope.repositories.clear()
        request.options.page_size = 99
        seen = 0
        async for page in pages:
            seen += 1
            assert page.status == "partial" and page.scope_reduced and page.output_truncated
            page.continuation = "consumer-change"
    assert seen == 2
    for body in sent:
        assert body["query"] == '"original"'
        assert body["scope"]["repositories"] == [{"kind": "id", "repositoryId": "7"}]
        assert body["options"]["pageSize"] == 3
    assert "continuation" not in sent[0] and sent[1]["continuation"] == "next"


async def test_tree_traversal_ends_with_a_stale_page() -> None:
    script = Script()
    current = "fedcba9876543210fedcba9876543210fedcba98"
    sent = scripted(
        script,
        "code/tree",
        lambda count, _: (
            {
                "status": "found",
                "repository": REPOSITORY,
                "revision": REVISION,
                "entries": [{"path": "src", "directory": True}],
                "continuation": "next",
            }
            if count == 1
            else {"status": "stale", "repository": REPOSITORY, "currentRevision": current}
        ),
    )
    async with scripted_client(script) as client:
        pages = [page async for page in client.pages.tree(ListCodeTree(repository=REPOSITORY))]
    assert [page.status for page in pages] == ["found", "stale"]
    assert pages[1].entries == [] and pages[1].continuation is None and pages[1].current_revision == current
    assert [body.get("continuation") for body in sent] == [None, "next"]


async def test_symbol_search_traverses_its_pages_with_declaration_totals() -> None:
    script = Script()

    def symbol_page(count: int, _: dict[str, Any]) -> dict[str, Any]:
        return {
            "status": "complete",
            "resultType": "symbol",
            "results": [
                {
                    "kind": "symbol",
                    "status": "found",
                    "repository": REPOSITORY,
                    "repositoryId": "7",
                    "revision": REVISION,
                    "path": PATH,
                    "symbol": {
                        "id": 0,
                        "name": f"Retry{count}",
                        "kind": "class",
                        "bytes": {"start": "0", "end": "5"},
                        "lines": {"start": 1, "end": 1},
                    },
                }
            ],
            "unsearchedTexts": ["the of"],
            "declarationTotals": {
                "declarations": "18446744073709551615",
                "repositories": [{"repositoryId": "7", "repository": REPOSITORY, "declarations": "2"}],
                "languages": [{"language": "C#", "declarations": "2"}],
                "complete": count == 2,
            },
        } | ({"continuation": "next"} if count == 1 else {})

    sent = scripted(script, "search", symbol_page)
    async with scripted_client(script) as client:
        pages = [page async for page in client.pages.search(SearchCode(query="type:symbol Retry the of"))]
    assert [body.get("continuation") for body in sent] == [None, "next"]
    assert [page.continuation for page in pages] == ["next", None]
    first, last = pages
    assert first.unsearched_texts == ["the of"]
    totals = first.declaration_totals
    assert totals is not None and totals.declarations == 18446744073709551615 and not totals.complete
    assert totals.repositories[0].repository_id == 7 and totals.repositories[0].declarations == 2
    assert totals.languages[0].language == "C#" and totals.languages[0].declarations == 2
    assert last.declaration_totals is not None and last.declaration_totals.complete


TRAVERSALS: list[tuple[str, Callable[[CorfedoClient], PageTraversal[Any]], dict[str, Any]]] = [
    ("search", lambda c: c.pages.search(SearchCode(query="q")), {"status": "complete"}),
    (
        "code/symbols",
        lambda c: c.pages.file_symbols(ListCodeSymbols(repository=REPOSITORY, path=PATH)),
        {"status": "found", "repository": REPOSITORY, "path": PATH},
    ),
]


@pytest.mark.parametrize(("route", "traverse", "page"), TRAVERSALS)
async def test_traversals_continue_with_the_returned_continuation(
    route: str, traverse: Callable[[CorfedoClient], PageTraversal[Any]], page: dict[str, Any]
) -> None:
    script = Script()
    sent = scripted(script, route, lambda count, _: page | ({"continuation": "next"} if count == 1 else {}))
    async with scripted_client(script) as client:
        pages = [item async for item in traverse(client)]
    assert len(pages) == 2
    assert [body.get("continuation") for body in sent] == [None, "next"]


@pytest.mark.parametrize(
    ("maximum", "expected", "calls"),
    [(1, CorfedoFailure.PAGINATION_LIMIT_REACHED, 1), (5, CorfedoFailure.CONTINUATION_INVALID, 2)],
)
async def test_cycles_and_page_limits_stop_without_an_extra_fetch(
    maximum: int, expected: CorfedoFailure, calls: int
) -> None:
    script = Script()
    sent = scripted(script, "search", lambda _, __: {"status": "complete", "continuation": "same"})
    async with scripted_client(script) as client:
        with pytest.raises(CorfedoError) as caught:
            async for _ in client.pages.search(SearchCode(query="q"), maximum_pages=maximum):
                pass
    assert caught.value.failure is expected
    assert len(sent) == calls


async def test_a_cursor_equal_to_the_initial_continuation_is_a_cycle() -> None:
    script = Script()
    sent = scripted(script, "search", lambda _, __: {"status": "complete", "continuation": "start"})
    async with scripted_client(script) as client:
        with pytest.raises(CorfedoError) as caught:
            async for _ in client.pages.search(SearchCode(query="q", continuation="start")):
                pass
    assert caught.value.failure is CorfedoFailure.CONTINUATION_INVALID
    assert len(sent) == 1


async def test_traversals_are_single_use_and_bounded() -> None:
    script = Script()
    scripted(script, "search", lambda _, __: {"status": "complete"})
    async with scripted_client(script) as client:
        traversal = client.pages.search(SearchCode(query="q"))
        assert [page async for page in traversal]
        with pytest.raises(RuntimeError):
            traversal.__aiter__()
        for options in ({"maximum_pages": 0}, {"maximum_pages": 10001}, {"timeout": 0}, {"timeout": 1801}):
            with pytest.raises(ValueError):
                client.pages.search(SearchCode(query="q"), **options)  # type: ignore[arg-type]


async def test_the_traversal_timeout_is_a_deadline() -> None:
    script = Script()

    async def slow(_: httpx2.Request) -> httpx2.Response:
        await asyncio.sleep(5)
        raise AssertionError

    script.route("POST", "acme.corfedo.example", PREFIX + "search", slow)
    async with scripted_client(script) as client:
        with pytest.raises(CorfedoError) as caught:
            async for _ in client.pages.search(SearchCode(query="q"), timeout=0.05):
                pass
    assert caught.value.failure is CorfedoFailure.DEADLINE_EXCEEDED
    assert caught.value.operation_id == "pageTraversal"


async def test_repository_pages_follow_the_cursor() -> None:
    script = Script()
    sent = scripted(
        script,
        "repositories",
        lambda count, _: {
            "repositories": [{"repositoryId": str(count), "name": f"r{count}"}],
            "nextCursor": {1: "first/page", 2: "second+page"}.get(count),
        },
        method="GET",
    )
    async with scripted_client(script) as client:
        pages = [page async for page in client.pages.repositories(limit=1)]
    assert len(pages) == 3
    assert sent == [{"limit": "1"}, {"limit": "1", "cursor": "first/page"}, {"limit": "1", "cursor": "second+page"}]


async def test_repository_pages_that_repeat_a_cursor_are_invalid() -> None:
    script = Script()
    scripted(script, "repositories", lambda _, __: {"repositories": [], "nextCursor": "same"}, method="GET")
    async with scripted_client(script) as client:
        with pytest.raises(CorfedoError) as caught:
            async for _ in client.pages.repositories():
                pass
        assert caught.value.failure is CorfedoFailure.CONTINUATION_INVALID
        with pytest.raises(CorfedoError):
            client.pages.repositories(limit=0)
