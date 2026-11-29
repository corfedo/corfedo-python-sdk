import asyncio
import base64
import json
from datetime import UTC, datetime
from typing import Any

import httpx2
import pytest

from corfedo import CorfedoClient, CorfedoClientOptions
from corfedo.tools import INSTRUCTIONS, CorfedoToolError, CorfedoTools, ToolGroup

from ..client.fixtures import CORRELATION, PATH, REPOSITORY, REVISION, FixedCredential, failure, response, session


class Peer:
    """Answers API requests with queued responses and records the requests."""

    def __init__(self, *responses: httpx2.Response) -> None:
        self.responses = list(responses)
        self.requests: list[httpx2.Request] = []

    async def __call__(self, request: httpx2.Request) -> httpx2.Response:
        await request.aread()
        self.requests.append(request)
        return self.responses.pop(0)

    def body(self, index: int = 0) -> Any:
        return json.loads(self.requests[index].content)


def tools(peer: Peer, name: str, maximum: int = 512 * 1024) -> CorfedoTools:
    client = CorfedoClient._create(  # pyright: ignore[reportPrivateUsage]
        session(), CorfedoClientOptions(), httpx2.MockTransport(peer), FixedCredential()
    )
    return CorfedoTools(client, groups=(), tools=[name], maximum_result_bytes=maximum)


async def run(name: str, arguments: dict[str, Any], *responses: httpx2.Response) -> tuple[Any, Peer]:
    peer = Peer(*responses)
    text = await tools(peer, name).execute(name, arguments)
    assert text == json.dumps(json.loads(text), ensure_ascii=False, separators=(",", ":"))
    return json.loads(text), peer


async def fails(name: str, arguments: dict[str, Any], *responses: httpx2.Response) -> tuple[CorfedoToolError, Peer]:
    peer = Peer(*responses)
    with pytest.raises(CorfedoToolError) as caught:
        await tools(peer, name).execute(name, arguments)
    return caught.value, peer


def file_hit(path: str, content: str | None = None, *highlights: tuple[int, int], **extra: Any) -> dict[str, Any]:
    hit: dict[str, Any] = {
        "kind": "file",
        "repository": REPOSITORY,
        "repositoryId": "5",
        "path": path,
        "revision": REVISION,
    }
    if content is not None:
        size = len(content.encode())
        hit["contentMatch"] = {
            "ranges": [{"start": "0", "end": "1"}],
            "chunks": [
                {
                    "bytes": {"start": "0", "end": str(size)},
                    "lines": {"start": 10, "end": 10 + content.count("\n")},
                    "content": content,
                    "highlights": [{"start": str(s), "end": str(e)} for s, e in highlights],
                }
            ],
        }
    return hit | extra


def test_selection() -> None:
    client = CorfedoClient._create(  # pyright: ignore[reportPrivateUsage]
        session(), CorfedoClientOptions(), httpx2.MockTransport(Peer()), FixedCredential()
    )
    defaults = [d.name for d in CorfedoTools(client).definitions]
    assert len(defaults) == 9 and "connection_info" not in defaults
    assert len(CorfedoTools(client, groups=set(ToolGroup)).definitions) == 10
    assert [d.name for d in CorfedoTools(client, groups=(), tools=["read_file"]).definitions] == ["read_file"]
    assert "connection_info" in [d.name for d in CorfedoTools(client, tools=["connection_info"]).definitions]
    with pytest.raises(ValueError):
        CorfedoTools(client, tools=["unknown"])
    with pytest.raises(ValueError):
        CorfedoTools(client, maximum_result_bytes=1023)
    # The masked-credential sentence is the consumer's to add to its prompt, once; no tool description repeats it.
    assert "credential the index hides" in INSTRUCTIONS
    for definition in CorfedoTools(client, groups=set(ToolGroup)).definitions:
        assert "credential the index hides" not in definition.description
        assert definition.input_schema["additionalProperties"] is False
        definition.input_schema["mutated"] = True
        assert "mutated" not in definition.input_schema


async def test_search_groups_by_repository_revision_and_path_with_match_lines() -> None:
    page = {
        "status": "complete",
        "continuation": "c2",
        "unsearchedTexts": ["the of", "a"],
        "results": [
            file_hit("src/a.cs", "é\nfoo bar\nbaz", (3, 6), (7, 14), (3, 6)),
            file_hit("src/x.cs", "one", (0, 3), repository="github.com/corfedo/other", repositoryId="9007199254740993"),
            file_hit("src/b.cs"),
            file_hit("src/a.cs", "again\n", (0, 6)),
        ],
    }
    result, peer = await run("search_code", {"query": '"foo bar" OR /ba[rz]/', "limit": 5}, response(page))
    assert peer.body() == {"query": '"foo bar" OR /ba[rz]/', "options": {"pageSize": 5}}
    assert result == {
        "repos": [
            {
                "repo": REPOSITORY,
                "revision": REVISION,
                "files": [
                    {"path": "src/a.cs", "lines": [[11, 11], [11, 12], [10, 10]], "snippet": "é\nfoo bar\nbaz"},
                    {"path": "src/b.cs"},
                ],
            },
            {
                "repo": "github.com/corfedo/other",
                "revision": REVISION,
                "files": [{"path": "src/x.cs", "lines": [[10, 10]], "snippet": "one"}],
            },
        ],
        "notSearched": ["the of", "a"],
        "next": "c2",
        "status": "complete",
    }
    assert list(result)[-3:] == ["notSearched", "next", "status"]


async def test_coverage_names_ignored_and_excluded_scope_and_dropped_symbols() -> None:
    page = {
        "status": "partial",
        "resultType": "symbol",
        "results": [
            {
                "kind": "symbol",
                "repository": REPOSITORY,
                "repositoryId": "5",
                "revision": REVISION,
                "status": "found",
                "path": "src/s.cs",
                "snippet": "Task Run()",
                "symbol": {
                    "id": 7,
                    "name": "Run",
                    "kind": "method",
                    "bytes": {"start": "0", "end": "9"},
                    "lines": {"start": 3, "end": 5},
                    "parentId": 0,
                },
            },
            {
                "kind": "symbol",
                "repository": REPOSITORY,
                "repositoryId": "5",
                "revision": REVISION,
                "status": "unavailable",
            },
        ],
        "repositories": [
            {
                "repositoryId": "9007199254740993",
                "repository": "github.com/acme/large",
                "state": "partial",
                "partialReasons": ["deadline", "deadline"],
            },
            {
                "repositoryId": "7",
                "repository": "gitlab.example.com/team/service",
                "state": "unavailable",
                "failure": "engineFailure",
            },
            {
                "repositoryId": "8",
                "repository": "github.com/acme/done",
                "state": "complete",
                "partialReasons": ["workLimit"],
            },
        ],
        "scope": {
            "includedCount": 3,
            "excludedCount": 0,
            "ignored": [
                {"kind": "context", "name": "ctx"},
                {"kind": "repository", "selector": {"kind": "glob", "pattern": "a/*"}, "excluded": True},
                {"kind": "organization", "namespace": "acmee"},
                {"kind": "organization", "namespace": "globx", "excluded": True},
            ],
            "exclusions": [
                {"qualifier": "depends_on", "value": "serde", "reason": "notAnalysed", "repositories": 2},
                {
                    "qualifier": "affected_by",
                    "value": "CVE-1",
                    "negated": True,
                    "reason": "noAccess",
                    "repositories": 1,
                },
            ],
        },
        "execution": {"workUnits": "3", "partialReasons": ["cancelled"]},
    }
    result, _ = await run("search_code", {"query": "sym:Run type:symbol"}, response(page))
    assert result["repos"] == [
        {
            "repo": REPOSITORY,
            "revision": REVISION,
            "files": [
                {
                    "path": "src/s.cs",
                    "symbols": [
                        {"name": "Run", "kind": "method", "lines": [3, 5], "parent": 0, "snippet": "Task Run()"}
                    ],
                }
            ],
        }
    ]
    assert result["incomplete"] == [
        {"repo": "github.com/acme/large", "state": "partial", "reasons": ["deadline"]},
        {"repo": "gitlab.example.com/team/service", "state": "unavailable", "failure": "engineFailure"},
    ]
    assert result["reasons"] == ["cancelled", "deadline", "workLimit"]
    assert result["ignored"] == [
        {"kind": "context", "value": "ctx"},
        {"kind": "repo", "value": "a/*", "excluded": True},
        {"kind": "org", "value": "acmee"},
        {"kind": "org", "value": "globx", "excluded": True},
    ]
    assert result["exclusions"] == [
        {"qualifier": "depends_on", "value": "serde", "reason": "notAnalysed", "repos": 2},
        {"qualifier": "affected_by", "value": "CVE-1", "negated": True, "reason": "noAccess", "repos": 1},
    ]


async def test_unknown_labels_and_kinds_keep_their_text() -> None:
    # Results of an unknown kind are left out; ignored entries of an unknown kind keep their JSON.
    page = {
        "status": "degraded",
        "results": [{"kind": "commit", "sha": "abc"}],
        "repositories": [
            {"repositoryId": "2", "repository": "github.com/corfedo/other", "state": "paused", "failure": "quota"}
        ],
        "scope": {
            "includedCount": 1,
            "excludedCount": 0,
            "ignored": [{"kind": "team", "name": "payments", "excluded": True}],
        },
    }
    result, _ = await run("search_code", {"query": "x"}, response(page))
    assert result["status"] == "degraded"
    assert "repos" not in result
    assert result["incomplete"] == [{"repo": "github.com/corfedo/other", "state": "paused", "failure": "quota"}]
    assert result["ignored"] == [
        {"kind": "team", "value": '{"kind":"team","name":"payments","excluded":true}', "excluded": True}
    ]


def file_result(content: bytes, size: int, start: int, end: int, **extra: Any) -> httpx2.Response:
    body = {
        "status": "found",
        "repository": REPOSITORY,
        "path": PATH,
        "revision": REVISION,
        "content": base64.b64encode(content).decode(),
        "fileSizeBytes": str(size),
        "bytes": {"start": "0", "end": str(len(content))},
        "lines": {"start": start, "end": end},
        "lineCount": 9,
    }
    return response(body | extra)


@pytest.mark.parametrize(
    ("content", "size", "end", "expected"),
    [
        (b"A\nB", 100, 4, {"lines": [3, 4], "encoding": "utf-8", "text": "A\nB"}),
        (b"A\n\xe2\x82", 100, 4, {"lines": [3, 3], "text": "A\n", "truncated": True, "nextLine": 4}),
        (
            b"A\xe2\x82",
            100,
            3,
            {"lines": [3, 3], "text": "A", "truncated": True, "lastLinePartial": True, "nextLine": 4},
        ),
        (b"\xe2\x82", 100, 3, {"lines": [3, 2], "text": "", "truncated": True, "lastLinePartial": True, "nextLine": 4}),
        (b"A\xe2\x82", 3, 3, {"lines": [3, 3], "encoding": "unsupported"}),
        (b"\x00A", 100, 3, {"encoding": "unsupported"}),
        (b"A\xe0\x80", 100, 3, {"encoding": "unsupported"}),
    ],
)
async def test_read_file_decodes_strict_utf8_and_defers_a_cut_tail(
    content: bytes, size: int, end: int, expected: dict[str, Any]
) -> None:
    result, peer = await run("read_file", {"repo": REPOSITORY, "path": PATH}, file_result(content, size, 3, end))
    assert peer.body() == {"repository": REPOSITORY, "path": PATH, "lines": {"start": 1}, "maximumBytes": 32768}
    assert result.items() >= expected.items()
    if expected.get("encoding") == "unsupported":
        assert "text" not in result


async def test_tree_names_are_relative_and_stale_pages_keep_dir() -> None:
    page = {
        "status": "found",
        "repository": REPOSITORY,
        "revision": REVISION,
        "continuation": "out",
        "entries": [{"path": "src/lib", "directory": True}, {"path": "src/a.cs", "directory": False, "sizeBytes": "0"}],
    }
    result, peer = await run("list_tree", {"repo": REPOSITORY, "dir": "src", "next": "in"}, response(page))
    assert peer.body()["continuation"] == "in"
    assert result == {
        "revision": REVISION,
        "dir": "src",
        "dirs": ["lib"],
        "files": [{"name": "a.cs", "size": 0}],
        "next": "out",
        "status": "found",
    }
    stale, _ = await run(
        "list_tree",
        {"repo": REPOSITORY},
        response({"status": "stale", "repository": REPOSITORY, "currentRevision": REVISION}),
    )
    assert stale == {"currentRevision": REVISION, "dir": "", "status": "stale"}


async def test_repository_continuations_pass_through() -> None:
    page = {"repositories": [{"repositoryId": "9007199254740993", "name": REPOSITORY}], "nextCursor": "next/page+1="}
    result, peer = await run("list_repositories", {"next": "page/one+="}, response(page))
    assert peer.requests[0].url.query == b"limit=25&cursor=page%2Fone%2B%3D"
    assert result == {"repos": [{"name": REPOSITORY}], "next": "next/page+1="}


@pytest.mark.parametrize(
    ("tool", "arguments", "message"),
    [
        ("search_code", {"query": "x", "limit": 51}, "limit must be between 1 and 50."),
        ("search_code", {"query": " "}, "query must be nonempty text."),
        ("search_code", {"query": None}, "Supply all required arguments with the declared types and bounds."),
        ("search_code", {"query": "x", "tenant": "t"}, "Use only declared arguments with the documented types."),
        ("search_code", {}, "Use only declared arguments with the documented types."),
        (
            "search_code",
            {"query": "x", "limit": "5"},
            "Supply all required arguments with the declared types and bounds.",
        ),
        (
            "search_code",
            {"query": "x", "limit": True},
            "Supply all required arguments with the declared types and bounds.",
        ),
        (
            "lookup_symbols",
            {"name": "x", "match": "fuzzy"},
            "Supply all required arguments with the declared types and bounds.",
        ),
        (
            "read_file",
            {"repo": "r", "path": "p", "startLine": 8, "endLine": 6},
            "startLine must be at least 1 and endLine at least startLine - 1.",
        ),
        (
            "read_chunks",
            {"repo": "r", "path": "p", "spans": [[3, 2]]},
            "spans must contain at most 50 [start,end] ranges.",
        ),
        ("lookup_symbols", {"name": "x", "repos": [" "]}, "repos must contain nonempty names or globs."),
    ],
)
async def test_invalid_arguments_make_no_request(tool: str, arguments: dict[str, Any], message: str) -> None:
    error, peer = await fails(tool, arguments)
    assert str(error) == f"InvalidArguments: {message}"
    assert peer.requests == []


async def test_repository_scopes_use_glob_and_name_selectors() -> None:
    _, peer = await run("lookup_symbols", {"name": "q", "repos": ["sample*", "a/b"]}, response({"status": "complete"}))
    assert peer.body()["scope"]["repositories"] == [
        {"kind": "glob", "pattern": "sample*"},
        {"kind": "name", "name": "a/b"},
    ]


async def test_scope_lookup_lists_owners_with_their_repository_count() -> None:
    owners = {"matches": [{"kind": "owner", "name": "acme", "repositoryCount": 12}]}
    result, peer = await run("lookup_scope", {"prefix": "ac", "target": "owners"}, response(owners))
    assert peer.body() == {"prefix": "ac", "target": "owners", "limit": 20}
    assert result == {"owners": [{"name": "acme", "repositoryCount": 12}]}


async def test_failures_are_safe_and_carry_candidates_correlation_and_retry() -> None:
    error, _ = await fails(
        "read_file",
        {"repo": "a/x", "path": "x"},
        failure("ambiguous_repository", 400, candidates=["github.com/a/x", "gitlab.com/a/x"]),
    )
    assert str(error) == (
        "ambiguous_repository: Several repositories have this name; use one of the canonical names. "
        f"Candidates: github.com/a/x, gitlab.com/a/x. Correlation: {CORRELATION}."
    )
    error, _ = await fails(
        "read_file", {"repo": "a/x", "path": "x"}, failure("repository_not_found", 404, candidates=["github.com/b/x"])
    )
    assert str(error) == (
        "repository_not_found: No repository with this name is available; use one of the candidate names if it is the "
        "intended repository, or a name from list_repositories or a search result. "
        f"Candidates: github.com/b/x. Correlation: {CORRELATION}."
    )
    error, _ = await fails(
        "read_file", {"repo": "a/x", "path": "x"}, failure("repository_not_found", 404, candidates=[])
    )
    assert str(error) == (
        "repository_not_found: No repository with this name is available; use a name from list_repositories or a "
        f"search result. Correlation: {CORRELATION}."
    )
    limited = failure("resource_exhausted", 429)
    limited.headers["Retry-After"] = "9"
    error, _ = await fails("search_code", {"query": "x"}, limited)
    assert str(error).endswith("Retry after 9 seconds.") and error.retry_after == 9
    assert "secret" not in str(error) and error.__cause__ is None
    assert not error.requires_consumer
    for code, status in (("unauthenticated", 401), ("teapot", 418)):
        error, _ = await fails("search_code", {"query": "x"}, failure(code, status))
        assert error.requires_consumer


async def test_oversize_results_fail_without_a_continuation() -> None:
    def page(length: int) -> httpx2.Response:
        return response({"status": "complete", "continuation": "skipping", "results": [file_hit("x", "a" * length)]})

    peer = Peer(page(2048))
    with pytest.raises(CorfedoToolError) as caught:
        await tools(peer, "search_code", 1024).execute("search_code", {"query": "x"})
    assert caught.value.code == "OutputTooLarge" and "skipping" not in str(caught.value)
    assert len(await tools(Peer(page(10)), "search_code", 1024).execute("search_code", {"query": "x"})) < 1024


async def test_connection_info_reports_the_fixed_connection() -> None:
    from ..client.fixtures import connection

    result, _ = await run(
        "connection_info", {}, response(connection(expires_at=datetime(2030, 1, 2, 3, 4, 5, 123000, UTC)))
    )
    assert result["expires"] == "2030-01-02T03:04:05.123+00:00"
    assert result["repos"] == {"mode": "all"} and result["status"] == "complete"


async def test_cancellation_propagates() -> None:
    started = asyncio.Event()

    async def hang(_: httpx2.Request) -> httpx2.Response:
        started.set()
        await asyncio.Event().wait()
        raise AssertionError

    client = CorfedoClient._create(  # pyright: ignore[reportPrivateUsage]
        session(), CorfedoClientOptions(), httpx2.MockTransport(hang), FixedCredential()
    )
    task = asyncio.create_task(CorfedoTools(client).execute("search_code", {"query": "x"}))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
