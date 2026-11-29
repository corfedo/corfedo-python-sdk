import json
from collections.abc import Awaitable, Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

import pytest

from corfedo import CorfedoClient, CorfedoClientOptions, CorfedoCredentials, CorfedoError, CorfedoFailure
from corfedo.models import (
    CompleteCode,
    ListCodeSymbols,
    ListCodeTree,
    LookupCodeSymbols,
    LookupScopeNames,
    ReadCodeChunks,
    ReadCodeFile,
    SearchCode,
)

from .fixtures import BINDING, PATH, REPOSITORY, REVISION, Script, connection, response, scripted_client, session

PREFIX = "/api/v1/"

RESPONSES: dict[str, dict[str, Any]] = {
    "connection": connection(),
    "repositories": {"repositories": [], "nextCursor": "next/page+1="},
    "scope/lookup": {"matches": []},
    "search": {"status": "partial", "continuation": "opaque-cursor", "outputTruncated": True},
    "code/file": {"repository": REPOSITORY, "path": PATH, "status": "stale", "currentRevision": REVISION},
    "code/tree": {"repository": REPOSITORY, "status": "found"},
    "code/symbols": {"repository": REPOSITORY, "path": PATH, "status": "found"},
    "code/chunks": {"repository": REPOSITORY, "path": PATH, "status": "found"},
    "symbols/lookup": {"status": "unavailable"},
    "completions": {"status": "complete"},
}

CALLS: dict[str, Callable[[CorfedoClient], Awaitable[Any]]] = {
    "connection": lambda c: c.connection.get(),
    "repositories": lambda c: c.repositories.list(100, "page/one+="),
    "scope/lookup": lambda c: c.scope.lookup(LookupScopeNames()),
    "search": lambda c: c.search.search(SearchCode(query="where are search requests parsed")),
    "code/file": lambda c: c.code.read_file(ReadCodeFile(repository=REPOSITORY, path=PATH, revision="abcdef0")),
    "code/tree": lambda c: c.code.list_tree(ListCodeTree(repository=REPOSITORY)),
    "code/symbols": lambda c: c.code.list_symbols(ListCodeSymbols(repository=REPOSITORY, path=PATH)),
    "code/chunks": lambda c: c.code.read_chunks(ReadCodeChunks(repository=REPOSITORY, path=PATH)),
    "symbols/lookup": lambda c: c.symbols.lookup(LookupCodeSymbols(name="Search")),
    "completions": lambda c: c.completions.get(CompleteCode(field="symbol", prefix="Sea")),
}


def api(script: Script, bodies: dict[str, Any] | None = None) -> None:
    for name, body in (bodies or RESPONSES).items():
        method = "GET" if name in ("connection", "repositories") else "POST"
        script.route(method, "acme.corfedo.example", PREFIX + name, lambda _, body=body: response(body))


@pytest.mark.parametrize("operation", list(CALLS))
async def test_every_operation_uses_its_route_and_returns_the_model(operation: str) -> None:
    script = Script()
    api(script)
    async with scripted_client(script) as client:
        result = await CALLS[operation](client)
    (request,) = script.requests
    assert request.url.path == PREFIX + operation
    assert request.headers["Authorization"] == "Bearer opaque-test-credential"
    if operation in ("connection", "repositories"):
        assert request.method == "GET" and request.content == b""
    else:
        assert request.method == "POST"
        assert request.headers["Content-Type"] == "application/json"
        assert request.content and "tenantId" not in request.content.decode()
    if operation == "repositories":
        assert request.url.query == b"limit=100&cursor=page%2Fone%2B%3D"
        assert result.next_cursor == "next/page+1="
    if operation == "search":
        assert result.status == "partial" and result.continuation == "opaque-cursor" and result.output_truncated
    if operation == "code/file":
        assert result.status == "stale" and json.loads(request.content)["revision"] == "abcdef0"


async def test_a_closed_client_rejects_operations_without_sending() -> None:
    script = Script()
    api(script)
    client = scripted_client(script)
    await client.aclose()
    with pytest.raises(RuntimeError, match="closed"):
        await client.connection.get()
    assert script.requests == []


@pytest.mark.parametrize("operation", ["code/file", "code/symbols", "code/chunks"])
async def test_file_operations_reject_a_response_for_another_path(operation: str) -> None:
    script = Script()
    api(script, {operation: RESPONSES[operation] | {"path": "src/Other.cs"}})
    async with scripted_client(script) as client:
        with pytest.raises(CorfedoError) as caught:
            await CALLS[operation](client)
    assert caught.value.failure is CorfedoFailure.PROTOCOL_INCOMPATIBLE
    assert len(script.requests) == 1


async def test_file_operations_accept_a_canonical_repository_name() -> None:
    script = Script()
    api(script, {"code/file": RESPONSES["code/file"] | {"repository": "github.com/corfedo/canonical"}})
    async with scripted_client(script) as client:
        result = await client.code.read_file(ReadCodeFile(repository="canonical", path=PATH))
    assert result.repository == "github.com/corfedo/canonical"


@pytest.mark.parametrize(("limit", "cursor"), [(0, None), (101, None), (25, ""), (True, None), (2.5, None)])
async def test_repository_listing_arguments_are_checked_before_sending(limit: int, cursor: str | None) -> None:
    script = Script()
    async with scripted_client(script) as client:
        with pytest.raises(CorfedoError) as caught:
            await client.repositories.list(limit, cursor)
    assert caught.value.failure is CorfedoFailure.INVALID_REQUEST
    assert script.requests == []


INVALID: list[Callable[[CorfedoClient], Awaitable[Any]]] = [
    lambda c: c.code.read_file(ReadCodeFile(repository=REPOSITORY, path=PATH, revision="xyz")),
    lambda c: c.code.read_file(
        ReadCodeFile.model_validate({"repository": REPOSITORY, "path": PATH, "lines": {"start": 0}})
    ),
    lambda c: c.search.search(SearchCode.model_construct(query=5)),
]


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("call", INVALID)
async def test_invalid_requests_are_rejected_before_sending(call: Callable[[CorfedoClient], Awaitable[Any]]) -> None:
    script = Script()
    async with scripted_client(script) as client:
        with pytest.raises(CorfedoError) as caught:
            await call(client)
    assert caught.value.failure is CorfedoFailure.INVALID_REQUEST
    assert script.requests == []


@pytest.mark.parametrize(
    "body",
    [
        {"repositories": [{"repositoryId": "0", "name": "x"}]},
        {"repositories": [{"repositoryId": "01", "name": "x"}]},
        {"repositories": [None]},
        {"repositories": "none"},
    ],
)
async def test_malformed_collection_entries_are_protocol_failures(body: dict[str, Any]) -> None:
    script = Script()
    api(script, {"repositories": body})
    async with scripted_client(script) as client:
        with pytest.raises(CorfedoError) as caught:
            await client.repositories.list()
    assert caught.value.failure is CorfedoFailure.PROTOCOL_INCOMPATIBLE


def human(binding: Any = BINDING, **overrides: Any) -> CorfedoCredentials:
    return replace(session(binding), **overrides)


async def test_sessions_are_verified_lazily_once_and_pinned() -> None:
    script = Script()
    api(script)
    client = CorfedoClient._create(human(), transport=script.transport())  # pyright: ignore[reportPrivateUsage]
    assert script.requests == []
    async with client:
        await client.repositories.list()
        await client.repositories.list()
    assert [request.url.path.rsplit("/", 1)[-1] for request in script.requests] == [
        "connection",
        "repositories",
        "repositories",
    ]


async def test_a_session_mismatch_is_terminal() -> None:
    script = Script()
    api(script, {"connection": connection(actorId="55555555-5555-5555-5555-555555555555")})
    async with CorfedoClient._create(human(), transport=script.transport()) as client:  # pyright: ignore[reportPrivateUsage]
        for _ in range(2):
            with pytest.raises(CorfedoError) as caught:
                await client.repositories.list()
            assert caught.value.failure is CorfedoFailure.CONNECTION_MISMATCH
    assert len(script.requests) == 1


async def test_sessions_cannot_outlive_their_connection_or_token() -> None:
    script = Script()
    api(script, {"connection": connection(expires_at=datetime.now(UTC) - timedelta(minutes=1))})
    async with CorfedoClient._create(human(), transport=script.transport()) as client:  # pyright: ignore[reportPrivateUsage]
        with pytest.raises(CorfedoError) as caught:
            await client.connection.get()
    assert caught.value.failure is CorfedoFailure.AUTHENTICATION_REQUIRED

    script = Script()
    api(script)
    expired = human(expires_at=datetime.now(UTC) - timedelta(minutes=1))
    async with CorfedoClient._create(expired, transport=script.transport()) as client:  # pyright: ignore[reportPrivateUsage]
        with pytest.raises(CorfedoError) as caught:
            await client.connection.get()
    assert caught.value.failure is CorfedoFailure.AUTHENTICATION_REQUIRED


async def test_sessions_bound_to_a_proof_key_must_be_dpop_bound() -> None:
    from corfedo import InMemoryProofKey

    script = Script()
    api(script)
    async with CorfedoClient._create(human(proof_key=InMemoryProofKey()), transport=script.transport()) as client:  # pyright: ignore[reportPrivateUsage]
        with pytest.raises(CorfedoError) as caught:
            await client.connection.get()
    assert caught.value.failure is CorfedoFailure.CONNECTION_MISMATCH
    assert script.requests[0].headers["Authorization"].startswith("DPoP ")


@pytest.mark.parametrize(
    "binding",
    [
        replace(BINDING, tenant_id=UUID(int=0)),
        replace(BINDING, actor_id=UUID(int=0)),
        replace(BINDING, client_connection_id=UUID(int=0)),
        replace(BINDING, client_id=" "),
        replace(BINDING, api_base_uri="http://acme.corfedo.example/"),
        replace(BINDING, issuer="https://acme.corfedo.example/?x=1"),
    ],
)
def test_sessions_require_a_complete_binding(binding: Any) -> None:
    with pytest.raises(ValueError):
        CorfedoClient(human(binding))


def test_clients_take_an_api_key_or_session() -> None:
    with pytest.raises(TypeError):
        CorfedoClient("not credentials")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        CorfedoClient(human(), CorfedoClientOptions(maximum_error_bytes=0))
    assert repr(human()) == "[credentials redacted]"


async def test_closing_the_client_closes_its_connections() -> None:
    script = Script()
    client = scripted_client(script)
    await client.aclose()
    with pytest.raises(RuntimeError):
        await client._http.get("https://acme.corfedo.example/")  # pyright: ignore[reportPrivateUsage]
