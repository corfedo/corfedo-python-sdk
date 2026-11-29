import json
from typing import Any
from uuid import UUID

import pytest

from corfedo import CorfedoError, CorfedoFailure
from corfedo.models import (
    ChangeSavedContext,
    CreateSavedContext,
    RepositoryGlobSelector,
    RepositoryIdSelector,
    RepositoryNameSelector,
)

from .fixtures import Script, failure, response, scripted_client

HOST = "acme.corfedo.example"
ID = UUID("0f8fad5b-d9cb-469f-a165-70867728950e")
CONTEXT: dict[str, Any] = {
    "contextId": str(ID),
    "name": "payments",
    "description": None,
    "owner": "workspace",
    "revision": "18446744073709551615",
    "createdAt": "2026-10-30T10:00:00Z",
    "changedAt": "2026-10-30T11:00:00Z",
    "repositoryCount": 2,
    "inaccessibleCount": 1,
    "manageable": True,
}


async def test_context_operations_use_their_routes_statuses_and_decimal_revisions() -> None:
    script = Script()
    detail = {
        "context": CONTEXT,
        "repositories": [
            {
                "repositoryId": "42",
                "name": "acme/api",
                "provider": "github",
                "forgeHost": "github.com",
                "status": "unavailable",
            }
        ],
    }
    script.route("GET", HOST, "/api/v1/contexts", lambda _: response({"contexts": [CONTEXT]}))
    script.route("POST", HOST, "/api/v1/contexts", lambda _: response(CONTEXT, 201))
    script.route("GET", HOST, f"/api/v1/contexts/{ID}", lambda _: response(detail))
    script.route("PATCH", HOST, f"/api/v1/contexts/{ID}", lambda _: response(CONTEXT))
    script.route("DELETE", HOST, f"/api/v1/contexts/{ID}", lambda _: response(raw=b"", status=204))
    async with scripted_client(script) as client:
        (listed,) = (await client.contexts.list()).contexts
        assert (listed.owner, listed.revision, listed.inaccessible_count, listed.manageable) == (
            "workspace",
            2**64 - 1,
            1,
            True,
        )
        read = await client.contexts.get(ID)
        assert (read.repositories[0].repository_id, read.repositories[0].status) == (42, "unavailable")
        await client.contexts.create(
            CreateSavedContext(
                name="payments",
                owner="workspace",
                repositories=[
                    RepositoryIdSelector(kind="id", repository_id=42),
                    RepositoryNameSelector(kind="name", name="acme/billing"),
                ],
            )
        )
        await client.contexts.change(
            ID,
            ChangeSavedContext(
                revision=7,
                description="",
                remove=[RepositoryIdSelector(kind="id", repository_id=42)],
                remove_inaccessible=True,
            ),
        )
        await client.contexts.delete(ID, 2**64 - 1)
    sent = [(r.method, str(r.url.raw_path, "ascii")) for r in script.requests]
    assert sent == [
        ("GET", "/api/v1/contexts"),
        ("GET", f"/api/v1/contexts/{ID}"),
        ("POST", "/api/v1/contexts"),
        ("PATCH", f"/api/v1/contexts/{ID}"),
        ("DELETE", f"/api/v1/contexts/{ID}?revision=18446744073709551615"),
    ]
    assert json.loads(script.requests[2].content) == {
        "name": "payments",
        "owner": "workspace",
        "repositories": [{"kind": "id", "repositoryId": "42"}, {"kind": "name", "name": "acme/billing"}],
    }
    assert json.loads(script.requests[3].content) == {
        "revision": "7",
        "description": "",
        "remove": [{"kind": "id", "repositoryId": "42"}],
        "removeInaccessible": True,
    }


async def test_create_requires_201_and_conflict_and_name_failures_keep_their_codes() -> None:
    script = Script()
    replies = iter(
        [
            response(CONTEXT),
            failure("ambiguous_repository", 400, candidates=["github.com/a/x", "gitlab.com/a/x"]),
        ]
    )
    script.route("POST", HOST, "/api/v1/contexts", lambda _: next(replies))
    script.route("PATCH", HOST, f"/api/v1/contexts/{ID}", lambda _: failure("conflict", 409))
    create = CreateSavedContext(
        name="payments", owner="personal", repositories=[RepositoryNameSelector(kind="name", name="a/x")]
    )
    async with scripted_client(script) as client:
        with pytest.raises(CorfedoError) as created:
            await client.contexts.create(create)
        assert created.value.failure is CorfedoFailure.PROTOCOL_INCOMPATIBLE
        with pytest.raises(CorfedoError) as conflict:
            await client.contexts.change(ID, ChangeSavedContext(revision=3, name="renamed"))
        assert conflict.value.server_code == "conflict"
        with pytest.raises(CorfedoError) as ambiguous:
            await client.contexts.create(create)
        assert (ambiguous.value.failure, ambiguous.value.server_code) == (
            CorfedoFailure.INVALID_REQUEST,
            "ambiguous_repository",
        )
        assert ambiguous.value.candidates == ("github.com/a/x", "gitlab.com/a/x")
    assert len(script.requests) == 3


async def test_invalid_context_requests_are_rejected_before_sending() -> None:
    script = Script()
    async with scripted_client(script) as client:
        calls = [
            lambda: client.contexts.get(UUID(int=0)),
            lambda: client.contexts.delete(ID, 0),
            lambda: client.contexts.delete(ID, 2**64),
            lambda: client.contexts.change(ID, ChangeSavedContext(revision=0)),
            lambda: client.contexts.create(CreateSavedContext(name=" ", owner="personal")),
            lambda: client.contexts.create(
                CreateSavedContext(
                    name="payments",
                    owner="personal",
                    repositories=[RepositoryGlobSelector(kind="glob", pattern="acme/*")],
                )
            ),
        ]
        for call in calls:
            with pytest.raises(CorfedoError) as error:
                await call()
            assert error.value.failure is CorfedoFailure.INVALID_REQUEST
    assert script.requests == []
