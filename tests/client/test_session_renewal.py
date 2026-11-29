import asyncio
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from uuid import UUID

import pytest

from corfedo import CorfedoClient, CorfedoCredentials, CorfedoError, CorfedoFailure, CorfedoSessionRenewal

from .fixtures import BINDING, Script, connection, key_json, response

PREFIX = "/api/v1/"


def human(lifetime: timedelta, token: str = "human-token") -> CorfedoCredentials:
    return CorfedoCredentials(BINDING, token, datetime.now(UTC) + lifetime, "refresh")


def api() -> Script:
    script = Script()
    script.route("GET", "acme.corfedo.example", PREFIX + "connection", lambda _: response(connection()))
    script.route("GET", "acme.corfedo.example", PREFIX + "repositories", lambda _: response({"repositories": []}))
    return script


def client(script: Script, renew: CorfedoSessionRenewal) -> CorfedoClient:
    return CorfedoClient._create(human(timedelta(seconds=10)), transport=script.transport(), renew=renew)  # pyright: ignore[reportPrivateUsage]


async def test_an_expiring_session_is_renewed_once_for_concurrent_calls_and_requests_use_the_replacement() -> None:
    script = api()
    release = asyncio.Event()
    renewed: list[str] = []

    async def renew(current: CorfedoCredentials) -> CorfedoCredentials:
        renewed.append(current.access_token)
        await release.wait()
        return human(timedelta(hours=1), "renewed-token")

    async with client(script, renew) as corfedo:
        calls = [asyncio.create_task(corfedo.repositories.list()) for _ in range(2)]
        await asyncio.sleep(0)
        release.set()
        await asyncio.gather(*calls)

    assert renewed == ["human-token"]
    assert [(request.url.path.rsplit("/", 1)[-1], request.headers["Authorization"]) for request in script.requests] == [
        ("connection", "Bearer renewed-token"),
        ("repositories", "Bearer renewed-token"),
        ("repositories", "Bearer renewed-token"),
    ]


async def test_a_failed_or_mismatched_renewal_fails_the_client_without_renewing_again() -> None:
    store = RuntimeError("The session store is locked.")
    other = replace(BINDING, actor_id=UUID("55555555-5555-5555-5555-555555555555"))

    async def failing(_: CorfedoCredentials) -> CorfedoCredentials:
        raise store

    async def mismatched(_: CorfedoCredentials) -> CorfedoCredentials:
        return replace(human(timedelta(hours=1)), binding=other)

    for renew, expected in (
        (failing, CorfedoFailure.REAUTHORIZATION_REQUIRED),
        (mismatched, CorfedoFailure.CONNECTION_MISMATCH),
    ):
        script = api()
        calls = 0

        async def counted(current: CorfedoCredentials, renew: CorfedoSessionRenewal = renew) -> CorfedoCredentials:
            nonlocal calls
            calls += 1
            return await renew(current)

        async with client(script, counted) as corfedo:
            for _ in range(2):
                with pytest.raises(CorfedoError) as caught:
                    await corfedo.repositories.list()
                assert caught.value.failure is expected
                if expected is CorfedoFailure.REAUTHORIZATION_REQUIRED:
                    assert caught.value.__cause__ is store
        assert calls == 1
        assert script.requests == []


def test_renewal_applies_to_human_sessions_only() -> None:
    from corfedo import CorfedoApiKey

    async def renew(current: CorfedoCredentials) -> CorfedoCredentials:
        return current

    with pytest.raises(TypeError):
        CorfedoClient(CorfedoApiKey.from_json(key_json()[0]), renew=renew)
