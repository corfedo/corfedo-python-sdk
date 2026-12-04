"""Smoke test run inside a clean virtual environment with the built wheel installed.

Usage: python smoke.py base|extras|trpc-agent
"""

import asyncio
import base64
import hashlib
import importlib
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

from cryptography.hazmat.primitives.asymmetric import ec


def b64url(value: int) -> str:
    return base64.urlsafe_b64encode(value.to_bytes(32, "big")).rstrip(b"=").decode()


def key_file(directory: Path) -> Path:
    key = ec.generate_private_key(ec.SECP256R1())
    numbers = key.private_numbers()
    x, y = b64url(numbers.public_numbers.x), b64url(numbers.public_numbers.y)
    kid = base64.urlsafe_b64encode(
        hashlib.sha256(f'{{"crv":"P-256","kty":"EC","x":"{x}","y":"{y}"}}'.encode()).digest()
    ).rstrip(b"=")
    document = {
        "type": "corfedo_api_key",
        "apiBaseUri": "https://acme.corfedo.example/",
        "clientId": "package-test",
        "clientConnectionId": "33333333-3333-3333-3333-333333333333",
        "tenantId": "22222222-2222-2222-2222-222222222222",
        "actorId": "11111111-1111-1111-1111-111111111111",
        "key": {"kty": "EC", "crv": "P-256", "kid": kid.decode(), "x": x, "y": y, "d": b64url(numbers.private_value)},
    }
    path = directory / "key.json"
    path.write_text(json.dumps(document))
    return path


async def base() -> None:
    import corfedo
    from corfedo.tools import CorfedoToolError, CorfedoTools

    assert not {"pydantic_ai", "langchain_core", "agent_framework", "agentscope", "trpc_agent_sdk"} & set(sys.modules)
    assert (Path(corfedo.__file__).parent / "py.typed").exists()
    with tempfile.TemporaryDirectory() as directory:
        async with corfedo.CorfedoClient.from_api_key_file(key_file(Path(directory))) as client:
            tools = CorfedoTools(client)
            assert len(tools.definitions) == 9
            try:
                await tools.execute("search_code", {})
            except CorfedoToolError as error:
                assert error.code == "InvalidArguments"
            else:
                raise AssertionError("Expected InvalidArguments.")


def missing_extras() -> None:
    for module, extra in (
        ("corfedo.pydantic_ai", "pydantic-ai"),
        ("corfedo.langchain", "langchain"),
        ("corfedo.agent_framework", "agent-framework"),
        ("corfedo.agentscope", "agentscope"),
        ("corfedo.trpc_agent", "trpc-agent"),
    ):
        try:
            __import__(module)
        except ImportError as error:
            assert f"'{extra}' extra" in str(error), error
        else:
            raise AssertionError(f"{module} imported without its extra.")


async def extras() -> None:
    import corfedo
    from corfedo import agent_framework, agentscope
    from corfedo.langchain import get_corfedo_tools
    from corfedo.pydantic_ai import CorfedoToolset

    with tempfile.TemporaryDirectory() as directory:
        async with corfedo.CorfedoClient.from_api_key_file(key_file(Path(directory))) as client:
            assert len(CorfedoToolset(client).tools) == 9
            assert len(get_corfedo_tools(client)) == 9
            assert len(agent_framework.get_corfedo_tools(client)) == 9
            assert len(agentscope.get_corfedo_tools(client)) == 9


async def trpc_agent() -> None:
    import corfedo

    # Imported by name: the trpc-agent extra is not installed where the repository is type-checked.
    trpc_agent: Any = importlib.import_module("corfedo.trpc_agent")
    with tempfile.TemporaryDirectory() as directory:
        async with corfedo.CorfedoClient.from_api_key_file(key_file(Path(directory))) as client:
            assert len(trpc_agent.get_corfedo_tools(client)) == 9


if __name__ == "__main__":
    asyncio.run(base())
    if sys.argv[1] == "base":
        missing_extras()
    elif sys.argv[1] == "extras":
        asyncio.run(extras())
    else:
        asyncio.run(trpc_agent())
    print(f"{sys.argv[1]} ok")
