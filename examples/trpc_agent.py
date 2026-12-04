"""Asks Corfedo AI the question you pass, then "Which modules call that code?", through a tRPC-Agent agent. The
agent's session continues the Corfedo conversation, so the second question refers to the first answer.

Requires ``corfedo[trpc-agent]`` and an API key with the Search and read code and Ask Corfedo AI permissions.

Usage: CORFEDO_API_KEY_FILE=key.json python examples/trpc_agent.py "How are search requests parsed?"
"""

import asyncio
import os
import sys

from google.genai.types import Content, Part
from trpc_agent_sdk.agents import LlmAgent  # pyright: ignore[reportMissingTypeStubs]
from trpc_agent_sdk.runners import Runner  # pyright: ignore[reportMissingTypeStubs]
from trpc_agent_sdk.sessions import InMemorySessionService  # pyright: ignore[reportMissingTypeStubs]

from corfedo import CorfedoClient
from corfedo.trpc_agent import CorfedoModel


async def ask(runner: Runner, session_id: str, text: str) -> str:
    message = Content(role="user", parts=[Part(text=text)])
    answer = ""
    async for event in runner.run_async(user_id="me", session_id=session_id, new_message=message):
        if event.error_code is not None:
            raise RuntimeError(f"{event.error_code}: {event.error_message}")
        if not event.partial and event.content is not None and event.content.role == "model":
            answer += "".join(part.text or "" for part in event.content.parts or ())
    return answer


async def main(question: str) -> None:
    async with CorfedoClient.from_api_key_file(os.environ["CORFEDO_API_KEY_FILE"]) as client:
        # Corfedo AI follows the profile an administrator set, so the agent has no instruction of its own.
        agent = LlmAgent(name="corfedo", model=CorfedoModel(client))
        sessions = InMemorySessionService()
        runner = Runner(app_name="example", agent=agent, session_service=sessions)
        session = await sessions.create_session(app_name="example", user_id="me")
        print(await ask(runner, session.id, question))
        print(await ask(runner, session.id, "Which modules call that code?"))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "How are search requests parsed?"))
