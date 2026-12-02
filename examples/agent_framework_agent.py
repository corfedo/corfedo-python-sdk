"""Asks Corfedo AI the question you pass, then "Which modules call that code?", through a Microsoft Agent Framework
agent. The agent's session continues the Corfedo conversation, so the second question refers to the first answer.

Requires ``corfedo[agent-framework]`` and an API key with the Search and read code and Ask Corfedo AI permissions.

Usage: CORFEDO_API_KEY_FILE=key.json python examples/agent_framework_agent.py "How are search requests parsed?"
"""

import asyncio
import os
import sys

from agent_framework import Agent

from corfedo import CorfedoClient
from corfedo.agent_framework import CorfedoChatClient


async def main(question: str) -> None:
    async with CorfedoClient.from_api_key_file(os.environ["CORFEDO_API_KEY_FILE"]) as client:
        agent = Agent(client=CorfedoChatClient(client))
        session = agent.create_session()
        print((await agent.run(question, session=session)).text)
        print((await agent.run("Which modules call that code?", session=session)).text)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "How are search requests parsed?"))
