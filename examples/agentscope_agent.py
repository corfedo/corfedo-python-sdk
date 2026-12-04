"""Asks Corfedo AI the question you pass, then "Which modules call that code?", through an AgentScope agent. The
agent's context continues the Corfedo conversation, so the second question refers to the first answer.

Requires ``corfedo[agentscope]`` and an API key with the Search and read code and Ask Corfedo AI permissions.

Usage: CORFEDO_API_KEY_FILE=key.json python examples/agentscope_agent.py "How are search requests parsed?"
"""

import asyncio
import os
import sys

from agentscope.agent import Agent, InjectionConfig
from agentscope.message import Msg, TextBlock

from corfedo import CorfedoClient
from corfedo.agentscope import CorfedoChatModel


def ask(text: str) -> Msg:
    return Msg(name="user", role="user", content=[TextBlock(text=text)])


async def main(question: str) -> None:
    async with CorfedoClient.from_api_key_file(os.environ["CORFEDO_API_KEY_FILE"]) as client:
        # Corfedo AI follows the profile an administrator set, so the agent adds no instructions of its own.
        agent = Agent(
            name="corfedo",
            system_prompt="",
            model=CorfedoChatModel(client),
            injection_config=InjectionConfig(inject_runtime_state=False),
        )
        print((await agent.reply(ask(question))).get_text_content())
        print((await agent.reply(ask("Which modules call that code?"))).get_text_content())


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "How are search requests parsed?"))
