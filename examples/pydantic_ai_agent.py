"""Answers a question about code with a Pydantic AI agent and Corfedo tools.

Requires ``corfedo[pydantic-ai]`` and the model provider's package, for example
``pydantic-ai-slim[anthropic]`` with ANTHROPIC_API_KEY.

Usage: CORFEDO_API_KEY_FILE=key.json python examples/pydantic_ai_agent.py "How are search requests parsed?"
"""

import asyncio
import os
import sys

from pydantic_ai import Agent

from corfedo import CorfedoClient
from corfedo.pydantic_ai import CorfedoToolset


async def main(question: str) -> None:
    async with CorfedoClient.from_api_key_file(os.environ["CORFEDO_API_KEY_FILE"]) as client:
        agent = Agent(
            os.environ.get("PYDANTIC_AI_MODEL", "anthropic:claude-sonnet-5-5"),
            toolsets=[CorfedoToolset(client)],
            instructions="Answer questions about code. Search with the Corfedo tools and cite repository paths.",
        )
        result = await agent.run(question)
        print(result.output)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "How are search requests parsed?"))
