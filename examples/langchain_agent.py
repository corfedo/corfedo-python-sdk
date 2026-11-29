"""Answers a question about code with a LangChain agent and Corfedo tools.

Requires ``corfedo[langchain]``, ``langchain`` and the model provider's package, for example
``langchain-anthropic`` with ANTHROPIC_API_KEY.

Usage: CORFEDO_API_KEY_FILE=key.json python examples/langchain_agent.py "How are search requests parsed?"
"""

import asyncio
import os
import sys
from typing import Any

from langchain.agents import create_agent  # pyright: ignore[reportUnknownVariableType]

from corfedo import CorfedoClient
from corfedo.langchain import get_corfedo_tools


async def main(question: str) -> None:
    async with CorfedoClient.from_api_key_file(os.environ["CORFEDO_API_KEY_FILE"]) as client:
        agent: Any = create_agent(  # pyright: ignore[reportUnknownVariableType]
            os.environ.get("LANGCHAIN_MODEL", "anthropic:claude-sonnet-5-5"),
            get_corfedo_tools(client),
            system_prompt="Answer questions about code. Search with the Corfedo tools and cite repository paths.",
        )
        result = await agent.ainvoke({"messages": [{"role": "user", "content": question}]})
        print(result["messages"][-1].content)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "How are search requests parsed?"))
