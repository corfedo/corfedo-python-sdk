"""Answers a question about code with the OpenAI Agents SDK and Corfedo tools, built from the
framework-neutral tool layer. Strict schemas stay off: Corfedo tools have optional arguments.

Requires ``openai-agents`` and OPENAI_API_KEY.

Usage: CORFEDO_API_KEY_FILE=key.json python examples/openai_agents.py "How are search requests parsed?"
"""

import asyncio
import json
import os
import sys
from collections.abc import Awaitable, Callable
from typing import Any

from agents import Agent, FunctionTool, Runner
from agents.tool_context import ToolContext

from corfedo import CorfedoClient
from corfedo.tools import CorfedoToolError, CorfedoTools


def invoker(tools: CorfedoTools, name: str) -> Callable[[ToolContext[Any], str], Awaitable[str]]:
    async def invoke(_: ToolContext[Any], arguments: str) -> str:
        try:
            return await tools.execute(name, json.loads(arguments or "{}"))
        except CorfedoToolError as error:
            # Failures that need the application end the run; the model can work around the rest.
            if error.requires_consumer:
                raise
            return str(error)

    return invoke


async def main(question: str) -> None:
    async with CorfedoClient.from_api_key_file(os.environ["CORFEDO_API_KEY_FILE"]) as client:
        tools = CorfedoTools(client)
        agent = Agent(
            name="Code search",
            instructions="Answer questions about code. Search with the Corfedo tools and cite repository paths.",
            tools=[
                FunctionTool(
                    name=d.name,
                    description=d.description,
                    params_json_schema=d.input_schema,
                    on_invoke_tool=invoker(tools, d.name),
                    strict_json_schema=False,
                )
                for d in tools.definitions
            ],
        )
        result = await Runner.run(agent, question)
        print(result.final_output)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "How are search requests parsed?"))
