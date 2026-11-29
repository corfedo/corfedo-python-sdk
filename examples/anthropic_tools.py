"""Answers a question about code with Claude through the Anthropic SDK and Corfedo tools.

The application owns the loop: Corfedo supplies the tool definitions and executes each tool call.
Failures the model can work around return as error results; failures with ``requires_consumer``
end the run. The request falls back to another model when Claude declines it.

Requires ``anthropic`` and an Anthropic credential (for example ANTHROPIC_API_KEY).

Usage: CORFEDO_API_KEY_FILE=key.json python examples/anthropic_tools.py "How are search requests parsed?"
"""

import asyncio
import os
import sys

from anthropic import AsyncAnthropic
from anthropic.types.beta import BetaMessageParam, BetaToolParam, BetaToolResultBlockParam, BetaToolUseBlock

from corfedo import CorfedoClient
from corfedo.tools import CorfedoToolError, CorfedoTools


async def call(tools: CorfedoTools, block: BetaToolUseBlock) -> BetaToolResultBlockParam:
    try:
        output = await tools.execute(block.name, block.input)
        return {"type": "tool_result", "tool_use_id": block.id, "content": output}
    except CorfedoToolError as error:
        if error.requires_consumer:
            raise
        return {"type": "tool_result", "tool_use_id": block.id, "content": str(error), "is_error": True}


async def answer(tools: CorfedoTools, question: str) -> str:
    anthropic = AsyncAnthropic()
    declarations: list[BetaToolParam] = [
        {"name": d.name, "description": d.description, "input_schema": d.input_schema} for d in tools.definitions
    ]
    messages: list[BetaMessageParam] = [{"role": "user", "content": question}]
    while True:
        response = await anthropic.beta.messages.create(
            model="claude-opus-5-5",
            max_tokens=16000,
            system="Answer questions about code. Search with the Corfedo tools and cite repository paths.",
            tools=declarations,
            messages=messages,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if response.stop_reason == "refusal":
            raise RuntimeError("The request was declined.")
        if response.stop_reason != "tool_use":
            return "".join(block.text for block in response.content if block.type == "text")
        messages.append({"role": "assistant", "content": response.content})
        calls = [block for block in response.content if block.type == "tool_use"]
        results = await asyncio.gather(*(call(tools, block) for block in calls))
        messages.append({"role": "user", "content": list(results)})


async def main(question: str) -> None:
    async with CorfedoClient.from_api_key_file(os.environ["CORFEDO_API_KEY_FILE"]) as client:
        print(await answer(CorfedoTools(client), question))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "How are search requests parsed?"))
