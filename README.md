<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/corfedo/corfedo-python-sdk/main/docs/images/corfedo-logo-dark.svg">
    <img src="https://raw.githubusercontent.com/corfedo/corfedo-python-sdk/main/docs/images/corfedo-logo-light.svg" alt="Corfedo" width="280">
  </picture>
</p>

<h1 align="center">Corfedo Python SDK</h1>

<p align="center">
  <a href="https://github.com/corfedo/corfedo-python-sdk/actions/workflows/ci.yml"><img src="https://github.com/corfedo/corfedo-python-sdk/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://pypi.org/project/corfedo/"><img src="https://img.shields.io/pypi/v/corfedo.svg" alt="PyPI"></a>
  <a href="https://pypi.org/project/corfedo/"><img src="https://img.shields.io/badge/python-3.11%2B-3776AB.svg" alt="Python 3.11+"></a>
  <a href="https://github.com/corfedo/corfedo-python-sdk/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue.svg" alt="License: Apache-2.0"></a>
  <a href="https://docs.corfedo.ai/connect/sdks/python/"><img src="https://img.shields.io/badge/docs-docs.corfedo.ai-783B56.svg" alt="Documentation"></a>
</p>

<p align="center"><strong>Search and read code across every repository your Corfedo workspace indexes, and ask Corfedo AI, from Python.</strong></p>

[Corfedo](https://corfedo.ai) is a self-hosted code search and AI service. It indexes the repositories you choose
across your code hosts and answers searches and questions across them, for people and coding agents.
This repository holds the async Python client for its public HTTP API, with optional LangChain, Pydantic AI,
Microsoft Agent Framework, AgentScope and tRPC-Agent integrations. Python 3.11 or later.

## Install

```sh
pip install corfedo                    # client and framework-neutral tools
pip install 'corfedo[pydantic-ai]'     # Pydantic AI toolset and model (corfedo.pydantic_ai)
pip install 'corfedo[langchain]'       # LangChain tools and chat model (corfedo.langchain)
pip install 'corfedo[agent-framework]' # Agent Framework tools and chat client (corfedo.agent_framework)
pip install 'corfedo[agentscope]'      # AgentScope tools and chat model (corfedo.agentscope)
pip install 'corfedo[trpc-agent]'      # tRPC-Agent tools and model (corfedo.trpc_agent)
```

The `agentscope` and `trpc-agent` extras can't be installed in the same environment. Use a separate environment for
each.

## Quick start

In your Corfedo workspace, open **Connect** › **Manage connections**, select **Create API key** with the **Search and read code** permission
and download its key file. Set `CORFEDO_API_KEY_FILE` to its path. In a script, run the examples inside an `async def main()` with
`asyncio.run(main())`.

```python
import os
from corfedo import CorfedoClient
from corfedo.models import SearchCode

async with CorfedoClient.from_api_key_file(os.environ["CORFEDO_API_KEY_FILE"]) as client:
    page = await client.search.search(SearchCode(query="where are search requests parsed"))
    for result in page.results:
        if result.kind == "file":
            print(f"{result.repository} {result.path} @{result.revision}")
```

Bare words find the most relevant files. Text in double quotes
matches exactly and a regular expression between slashes matches a pattern; uppercase `AND`, `OR`
and `NOT` combine them, and filters such as `repo:`, `file:` and `lang:` narrow the search:

```python
SearchCode(query=r'"RetryPolicy" OR /retr(y|ies)\b/ lang:python')
```

A person can sign in through the browser instead, for notebooks and local tools:

```python
from corfedo import CorfedoAuthentication, CorfedoClient, HumanAuthenticationOptions

credentials = await CorfedoAuthentication.sign_in(
    HumanAuthenticationOptions(api_base_uri="https://corfedo.example.com/")
)
async with CorfedoClient(credentials) as client:
    ...
```

## Give your model Corfedo's tools

Give the model your application already runs Corfedo's tools:

```python
from pydantic_ai import Agent
from corfedo.pydantic_ai import CorfedoToolset

agent = Agent(model, toolsets=[CorfedoToolset(client)])
```

`corfedo.langchain.get_corfedo_tools(client)` returns LangChain structured tools for
`create_agent`, `corfedo.agent_framework.get_corfedo_tools(client)` returns Agent Framework function tools,
`corfedo.agentscope.get_corfedo_tools(client)` returns tools you add to an AgentScope `Toolkit` with
`await toolkit.add_tool(tool)`, and `corfedo.trpc_agent.get_corfedo_tools(client)` returns tools for a tRPC-Agent
`LlmAgent`. Optionally add `corfedo.tools.INSTRUCTIONS` to the system prompt or instruction so the model
knows that masked credentials appear as a run of `*`.
Tools return JSON text. A failed call returns an error message you don't need to filter before the model reads it. A
failure the model can't fix, such as an expired API key, ends the run with an error. Other frameworks and provider SDKs use `CorfedoTools` directly: pass its
`definitions` to the model and its tool calls to `execute`.

## Ask Corfedo AI

With an API key that also has the **Ask Corfedo AI** permission, or a browser sign-in with the
`corfedo:ai:invoke` and `corfedo:repositories:code:read` scopes, `client.ai` sends messages to Corfedo AI and streams its runs:

```python
from corfedo.models import SendAiMessage

async with client.ai.stream(SendAiMessage(text="How are failed payments retried?")) as run:
    async for event in run:
        if event.type == "text.delta":
            print(event.text, end="")
print(run.answer)
```

Streamed text is for display and can change before the run ends. Use `run.answer` as the answer. The call reconnects after a
dropped connection for up to 30 seconds. Corfedo AI is also a chat model for LangChain, Pydantic AI and AgentScope, a model for tRPC-Agent, and a chat client
for Agent Framework. The
conversation lives in Corfedo, so each call sends only the new message or the results of client
tools:

```python
from pydantic_ai import Agent
from corfedo.langchain import ChatCorfedo
from corfedo.pydantic_ai import CorfedoModel, CorfedoModelSettings

answer = await ChatCorfedo(client=client).ainvoke("How are failed payments retried?")
agent = Agent(CorfedoModel(client), model_settings=CorfedoModelSettings(corfedo_tools=["search_code"]))
```

In Agent Framework, use `corfedo.agent_framework.CorfedoChatClient(client)` as the agent's client. Runs in one agent
session continue one conversation.

In AgentScope, use `corfedo.agentscope.CorfedoChatModel(client)` as the agent's model, and create the agent with
`system_prompt=""` and `InjectionConfig(inject_runtime_state=False)`. An agent's later replies continue its
conversation.

In tRPC-Agent, use `corfedo.trpc_agent.CorfedoModel(client)` as the model of an `LlmAgent` without an `instruction`.
Turns in one session continue one conversation. A failure arrives as an event whose `error_code` starts with
`corfedo_`.

Messages are text. Sampling settings, system prompts and other content are rejected with
`CorfedoUnsupportedInputError`, or in tRPC-Agent with an event whose `error_code` is `corfedo_unsupported_input`.

A history whose latest answer came from another model, or that the framework added, such as LangChain's
`ModelRetryMiddleware` note after a failed call, is rejected the same way. To continue the conversation the error names
without that answer, set its ID as the conversation option: `corfedo={"conversation_id": ...}` in LangChain,
`corfedo_conversation_id` in Pydantic AI, `conversation_id` in Agent Framework, or
`options={"conversation_id": ...}` on the AgentScope or tRPC-Agent model. An administrator sets sampling and instructions in the Corfedo AI profile for API
access.

More examples, including OpenAI Agents, Anthropic tool use, an Agent Framework session, an AgentScope agent and a
tRPC-Agent session, are in [`examples/`](https://github.com/corfedo/corfedo-python-sdk/tree/main/examples).

## Documentation

- [Python SDK guide](https://docs.corfedo.ai/connect/sdks/python/), [LangChain](https://docs.corfedo.ai/connect/frameworks/langchain/), [Pydantic AI](https://docs.corfedo.ai/connect/frameworks/pydantic-ai/), [Agent Framework](https://docs.corfedo.ai/connect/frameworks/agent-framework/), [AgentScope](https://docs.corfedo.ai/connect/frameworks/agentscope/) and [tRPC-Agent](https://docs.corfedo.ai/connect/frameworks/trpc-agent/) on docs.corfedo.ai
- [API keys](https://github.com/corfedo/corfedo-python-sdk/blob/main/docs/api-keys.md) and [authentication](https://github.com/corfedo/corfedo-python-sdk/blob/main/docs/authentication.md)
- [Changelog](https://github.com/corfedo/corfedo-python-sdk/blob/main/CHANGELOG.md)

## Related repositories

- [corfedo-dotnet-sdk](https://github.com/corfedo/corfedo-dotnet-sdk): .NET client with Microsoft.Extensions.AI and Agent Framework integrations
- [corfedo-typescript-sdk](https://github.com/corfedo/corfedo-typescript-sdk): TypeScript client with Vercel AI SDK and LangChain.js integrations
- [corfedo-install](https://github.com/corfedo/corfedo-install): installer for self-hosted Corfedo on Docker or Kubernetes

## Development

```sh
uv sync --locked --all-extras
uv run python scripts/check_contract.py
uv run python scripts/check_version.py
uv run ruff check && uv run ruff format --check
uv run pyright
uv run pytest
uv build
uv run python tests/package/check_wheel.py
```

`python3 scripts/prepare_package.py` builds a preview package for testing before a release. Its version comes
from the sources, such as `0.0.1.dev0+s14275fd1c9c8e82a`, so the same sources always give the same version. The wheel,
the sdist and `manifest.json` go to `artifacts/packages/<version>/`. See [CONTRIBUTING.md](https://github.com/corfedo/corfedo-python-sdk/blob/main/CONTRIBUTING.md).

## License

Apache-2.0, see [LICENSE](https://github.com/corfedo/corfedo-python-sdk/blob/main/LICENSE) and [NOTICE](https://github.com/corfedo/corfedo-python-sdk/blob/main/NOTICE). The bundled API contract has its own notice in
[contracts/NOTICE](https://github.com/corfedo/corfedo-python-sdk/blob/main/contracts/NOTICE). Corfedo names, logos and brand assets are reserved and not covered by these
licenses.
