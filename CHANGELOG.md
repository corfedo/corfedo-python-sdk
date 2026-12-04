# Changelog

All notable changes to the `corfedo` distribution. Versions follow PEP 440; each release is tagged
`v<version>`.

## Unreleased

- Adapter for AgentScope (`corfedo[agentscope]`): `corfedo.agentscope.get_corfedo_tools` returns Corfedo's tools for
  an AgentScope toolkit. `CorfedoChatModel` makes Corfedo AI an AgentScope chat model, and an agent's later replies
  continue its conversation.
- Adapter for tRPC-Agent (`corfedo[trpc-agent]`): `corfedo.trpc_agent.get_corfedo_tools` returns Corfedo's tools for
  a tRPC-Agent agent. `CorfedoModel` makes Corfedo AI a tRPC-Agent model, and a session continues one conversation.
  Failures arrive as error events with `corfedo_` error codes. The `agentscope` and `trpc-agent` extras cannot be
  installed in the same environment.
- Breaking: the Corfedo AI chat models of every framework adapter reject a history whose latest assistant message came
  from another model or that the framework added, with `CorfedoUnsupportedInputError` (in tRPC-Agent, a
  `corfedo_unsupported_input` event). To continue the conversation the error names without that message, set its ID as
  the conversation option: `corfedo={"conversation_id": ...}` in LangChain, `corfedo_conversation_id` in Pydantic AI,
  `conversation_id` in Agent Framework. Before, such a call continued the conversation without telling you that those
  turns were left out.

## 0.0.3

- Adapter for Microsoft Agent Framework (`corfedo[agent-framework]`): `corfedo.agent_framework.get_corfedo_tools`
  returns Corfedo's tools as function tools. `CorfedoChatClient` with `CorfedoChatClientOptions` makes Corfedo AI an
  Agent Framework chat client. Runs in one agent session continue one Corfedo conversation.

## 0.0.2

- `SendAiMessage.client_message_id` is optional. A message without one gets a new ID per call, which the SDK's
  resends inside that call keep; set it to repeat a message across calls or processes.

## 0.0.1

First public release.

- Async client for the public read API: the 11 code and connection operations, bounded pagination, typed failures
  (`CorfedoError`, `CorfedoFailure`; unknown and ambiguous repository names carry candidate names) and models generated from the pinned API contract.
- API-key authentication with DPoP-bound tokens, connection pinning, renewal and quarantine; the
  key file loads synchronously (`CorfedoClient.from_api_key_file`).
- Human sign-in through the system browser (authorization code with PKCE and a loopback
  callback) with the Corfedo SDK Client ID Metadata Document URL as the default client ID,
  refresh and verification of consumer-held credentials, and session renewal through a
  consumer callback (`CorfedoClient(credentials, renew=...)`).
- One code search, `client.search.search` (`POST /search`): bare words are ranked by the files that contain them,
  `"…"` is an exact phrase, `/…/` a regular expression, and uppercase `AND`, `OR` and `NOT` combine them. Pages
  name the query texts that were not searched (`unsearched_texts`); `type:symbol` pages continue like the other
  result types and carry declaration totals per repository and language (`declaration_totals`).
- Framework-neutral AI tools (`corfedo.tools`): 10 tools with exact JSON results and safe errors.
- Adapters for Pydantic AI (`corfedo[pydantic-ai]`) and LangChain (`corfedo[langchain]`).
- `client.ai`: messages, client tool results, run streams with recovery inside each call,
  reattach, runs, profiles and API conversations; sign-in requests code and dependency read by default
  and can request `corfedo:repositories:security:read` and `corfedo:ai:invoke`.
- `client.contexts`: list, get, create, change and delete saved contexts; sign-in can request
  `corfedo:tenant:contexts:read`, `corfedo:tenant:contexts:write` and `corfedo:tenant:workspace-contexts:write`.
- `client.dependencies`, `client.packages` and `client.security`: the dependency and security reads (a
  dependency row holds its uses by file, each use with its contexts; `packages.list_uses` returns which
  repositories use a package, each with its files, their uses' contexts and their findings), with
  `…_text` methods for the record text the read tools return (with the coverage state for a dependency list and a
  finding) and cursor traversals in `client.pages`.
- Corfedo's agent as stateful chat models: `corfedo.langchain.ChatCorfedo` and
  `corfedo.pydantic_ai.CorfedoModel` with `CorfedoModelSettings`, sending only the new message or
  the client tool results; per-call options and typed errors in `corfedo.chat`.
- `client.scope.lookup` with `target="owners"` suggests owners for `org:` filters: repository namespaces with their
  repository count. The `lookup_scope` tool accepts `owners`.
