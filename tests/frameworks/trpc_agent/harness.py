"""A tRPC-Agent runner over an in-memory session, and a scripted model that records what it receives."""

from collections.abc import AsyncGenerator, Sequence
from typing import Any

from google.genai.types import Content, FunctionCall, Part
from trpc_agent_sdk.agents import LlmAgent  # pyright: ignore[reportMissingTypeStubs]
from trpc_agent_sdk.configs import RunConfig  # pyright: ignore[reportMissingTypeStubs]
from trpc_agent_sdk.context import InvocationContext  # pyright: ignore[reportMissingTypeStubs]
from trpc_agent_sdk.events import Event  # pyright: ignore[reportMissingTypeStubs]
from trpc_agent_sdk.models import LLMModel, LlmRequest, LlmResponse  # pyright: ignore[reportMissingTypeStubs]
from trpc_agent_sdk.runners import Runner  # pyright: ignore[reportMissingTypeStubs]
from trpc_agent_sdk.sessions import InMemorySessionService  # pyright: ignore[reportMissingTypeStubs]


class ScriptedModel(LLMModel):  # pyright: ignore[reportUntypedBaseClass]
    """Answers with scripted parts and records the contents and tool names of each request."""

    def __init__(self, *replies: list[Part]) -> None:
        super().__init__("scripted")  # pyright: ignore[reportUnknownMemberType]
        self.replies = list(replies)
        self.received: list[list[Content]] = []
        self.declared: list[str] = []

    @classmethod
    def supported_models(cls) -> list[str]:
        return []

    async def _generate_async_impl(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, request: LlmRequest, stream: bool = False, ctx: InvocationContext | None = None
    ) -> AsyncGenerator[LlmResponse, None]:
        self.received.append(list(request.contents))
        tools = request.config.tools if request.config is not None else None
        self.declared = [
            d.name or "" for tool in tools or () for d in getattr(tool, "function_declarations", None) or ()
        ]
        yield LlmResponse(content=Content(role="model", parts=self.replies.pop(0)))


def calls(*parts: tuple[str, str, dict[str, Any]]) -> list[Part]:
    return [Part(function_call=FunctionCall(id=i, name=n, args=a)) for i, n, a in parts]


def done() -> list[Part]:
    return [Part(text="done")]


class Session:
    """One session of an agent; ``ask`` runs a turn and returns its events."""

    def __init__(self, agent: LlmAgent) -> None:
        self.service = InMemorySessionService()
        self.runner = Runner(app_name="app", agent=agent, session_service=self.service)
        self.id: str | None = None

    async def ask(self, text: str, *, streaming: bool = True) -> list[Event]:
        if self.id is None:
            self.id = (await self.service.create_session(app_name="app", user_id="u")).id
        message = Content(role="user", parts=[Part(text=text)])
        config = RunConfig(streaming=streaming)
        return [
            event
            async for event in self.runner.run_async(
                user_id="u", session_id=self.id, new_message=message, run_config=config
            )
        ]


def text(events: Sequence[Event]) -> str:
    """The text of the turn's final, non-partial model responses."""
    return "".join(
        part.text or ""
        for event in events
        if not event.partial and event.content is not None and event.content.role == "model"
        for part in event.content.parts or ()
    )
