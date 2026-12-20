"""Per-sender tool permissions for multiplayer threads.

One thread can receive messages from many people. Each run belongs to the
person who sent the latest message. This middleware:

- shows the model only the tools that sender may use in this thread type,
- blocks a call to a hidden tool if the model asks for it anyway,
- labels each human message with its author, in the model's view only.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.messages import AnyMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.prebuilt.tool_node import ToolCallRequest

from persistent_agent.context import AgentContext
from persistent_agent.tools import PERSONAL, tool_access

SENDER_KEY = "persistent_agent"


def message_sender(message: AnyMessage) -> str | None:
    """Return the author of a human message, if known."""
    if not isinstance(message, HumanMessage):
        return None
    meta = message.additional_kwargs.get(SENDER_KEY) or {}
    return meta.get("sender_id") or message.name


def is_tool_allowed(candidate: BaseTool | dict, context: AgentContext | None) -> bool:
    """Personal tools need a direct thread. Shared tools are always allowed."""
    if tool_access(candidate) != PERSONAL:
        return True
    return context is not None and context.is_direct


class SenderPermissionMiddleware(AgentMiddleware):
    """Filters tools by the current sender and thread type."""

    def __init__(self, tools: list[BaseTool]) -> None:
        super().__init__()
        self._access = {candidate.name: candidate for candidate in tools}

    @staticmethod
    def _context(runtime: Any) -> AgentContext | None:
        context = getattr(runtime, "context", None)
        return context if isinstance(context, AgentContext) else None

    def _prepare(self, request: ModelRequest) -> ModelRequest:
        context = self._context(request.runtime)
        tools = [t for t in request.tools if is_tool_allowed(t, context)]
        messages = [_labelled(message) for message in request.messages]
        return request.override(tools=tools, messages=messages)

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> Any:
        return handler(self._prepare(request))

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> Any:
        return await handler(self._prepare(request))

    def _denied(self, request: ToolCallRequest) -> ToolMessage | None:
        name = request.tool_call["name"]
        candidate = request.tool or self._access.get(name)
        context = self._context(request.runtime)
        if candidate is None or is_tool_allowed(candidate, context):
            return None
        sender = context.sender_id if context else "unknown sender"
        return ToolMessage(
            content=f"Error: {name} is a personal tool. {sender} can only use it in a "
            "direct thread.",
            name=name,
            tool_call_id=request.tool_call["id"],
            status="error",
        )

    def wrap_tool_call(self, request: ToolCallRequest, handler: Callable) -> Any:
        return self._denied(request) or handler(request)

    async def awrap_tool_call(self, request: ToolCallRequest, handler: Callable) -> Any:
        return self._denied(request) or await handler(request)


def _labelled(message: AnyMessage) -> AnyMessage:
    """Prefix a human message with its author and drop local metadata."""
    sender = message_sender(message)
    if sender is None:
        return message
    text = message.text if isinstance(message.content, list) else message.content
    return HumanMessage(content=f"[{sender}] {text}", id=message.id)
