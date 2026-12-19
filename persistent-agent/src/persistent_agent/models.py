"""Model selection.

``PERSISTENT_AGENT_MODEL`` picks the model. ``scripted`` (the default) is a
deterministic offline model. Any other value is passed to
``init_chat_model``, for example ``anthropic:claude-sonnet-4-6`` or
``openai:gpt-5.5``. The matching provider package and API key are needed.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Sequence
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool

SCRIPTED = "scripted"

_LABEL = re.compile(r"^\[(?P<sender>[^\]]+)\]\s*(?P<text>.*)$", re.DOTALL)


def resolve_model(spec: str) -> BaseChatModel:
    """Return the chat model named by ``spec``."""
    if spec == SCRIPTED:
        return ScriptedChatModel()
    from langchain.chat_models import init_chat_model

    return init_chat_model(spec)


class ScriptedChatModel(BaseChatModel):
    """A deterministic chat model for tests, evals, and the offline demo.

    It reads the latest human message and answers with scripted tool calls.
    It only calls tools that are bound for this call, so it obeys the same
    per-sender tool filter as a real model. After tool results arrive, it
    replies with their content.

    Recognized requests:

    - ``remember: <fact>``: append to private user memory.
    - ``team note: <fact>``: append to shared agent memory.
    - ``org note: <fact>``: try to write org memory (always denied).
    - ``what do you remember``: read private user memory.
    - ``read /path``: read a file.
    - ``research <topic>``: delegate to the researcher subagent.
    - anything with ``calendar`` or ``schedule``: personal calendar tool.
    - ``weather in <city>``: weather tool.
    - ``search <query>``: knowledge base search.
    """

    @property
    def _llm_type(self) -> str:
        return SCRIPTED

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Any | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable:
        names = [_name_of(candidate) for candidate in tools]
        return self.bind(tool_names=names, **kwargs)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        tool_names: list[str] | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        reply = _respond(messages, set(tool_names or []))
        return ChatResult(generations=[ChatGeneration(message=reply)])


def _name_of(candidate: Any) -> str:
    if isinstance(candidate, BaseTool):
        return candidate.name
    if isinstance(candidate, dict):
        return str(candidate.get("name") or candidate.get("function", {}).get("name", ""))
    return getattr(candidate, "__name__", str(candidate))


def _call(name: str, **args: Any) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": f"call_{uuid.uuid4().hex[:12]}"}],
    )


def _memory_block(messages: list[BaseMessage], tag: str) -> str | None:
    system = next((m for m in messages if m.type == "system"), None)
    if system is None:
        return None
    match = re.search(rf"<{tag}[^>]*>\n(.*?)\n</{tag}>", system.text, re.DOTALL)
    return match.group(1).strip() if match else None


def _append(existing: str | None, fact: str) -> str:
    lines = [existing] if existing else []
    lines.append(f"- {fact.strip()}")
    return "\n".join(lines) + "\n"


def _respond(messages: list[BaseMessage], tools: set[str]) -> AIMessage:
    trailing: list[ToolMessage] = []
    for message in reversed(messages):
        if not isinstance(message, ToolMessage):
            break
        trailing.insert(0, message)
    if trailing:
        return AIMessage(content=" ".join(str(m.content) for m in trailing))

    human = next((m for m in reversed(messages) if isinstance(m, HumanMessage)), None)
    raw = human.text if human else ""
    label = _LABEL.match(raw)
    sender = label["sender"] if label else "there"
    text = (label["text"] if label else raw).strip()
    lowered = text.lower()

    if match := re.match(r"remember(?: that)?:?\s+(.+)", text, re.IGNORECASE | re.DOTALL):
        existing = _memory_block(messages, "user_memory")
        if existing is None:
            return AIMessage(content="I can only keep private notes in a direct thread with you.")
        return _call(
            "write_file", file_path="/memory/user/AGENTS.md", content=_append(existing, match[1])
        )
    if match := re.match(r"team note:?\s+(.+)", text, re.IGNORECASE | re.DOTALL):
        existing = _memory_block(messages, "agent_memory")
        return _call(
            "write_file", file_path="/memory/agent/AGENTS.md", content=_append(existing, match[1])
        )
    if match := re.match(r"org note:?\s+(.+)", text, re.IGNORECASE | re.DOTALL):
        existing = _memory_block(messages, "org_memory")
        return _call(
            "write_file", file_path="/memory/org/AGENTS.md", content=_append(existing, match[1])
        )
    if "what do you remember" in lowered:
        return _call("read_file", file_path="/memory/user/AGENTS.md")
    if match := re.match(r"read\s+(/\S+)", text, re.IGNORECASE):
        return _call("read_file", file_path=match[1])
    if (match := re.match(r"research:?\s+(.+)", text, re.IGNORECASE)) and "task" in tools:
        return _call("task", subagent_type="researcher", description=f"search {match[1]}")
    if "calendar" in lowered or "schedule" in lowered:
        if "read_my_calendar" in tools:
            return _call("read_my_calendar")
        return AIMessage(
            content="Your calendar is a personal tool. I cannot use it in this shared "
            "thread. Send me a direct message instead."
        )
    if match := re.search(r"weather in ([a-z .]+)", lowered):
        return _call("get_weather", city=match[1].strip(" .").title())
    if match := re.match(r"(?:search|docs?)(?: for)?:?\s+(.+)", text, re.IGNORECASE):
        return _call("search_docs", query=match[1])
    return AIMessage(content=f"Hi {sender}! You said: {text}")
