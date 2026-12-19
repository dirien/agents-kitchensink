"""Service layer shared by every surface.

The CLI and the webhook both call ``AgentService``. Neither keeps state of its
own. Thread state lives in a SQLite LangGraph checkpointer, so a message
posted from one surface is visible from every other surface.
"""

from __future__ import annotations

import sqlite3
import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver

from persistent_agent.agent import AGENT_NAME, build_agent
from persistent_agent.config import Settings
from persistent_agent.context import AgentContext, ThreadType, validate_user_id
from persistent_agent.memory import MemoryLayout
from persistent_agent.models import resolve_model
from persistent_agent.permissions import SENDER_KEY, message_sender
from persistent_agent.threads import ThreadInfo, ThreadRegistry
from persistent_agent.tracing import (
    TraceStore,
    TracingCallbackHandler,
    configure_langsmith,
    new_trace_id,
)


@dataclass(frozen=True)
class RunResult:
    thread_id: str
    sender_id: str
    trace_id: str
    reply: str


@dataclass(frozen=True)
class ThreadMessage:
    role: str
    author: str
    content: str
    surface: str | None = None
    tool_calls: list[str] = field(default_factory=list)


class AgentService:
    def __init__(self, settings: Settings, model: BaseChatModel | None = None) -> None:
        self.settings = settings
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        self.langsmith = configure_langsmith(settings.langsmith_project)

        self.memory = MemoryLayout(settings.memory_dir)
        self.memory.ensure()
        self.traces = TraceStore(settings.traces_dir)
        self.threads = ThreadRegistry(settings.database_path)

        self._conn = sqlite3.connect(settings.database_path, check_same_thread=False)
        self._checkpointer = SqliteSaver(self._conn)
        self._checkpointer.setup()
        self.agent = build_agent(
            model or resolve_model(settings.model), self.memory, self._checkpointer
        )
        self._locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()

    def create_thread(
        self,
        thread_type: ThreadType | str,
        owner: str | None = None,
        title: str | None = None,
        thread_id: str | None = None,
    ) -> ThreadInfo:
        return self.threads.create(ThreadType(thread_type), owner, title, thread_id)

    def get_thread(self, thread_id: str) -> ThreadInfo:
        return self.threads.get(thread_id)

    def list_threads(self) -> list[ThreadInfo]:
        return self.threads.list()

    def post_message(
        self, thread_id: str, sender_id: str, text: str, surface: str = "cli"
    ) -> RunResult:
        """Run the agent for one message from ``sender_id`` and return its reply."""
        info = self.threads.get(thread_id)
        validate_user_id(sender_id)
        if info.type is ThreadType.DIRECT and sender_id != info.owner:
            raise PermissionError(f"Thread {thread_id} is a direct thread of {info.owner}.")
        if not text.strip():
            raise ValueError("Message text is empty.")

        context = AgentContext(sender_id=sender_id, thread_id=thread_id, thread_type=info.type)
        run_metadata = {
            "thread_id": thread_id,
            "sender_id": sender_id,
            "thread_type": info.type.value,
            "surface": surface,
        }
        trace_id = new_trace_id()
        message = HumanMessage(
            content=text,
            name=sender_id,
            additional_kwargs={
                SENDER_KEY: {
                    "sender_id": sender_id,
                    "surface": surface,
                    "sent_at": datetime.now(UTC).isoformat(),
                }
            },
        )
        config: dict[str, Any] = {
            "configurable": {"thread_id": thread_id},
            "callbacks": [TracingCallbackHandler(self.traces, run_metadata)],
            "run_id": UUID(trace_id),
            "run_name": AGENT_NAME,
            "metadata": run_metadata,
            "tags": [f"thread:{thread_id}", f"sender:{sender_id}", info.type.value],
        }
        with self._lock_for(thread_id):
            state = self.agent.invoke({"messages": [message]}, config=config, context=context)
        return RunResult(thread_id, sender_id, trace_id, _final_reply(state["messages"]))

    def history(self, thread_id: str) -> list[ThreadMessage]:
        """Return the messages of a thread, oldest first."""
        self.threads.get(thread_id)
        snapshot = self.agent.get_state({"configurable": {"thread_id": thread_id}})
        return [_view(m) for m in snapshot.values.get("messages", [])]

    def close(self) -> None:
        self.threads.close()
        self._conn.close()

    def _lock_for(self, thread_id: str) -> threading.Lock:
        with self._locks_guard:
            return self._locks.setdefault(thread_id, threading.Lock())


def _final_reply(messages: list[AnyMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, AIMessage) and not message.tool_calls:
            return message.text
    return ""


def _view(message: AnyMessage) -> ThreadMessage:
    if isinstance(message, HumanMessage):
        meta = message.additional_kwargs.get(SENDER_KEY) or {}
        return ThreadMessage(
            "user", message_sender(message) or "unknown", message.text, meta.get("surface")
        )
    if isinstance(message, ToolMessage):
        return ThreadMessage("tool", message.name or "tool", message.text)
    calls = [c["name"] for c in getattr(message, "tool_calls", None) or []]
    return ThreadMessage("assistant", AGENT_NAME, message.text, tool_calls=calls)
