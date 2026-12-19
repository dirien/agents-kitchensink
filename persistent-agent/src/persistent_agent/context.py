"""Run-scoped context: who sent the message and where."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum

from langgraph.runtime import get_runtime

_USER_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


class ThreadType(StrEnum):
    """A shared thread has many participants. A direct thread has one owner."""

    SHARED = "shared"
    DIRECT = "direct"


def validate_user_id(user_id: str) -> str:
    """Return ``user_id`` if it is safe to use as a directory name."""
    if not _USER_ID.fullmatch(user_id) or user_id in {".", ".."}:
        msg = f"Invalid user id {user_id!r}: use letters, digits, '.', '_', or '-'."
        raise ValueError(msg)
    return user_id


@dataclass(frozen=True)
class AgentContext:
    """Immutable context for one agent run.

    It travels with the run as the LangGraph runtime context. Middleware,
    tools, and backends read it to act on behalf of the current sender only.
    """

    sender_id: str
    thread_id: str
    thread_type: ThreadType

    @property
    def is_direct(self) -> bool:
        return self.thread_type is ThreadType.DIRECT


def current_context() -> AgentContext | None:
    """Return the context of the running graph, or ``None`` outside a run."""
    try:
        runtime = get_runtime()
    except RuntimeError:
        return None
    context = getattr(runtime, "context", None)
    return context if isinstance(context, AgentContext) else None
