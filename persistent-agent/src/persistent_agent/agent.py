"""Agent harness: a deepagents agent on LangGraph."""

from __future__ import annotations

from deepagents import create_deep_agent
from deepagents.middleware.subagents import SubAgent
from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.types import Checkpointer

from persistent_agent.context import AgentContext
from persistent_agent.memory import (
    MemoryLayout,
    ScopedMemoryMiddleware,
    build_backend,
    memory_permissions,
)
from persistent_agent.permissions import SenderPermissionMiddleware
from persistent_agent.tools import default_tools

AGENT_NAME = "persistent-agent"

SYSTEM_PROMPT = """\
You are the Kitchen Sink agent, a persistent assistant for a small team.

Several people can write in the same thread. Each human message starts with
the sender in brackets, for example "[alice] ...". Always act for the sender
of the latest message, and only with the tools you are given in this turn.

Memory is in files:
- /memory/org/AGENTS.md: organization rules. You cannot change it.
- /memory/agent/AGENTS.md: your own notes, shared with everyone. Record durable
  team learnings here with write_file or edit_file.
- /memory/user/AGENTS.md: private notes of the current sender. It exists only
  in a direct thread. Never repeat one person's private notes to another.

Use the researcher subagent (task tool) for research questions.
Keep answers short.
"""

RESEARCHER_PROMPT = """\
You are a researcher. Use search_docs to answer the question. Reply with the
facts you found in two sentences or less.
"""


def build_agent(model: BaseChatModel, layout: MemoryLayout, checkpointer: Checkpointer):
    """Compile the agent graph.

    The graph is built once and shared by every thread and every sender.
    Per-sender behavior comes from the ``AgentContext`` of each run.
    """
    tools = default_tools()
    backend = build_backend(layout)
    permission = SenderPermissionMiddleware(tools)

    # Every subagent gets the permission middleware too. Without it a subagent
    # would offer personal tools in a shared thread. The spec named
    # "general-purpose" replaces the deepagents default, which would not
    # include this middleware.
    subagents: list[SubAgent] = [
        {
            "name": "researcher",
            "description": "Researches a question in the team knowledge base.",
            "system_prompt": RESEARCHER_PROMPT,
            "tools": tools,
            "middleware": [permission],
        },
        {
            "name": "general-purpose",
            "description": "General helper for multi-step work in an isolated context.",
            "system_prompt": "You are a careful general-purpose helper. Answer briefly.",
            "tools": tools,
            "middleware": [permission],
        },
    ]

    return create_deep_agent(
        model=model,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
        middleware=[ScopedMemoryMiddleware(backend), permission],
        subagents=subagents,
        permissions=memory_permissions(),
        backend=backend,
        context_schema=AgentContext,
        checkpointer=checkpointer,
        name=AGENT_NAME,
    )
