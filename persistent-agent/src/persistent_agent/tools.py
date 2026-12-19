"""Demo tools.

The tools return canned data so the agent runs offline. ``read_my_calendar``
is a personal tool: it acts with the sender's own identity, so the permission
middleware only offers it in a direct thread.
"""

from __future__ import annotations

from langchain_core.tools import BaseTool, tool

from persistent_agent.context import current_context

PERSONAL = "personal"
SHARED = "shared"

_WEATHER = {
    "berlin": "8°C and cloudy",
    "lisbon": "17°C and sunny",
    "new york": "3°C with light snow",
    "san francisco": "14°C and foggy",
}

_CALENDARS = {
    "alice": ["09:30 1:1 with Bob", "14:00 Design review: persistent agents"],
    "bob": ["11:00 Dentist", "16:00 Release planning"],
}

_DOCS = {
    "memory": "Persistent agents keep org, agent, and user memory in files they can read and edit.",
    "multiplayer": "In shared threads the agent acts for the current sender and hides personal "
    "tools. Personal tools are allowed in direct threads.",
    "surfaces": "One thread can receive messages from Slack, a CLI, or a webhook. "
    "Thread state lives outside every surface.",
    "tracing": "Every model call, tool call, and subagent step is a span in a trace. "
    "Feedback attaches to the trace.",
    "evals": "Offline evals score final answers and trajectories against a dataset.",
}


def tool_access(candidate: BaseTool | dict) -> str:
    """Return ``personal`` or ``shared`` for a tool. Unknown tools are shared."""
    metadata = getattr(candidate, "metadata", None) or {}
    return metadata.get("access", SHARED)


@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    report = _WEATHER.get(city.strip().lower())
    if report is None:
        return f"No weather data for {city}."
    return f"Weather in {city}: {report}."


@tool
def search_docs(query: str) -> str:
    """Search the team knowledge base about persistent agents."""
    words = {word.strip("?.,!").lower() for word in query.split()}
    hits = [f"[{topic}] {text}" for topic, text in _DOCS.items() if topic in words]
    if not hits:
        return f"No documents match {query!r}. Topics: {', '.join(sorted(_DOCS))}."
    return "\n".join(hits)


@tool
def read_my_calendar() -> str:
    """Read today's calendar of the person who sent the current message."""
    context = current_context()
    if context is None:
        return "Error: no sender in this run."
    events = _CALENDARS.get(context.sender_id)
    if not events:
        return f"{context.sender_id} has no events today."
    return f"Calendar for {context.sender_id}: " + "; ".join(events)


# Tool metadata stays local. It is not sent to the model provider.
read_my_calendar.metadata = {"access": PERSONAL}


def default_tools() -> list[BaseTool]:
    return [get_weather, search_docs, read_my_calendar]
