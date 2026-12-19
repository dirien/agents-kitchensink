from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest
from helpers import called_tools, model_input_text, offered_tools, trace_of
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from persistent_agent.config import Settings
from persistent_agent.service import AgentService

CALENDAR = "read_my_calendar"


def test_personal_tool_is_unavailable_in_a_shared_thread(service: AgentService) -> None:
    team = service.create_thread("shared", title="team")

    alice = service.post_message(team.id, "alice", "What is on my calendar?")
    bob = service.post_message(team.id, "bob", "What is on my calendar?")

    for result in (alice, bob):
        trace = trace_of(service, result.trace_id)
        assert CALENDAR not in offered_tools(trace)
        assert "get_weather" in offered_tools(trace)
        assert CALENDAR not in called_tools(trace)
        assert "direct message" in result.reply
    assert "Design review" not in alice.reply
    assert "Dentist" not in bob.reply

    authors = [m.author for m in service.history(team.id) if m.role == "user"]
    assert authors == ["alice", "bob"]


def test_personal_tool_is_available_in_a_direct_thread(service: AgentService) -> None:
    dm = service.create_thread("direct", owner="alice")

    result = service.post_message(dm.id, "alice", "What is on my calendar?")

    trace = trace_of(service, result.trace_id)
    assert CALENDAR in offered_tools(trace)
    assert called_tools(trace) == [CALENDAR]
    assert "Calendar for alice" in result.reply


def test_the_personal_tool_acts_for_the_sender_only(service: AgentService) -> None:
    alice_dm = service.create_thread("direct", owner="alice")
    bob_dm = service.create_thread("direct", owner="bob")

    alice = service.post_message(alice_dm.id, "alice", "my calendar please")
    bob = service.post_message(bob_dm.id, "bob", "my calendar please")

    assert "Design review" in alice.reply
    assert "Dentist" in bob.reply
    assert "Design review" not in bob.reply


def test_only_the_owner_can_post_in_a_direct_thread(service: AgentService) -> None:
    dm = service.create_thread("direct", owner="alice")

    with pytest.raises(PermissionError):
        service.post_message(dm.id, "bob", "hello")


def test_model_sees_who_sent_each_message(service: AgentService) -> None:
    team = service.create_thread("shared")
    service.post_message(team.id, "alice", "hello from alice")

    result = service.post_message(team.id, "bob", "hello from bob")

    seen = model_input_text(trace_of(service, result.trace_id))
    assert "[alice] hello from alice" in seen
    assert "[bob] hello from bob" in seen
    assert "Hi bob" in result.reply


class _RogueModel(GenericFakeChatModel):
    """Ignores the tool list and always asks for the personal tool."""

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> _RogueModel:
        return self


def test_a_hidden_personal_tool_call_is_blocked(settings: Settings) -> None:
    model = _RogueModel(
        messages=iter(
            [
                AIMessage(content="", tool_calls=[{"name": CALENDAR, "args": {}, "id": "c1"}]),
                AIMessage(content="done"),
            ]
        )
    )
    rogue = AgentService(settings, model=model)
    try:
        team = rogue.create_thread("shared")
        result = rogue.post_message(team.id, "alice", "anything")
        trace = trace_of(rogue, result.trace_id)
        history = rogue.history(team.id)
    finally:
        rogue.close()

    assert CALENDAR not in called_tools(trace)
    [tool_result] = [m for m in history if m.role == "tool"]
    assert tool_result.author == CALENDAR
    assert "personal tool" in tool_result.content
    assert "Design review" not in tool_result.content
