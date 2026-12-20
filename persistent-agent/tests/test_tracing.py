from __future__ import annotations

import json
import os

import pytest
from fastapi.testclient import TestClient
from helpers import trace_of

from persistent_agent.cli import main
from persistent_agent.service import AgentService
from persistent_agent.tracing import (
    AGENT,
    LLM,
    SUBAGENT,
    TOOL,
    TraceNotFoundError,
    configure_langsmith,
)
from persistent_agent.webhook import create_app


def test_each_run_writes_a_trace_with_model_and_tool_spans(service: AgentService) -> None:
    team = service.create_thread("shared")

    first = service.post_message(team.id, "alice", "weather in Lisbon")
    second = service.post_message(team.id, "bob", "hello")

    assert first.trace_id != second.trace_id
    trace = trace_of(service, first.trace_id)
    root = trace.root
    assert root is not None and root.kind == AGENT
    assert root.span_id == first.trace_id
    assert root.metadata["thread_id"] == team.id
    assert root.metadata["sender_id"] == "alice"

    llm_spans = trace.spans_of(LLM)
    [tool_span] = trace.spans_of(TOOL)
    assert len(llm_spans) == 2
    assert tool_span.name == "get_weather"
    assert tool_span.inputs == {"city": "Lisbon"}
    assert "17°C" in tool_span.outputs
    assert all(span.parent_id == root.span_id for span in [*llm_spans, tool_span])
    assert all(span.duration_ms is not None for span in trace.spans)

    assert [r.trace_id for r in service.traces.list_traces(team.id)] == [
        second.trace_id,
        first.trace_id,
    ]


def test_trajectory_lists_steps_in_order(service: AgentService) -> None:
    team = service.create_thread("shared")
    result = service.post_message(team.id, "alice", "research tracing")

    steps = service.traces.trajectory(result.trace_id)

    assert [(s.kind, s.name, s.depth) for s in steps] == [
        (LLM, "ScriptedChatModel", 0),
        (TOOL, "task", 0),
        (SUBAGENT, "researcher", 0),
        (LLM, "ScriptedChatModel", 1),
        (TOOL, "search_docs", 1),
        (LLM, "ScriptedChatModel", 1),
        (LLM, "ScriptedChatModel", 0),
    ]
    assert [s.index for s in steps] == list(range(1, len(steps) + 1))
    assert steps[0].summary == "calls task"
    assert steps[-1].summary.startswith("answers:")


def test_failed_tool_call_is_marked_as_an_error(service: AgentService) -> None:
    team = service.create_thread("shared")
    result = service.post_message(team.id, "bob", "org note: no more meetings")

    [write] = trace_of(service, result.trace_id).spans_of(TOOL)
    assert write.name == "write_file"
    assert "permission denied" in write.error


def test_feedback_attached_later_is_stored_on_the_trace(
    service: AgentService, capsys: pytest.CaptureFixture[str]
) -> None:
    team = service.create_thread("shared")
    result = service.post_message(team.id, "alice", "weather in Berlin")

    service.traces.add_feedback(result.trace_id, "correctness", 1.0, "Right city.")
    assert (
        main(
            ["trace", "feedback", result.trace_id, "--key", "helpfulness", "--score", "0.5"],
            service=service,
        )
        == 0
    )
    response = TestClient(create_app(service)).post(
        f"/traces/{result.trace_id}/feedback", json={"key": "tone", "score": 1}
    )
    assert response.status_code == 200

    feedback = trace_of(service, result.trace_id).feedback
    assert [(f.key, f.score, f.source) for f in feedback] == [
        ("correctness", 1.0, "user"),
        ("helpfulness", 0.5, "cli"),
        ("tone", 1.0, "webhook"),
    ]
    assert feedback[0].comment == "Right city."

    capsys.readouterr()
    assert main(["trace", "show", result.trace_id], service=service) == 0
    shown = capsys.readouterr().out
    assert "[tool] get_weather" in shown
    assert "feedback correctness=1.0" in shown


def test_feedback_needs_an_existing_trace(service: AgentService) -> None:
    with pytest.raises(TraceNotFoundError):
        service.traces.add_feedback("00000000-0000-0000-0000-000000000000", "correctness", 1)
    with pytest.raises(TraceNotFoundError):
        service.traces.add_feedback("../../etc/passwd", "correctness", 1)


def test_trace_file_is_plain_jsonl(service: AgentService) -> None:
    team = service.create_thread("shared")
    result = service.post_message(team.id, "alice", "hello")

    path = service.settings.traces_dir / f"{result.trace_id}.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert {record["type"] for record in records} == {"span"}
    assert {record["trace_id"] for record in records} == {result.trace_id}


def test_langsmith_stays_off_without_a_key() -> None:
    assert configure_langsmith("persistent-agent") is False
    assert "LANGSMITH_TRACING" not in os.environ


def test_langsmith_turns_on_with_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGSMITH_API_KEY", "test-key")
    monkeypatch.delenv("LANGSMITH_PROJECT", raising=False)

    assert configure_langsmith("persistent-agent") is True
    assert os.environ["LANGSMITH_TRACING"] == "true"
    assert os.environ["LANGSMITH_PROJECT"] == "persistent-agent"
