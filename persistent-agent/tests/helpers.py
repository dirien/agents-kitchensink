from __future__ import annotations

from persistent_agent.service import AgentService
from persistent_agent.tracing import LLM, TOOL, Trace


def trace_of(service: AgentService, trace_id: str) -> Trace:
    return service.traces.load(trace_id)


def offered_tools(trace: Trace) -> set[str]:
    """Every tool name any model call in the trace could see."""
    return {name for span in trace.spans_of(LLM) for name in span.inputs["tools"]}


def called_tools(trace: Trace) -> list[str]:
    return [span.name for span in trace.spans_of(TOOL)]


def model_input_text(trace: Trace) -> str:
    return "\n".join(
        message["content"] for span in trace.spans_of(LLM) for message in span.inputs["messages"]
    )
