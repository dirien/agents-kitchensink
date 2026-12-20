"""Local tracing with optional LangSmith upload.

A trace is one agent run. Its id is the LangChain root run id, so the same id
works in the local store and in LangSmith. Each model call, tool call, and
subagent step becomes a span. Spans and feedback are stored as JSON lines in
``<traces_dir>/<trace_id>.jsonl``.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage, ToolMessage
from langchain_core.outputs import LLMResult
from langgraph.types import Command

logger = logging.getLogger(__name__)

AGENT = "agent"
LLM = "llm"
TOOL = "tool"
SUBAGENT = "subagent"
STEP_KINDS = (LLM, TOOL, SUBAGENT)
SUBAGENT_TOOL = "task"
MAX_TEXT = 4000


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _clip(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    return text if len(text) <= MAX_TEXT else text[:MAX_TEXT] + "…"


def _message_view(message: BaseMessage) -> dict[str, Any]:
    view: dict[str, Any] = {"type": message.type, "content": _clip(message.text)}
    if message.name:
        view["name"] = message.name
    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        view["tool_calls"] = [{"name": c["name"], "args": c["args"]} for c in tool_calls]
    return view


@dataclass
class Span:
    trace_id: str
    span_id: str
    parent_id: str | None
    kind: str
    name: str
    seq: int
    start_time: str
    end_time: str | None = None
    duration_ms: float | None = None
    inputs: Any = None
    outputs: Any = None
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Feedback:
    trace_id: str
    key: str
    score: float | None
    comment: str | None
    source: str
    created_at: str


@dataclass
class Step:
    """One row of a flattened trajectory."""

    index: int
    kind: str
    name: str
    depth: int
    summary: str
    error: str | None
    duration_ms: float | None


@dataclass
class Trace:
    trace_id: str
    spans: list[Span]
    feedback: list[Feedback]

    @property
    def root(self) -> Span | None:
        return next((s for s in self.spans if s.parent_id is None), None)

    def spans_of(self, kind: str) -> list[Span]:
        return [s for s in self.spans if s.kind == kind]


class TraceNotFoundError(KeyError):
    pass


class TraceStore:
    """Append-only JSONL store, one file per trace."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _path(self, trace_id: str) -> Path:
        return self.directory / f"{UUID(str(trace_id))}.jsonl"

    def _append(self, trace_id: str, record: dict[str, Any]) -> None:
        line = json.dumps(record, default=str) + "\n"
        with self._lock, self._path(trace_id).open("a", encoding="utf-8") as handle:
            handle.write(line)

    def write_span(self, span: Span) -> None:
        self._append(span.trace_id, {"type": "span", **asdict(span)})

    def exists(self, trace_id: str) -> bool:
        try:
            return self._path(trace_id).exists()
        except ValueError:
            return False

    def add_feedback(
        self,
        trace_id: str,
        key: str,
        score: float | None = None,
        comment: str | None = None,
        source: str = "user",
    ) -> Feedback:
        """Attach feedback to an existing trace. Also sends it to LangSmith if enabled."""
        if not self.exists(trace_id):
            raise TraceNotFoundError(trace_id)
        feedback = Feedback(str(trace_id), key, score, comment, source, _now())
        self._append(trace_id, {"type": "feedback", **asdict(feedback)})
        if langsmith_enabled():
            _send_langsmith_feedback(feedback)
        return feedback

    def load(self, trace_id: str) -> Trace:
        if not self.exists(trace_id):
            raise TraceNotFoundError(trace_id)
        spans, feedback = [], []
        for line in self._path(trace_id).read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            kind = record.pop("type")
            if kind == "span":
                spans.append(Span(**record))
            elif kind == "feedback":
                feedback.append(Feedback(**record))
        spans.sort(key=lambda s: s.seq)
        return Trace(str(trace_id), spans, feedback)

    def list_traces(self, thread_id: str | None = None) -> list[Span]:
        """Return root spans, newest first, optionally for one thread."""
        roots = []
        for path in self.directory.glob("*.jsonl"):
            root = self.load(path.stem).root
            if root and (thread_id is None or root.metadata.get("thread_id") == thread_id):
                roots.append(root)
        return sorted(roots, key=lambda s: s.start_time, reverse=True)

    def trajectory(self, trace_id: str) -> list[Step]:
        """Flatten a trace into model, tool, and subagent steps in start order."""
        trace = self.load(trace_id)
        by_id = {s.span_id: s for s in trace.spans}

        def depth(span: Span) -> int:
            level, parent = 0, by_id.get(span.parent_id or "")
            while parent is not None:
                if parent.kind == SUBAGENT:
                    level += 1
                parent = by_id.get(parent.parent_id or "")
            return level

        steps = []
        for span in trace.spans:
            if span.kind not in STEP_KINDS:
                continue
            steps.append(
                Step(
                    index=len(steps) + 1,
                    kind=span.kind,
                    name=span.name,
                    depth=depth(span),
                    summary=_summary(span),
                    error=span.error,
                    duration_ms=span.duration_ms,
                )
            )
        return steps


def _summary(span: Span) -> str:
    if span.kind == LLM:
        out = span.outputs or {}
        calls = out.get("tool_calls") or []
        if calls:
            return "calls " + ", ".join(c["name"] for c in calls)
        return f"answers: {_clip(out.get('content', ''))[:120]}"
    if span.kind == TOOL:
        args = json.dumps(span.inputs, default=str)[:80]
        return f"{args} -> {str(span.outputs or '')[:120]}"
    return f"returns: {str(span.outputs or '')[:120]}"


class TracingCallbackHandler(BaseCallbackHandler):
    """Writes one span per model call, tool call, and subagent run.

    Graph nodes and middleware hooks are not stored as spans. Their children
    attach to the nearest stored ancestor, so the tree stays connected.
    """

    def __init__(self, store: TraceStore, metadata: dict[str, Any] | None = None) -> None:
        self.store = store
        self.metadata = metadata or {}
        self.trace_id: str | None = None
        self._open: dict[UUID, tuple[Span, float]] = {}
        self._parents: dict[UUID, UUID | None] = {}
        self._tool_names: dict[UUID, str] = {}
        self._seq = 0
        self._lock = threading.Lock()

    def _ancestor(self, parent_run_id: UUID | None) -> str | None:
        current = parent_run_id
        while current is not None:
            if current in self._open:
                return str(current)
            current = self._parents.get(current)
        return None

    def _start(
        self,
        run_id: UUID,
        parent_run_id: UUID | None,
        kind: str,
        name: str,
        inputs: Any,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        with self._lock:
            if parent_run_id is None:
                self.trace_id = str(run_id)
            self._seq += 1
            span = Span(
                trace_id=self.trace_id or str(run_id),
                span_id=str(run_id),
                parent_id=self._ancestor(parent_run_id),
                kind=kind,
                name=name,
                seq=self._seq,
                start_time=_now(),
                inputs=inputs,
                metadata={**self.metadata, **(metadata or {})},
            )
            self._open[run_id] = (span, time.perf_counter())

    def _end(self, run_id: UUID, outputs: Any = None, error: BaseException | None = None) -> None:
        with self._lock:
            entry = self._open.pop(run_id, None)
        if entry is None:
            return
        span, started = entry
        span.end_time = _now()
        span.duration_ms = round((time.perf_counter() - started) * 1000, 3)
        span.outputs = outputs
        if error is not None:
            span.error = f"{type(error).__name__}: {error}"
        self.store.write_span(span)

    # Chains: the root run and subagent runs are spans. Other chains are not.

    def on_chain_start(
        self,
        serialized: dict[str, Any] | None,
        inputs: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        name = kwargs.get("name") or (serialized or {}).get("name") or "chain"
        if parent_run_id is None:
            self._start(run_id, None, AGENT, name, _chain_inputs(inputs))
            return
        with self._lock:
            self._parents[run_id] = parent_run_id
            parent_tool = self._tool_names.get(parent_run_id)
        if parent_tool == SUBAGENT_TOOL and "lc_subagent_tool_call_id" in (metadata or {}):
            agent_name = (metadata or {}).get("lc_agent_name") or name
            self._start(run_id, parent_run_id, SUBAGENT, agent_name, _chain_inputs(inputs))

    def on_chain_end(self, outputs: Any, *, run_id: UUID, **kwargs: Any) -> None:
        self._end(run_id, _chain_outputs(outputs))

    def on_chain_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._end(run_id, error=error)

    def on_chat_model_start(
        self,
        serialized: dict[str, Any] | None,
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        with self._lock:
            self._parents[run_id] = parent_run_id
        meta = metadata or {}
        name = meta.get("ls_model_name") or kwargs.get("name") or (serialized or {}).get("name")
        inputs = {
            "messages": [_message_view(m) for m in (messages[0] if messages else [])],
            "tools": _offered_tools(kwargs.get("invocation_params") or {}),
        }
        extra = {"agent": meta.get("lc_agent_name"), "provider": meta.get("ls_provider")}
        self._start(run_id, parent_run_id, LLM, name or "model", inputs, extra)

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        generation = response.generations[0][0] if response.generations else None
        message = getattr(generation, "message", None)
        outputs: dict[str, Any] = {}
        if message is not None:
            outputs = _message_view(message)
            usage = getattr(message, "usage_metadata", None)
            if usage:
                outputs["usage"] = dict(usage)
        elif generation is not None:
            outputs = {"content": _clip(generation.text)}
        self._end(run_id, outputs)

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._end(run_id, error=error)

    def on_tool_start(
        self,
        serialized: dict[str, Any] | None,
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        inputs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        name = kwargs.get("name") or (serialized or {}).get("name") or "tool"
        with self._lock:
            self._parents[run_id] = parent_run_id
            self._tool_names[run_id] = name
        self._start(run_id, parent_run_id, TOOL, name, inputs if inputs is not None else input_str)

    def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        text, failed = _tool_output(output)
        with self._lock:
            entry = self._open.get(run_id)
        if entry is not None and failed:
            entry[0].error = text
        self._end(run_id, text)

    def on_tool_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._end(run_id, error=error)


def _offered_tools(params: dict[str, Any]) -> list[str]:
    """Names of the tools bound to a model call, as the provider received them."""
    if "tool_names" in params:
        return list(params["tool_names"])
    names = []
    for spec in params.get("tools") or []:
        if isinstance(spec, dict):
            names.append(spec.get("name") or spec.get("function", {}).get("name", "?"))
    return names


def _chain_inputs(inputs: Any) -> Any:
    if isinstance(inputs, dict) and isinstance(inputs.get("messages"), list):
        messages = [m for m in inputs["messages"] if isinstance(m, BaseMessage)]
        return {"messages": [_message_view(m) for m in messages[-1:]]}
    return _clip(inputs)


def _chain_outputs(outputs: Any) -> Any:
    if isinstance(outputs, dict) and isinstance(outputs.get("messages"), list):
        messages = [m for m in outputs["messages"] if isinstance(m, BaseMessage)]
        return _message_view(messages[-1])["content"] if messages else None
    if isinstance(outputs, Command):
        return _tool_output(outputs)[0]
    return None


def _tool_output(output: Any) -> tuple[str, bool]:
    if isinstance(output, ToolMessage):
        return _clip(output.text), output.status == "error"
    if isinstance(output, Command) and isinstance(output.update, dict):
        messages = output.update.get("messages") or []
        tool_messages = [m for m in messages if isinstance(m, ToolMessage)]
        if tool_messages:
            return _tool_output(tool_messages[-1])
    return _clip(str(output)), False


def new_trace_id() -> str:
    return str(uuid.uuid4())


def langsmith_enabled() -> bool:
    return bool(os.environ.get("LANGSMITH_API_KEY")) and os.environ.get(
        "LANGSMITH_TRACING", ""
    ).lower() in {"true", "1"}


def configure_langsmith(project: str) -> bool:
    """Turn on LangSmith tracing when an API key is set. Returns whether it is on.

    LangChain reads the standard environment variables, so no other wiring
    is needed. Set ``LANGSMITH_TRACING=false`` to keep a key but stay local.
    """
    if not os.environ.get("LANGSMITH_API_KEY"):
        return False
    os.environ.setdefault("LANGSMITH_TRACING", "true")
    os.environ.setdefault("LANGSMITH_PROJECT", project)
    return langsmith_enabled()


def _send_langsmith_feedback(feedback: Feedback) -> None:
    try:
        from langsmith import Client

        Client().create_feedback(
            run_id=feedback.trace_id,
            trace_id=feedback.trace_id,
            key=feedback.key,
            score=feedback.score,
            comment=feedback.comment,
        )
    except Exception:  # Local feedback is already stored.
        logger.warning("Could not send feedback to LangSmith", exc_info=True)
