"""Runs eval cases against a fresh agent and scores them."""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from pathlib import Path

from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import BaseModel, Field

from persistent_agent.config import Settings
from persistent_agent.evals.dataset import EvalCase, load_dataset
from persistent_agent.evals.evaluators import (
    CODE_EVALUATORS,
    EvalResult,
    Evaluator,
    ToolCall,
    TurnOutcome,
)
from persistent_agent.evals.judge import judge_skip_reason, llm_judge
from persistent_agent.models import ScriptedChatModel
from persistent_agent.service import AgentService
from persistent_agent.tracing import LLM, TOOL, TraceStore

ModelFactory = Callable[[], BaseChatModel]


class CaseReport(BaseModel):
    case_id: str
    outcomes: list[TurnOutcome]
    results: list[EvalResult]


class SuiteReport(BaseModel):
    cases: list[CaseReport]
    scores: dict[str, float] = Field(description="Mean score per evaluator.")
    skipped: dict[str, str] = Field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return all(score == 1.0 for score in self.scores.values())


def run_case(case: EvalCase, model_factory: ModelFactory = ScriptedChatModel) -> list[TurnOutcome]:
    """Play the turns of ``case`` in a new, empty data directory."""
    with tempfile.TemporaryDirectory(prefix="persistent-agent-eval-") as data_dir:
        service = AgentService(Settings(data_dir=Path(data_dir)), model=model_factory())
        try:
            for name, spec in case.threads.items():
                service.create_thread(spec.type, spec.owner, thread_id=name)
            return [_outcome(service, turn.thread, turn.sender, turn.text) for turn in case.turns]
        finally:
            service.close()


def _outcome(service: AgentService, thread: str, sender: str, text: str) -> TurnOutcome:
    result = service.post_message(thread, sender, text, surface="eval")
    return outcome_from_trace(service.traces, result.trace_id, thread, sender, text, result.reply)


def outcome_from_trace(
    store: TraceStore, trace_id: str, thread: str, sender: str, text: str, reply: str
) -> TurnOutcome:
    trace = store.load(trace_id)
    steps = store.trajectory(trace_id)
    calls = [ToolCall(name=s.name, depth=s.depth, error=s.error) for s in steps if s.kind == TOOL]
    model_inputs = "\n".join(
        message.get("content", "")
        for span in trace.spans_of(LLM)
        for message in (span.inputs or {}).get("messages", [])
    )
    return TurnOutcome(
        thread=thread,
        sender=sender,
        text=text,
        reply=reply,
        trace_id=trace_id,
        tool_calls=calls,
        steps=len(steps),
        model_inputs=model_inputs,
    )


def active_evaluators() -> tuple[list[Evaluator], dict[str, str]]:
    evaluators = list(CODE_EVALUATORS)
    skipped = {}
    reason = judge_skip_reason()
    if reason is None:
        evaluators.append(llm_judge)
    else:
        skipped["llm_judge"] = reason
    return evaluators, skipped


def run_suite(dataset: Path, model_factory: ModelFactory = ScriptedChatModel) -> SuiteReport:
    evaluators, skipped = active_evaluators()
    cases = []
    for case in load_dataset(dataset):
        outcomes = run_case(case, model_factory)
        results = [r for evaluate in evaluators if (r := evaluate(case, outcomes)) is not None]
        cases.append(CaseReport(case_id=case.id, outcomes=outcomes, results=results))

    totals: dict[str, list[float]] = {}
    for report in cases:
        for result in report.results:
            totals.setdefault(result.key, []).append(result.score)
    scores = {key: sum(values) / len(values) for key, values in totals.items()}
    return SuiteReport(cases=cases, scores=scores, skipped=skipped)


def format_report(report: SuiteReport) -> str:
    lines = ["Eval scores (mean over cases with checks):"]
    for key, score in report.scores.items():
        lines.append(f"  {key:<16} {score:.2f}")
    for key, reason in report.skipped.items():
        lines.append(f"  {key:<16} skipped ({reason})")
    failures = [
        f"  {case.case_id} / {result.key}: {failure}"
        for case in report.cases
        for result in case.results
        for failure in result.failures
    ]
    if failures:
        lines.append("Failures:")
        lines.extend(failures)
    return "\n".join(lines)
