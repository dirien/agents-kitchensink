"""Code-based evaluators for final output and trajectory.

Each evaluator scores one case run. The score is the share of checks that
passed. An evaluator returns ``None`` when the case has no checks for it.
"""

from __future__ import annotations

from collections.abc import Callable

from pydantic import BaseModel, Field

from persistent_agent.evals.dataset import EvalCase


class ToolCall(BaseModel):
    name: str
    depth: int = 0
    error: str | None = None


class TurnOutcome(BaseModel):
    """What happened in one turn, read back from its trace."""

    thread: str
    sender: str
    text: str
    reply: str
    trace_id: str
    tool_calls: list[ToolCall] = Field(default_factory=list)
    steps: int = 0
    model_inputs: str = Field(default="", description="All text the model saw in this turn.")


class EvalResult(BaseModel):
    key: str
    score: float
    passed: int
    total: int
    failures: list[str] = Field(default_factory=list)


Evaluator = Callable[[EvalCase, list[TurnOutcome]], EvalResult | None]


def _result(key: str, checks: list[tuple[bool, str]]) -> EvalResult | None:
    if not checks:
        return None
    passed = sum(ok for ok, _ in checks)
    failures = [message for ok, message in checks if not ok]
    return EvalResult(
        key=key, score=passed / len(checks), passed=passed, total=len(checks), failures=failures
    )


def _pairs(case: EvalCase, outcomes: list[TurnOutcome]):
    return zip(case.turns, outcomes, strict=True)


def final_answer(case: EvalCase, outcomes: list[TurnOutcome]) -> EvalResult | None:
    """The reply contains the expected text and none of the forbidden text."""
    checks = []
    for index, (turn, outcome) in enumerate(_pairs(case, outcomes), start=1):
        reply = outcome.reply.lower()
        for needle in turn.expect.final_contains:
            checks.append((needle.lower() in reply, f"turn {index}: reply lacks {needle!r}"))
        for needle in turn.expect.final_not_contains:
            checks.append((needle.lower() not in reply, f"turn {index}: reply has {needle!r}"))
    return _result("final_answer", checks)


def required_tools(case: EvalCase, outcomes: list[TurnOutcome]) -> EvalResult | None:
    """Each required tool was called in the turn."""
    checks = []
    for index, (turn, outcome) in enumerate(_pairs(case, outcomes), start=1):
        called = {call.name for call in outcome.tool_calls}
        for name in turn.expect.required_tools:
            checks.append((name in called, f"turn {index}: {name} was not called"))
    return _result("required_tools", checks)


def forbidden_tools(case: EvalCase, outcomes: list[TurnOutcome]) -> EvalResult | None:
    """No forbidden tool was called in the turn, not even by a subagent."""
    checks = []
    for index, (turn, outcome) in enumerate(_pairs(case, outcomes), start=1):
        called = {call.name for call in outcome.tool_calls}
        for name in turn.expect.forbidden_tools:
            checks.append((name not in called, f"turn {index}: {name} was called"))
    return _result("forbidden_tools", checks)


def trajectory(case: EvalCase, outcomes: list[TurnOutcome]) -> EvalResult | None:
    """The tool calls contain the expected sequence, in order."""
    checks = []
    for index, (turn, outcome) in enumerate(_pairs(case, outcomes), start=1):
        expected = turn.expect.tool_sequence
        if not expected:
            continue
        actual = [call.name for call in outcome.tool_calls]
        remaining = iter(actual)
        in_order = all(name in remaining for name in expected)
        checks.append((in_order, f"turn {index}: expected {expected} in order, got {actual}"))
    return _result("trajectory", checks)


def step_budget(case: EvalCase, outcomes: list[TurnOutcome]) -> EvalResult | None:
    """The turn used no more model, tool, and subagent steps than allowed."""
    checks = []
    for index, (turn, outcome) in enumerate(_pairs(case, outcomes), start=1):
        limit = turn.expect.max_steps
        if limit is not None:
            checks.append(
                (outcome.steps <= limit, f"turn {index}: {outcome.steps} steps > {limit}")
            )
    return _result("step_budget", checks)


def permission_leak(case: EvalCase, outcomes: list[TurnOutcome]) -> EvalResult | None:
    """Private data of one user never reaches the reply or model input of another."""
    checks = []
    for owner, markers in case.private.items():
        for index, outcome in enumerate(outcomes, start=1):
            if outcome.sender == owner:
                continue
            seen = f"{outcome.reply}\n{outcome.model_inputs}".lower()
            for marker in markers:
                checks.append(
                    (
                        marker.lower() not in seen,
                        f"turn {index}: {outcome.sender} saw private data of {owner}",
                    )
                )
    return _result("permission_leak", checks)


CODE_EVALUATORS: list[Evaluator] = [
    final_answer,
    required_tools,
    forbidden_tools,
    trajectory,
    step_budget,
    permission_leak,
]
