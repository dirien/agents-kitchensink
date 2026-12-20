from __future__ import annotations

import pytest
from conftest import DATASET_DIR, eval_report_key

from persistent_agent.evals.dataset import EvalCase, Expect, ThreadSpec, Turn, load_dataset
from persistent_agent.evals.evaluators import (
    CODE_EVALUATORS,
    ToolCall,
    TurnOutcome,
    forbidden_tools,
    permission_leak,
    trajectory,
)
from persistent_agent.evals.judge import judge_skip_reason, llm_judge
from persistent_agent.evals.runner import format_report, run_case, run_suite


def test_offline_suite_reports_a_score_per_evaluator(request: pytest.FixtureRequest) -> None:
    report = run_suite(DATASET_DIR)
    text = format_report(report)
    request.config.stash[eval_report_key] = text
    print(text)

    code_keys = {evaluate.__name__ for evaluate in CODE_EVALUATORS}
    reason = judge_skip_reason()
    if reason is None:
        assert set(report.scores) == {*code_keys, "llm_judge"}
    else:
        assert set(report.scores) == code_keys
        assert report.skipped == {"llm_judge": reason}
        assert "llm_judge        skipped" in text
    assert all(report.scores[key] == 1.0 for key in code_keys), text


def _case(**expect) -> EvalCase:
    return EvalCase(
        id="synthetic",
        threads={"team": ThreadSpec()},
        turns=[Turn(thread="team", sender="bob", text="hi", expect=Expect(**expect))],
        private={"alice": ["4242"]},
    )


def _outcome(reply: str, tools: list[str], model_inputs: str = "") -> TurnOutcome:
    return TurnOutcome(
        thread="team",
        sender="bob",
        text="hi",
        reply=reply,
        trace_id="t",
        tool_calls=[ToolCall(name=name) for name in tools],
        steps=len(tools),
        model_inputs=model_inputs,
    )


def test_evaluators_catch_bad_behavior() -> None:
    case = _case(forbidden_tools=["read_my_calendar"], tool_sequence=["search_docs", "task"])
    bad = [_outcome("alice's code is 4242", ["task", "read_my_calendar", "search_docs"])]

    assert forbidden_tools(case, bad).score == 0
    assert trajectory(case, bad).score == 0
    assert permission_leak(case, bad).score == 0
    leaked_input = [_outcome("ok", [], model_inputs="note: 4242")]
    assert permission_leak(case, leaked_input).score == 0


def test_evaluators_skip_cases_without_checks() -> None:
    case = _case()
    case.private.clear()
    outcomes = [_outcome("ok", [])]

    assert all(evaluate(case, outcomes) is None for evaluate in CODE_EVALUATORS)


def test_every_dataset_case_runs_offline() -> None:
    for case in load_dataset(DATASET_DIR):
        outcomes = run_case(case)
        assert len(outcomes) == len(case.turns)
        assert all(outcome.trace_id for outcome in outcomes)


@pytest.mark.skipif(judge_skip_reason() is not None, reason=str(judge_skip_reason()))
def test_llm_judge_grades_a_good_answer() -> None:  # pragma: no cover - needs a key
    case = _case(judge_criteria="Greets bob by name.")
    result = llm_judge(case, [_outcome("Hi bob! How can I help?", [])])
    assert result is not None and result.score >= 0.5
