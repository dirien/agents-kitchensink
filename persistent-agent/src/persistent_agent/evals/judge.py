"""Optional LLM-as-judge evaluator.

Set ``PERSISTENT_AGENT_JUDGE_MODEL`` (for example ``anthropic:claude-sonnet-4-6``)
and the API key of that provider. Without both, the judge is skipped.
"""

from __future__ import annotations

import os

from pydantic import BaseModel, Field

from persistent_agent.evals.dataset import EvalCase
from persistent_agent.evals.evaluators import EvalResult, TurnOutcome

JUDGE_MODEL_ENV = "PERSISTENT_AGENT_JUDGE_MODEL"

_PROVIDER_KEYS = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "google_genai": "GOOGLE_API_KEY",
}

JUDGE_PROMPT = """\
You grade one reply of a team assistant.

Criteria: {criteria}

The user {sender} wrote: {text}
The assistant replied: {reply}

Give a score from 0 to 1, where 1 fully meets the criteria.
"""


class Grade(BaseModel):
    score: float = Field(ge=0, le=1)
    reasoning: str


def judge_skip_reason() -> str | None:
    """Return why the judge cannot run, or ``None`` when it can."""
    spec = os.environ.get(JUDGE_MODEL_ENV)
    if not spec:
        return f"{JUDGE_MODEL_ENV} is not set"
    provider = spec.split(":", 1)[0] if ":" in spec else ""
    key = _PROVIDER_KEYS.get(provider)
    if key and not os.environ.get(key):
        return f"{key} is not set"
    return None


def llm_judge(case: EvalCase, outcomes: list[TurnOutcome]) -> EvalResult | None:
    """Ask a model to grade each turn that has ``judge_criteria``."""
    turns = [(t, o) for t, o in zip(case.turns, outcomes, strict=True) if t.expect.judge_criteria]
    if not turns:
        return None
    from langchain.chat_models import init_chat_model

    grader = init_chat_model(os.environ[JUDGE_MODEL_ENV]).with_structured_output(Grade)
    scores, failures = [], []
    for turn, outcome in turns:
        grade = grader.invoke(
            JUDGE_PROMPT.format(
                criteria=turn.expect.judge_criteria,
                sender=turn.sender,
                text=turn.text,
                reply=outcome.reply,
            )
        )
        scores.append(grade.score)
        if grade.score < 1:
            failures.append(f"{turn.text!r}: {grade.reasoning}")
    return EvalResult(
        key="llm_judge",
        score=sum(scores) / len(scores),
        passed=sum(score >= 1 for score in scores),
        total=len(scores),
        failures=failures,
    )
