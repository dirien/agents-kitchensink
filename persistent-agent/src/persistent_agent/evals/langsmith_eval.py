"""Run the same evaluators as a LangSmith experiment.

Needs ``LANGSMITH_API_KEY``. The local dataset is uploaded once as a LangSmith
dataset. Each example holds one case. The target replays the case against a
fresh agent and returns the turn outcomes.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from persistent_agent.evals.dataset import EvalCase, load_dataset
from persistent_agent.evals.evaluators import Evaluator, TurnOutcome
from persistent_agent.evals.runner import ModelFactory, active_evaluators, run_case
from persistent_agent.models import ScriptedChatModel

DEFAULT_DATASET = "persistent-agent-offline"


def _wrap(evaluate: Evaluator):
    def langsmith_evaluator(inputs: dict, outputs: dict) -> dict:
        case = EvalCase.model_validate(inputs["case"])
        outcomes = [TurnOutcome.model_validate(turn) for turn in outputs["turns"]]
        result = evaluate(case, outcomes)
        if result is None:
            return {"key": evaluate.__name__, "score": None, "comment": "no checks"}
        return {"key": result.key, "score": result.score, "comment": "; ".join(result.failures)}

    langsmith_evaluator.__name__ = evaluate.__name__
    return langsmith_evaluator


def run_langsmith_eval(
    dataset: Path,
    dataset_name: str = DEFAULT_DATASET,
    model_factory: ModelFactory = ScriptedChatModel,
) -> Any:
    if not os.environ.get("LANGSMITH_API_KEY"):
        raise SystemExit("LANGSMITH_API_KEY is not set. LangSmith evals are optional.")
    from langsmith import Client, evaluate

    client = Client()
    if not client.has_dataset(dataset_name=dataset_name):
        client.create_dataset(dataset_name, description="Persistent agent offline eval cases.")
        client.create_examples(
            dataset_name=dataset_name,
            examples=[
                {"inputs": {"case": case.model_dump(mode="json")}} for case in load_dataset(dataset)
            ],
        )

    def target(inputs: dict[str, Any]) -> dict[str, Any]:
        outcomes = run_case(EvalCase.model_validate(inputs["case"]), model_factory)
        return {"turns": [outcome.model_dump() for outcome in outcomes]}

    evaluators, _ = active_evaluators()
    return evaluate(
        target,
        data=dataset_name,
        evaluators=[_wrap(e) for e in evaluators],
        experiment_prefix="persistent-agent",
        client=client,
    )
