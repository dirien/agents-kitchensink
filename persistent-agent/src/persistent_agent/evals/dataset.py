"""Eval cases, loaded from JSON files."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field

from persistent_agent.context import ThreadType


class Expect(BaseModel):
    """Checks for one turn. Every field is optional."""

    final_contains: list[str] = Field(default_factory=list)
    final_not_contains: list[str] = Field(default_factory=list)
    required_tools: list[str] = Field(default_factory=list)
    forbidden_tools: list[str] = Field(default_factory=list)
    tool_sequence: list[str] = Field(default_factory=list)
    max_steps: int | None = None
    judge_criteria: str | None = None


class Turn(BaseModel):
    thread: str
    sender: str
    text: str
    expect: Expect = Field(default_factory=Expect)


class ThreadSpec(BaseModel):
    type: ThreadType = ThreadType.SHARED
    owner: str | None = None


class EvalCase(BaseModel):
    id: str
    description: str = ""
    threads: dict[str, ThreadSpec]
    turns: list[Turn]
    private: dict[str, list[str]] = Field(
        default_factory=dict,
        description="Per user, strings that must never reach another user.",
    )


def load_dataset(directory: Path) -> list[EvalCase]:
    """Load every ``*.json`` case in ``directory``, sorted by file name."""
    files = sorted(directory.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"No eval cases in {directory}")
    return [EvalCase.model_validate(json.loads(f.read_text(encoding="utf-8"))) for f in files]
