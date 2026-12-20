"""Runtime settings, read from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_MODEL = "scripted"
DEFAULT_LANGSMITH_PROJECT = "persistent-agent"


@dataclass(frozen=True)
class Settings:
    """Where the agent keeps its state and which model it uses.

    Everything the agent persists lives under ``data_dir``:

    - ``state.sqlite``: LangGraph checkpoints and the thread registry.
    - ``memory/``: org, agent, and per-user Markdown memory.
    - ``traces/``: one JSONL file per trace.
    """

    data_dir: Path
    model: str = DEFAULT_MODEL
    webhook_secret: str | None = None
    langsmith_project: str = DEFAULT_LANGSMITH_PROJECT

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            data_dir=Path(os.environ.get("PERSISTENT_AGENT_HOME", ".data")).resolve(),
            model=os.environ.get("PERSISTENT_AGENT_MODEL", DEFAULT_MODEL),
            webhook_secret=os.environ.get("PERSISTENT_AGENT_WEBHOOK_SECRET") or None,
            langsmith_project=os.environ.get("LANGSMITH_PROJECT", DEFAULT_LANGSMITH_PROJECT),
        )

    @property
    def database_path(self) -> Path:
        return self.data_dir / "state.sqlite"

    @property
    def memory_dir(self) -> Path:
        return self.data_dir / "memory"

    @property
    def traces_dir(self) -> Path:
        return self.data_dir / "traces"
