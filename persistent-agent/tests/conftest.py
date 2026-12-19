from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from persistent_agent.config import Settings
from persistent_agent.models import ScriptedChatModel
from persistent_agent.service import AgentService

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_DIR / "evals" / "dataset"

eval_report_key = pytest.StashKey[str]()


@pytest.fixture(autouse=True)
def offline_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests never send traces to LangSmith. The agent always uses the scripted model."""
    for name in (
        "LANGSMITH_API_KEY",
        "LANGSMITH_TRACING",
        "LANGCHAIN_API_KEY",
        "LANGCHAIN_TRACING_V2",
        "PERSISTENT_AGENT_WEBHOOK_SECRET",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(data_dir=tmp_path / "data")


@pytest.fixture
def service(settings: Settings) -> Iterator[AgentService]:
    agent_service = AgentService(settings, model=ScriptedChatModel())
    yield agent_service
    agent_service.close()


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
    report = terminalreporter.config.stash.get(eval_report_key, None)
    if report:
        terminalreporter.section("offline eval scores")
        terminalreporter.write_line(report)
