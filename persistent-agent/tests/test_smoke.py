"""Run the deploy smoke test against a real HTTP server on a free port."""

from __future__ import annotations

import importlib.util
import socket
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import pytest
import uvicorn

from persistent_agent.config import Settings
from persistent_agent.models import ScriptedChatModel
from persistent_agent.service import AgentService
from persistent_agent.webhook import create_app

SMOKE_SCRIPT = Path(__file__).resolve().parents[1] / "deploy" / "smoke_test.py"
SECRET = "smoke-secret"


def _load_smoke() -> ModuleType:
    spec = importlib.util.spec_from_file_location("smoke_test", SMOKE_SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def server_url(settings: Settings) -> Iterator[str]:
    service = AgentService(
        Settings(data_dir=settings.data_dir, webhook_secret=SECRET), model=ScriptedChatModel()
    )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = uvicorn.Server(
        uvicorn.Config(create_app(service), host="127.0.0.1", port=port, log_level="warning")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline, "server did not start"
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=10)
    service.close()


def test_smoke_test_passes_against_a_running_server(server_url: str) -> None:
    smoke = _load_smoke()
    lines: list[str] = []

    passed = smoke.run(smoke.Client(server_url, SECRET), log=lines.append)

    assert passed, "\n".join(lines)
    assert lines[-1] == "10/10 checks passed"


def test_smoke_test_reports_a_wrong_secret(server_url: str) -> None:
    smoke = _load_smoke()
    lines: list[str] = []

    assert not smoke.run(smoke.Client(server_url, "wrong"), log=lines.append)
    assert any(line.startswith("FAIL  create shared and direct threads") for line in lines)
