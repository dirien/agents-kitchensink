from __future__ import annotations

from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from persistent_agent.cli import main
from persistent_agent.config import Settings
from persistent_agent.models import ScriptedChatModel
from persistent_agent.service import AgentService
from persistent_agent.webhook import create_app


@pytest.fixture
def client(service: AgentService) -> TestClient:
    return TestClient(create_app(service))


def test_webhook_message_is_visible_through_the_cli_service(
    service: AgentService, client: TestClient, capsys: pytest.CaptureFixture[str]
) -> None:
    thread = client.post("/threads", json={"type": "shared", "title": "team"}).json()

    response = client.post(
        f"/threads/{thread['id']}/messages",
        json={"sender_id": "alice", "text": "weather in Berlin"},
    )

    assert response.status_code == 200
    assert "8°C" in response.json()["reply"]

    history = service.history(thread["id"])
    assert [(m.role, m.author, m.surface) for m in history if m.role == "user"] == [
        ("user", "alice", "webhook")
    ]
    assert "8°C" in history[-1].content

    assert main(["thread", "show", thread["id"]], service=service) == 0
    printed = capsys.readouterr().out
    assert "alice via webhook: weather in Berlin" in printed
    assert "agent: Weather in Berlin" in printed


def test_cli_message_is_visible_through_the_webhook(
    service: AgentService, client: TestClient
) -> None:
    thread = service.create_thread("shared")

    assert main(["send", thread.id, "--as", "bob", "hello", "agent"], service=service) == 0

    body = client.get(f"/threads/{thread.id}").json()
    assert body["thread"]["type"] == "shared"
    assert [(m["author"], m["surface"]) for m in body["messages"] if m["role"] == "user"] == [
        ("bob", "cli")
    ]
    assert body["messages"][-1]["content"] == "Hi bob! You said: hello agent"


def test_thread_state_outlives_each_surface_process(settings: Settings) -> None:
    server = AgentService(settings, model=ScriptedChatModel())
    client = TestClient(create_app(server))
    thread = client.post("/threads", json={"type": "shared"}).json()
    client.post(f"/threads/{thread['id']}/messages", json={"sender_id": "alice", "text": "hi"})
    server.close()

    cli = AgentService(settings, model=ScriptedChatModel())
    try:
        cli.post_message(thread["id"], "bob", "hi too", surface="cli")
        history = cli.history(thread["id"])
    finally:
        cli.close()

    users = [(m.author, m.surface) for m in history if m.role == "user"]
    assert users == [("alice", "webhook"), ("bob", "cli")]


def test_webhook_maps_errors_to_status_codes(client: TestClient) -> None:
    dm = client.post("/threads", json={"type": "direct", "owner": "alice"}).json()

    assert client.get("/threads/missing").status_code == 404
    assert client.get("/traces/missing").status_code == 404
    forbidden = client.post(
        f"/threads/{dm['id']}/messages", json={"sender_id": "bob", "text": "hi"}
    )
    assert forbidden.status_code == 403
    assert client.post("/threads", json={"type": "direct"}).status_code == 422
    duplicate = client.post("/threads", json={"type": "shared", "thread_id": dm["id"]})
    assert duplicate.status_code == 409


def test_webhook_secret_is_required_when_set(settings: Settings) -> None:
    secured = AgentService(replace(settings, webhook_secret="s3cret"), model=ScriptedChatModel())
    try:
        client = TestClient(create_app(secured))
        assert client.post("/threads", json={}).status_code == 401
        wrong = client.post("/threads", json={}, headers={"X-Webhook-Secret": "nope"})
        assert wrong.status_code == 401
        ok = client.post("/threads", json={}, headers={"X-Webhook-Secret": "s3cret"})
        assert ok.status_code == 201
        assert client.get("/healthz").status_code == 200
    finally:
        secured.close()
