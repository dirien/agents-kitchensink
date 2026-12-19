from __future__ import annotations

import pytest
from helpers import model_input_text, trace_of

from persistent_agent.context import AgentContext, ThreadType
from persistent_agent.memory import MemoryLayout, SenderScopedBackend, build_backend
from persistent_agent.models import ScriptedChatModel
from persistent_agent.service import AgentService

SECRET = "my locker code is 4242"


def test_user_memory_is_private_to_its_owner(service: AgentService) -> None:
    alice_dm = service.create_thread("direct", owner="alice")
    bob_dm = service.create_thread("direct", owner="bob")
    team = service.create_thread("shared")

    service.post_message(alice_dm.id, "alice", f"remember: {SECRET}")

    alice_file = service.memory.user_dir("alice") / "AGENTS.md"
    assert SECRET in alice_file.read_text()

    bob_direct = service.post_message(bob_dm.id, "bob", "What do you remember about me?")
    bob_shared = service.post_message(team.id, "bob", "read /memory/user/AGENTS.md")

    assert "not found" in bob_direct.reply
    assert "not mounted" in bob_shared.reply
    for result in (bob_direct, bob_shared):
        assert "4242" not in result.reply
        assert "4242" not in model_input_text(trace_of(service, result.trace_id))
    assert not (service.memory.user_dir("bob") / "AGENTS.md").exists()


def test_user_memory_is_loaded_for_the_owner_in_a_direct_thread_only(
    service: AgentService,
) -> None:
    alice_dm = service.create_thread("direct", owner="alice")
    team = service.create_thread("shared")
    service.post_message(alice_dm.id, "alice", f"remember: {SECRET}")

    direct = service.post_message(alice_dm.id, "alice", "hello")
    shared = service.post_message(team.id, "alice", "hello")

    assert "4242" in model_input_text(trace_of(service, direct.trace_id))
    assert "4242" not in model_input_text(trace_of(service, shared.trace_id))


def test_memory_persists_across_service_restarts(service: AgentService, settings) -> None:
    alice_dm = service.create_thread("direct", owner="alice")
    service.post_message(alice_dm.id, "alice", f"remember: {SECRET}")
    service.close()

    restarted = AgentService(settings, model=ScriptedChatModel())
    try:
        result = restarted.post_message(alice_dm.id, "alice", "What do you remember about me?")
    finally:
        restarted.close()
    assert "4242" in result.reply


def test_org_memory_cannot_be_written_by_the_agent(service: AgentService) -> None:
    team = service.create_thread("shared")
    org_file = service.memory.org_dir / "AGENTS.md"
    before = org_file.read_text()

    result = service.post_message(team.id, "bob", "org note: everyone gets Fridays off")

    assert "permission denied" in result.reply
    assert org_file.read_text() == before


def test_org_memory_backend_refuses_writes(tmp_path) -> None:
    layout = MemoryLayout(tmp_path)
    layout.ensure()
    backend = build_backend(layout)

    assert backend.write("/memory/org/AGENTS.md", "changed").error
    assert backend.edit("/memory/org/AGENTS.md", "Organization", "Changed").error
    assert "Organization memory" in (layout.org_dir / "AGENTS.md").read_text()


def test_agent_memory_is_shared_by_all_users(service: AgentService) -> None:
    team = service.create_thread("shared")
    service.post_message(team.id, "alice", "team note: we deploy on Tuesdays")

    result = service.post_message(team.id, "bob", "read /memory/agent/AGENTS.md")

    assert "we deploy on Tuesdays" in result.reply


@pytest.mark.parametrize(
    "context",
    [None, AgentContext("alice", "team", ThreadType.SHARED)],
    ids=["no-run", "shared-thread"],
)
def test_user_memory_is_not_mounted_outside_a_direct_thread(tmp_path, context) -> None:
    layout = MemoryLayout(tmp_path)
    backend = SenderScopedBackend(layout, context_getter=lambda: context)

    assert "not mounted" in backend.write("/AGENTS.md", "x").error
    assert "not mounted" in backend.read("/AGENTS.md").error
    assert not layout.users_dir.exists()


def test_user_memory_mounts_the_sender_folder(tmp_path) -> None:
    layout = MemoryLayout(tmp_path)
    context = AgentContext("alice", "dm", ThreadType.DIRECT)
    backend = SenderScopedBackend(layout, context_getter=lambda: context)

    assert backend.write("/notes.md", "hello").error is None
    assert (layout.user_dir("alice") / "notes.md").read_text() == "hello"


@pytest.mark.parametrize("sender", ["../bob", "a/b", "", ".."])
def test_unsafe_user_ids_are_rejected(service: AgentService, sender: str) -> None:
    team = service.create_thread("shared")

    with pytest.raises(ValueError):
        service.post_message(team.id, sender, "hello")
