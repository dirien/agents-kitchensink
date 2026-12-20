"""End-to-end smoke test for a deployed persistent agent webhook.

Uses only the Python standard library, so it runs from any machine:

    python deploy/smoke_test.py --url https://my-agent.example.com --secret "$SECRET"

Extra headers (for example a Daytona preview token) go through ``--header``:

    python deploy/smoke_test.py --url "$URL" --header "x-daytona-preview-token: $TOKEN"

Permission checks read the trace of each run, not the wording of the reply,
so they hold for the scripted model and for a real model. Every run uses new
thread ids, so the test can run again against the same deployment.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


class SmokeError(AssertionError):
    pass


@dataclass
class Client:
    base_url: str
    secret: str | None = None
    headers: dict[str, str] = field(default_factory=dict)
    timeout: float = 120.0

    def request(
        self, method: str, path: str, body: Any = None, *, auth: bool = True
    ) -> tuple[int, Any]:
        headers = {"content-type": "application/json", **self.headers}
        if auth and self.secret:
            headers["x-webhook-secret"] = self.secret
        data = None if body is None else json.dumps(body).encode()
        url = self.base_url.rstrip("/") + path
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as response:
                status, raw = response.status, response.read()
        except urllib.error.HTTPError as error:
            status, raw = error.code, error.read()
        try:
            return status, json.loads(raw) if raw else None
        except json.JSONDecodeError:
            return status, raw.decode(errors="replace")

    def ok(self, method: str, path: str, body: Any = None, expect: int = 200) -> Any:
        status, payload = self.request(method, path, body)
        if status != expect:
            raise SmokeError(f"{method} {path}: expected {expect}, got {status}: {payload}")
        return payload


def _tools_called(client: Client, trace_id: str) -> list[str]:
    trace = client.ok("GET", f"/traces/{trace_id}")
    return [step["name"] for step in trace["steps"] if step["kind"] == "tool"]


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise SmokeError(message)


def run(client: Client, log: Callable[[str], None] = print) -> bool:
    """Run every check. Return True when all pass."""
    run_id = uuid.uuid4().hex[:8]
    team, dm = f"smoke-team-{run_id}", f"smoke-alice-{run_id}"
    marker = f"smoke-{run_id}"
    state: dict[str, Any] = {}

    def health() -> None:
        health = client.ok("GET", "/healthz")
        _check(health.get("status") == "ok", f"unexpected health payload: {health}")

    def secret_enforced() -> None:
        if not client.secret:
            log("      (no --secret given, skipped)")
            return
        status, _ = client.request("GET", "/threads", auth=False)
        _check(status == 401, f"request without secret returned {status}, expected 401")

    def create_threads() -> None:
        client.ok("POST", "/threads", {"type": "shared", "thread_id": team, "title": "Smoke"}, 201)
        client.ok("POST", "/threads", {"type": "direct", "owner": "alice", "thread_id": dm}, 201)
        ids = {t["id"] for t in client.ok("GET", "/threads")}
        _check({team, dm} <= ids, "new threads are missing from GET /threads")

    def shared_tool() -> None:
        result = client.ok(
            "POST", f"/threads/{team}/messages", {"sender_id": "bob", "text": "weather in Lisbon"}
        )
        _check(bool(result["reply"].strip()), "empty reply")
        _check("get_weather" in _tools_called(client, result["trace_id"]), "get_weather not used")
        state["trace_id"] = result["trace_id"]

    def personal_tool_hidden_in_shared() -> None:
        text = "what is on my calendar today?"
        result = client.ok(
            "POST", f"/threads/{team}/messages", {"sender_id": "alice", "text": text}
        )
        tools = _tools_called(client, result["trace_id"])
        _check("read_my_calendar" not in tools, f"personal tool ran in shared thread: {tools}")
        _check("Design review" not in result["reply"], "calendar data leaked into shared thread")

    def personal_tool_in_direct() -> None:
        text = "what is on my calendar today?"
        result = client.ok("POST", f"/threads/{dm}/messages", {"sender_id": "alice", "text": text})
        tools = _tools_called(client, result["trace_id"])
        _check("read_my_calendar" in tools, f"personal tool not used in direct thread: {tools}")

    def direct_thread_owner_only() -> None:
        status, _ = client.request(
            "POST", f"/threads/{dm}/messages", {"sender_id": "bob", "text": "hi"}
        )
        _check(status == 403, f"bob posted in alice's direct thread: status {status}")

    def user_memory() -> None:
        client.ok(
            "POST",
            f"/threads/{dm}/messages",
            {"sender_id": "alice", "text": f"remember: my smoke test code is {marker}"},
        )
        result = client.ok(
            "POST",
            f"/threads/{dm}/messages",
            {"sender_id": "alice", "text": "what do you remember about me?"},
        )
        _check(marker in result["reply"], f"memory reply lacks {marker}: {result['reply']!r}")

    def history() -> None:
        thread = client.ok("GET", f"/threads/{team}")
        users = [m for m in thread["messages"] if m["role"] == "user"]
        senders = [(m["author"], m["surface"]) for m in users]
        _check(senders == [("bob", "webhook"), ("alice", "webhook")], f"history: {senders}")

    def feedback() -> None:
        trace_id = state["trace_id"]
        client.ok("POST", f"/traces/{trace_id}/feedback", {"key": "smoke", "score": 1})
        keys = [item["key"] for item in client.ok("GET", f"/traces/{trace_id}")["feedback"]]
        _check("smoke" in keys, f"feedback not stored: {keys}")

    checks = [
        ("health", health),
        ("webhook secret enforced", secret_enforced),
        ("create shared and direct threads", create_threads),
        ("shared tool in shared thread", shared_tool),
        ("personal tool hidden in shared thread", personal_tool_hidden_in_shared),
        ("personal tool allowed in direct thread", personal_tool_in_direct),
        ("only the owner posts in a direct thread", direct_thread_owner_only),
        ("private user memory round trip", user_memory),
        ("thread history keeps sender and surface", history),
        ("trace feedback", feedback),
    ]
    failed = 0
    for name, check in checks:
        try:
            check()
            log(f"PASS  {name}")
        except (SmokeError, KeyError, OSError) as error:
            failed += 1
            log(f"FAIL  {name}: {error}")
    log(f"{len(checks) - failed}/{len(checks)} checks passed")
    return failed == 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default=os.environ.get("AGENT_URL", "http://127.0.0.1:8000"))
    parser.add_argument(
        "--secret",
        default=os.environ.get("PERSISTENT_AGENT_WEBHOOK_SECRET"),
        help="Webhook secret. Defaults to PERSISTENT_AGENT_WEBHOOK_SECRET.",
    )
    parser.add_argument(
        "--header", action="append", default=[], help="Extra header 'Name: value'. Repeatable."
    )
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args(argv)

    headers = {}
    for item in args.header:
        name, sep, value = item.partition(":")
        if not sep:
            parser.error(f"--header needs 'Name: value', got {item!r}")
        headers[name.strip()] = value.strip()

    client = Client(args.url, args.secret or None, headers, args.timeout)
    return 0 if run(client) else 1


if __name__ == "__main__":
    sys.exit(main())
