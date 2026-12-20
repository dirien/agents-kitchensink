"""Deploy the webhook to a Daytona sandbox.

Run from the ``persistent-agent`` directory, with ``DAYTONA_API_KEY`` set:

    uv run --with daytona python deploy/daytona_deploy.py deploy
    uv run --with daytona python deploy/daytona_deploy.py url <sandbox-id>
    uv run --with daytona python deploy/daytona_deploy.py delete <sandbox-id>

``deploy`` builds an image from this project, creates a persistent sandbox,
starts ``persistent-agent serve`` inside it, waits for ``/healthz``, and
prints the preview URL, the preview token, and a smoke test command.

The sandbox is persistent, so the SQLite thread state, memory files, and
traces under ``/data`` survive pause and resume. It pauses after
``--pause-after`` seconds and wakes on the next authenticated preview request.

Written against the Daytona Python SDK 2.x (``daytona.v2``).
"""

from __future__ import annotations

import argparse
import os
import secrets
import shlex
import sys
import time
from pathlib import Path

from daytona import Daytona
from daytona.v2 import ImageBuilder

PROJECT = Path(__file__).resolve().parents[1]
BASE_IMAGE = "ghcr.io/astral-sh/uv:python3.11-bookworm-slim"
PORT = 8000
NAME = "persistent-agent"

# Local variables forwarded into the sandbox when they are set.
FORWARDED_ENV = (
    "PERSISTENT_AGENT_MODEL",
    "PERSISTENT_AGENT_JUDGE_MODEL",
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "LANGSMITH_API_KEY",
    "LANGSMITH_PROJECT",
    "LANGSMITH_TRACING",
)

HEALTH_CHECK = (
    'python -c "import urllib.request; '
    f"urllib.request.urlopen('http://127.0.0.1:{PORT}/healthz', timeout=2)\""
)


def image() -> ImageBuilder:
    """Same layout as the Dockerfile, without .venv, .data, or .env."""
    return (
        ImageBuilder.from_registry(BASE_IMAGE)
        .env({"UV_LINK_MODE": "copy", "UV_COMPILE_BYTECODE": "1", "PYTHONUNBUFFERED": "1"})
        .workdir("/app")
        .add_local_file(PROJECT / "pyproject.toml", "/app/pyproject.toml")
        .add_local_file(PROJECT / "uv.lock", "/app/uv.lock")
        .add_local_file(PROJECT / "README.md", "/app/README.md")
        .add_local_dir(PROJECT / "src", "/app/src")
        .add_local_dir(PROJECT / "evals", "/app/evals")
        .run_commands("uv sync --frozen --no-dev")
        .env("PATH", "/app/.venv/bin:/usr/local/bin:/usr/bin:/bin")
    )


def deploy(args: argparse.Namespace) -> int:
    secret = os.environ.get("PERSISTENT_AGENT_WEBHOOK_SECRET") or secrets.token_urlsafe(24)
    env = {name: os.environ[name] for name in FORWARDED_ENV if os.environ.get(name)}
    env |= {"PERSISTENT_AGENT_HOME": "/data", "PERSISTENT_AGENT_WEBHOOK_SECRET": secret}

    with Daytona() as client:
        print("Building the image and creating the sandbox (the first build takes a few minutes)")
        sandbox = client.v2.create_from_build(
            image(),
            name=args.name,
            env=env,
            persistent=True,
            lifecycle_policy={
                "timeout_seconds": args.pause_after,
                "on_timeout": "pause",
                "wake_on_request": True,
            },
            build_timeout=1800,
            wait_seconds=300,
        )
        print(f"Sandbox {sandbox.id} is {sandbox.state}")

        sandbox.process.start(
            f"persistent-agent serve --host 0.0.0.0 --port {PORT}",
            name="webhook",
            cwd="/app",
        )
        deadline = time.monotonic() + 120
        while sandbox.exec(HEALTH_CHECK).exit_code != 0:
            if time.monotonic() > deadline:
                print("The webhook did not become healthy within 120 seconds.", file=sys.stderr)
                return 1
            time.sleep(2)

        _print_access(sandbox, secret)
    return 0


def _print_access(sandbox, secret: str | None) -> None:
    link = sandbox.ports.preview_link(PORT)
    print()
    print(f"Sandbox id:    {sandbox.id}")
    print(f"Webhook URL:   {link.url}")
    print(f"Preview token: {link.token or '(public endpoint, none needed)'}")
    if secret:
        print(f"Webhook secret: {secret}")
    smoke = ["python", "deploy/smoke_test.py", "--url", link.url]
    if link.token:
        smoke += ["--header", f"x-daytona-preview-token: {link.token}"]
    if secret:
        smoke += ["--secret", secret]
    print()
    print("Smoke test:")
    print("  " + shlex.join(smoke))


def url(args: argparse.Namespace) -> int:
    with Daytona() as client:
        sandbox = client.v2.get(args.sandbox_id)
        _print_access(sandbox, None)
    print("  (add --secret with the webhook secret printed by deploy)")
    return 0


def delete(args: argparse.Namespace) -> int:
    with Daytona() as client:
        client.v2.delete(args.sandbox_id)
    print(f"Deleted sandbox {args.sandbox_id} and its data.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("deploy", help="Build, create, and start the webhook.")
    create.add_argument("--name", default=NAME, help="Sandbox display name.")
    create.add_argument(
        "--pause-after", type=int, default=3600, help="Seconds until the sandbox pauses."
    )
    create.set_defaults(handler=deploy)
    show = commands.add_parser("url", help="Print a fresh preview URL and token.")
    show.add_argument("sandbox_id")
    show.set_defaults(handler=url)
    remove = commands.add_parser("delete", help="Delete the sandbox and all its data.")
    remove.add_argument("sandbox_id")
    remove.set_defaults(handler=delete)
    args = parser.parse_args(argv)
    if not os.environ.get("DAYTONA_API_KEY"):
        parser.error("set DAYTONA_API_KEY first (Daytona dashboard, API Keys)")
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
