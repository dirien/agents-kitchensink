"""Deploy the webhook to Modal.

From the ``persistent-agent`` directory, after ``modal setup`` and creating the
``persistent-agent`` secret (see DEPLOY.md):

    uv run --with modal modal serve deploy/modal_app.py    # temporary dev URL
    uv run --with modal modal deploy deploy/modal_app.py   # stable URL

State lives on a Modal Volume mounted at ``/data``. SQLite needs one writer,
so the app runs in at most one container, and the volume is committed after
every request that can write state.
"""

from __future__ import annotations

from pathlib import Path

import modal

PROJECT = Path(__file__).resolve().parents[1]
DATA_DIR = "/data"

app = modal.App("persistent-agent")
volume = modal.Volume.from_name("persistent-agent-data", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_sync(str(PROJECT), extra_options="--no-dev")
    .env({"PERSISTENT_AGENT_HOME": DATA_DIR, "PYTHONUNBUFFERED": "1"})
    # The package, including its seed memory files. /root is on sys.path.
    .add_local_dir(
        PROJECT / "src" / "persistent_agent",
        "/root/persistent_agent",
        ignore=["**/__pycache__/**"],
    )
)


@app.function(
    image=image,
    volumes={DATA_DIR: volume},
    secrets=[modal.Secret.from_name("persistent-agent")],
    max_containers=1,
    scaledown_window=600,
    timeout=600,
)
@modal.concurrent(max_inputs=8)
@modal.asgi_app()
def web():
    from persistent_agent.webhook import create_app

    api = create_app()

    @api.middleware("http")
    async def commit_volume(request, call_next):
        response = await call_next(request)
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            await volume.commit.aio()
        return response

    return api
