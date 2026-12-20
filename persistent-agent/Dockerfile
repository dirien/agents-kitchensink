# Container image for the webhook surface. Works on any container runtime:
# Docker, Daytona, Modal (see deploy/), or a serverless container platform.
FROM ghcr.io/astral-sh/uv:python3.11-bookworm-slim

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    PERSISTENT_AGENT_HOME=/data

WORKDIR /app

# Dependencies first, so code changes do not reinstall them.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY README.md ./
COPY src ./src
COPY evals ./evals
RUN uv sync --frozen --no-dev

ENV PATH="/app/.venv/bin:$PATH"

# Thread state (SQLite), memory files, and traces. Mount a volume here.
VOLUME ["/data"]
EXPOSE 8000

CMD ["persistent-agent", "serve", "--host", "0.0.0.0", "--port", "8000"]
