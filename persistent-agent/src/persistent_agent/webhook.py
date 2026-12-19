"""HTTP webhook surface.

A chat platform, a script, or another service posts messages here. The app
only translates HTTP to ``AgentService`` calls. It keeps no state.
"""

from __future__ import annotations

import hmac
from dataclasses import asdict
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from persistent_agent.config import Settings
from persistent_agent.context import ThreadType
from persistent_agent.service import AgentService
from persistent_agent.threads import ThreadExistsError, ThreadInfo, ThreadNotFoundError
from persistent_agent.tracing import TraceNotFoundError

SURFACE = "webhook"


class CreateThread(BaseModel):
    type: ThreadType = ThreadType.SHARED
    owner: str | None = None
    title: str | None = None
    thread_id: str | None = Field(default=None, description="Optional id, e.g. a channel id.")


class PostMessage(BaseModel):
    sender_id: str
    text: str


class AddFeedback(BaseModel):
    key: str
    score: float | None = None
    comment: str | None = None


def _thread(info: ThreadInfo) -> dict:
    return {**asdict(info), "type": info.type.value}


def create_app(service: AgentService | None = None) -> FastAPI:
    service = service or AgentService(Settings.from_env())
    secret = service.settings.webhook_secret
    app = FastAPI(title="Persistent agent webhook")

    def verify(x_webhook_secret: Annotated[str | None, Header()] = None) -> None:
        if secret and not hmac.compare_digest(x_webhook_secret or "", secret):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid webhook secret.")

    errors = {
        ThreadNotFoundError: status.HTTP_404_NOT_FOUND,
        TraceNotFoundError: status.HTTP_404_NOT_FOUND,
        ThreadExistsError: status.HTTP_409_CONFLICT,
        PermissionError: status.HTTP_403_FORBIDDEN,
        ValueError: status.HTTP_422_UNPROCESSABLE_CONTENT,
    }
    for error_type, code in errors.items():

        def handler(_: Request, exc: Exception, code: int = code) -> JSONResponse:
            detail = exc.args[0] if exc.args else str(exc)
            return JSONResponse({"detail": str(detail)}, status_code=code)

        app.add_exception_handler(error_type, handler)

    guarded = [Depends(verify)]

    @app.get("/healthz")
    def health() -> dict:
        return {"status": "ok", "langsmith": service.langsmith}

    @app.post("/threads", status_code=status.HTTP_201_CREATED, dependencies=guarded)
    def create_thread(body: CreateThread) -> dict:
        return _thread(service.create_thread(body.type, body.owner, body.title, body.thread_id))

    @app.get("/threads", dependencies=guarded)
    def list_threads() -> list[dict]:
        return [_thread(info) for info in service.list_threads()]

    @app.get("/threads/{thread_id}", dependencies=guarded)
    def get_thread(thread_id: str) -> dict:
        info = service.get_thread(thread_id)
        messages = [asdict(m) for m in service.history(thread_id)]
        return {"thread": _thread(info), "messages": messages}

    @app.post("/threads/{thread_id}/messages", dependencies=guarded)
    def post_message(thread_id: str, body: PostMessage) -> dict:
        return asdict(service.post_message(thread_id, body.sender_id, body.text, SURFACE))

    @app.get("/traces/{trace_id}", dependencies=guarded)
    def get_trace(trace_id: str) -> dict:
        trace = service.traces.load(trace_id)
        return {
            "trace_id": trace.trace_id,
            "root": asdict(trace.root) if trace.root else None,
            "steps": [asdict(step) for step in service.traces.trajectory(trace_id)],
            "feedback": [asdict(item) for item in trace.feedback],
        }

    @app.post("/traces/{trace_id}/feedback", dependencies=guarded)
    def add_feedback(trace_id: str, body: AddFeedback) -> dict:
        feedback = service.traces.add_feedback(
            trace_id, body.key, body.score, body.comment, source=SURFACE
        )
        return asdict(feedback)

    return app
