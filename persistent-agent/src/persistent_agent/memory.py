"""File-based memory with three scopes.

Virtual paths, as the agent sees them:

- ``/memory/org/``: organization memory. Read-only for the agent.
- ``/memory/agent/``: the agent's own memory. Shared by everyone it talks to.
- ``/memory/user/``: the current sender's private memory. It is mounted only
  in a direct thread, and it points to that sender's own folder.

On disk, under ``<data_dir>/memory/``: ``org/``, ``agent/``, ``users/<id>/``.
"""

from __future__ import annotations

from collections.abc import Callable
from importlib import resources
from pathlib import Path
from typing import Any

from deepagents import FilesystemPermission
from deepagents.backends import CompositeBackend, FilesystemBackend, StateBackend
from deepagents.backends.protocol import (
    BackendProtocol,
    DeleteResult,
    EditResult,
    FileDownloadResponse,
    FileUploadResponse,
    GlobResult,
    GrepResult,
    LsResult,
    ReadResult,
    WriteResult,
)
from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.messages import SystemMessage

from persistent_agent.context import AgentContext, current_context, validate_user_id

ORG_PREFIX = "/memory/org/"
AGENT_PREFIX = "/memory/agent/"
USER_PREFIX = "/memory/user/"
MEMORY_FILE = "AGENTS.md"

READ_ONLY_ERROR = "Organization memory is read-only."
UNMOUNTED_ERROR = (
    "/memory/user/ is not mounted. Private user memory is only available "
    "in a direct thread with its owner."
)


class MemoryLayout:
    """Folders on disk that back each memory scope."""

    def __init__(self, root: Path) -> None:
        self.root = root

    @property
    def org_dir(self) -> Path:
        return self.root / "org"

    @property
    def agent_dir(self) -> Path:
        return self.root / "agent"

    @property
    def users_dir(self) -> Path:
        return self.root / "users"

    def user_dir(self, user_id: str) -> Path:
        return self.users_dir / validate_user_id(user_id)

    def ensure(self) -> None:
        """Create the folders and copy seed files that do not exist yet."""
        seed = resources.files("persistent_agent") / "seed"
        for scope, target in (("org", self.org_dir), ("agent", self.agent_dir)):
            target.mkdir(parents=True, exist_ok=True)
            destination = target / MEMORY_FILE
            if not destination.exists():
                destination.write_text((seed / scope / MEMORY_FILE).read_text(), encoding="utf-8")
        self.users_dir.mkdir(parents=True, exist_ok=True)


class ReadOnlyFilesystemBackend(FilesystemBackend):
    """A filesystem backend that refuses every write."""

    def write(self, file_path: str, content: str) -> WriteResult:
        return WriteResult(error=READ_ONLY_ERROR)

    def edit(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ) -> EditResult:
        return EditResult(error=READ_ONLY_ERROR)

    def delete(self, file_path: str) -> DeleteResult:
        return DeleteResult(error=READ_ONLY_ERROR)

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        return [FileUploadResponse(path=path, error="permission_denied") for path, _ in files]


class SenderScopedBackend(BackendProtocol):
    """Routes ``/memory/user/`` to the folder of the current sender.

    The backend reads the sender from the LangGraph runtime context of the
    running graph. With no direct-thread sender, nothing is mounted and every
    call returns an error. One user can never reach another user's folder.
    """

    def __init__(
        self,
        layout: MemoryLayout,
        context_getter: Callable[[], AgentContext | None] = current_context,
    ) -> None:
        self._layout = layout
        self._context_getter = context_getter

    def _mounted(self) -> FilesystemBackend | None:
        context = self._context_getter()
        if context is None or not context.is_direct:
            return None
        folder = self._layout.user_dir(context.sender_id)
        folder.mkdir(parents=True, exist_ok=True)
        return FilesystemBackend(root_dir=folder, virtual_mode=True)

    def ls(self, path: str) -> LsResult:
        backend = self._mounted()
        return backend.ls(path) if backend else LsResult(error=UNMOUNTED_ERROR)

    def read(self, file_path: str, offset: int = 0, limit: int = 2000) -> ReadResult:
        backend = self._mounted()
        if backend is None:
            return ReadResult(error=UNMOUNTED_ERROR)
        return backend.read(file_path, offset, limit)

    def grep(
        self,
        pattern: str,
        path: str | None = None,
        glob: str | None = None,
        *,
        max_count: int | None = None,
        ignore_case: bool = False,
    ) -> GrepResult:
        backend = self._mounted()
        if backend is None:
            return GrepResult(error=UNMOUNTED_ERROR)
        return backend.grep(pattern, path, glob, max_count=max_count, ignore_case=ignore_case)

    def glob(self, pattern: str, path: str | None = None) -> GlobResult:
        backend = self._mounted()
        return backend.glob(pattern, path) if backend else GlobResult(error=UNMOUNTED_ERROR)

    def write(self, file_path: str, content: str) -> WriteResult:
        backend = self._mounted()
        return backend.write(file_path, content) if backend else WriteResult(error=UNMOUNTED_ERROR)

    def edit(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ) -> EditResult:
        backend = self._mounted()
        if backend is None:
            return EditResult(error=UNMOUNTED_ERROR)
        return backend.edit(file_path, old_string, new_string, replace_all)

    def delete(self, file_path: str) -> DeleteResult:
        backend = self._mounted()
        return backend.delete(file_path) if backend else DeleteResult(error=UNMOUNTED_ERROR)

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        backend = self._mounted()
        if backend is None:
            return [FileUploadResponse(path=path, error="permission_denied") for path, _ in files]
        return backend.upload_files(files)

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        backend = self._mounted()
        if backend is None:
            return [FileDownloadResponse(path=path, error="permission_denied") for path in paths]
        return backend.download_files(paths)


def build_backend(layout: MemoryLayout) -> CompositeBackend:
    """Mount the memory scopes. Other paths are scratch files in thread state."""
    return CompositeBackend(
        default=StateBackend(),
        routes={
            ORG_PREFIX: ReadOnlyFilesystemBackend(root_dir=layout.org_dir, virtual_mode=True),
            AGENT_PREFIX: FilesystemBackend(root_dir=layout.agent_dir, virtual_mode=True),
            USER_PREFIX: SenderScopedBackend(layout),
        },
    )


def memory_permissions() -> list[FilesystemPermission]:
    """Tool-level rules. The backend also refuses org writes on its own."""
    return [
        FilesystemPermission(operations=["write"], paths=[f"{ORG_PREFIX}**"], mode="deny"),
    ]


class ScopedMemoryMiddleware(AgentMiddleware):
    """Injects org, agent, and the sender's own memory into the system prompt.

    The deepagents ``MemoryMiddleware`` caches memory in thread state. In a
    shared thread that cache would carry one user's private memory into
    another user's run. This middleware reads memory on every model call
    instead and keeps nothing in state.
    """

    def __init__(self, backend: BackendProtocol) -> None:
        super().__init__()
        self._backend = backend

    def _load(self, context: AgentContext | None) -> str:
        sources: list[tuple[str, str, str]] = [
            ("org_memory", f"{ORG_PREFIX}{MEMORY_FILE}", "read-only"),
            ("agent_memory", f"{AGENT_PREFIX}{MEMORY_FILE}", "shared, editable"),
        ]
        if context is not None and context.is_direct:
            sources.append(("user_memory", f"{USER_PREFIX}{MEMORY_FILE}", "private, editable"))

        responses = self._backend.download_files([path for _, path, _ in sources])
        sections = []
        for (tag, path, access), response in zip(sources, responses, strict=True):
            content = response.content.decode("utf-8").strip() if response.content else ""
            owner = f' owner="{context.sender_id}"' if tag == "user_memory" and context else ""
            sections.append(f'<{tag} path="{path}" access="{access}"{owner}>\n{content}\n</{tag}>')
        return "# Memory\n\n" + "\n\n".join(sections)

    def _with_memory(self, request: ModelRequest) -> ModelRequest:
        context = request.runtime.context if request.runtime else None
        memory = self._load(context if isinstance(context, AgentContext) else None)
        base = request.system_message.text if request.system_message else ""
        prompt = f"{base}\n\n{memory}" if base else memory
        return request.override(system_message=SystemMessage(content=prompt))

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> Any:
        return handler(self._with_memory(request))

    async def awrap_model_call(self, request: ModelRequest, handler: Any) -> Any:
        return await handler(self._with_memory(request))
