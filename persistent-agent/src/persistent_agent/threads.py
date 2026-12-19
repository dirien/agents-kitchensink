"""Thread registry: which threads exist, their type, and their owner.

Messages are not stored here. They live in LangGraph checkpoints in the same
SQLite file, so every surface reads the same history.
"""

from __future__ import annotations

import re
import sqlite3
import threading
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from persistent_agent.context import ThreadType, validate_user_id

_THREAD_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")


class ThreadNotFoundError(KeyError):
    pass


class ThreadExistsError(ValueError):
    pass


@dataclass(frozen=True)
class ThreadInfo:
    id: str
    type: ThreadType
    owner: str | None
    title: str | None
    created_at: str


class ThreadRegistry:
    def __init__(self, database: Path) -> None:
        self._conn = sqlite3.connect(database, check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock, self._conn:
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS threads ("
                " id TEXT PRIMARY KEY, type TEXT NOT NULL, owner TEXT,"
                " title TEXT, created_at TEXT NOT NULL)"
            )

    def create(
        self,
        thread_type: ThreadType,
        owner: str | None = None,
        title: str | None = None,
        thread_id: str | None = None,
    ) -> ThreadInfo:
        if thread_type is ThreadType.DIRECT and not owner:
            raise ValueError("A direct thread needs an owner.")
        if owner:
            validate_user_id(owner)
        thread_id = thread_id or uuid.uuid4().hex[:12]
        if not _THREAD_ID.fullmatch(thread_id):
            raise ValueError(f"Invalid thread id {thread_id!r}.")
        info = ThreadInfo(thread_id, thread_type, owner, title, datetime.now(UTC).isoformat())
        try:
            with self._lock, self._conn:
                self._conn.execute(
                    "INSERT INTO threads (id, type, owner, title, created_at) VALUES (?,?,?,?,?)",
                    (info.id, info.type.value, info.owner, info.title, info.created_at),
                )
        except sqlite3.IntegrityError as error:
            raise ThreadExistsError(f"Thread {thread_id!r} already exists.") from error
        return info

    def get(self, thread_id: str) -> ThreadInfo:
        with self._lock:
            row = self._conn.execute(
                "SELECT id, type, owner, title, created_at FROM threads WHERE id = ?",
                (thread_id,),
            ).fetchone()
        if row is None:
            raise ThreadNotFoundError(thread_id)
        return _info(row)

    def list(self) -> list[ThreadInfo]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, type, owner, title, created_at FROM threads ORDER BY created_at"
            ).fetchall()
        return [_info(row) for row in rows]

    def close(self) -> None:
        self._conn.close()


def _info(row: tuple) -> ThreadInfo:
    return ThreadInfo(row[0], ThreadType(row[1]), row[2], row[3], row[4])
