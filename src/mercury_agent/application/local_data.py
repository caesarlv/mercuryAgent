"""本地学习环境的用户、会话和消息持久化用例。"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from mercury_agent.core.errors import ResourceConflictError, ResourceNotFoundError


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


class LocalDataService:
    """通过独立业务表管理用户、会话和消息；与 LangGraph checkpoint 共用文件。"""

    def __init__(self, database_path: Path) -> None:
        self._database_path = database_path

    async def initialize(self) -> None:
        await asyncio.to_thread(self._initialize)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self._database_path, timeout=15)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._connection() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY,
                    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    display_name TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    title TEXT NOT NULL,
                    agent_name TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS ix_conversations_user_updated
                    ON conversations(user_id, updated_at DESC);
                CREATE TABLE IF NOT EXISTS conversation_messages (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'completed',
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS ix_messages_conversation_created
                    ON conversation_messages(conversation_id, created_at);
                CREATE TABLE IF NOT EXISTS managed_skills (
                    name TEXT PRIMARY KEY,
                    version TEXT NOT NULL,
                    description TEXT NOT NULL,
                    object_key TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS agent_skill_bindings (
                    agent_name TEXT NOT NULL,
                    skill_name TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (agent_name, skill_name)
                );
                CREATE TABLE IF NOT EXISTS agent_skill_binding_sets (
                    agent_name TEXT PRIMARY KEY,
                    updated_at TEXT NOT NULL
                );
                """
            )
            binding_foreign_keys = connection.execute(
                "PRAGMA foreign_key_list(agent_skill_bindings)"
            ).fetchall()
            if binding_foreign_keys:
                # Skill 既可来自 TOS，也可来自本地 TOML；绑定表不应把来源限制为托管表。
                connection.execute("DROP TABLE agent_skill_bindings")
                connection.execute(
                    """CREATE TABLE agent_skill_bindings (
                        agent_name TEXT NOT NULL,
                        skill_name TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        PRIMARY KEY (agent_name, skill_name)
                    )"""
                )
            now = _now()
            connection.execute(
                """INSERT OR IGNORE INTO users (id, username, display_name, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?)""",
                ("local-user", "local-user", "本地学习用户", now, now),
            )

    async def upsert_managed_skill(
        self, *, name: str, version: str, description: str, object_key: str
    ) -> dict[str, Any]:
        return await asyncio.to_thread(
            self._upsert_managed_skill, name, version, description, object_key
        )

    def _upsert_managed_skill(
        self, name: str, version: str, description: str, object_key: str
    ) -> dict[str, Any]:
        now = _now()
        with self._connection() as connection:
            connection.execute(
                """INSERT INTO managed_skills VALUES (?, ?, ?, ?, ?, ?)
                   ON CONFLICT(name) DO UPDATE SET version=excluded.version,
                     description=excluded.description, object_key=excluded.object_key,
                     updated_at=excluded.updated_at""",
                (name, version, description, object_key, now, now),
            )
            row = connection.execute(
                "SELECT * FROM managed_skills WHERE name = ?", (name,)
            ).fetchone()
        return dict(row)

    async def list_managed_skills(self) -> list[dict[str, Any]]:
        return await asyncio.to_thread(self._list_managed_skills)

    def _list_managed_skills(self) -> list[dict[str, Any]]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM managed_skills ORDER BY name"
            ).fetchall()
        return [dict(row) for row in rows]

    async def get_managed_skill(self, name: str) -> dict[str, Any]:
        return await asyncio.to_thread(self._get_managed_skill, name)

    def _get_managed_skill(self, name: str) -> dict[str, Any]:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM managed_skills WHERE name = ?", (name,)
            ).fetchone()
        if row is None:
            raise ResourceNotFoundError("skill_not_found")
        return dict(row)

    async def replace_agent_skill_bindings(
        self, agent_name: str, skill_names: list[str]
    ) -> None:
        await asyncio.to_thread(self._replace_agent_skill_bindings, agent_name, skill_names)

    def _replace_agent_skill_bindings(self, agent_name: str, skill_names: list[str]) -> None:
        now = _now()
        with self._connection() as connection:
            connection.execute(
                "INSERT INTO agent_skill_binding_sets VALUES (?, ?) "
                "ON CONFLICT(agent_name) DO UPDATE SET updated_at=excluded.updated_at",
                (agent_name, now),
            )
            connection.execute(
                "DELETE FROM agent_skill_bindings WHERE agent_name = ?", (agent_name,)
            )
            connection.executemany(
                "INSERT INTO agent_skill_bindings VALUES (?, ?, ?)",
                [(agent_name, name, now) for name in skill_names],
            )

    async def get_agent_skill_bindings(self, agent_name: str) -> list[str]:
        return await asyncio.to_thread(self._get_agent_skill_bindings, agent_name)

    async def has_agent_skill_binding_set(self, agent_name: str) -> bool:
        return await asyncio.to_thread(self._has_agent_skill_binding_set, agent_name)

    async def list_agent_skill_binding_sets(self) -> dict[str, list[str]]:
        return await asyncio.to_thread(self._list_agent_skill_binding_sets)

    def _list_agent_skill_binding_sets(self) -> dict[str, list[str]]:
        with self._connection() as connection:
            agents = connection.execute(
                "SELECT agent_name FROM agent_skill_binding_sets"
            ).fetchall()
            bindings = connection.execute(
                "SELECT agent_name, skill_name FROM agent_skill_bindings ORDER BY skill_name"
            ).fetchall()
        result = {row["agent_name"]: [] for row in agents}
        for row in bindings:
            result.setdefault(row["agent_name"], []).append(row["skill_name"])
        return result

    def _has_agent_skill_binding_set(self, agent_name: str) -> bool:
        with self._connection() as connection:
            return connection.execute(
                "SELECT 1 FROM agent_skill_binding_sets WHERE agent_name = ?",
                (agent_name,),
            ).fetchone() is not None

    def _get_agent_skill_bindings(self, agent_name: str) -> list[str]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT skill_name FROM agent_skill_bindings "
                "WHERE agent_name = ? ORDER BY skill_name",
                (agent_name,),
            ).fetchall()
        return [row["skill_name"] for row in rows]

    async def remove_managed_skill(self, name: str) -> None:
        await asyncio.to_thread(self._remove_managed_skill, name)

    def _remove_managed_skill(self, name: str) -> None:
        with self._connection() as connection:
            cursor = connection.execute("DELETE FROM managed_skills WHERE name = ?", (name,))
        if cursor.rowcount == 0:
            raise ResourceNotFoundError("skill_not_found")

    async def create_user(self, *, username: str, display_name: str) -> dict[str, Any]:
        return await asyncio.to_thread(self._create_user, username, display_name)

    def _create_user(self, username: str, display_name: str) -> dict[str, Any]:
        user_id, now = str(uuid4()), _now()
        try:
            with self._connection() as connection:
                connection.execute(
                    "INSERT INTO users VALUES (?, ?, ?, ?, ?)",
                    (user_id, username.strip(), display_name.strip(), now, now),
                )
        except sqlite3.IntegrityError as exc:
            raise ResourceConflictError("username_already_exists") from exc
        return self._get_user(user_id)

    async def list_users(self) -> list[dict[str, Any]]:
        return await asyncio.to_thread(self._list_users)

    def _list_users(self) -> list[dict[str, Any]]:
        with self._connection() as connection:
            rows = connection.execute("SELECT * FROM users ORDER BY created_at, id").fetchall()
        return [dict(row) for row in rows]

    async def get_user(self, user_id: str) -> dict[str, Any]:
        return await asyncio.to_thread(self._get_user, user_id)

    def _get_user(self, user_id: str) -> dict[str, Any]:
        with self._connection() as connection:
            row = connection.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        if row is None:
            raise ResourceNotFoundError("user_not_found")
        return dict(row)

    async def update_user(self, user_id: str, *, display_name: str) -> dict[str, Any]:
        return await asyncio.to_thread(self._update_user, user_id, display_name)

    def _update_user(self, user_id: str, display_name: str) -> dict[str, Any]:
        with self._connection() as connection:
            cursor = connection.execute(
                "UPDATE users SET display_name = ?, updated_at = ? WHERE id = ?",
                (display_name.strip(), _now(), user_id),
            )
        if cursor.rowcount == 0:
            raise ResourceNotFoundError("user_not_found")
        return self._get_user(user_id)

    async def delete_user(self, user_id: str) -> None:
        await asyncio.to_thread(self._delete_user, user_id)

    def _delete_user(self, user_id: str) -> None:
        with self._connection() as connection:
            cursor = connection.execute("DELETE FROM users WHERE id = ?", (user_id,))
        if cursor.rowcount == 0:
            raise ResourceNotFoundError("user_not_found")

    async def create_conversation(
        self, *, user_id: str, title: str, agent_name: str
    ) -> dict[str, Any]:
        conversation_id = str(uuid4())
        await asyncio.to_thread(
            self._create_conversation, conversation_id, user_id, title, agent_name
        )
        return await self.get_conversation(conversation_id, user_id=user_id)

    def _create_conversation(
        self, conversation_id: str, user_id: str, title: str, agent_name: str
    ) -> None:
        now = _now()
        with self._connection() as connection:
            if (
                connection.execute("SELECT 1 FROM users WHERE id = ?", (user_id,)).fetchone()
                is None
            ):
                raise ResourceNotFoundError("user_not_found")
            connection.execute(
                "INSERT INTO conversations VALUES (?, ?, ?, ?, ?, ?)",
                (conversation_id, user_id, title.strip() or "新会话", agent_name, now, now),
            )

    async def get_or_create_for_chat(
        self, *, user_id: str, conversation_id: str | None, agent_name: str, message: str
    ) -> str:
        resolved_id = conversation_id or str(uuid4())
        await asyncio.to_thread(
            self._get_or_create_for_chat, resolved_id, user_id, agent_name, message
        )
        return resolved_id

    def _get_or_create_for_chat(
        self, conversation_id: str, user_id: str, agent_name: str, message: str
    ) -> None:
        now = _now()
        with self._connection() as connection:
            if (
                connection.execute("SELECT 1 FROM users WHERE id = ?", (user_id,)).fetchone()
                is None
            ):
                raise ResourceNotFoundError("user_not_found")
            row = connection.execute(
                "SELECT user_id, agent_name FROM conversations WHERE id = ?", (conversation_id,)
            ).fetchone()
            if row is None:
                title = " ".join(message.split())[:48] or "新会话"
                connection.execute(
                    "INSERT INTO conversations VALUES (?, ?, ?, ?, ?, ?)",
                    (conversation_id, user_id, title, agent_name, now, now),
                )
            elif row["user_id"] != user_id or row["agent_name"] != agent_name:
                raise ResourceConflictError("conversation_owner_or_agent_mismatch")
            else:
                connection.execute(
                    "UPDATE conversations SET updated_at = ? WHERE id = ?",
                    (now, conversation_id),
                )
            connection.execute(
                """INSERT INTO conversation_messages
                   (id, conversation_id, user_id, role, content, status, metadata_json, created_at)
                   VALUES (?, ?, ?, 'user', ?, 'completed', '{}', ?)""",
                (str(uuid4()), conversation_id, user_id, message, now),
            )

    async def save_assistant_message(
        self,
        *,
        user_id: str,
        conversation_id: str,
        content: str,
        status: str = "completed",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return await asyncio.to_thread(
            self._save_assistant_message,
            user_id,
            conversation_id,
            content,
            status,
            metadata or {},
        )

    def _save_assistant_message(
        self,
        user_id: str,
        conversation_id: str,
        content: str,
        status: str,
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        now = _now()
        with self._connection() as connection:
            if (
                connection.execute(
                    "SELECT 1 FROM conversations WHERE id = ? AND user_id = ?",
                    (conversation_id, user_id),
                ).fetchone()
                is None
            ):
                raise ResourceNotFoundError("conversation_not_found")
            serialized_metadata = json.dumps(metadata, ensure_ascii=False)
            pending = None
            if status != "waiting_approval":
                pending = connection.execute(
                    """SELECT id FROM conversation_messages
                       WHERE conversation_id = ? AND user_id = ? AND role = 'assistant'
                         AND status = 'waiting_approval'
                       ORDER BY created_at DESC LIMIT 1""",
                    (conversation_id, user_id),
                ).fetchone()
            if pending is None:
                message_id = str(uuid4())
                connection.execute(
                    """INSERT INTO conversation_messages
                       (id, conversation_id, user_id, role, content, status,
                        metadata_json, created_at)
                       VALUES (?, ?, ?, 'assistant', ?, ?, ?, ?)""",
                    (
                        message_id,
                        conversation_id,
                        user_id,
                        content,
                        status,
                        serialized_metadata,
                        now,
                    ),
                )
            else:
                message_id = pending["id"]
                connection.execute(
                    """UPDATE conversation_messages
                       SET content = ?, status = ?, metadata_json = ?, created_at = ?
                       WHERE id = ?""",
                    (content, status, serialized_metadata, now, message_id),
                )
            connection.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (now, conversation_id),
            )
            row = connection.execute(
                "SELECT * FROM conversation_messages WHERE id = ?", (message_id,)
            ).fetchone()
        return self._message_dict(row)

    async def list_conversations(
        self, *, user_id: str, limit: int = 50, offset: int = 0
    ) -> list[dict[str, Any]]:
        return await asyncio.to_thread(self._list_conversations, user_id, limit, offset)

    def _list_conversations(self, user_id: str, limit: int, offset: int) -> list[dict[str, Any]]:
        with self._connection() as connection:
            rows = connection.execute(
                """SELECT * FROM conversations WHERE user_id = ?
                   ORDER BY updated_at DESC LIMIT ? OFFSET ?""",
                (user_id, limit, offset),
            ).fetchall()
        return [dict(row) for row in rows]

    async def get_conversation(self, conversation_id: str, *, user_id: str) -> dict[str, Any]:
        return await asyncio.to_thread(self._get_conversation, conversation_id, user_id)

    def _get_conversation(self, conversation_id: str, user_id: str) -> dict[str, Any]:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM conversations WHERE id = ? AND user_id = ?",
                (conversation_id, user_id),
            ).fetchone()
        if row is None:
            raise ResourceNotFoundError("conversation_not_found")
        return dict(row)

    async def rename_conversation(
        self, conversation_id: str, *, user_id: str, title: str
    ) -> dict[str, Any]:
        return await asyncio.to_thread(self._rename_conversation, conversation_id, user_id, title)

    def _rename_conversation(
        self, conversation_id: str, user_id: str, title: str
    ) -> dict[str, Any]:
        with self._connection() as connection:
            cursor = connection.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ? AND user_id = ?",
                (title.strip(), _now(), conversation_id, user_id),
            )
        if cursor.rowcount == 0:
            raise ResourceNotFoundError("conversation_not_found")
        return self._get_conversation(conversation_id, user_id)

    async def delete_conversation(self, conversation_id: str, *, user_id: str) -> None:
        await asyncio.to_thread(self._delete_conversation, conversation_id, user_id)

    def _delete_conversation(self, conversation_id: str, user_id: str) -> None:
        with self._connection() as connection:
            cursor = connection.execute(
                "DELETE FROM conversations WHERE id = ? AND user_id = ?",
                (conversation_id, user_id),
            )
        if cursor.rowcount == 0:
            raise ResourceNotFoundError("conversation_not_found")

    async def list_messages(self, conversation_id: str, *, user_id: str) -> list[dict[str, Any]]:
        return await asyncio.to_thread(self._list_messages, conversation_id, user_id)

    def _list_messages(self, conversation_id: str, user_id: str) -> list[dict[str, Any]]:
        with self._connection() as connection:
            if (
                connection.execute(
                    "SELECT 1 FROM conversations WHERE id = ? AND user_id = ?",
                    (conversation_id, user_id),
                ).fetchone()
                is None
            ):
                raise ResourceNotFoundError("conversation_not_found")
            rows = connection.execute(
                """SELECT * FROM conversation_messages WHERE conversation_id = ? AND user_id = ?
                   ORDER BY created_at, rowid""",
                (conversation_id, user_id),
            ).fetchall()
        return [self._message_dict(row) for row in rows]

    async def delete_message(self, message_id: str, *, user_id: str) -> None:
        await asyncio.to_thread(self._delete_message, message_id, user_id)

    def _delete_message(self, message_id: str, user_id: str) -> None:
        with self._connection() as connection:
            cursor = connection.execute(
                "DELETE FROM conversation_messages WHERE id = ? AND user_id = ?",
                (message_id, user_id),
            )
        if cursor.rowcount == 0:
            raise ResourceNotFoundError("message_not_found")

    @staticmethod
    def _message_dict(row: sqlite3.Row) -> dict[str, Any]:
        result = dict(row)
        result["metadata"] = json.loads(result.pop("metadata_json"))
        return result
