"""本地学习环境的用户、会话和消息持久化用例。"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from mercury_agent.agent_definitions.models import KNOWLEDGE_AGENT
from mercury_agent.application import accounts, image_catalog
from mercury_agent.core.errors import ResourceConflictError, ResourceNotFoundError
from mercury_agent.infra.sql_store import MySQLDatabase, connect, is_mysql

logger = logging.getLogger(__name__)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def checkpoint_key(user_id: str, agent_name: str, thread_id: str, revision: int = 0) -> str:
    """图的内部线程键。长度前缀允许账号和会话 ID 包含冒号。"""
    version = f"@{revision}" if revision else ""
    return f"@{len(user_id)}:{user_id}:{agent_name}{version}:{thread_id}"


def _migrate_checkpoint_owners(db: sqlite3.Connection) -> None:
    """仅在升级时复制有明确归属的旧图状态，永不按后续请求认领旧线程。"""
    marker = db.execute(
        "INSERT OR IGNORE INTO mercury_migrations(name, applied_at) VALUES (?, ?)",
        ("checkpoint_user_namespace_v1", _now()),
    )
    if not marker.rowcount:
        return

    # 首次启动时 LangGraph 可能还没建表。即使没有任何旧记录也必须保留迁移标记。
    tables = {
        row[0]
        for row in db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name IN ('checkpoints','writes')"
        )
    }
    if "checkpoints" not in tables:
        return

    # 旧版 writes 没有 task_path。只替换 thread_id，其余列在 SQLite 内按原样复制。
    statements = {}
    occupied = set()
    for table in ("checkpoints", "writes"):
        if table not in tables:
            continue
        columns = [row[1] for row in db.execute(f"PRAGMA table_info({table})")]
        columns.remove("thread_id")
        fields = ", ".join('"' + name.replace('"', '""') + '"' for name in columns)
        statements[table] = (
            f"INSERT INTO {table}(thread_id, {fields}) "
            f"SELECT ?, {fields} FROM {table} WHERE thread_id=?"
        )
        # 任一命名空间已有图或待处理写入时，不能把另一个版本的历史拼进去。
        for (key,) in db.execute(
            f"SELECT DISTINCT thread_id FROM {table} WHERE thread_id LIKE '@%'"
        ):
            prefix, _, rest = key.partition(":")
            if re.fullmatch(r"@[1-9][0-9]{0,5}", prefix):
                size = int(prefix[1:])
                if rest[size : size + 1] == ":":
                    occupied.add(rest[size + 1 :])

    owners = {
        (row["agent_name"], row["id"]): row["user_id"]
        for row in db.execute(
            """SELECT c.id, c.agent_name, c.user_id
               FROM conversations c JOIN users u ON u.id = c.user_id
               WHERE trim(c.user_id) != '' AND trim(c.id) != ''
                 AND NOT EXISTS (
                    SELECT 1 FROM conversation_messages m
                    WHERE m.conversation_id = c.id AND m.user_id <> c.user_id
                 )"""
        )
    }
    legacy = db.execute(
        "SELECT DISTINCT thread_id FROM checkpoints WHERE thread_id NOT LIKE '@%'"
    ).fetchall()
    for (key,) in legacy:
        if key in occupied:
            continue
        agent, _, thread = key.partition(":")
        match = re.fullmatch(r"([a-z][a-z0-9-]{0,62})(?:@([1-9][0-9]{0,18}))?", agent)
        if not match or not (owner := owners.get((match[1], thread))):
            continue
        target = checkpoint_key(owner, match[1], thread, int(match[2] or 0))
        for statement in statements.values():
            db.execute(statement, (target, key))


class LocalDataService:
    """通过独立业务表管理用户、会话、消息和记忆。"""

    def __init__(self, database_path: Path | MySQLDatabase) -> None:
        self._database_path = database_path
        self.accounts = accounts.AccountStore(self._connection)
        # 有后台消费者时才登记新消息。启动时不扫描历史对话。
        self.track_memory_sessions = False
        self.memory_per_turn = False
        self.memory_graph_enabled = False
        self.memory_wake: Callable[[], None] | None = None

    def images(self, bucket: str) -> image_catalog.ImageCatalog:
        return image_catalog.ImageCatalog(self._connection, bucket)

    async def initialize(self) -> None:
        await asyncio.to_thread(self._initialize)

    def _connect(self) -> sqlite3.Connection:
        connection = connect(self._database_path, timeout=15)
        if not is_mysql(connection):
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
            if is_mysql(connection):
                from mercury_agent.application.mysql_schema import initialize

                initialize(connection, self.memory_graph_enabled)
            else:
                self._initialize_sqlite(connection)
            for statement in accounts.SCHEMA:
                connection.execute(statement)
            connection.execute(
                """CREATE TABLE IF NOT EXISTS web_sessions (
                    digest CHAR(64) PRIMARY KEY, user_id VARCHAR(128) NOT NULL,
                    key_binding CHAR(64) NOT NULL, expires_at BIGINT NOT NULL,
                    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
                )"""
            )
            now = _now()
            connection.execute(
                """INSERT OR IGNORE INTO users (id, username, display_name, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?)""",
                ("local-user", "local-user", "本地学习用户", now, now),
            )

    def _initialize_sqlite(self, connection: sqlite3.Connection) -> None:
        from mercury_agent.application import memory_graph_queue
        from mercury_agent.application.memory_store import SCHEMA

        connection.executescript(
            """
            BEGIN IMMEDIATE;
            CREATE TABLE IF NOT EXISTS mercury_migrations (
                name TEXT PRIMARY KEY,
                applied_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                display_name TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS user_profile (
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                field TEXT NOT NULL,
                value TEXT NOT NULL,
                source TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY(user_id, field)
            );
            CREATE TABLE IF NOT EXISTS profile_on_demand (
                user_id TEXT NOT NULL, field TEXT NOT NULL,
                PRIMARY KEY (user_id,field),
                FOREIGN KEY (user_id,field) REFERENCES user_profile(user_id,field)
                    ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS memory_translations (
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                memory_id TEXT NOT NULL,
                original_digest TEXT NOT NULL,
                translated TEXT NOT NULL,
                PRIMARY KEY(user_id,memory_id)
            );
            CREATE TABLE IF NOT EXISTS memory_preferences (
                user_id TEXT PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
                weather_city TEXT NOT NULL DEFAULT '',
                recent_enabled INTEGER NOT NULL DEFAULT 1,
                recent_since TEXT NOT NULL DEFAULT '',
                source TEXT NOT NULL DEFAULT 'manual',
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
            CREATE TABLE IF NOT EXISTS eval_runs (
                run_id TEXT PRIMARY KEY,
                started_at TEXT NOT NULL,
                finished_at TEXT,
                total_cases INTEGER NOT NULL DEFAULT 0,
                config_json TEXT NOT NULL DEFAULT '{}'
            );
            CREATE TABLE IF NOT EXISTS eval_results (
                id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                case_id TEXT NOT NULL,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                trap INTEGER NOT NULL DEFAULT 0,
                tool_calls_json TEXT NOT NULL DEFAULT '[]',
                token_usage_json TEXT NOT NULL DEFAULT '{}',
                scores_json TEXT NOT NULL DEFAULT '{}',
                latency_ms INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS ix_eval_results_run
                ON eval_results(run_id, created_at);
            """
            + image_catalog.SCHEMA
            + SCHEMA
            + (memory_graph_queue.SCHEMA if self.memory_graph_enabled else "")
        )
        if self.memory_graph_enabled:
            memory_graph_queue.set_enabled(connection, True)
        # 在补建默认用户之前核对历史归属。标记、图和写入记录随初始化一起提交或回滚。
        _migrate_checkpoint_owners(connection)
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
            rows = connection.execute("SELECT * FROM managed_skills ORDER BY name").fetchall()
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

    async def replace_agent_skill_bindings(self, agent_name: str, skill_names: list[str]) -> None:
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
            return (
                connection.execute(
                    "SELECT 1 FROM agent_skill_binding_sets WHERE agent_name = ?",
                    (agent_name,),
                ).fetchone()
                is not None
            )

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

    async def ensure_user(self, user_id: str, display_name: str) -> None:
        """按固定 id 幂等确保用户存在；INSERT OR IGNORE 同启动引导的写法。"""
        await asyncio.to_thread(self._ensure_user, user_id, display_name)

    def _ensure_user(self, user_id: str, display_name: str) -> None:
        now = _now()
        with self._connection() as connection:
            connection.execute(
                """INSERT OR IGNORE INTO users (id, username, display_name, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (user_id, user_id, display_name, now, now),
            )

    def registered_ids(self) -> set[str]:
        with self._connection() as db:
            return {
                row[0]
                for row in db.execute(
                    f"""SELECT a.user_id {accounts.ACCOUNT_SOURCE}
                        WHERE {accounts.ACTIVE} AND a.provisioned=0"""
                )
            }

    def is_registered(self, user_id: str) -> bool:
        with self._connection() as db:
            return (
                db.execute(
                    f"""SELECT 1 {accounts.ACCOUNT_SOURCE}
                        WHERE a.user_id=? AND {accounts.ACTIVE} AND a.provisioned=0""",
                    (user_id,),
                ).fetchone()
                is not None
            )

    def issue_web_session(self, user, digest, binding, now, expires_at, *, replace=None):
        with self._connection() as db:
            created = db.execute(
                f"""INSERT INTO web_sessions(digest,user_id,key_binding,expires_at)
                    SELECT ?,a.user_id,?,? {accounts.ACCOUNT_SOURCE}
                    WHERE a.user_id=? AND {accounts.ACTIVE}""",
                (digest, binding, expires_at, user),
            )
            if not created.rowcount:
                return False
            db.execute("DELETE FROM web_sessions WHERE expires_at<=? OR digest=?", (now, replace))
        return True

    def web_session(self, digest, now):
        with self._connection() as db:
            return db.execute(
                f"""SELECT s.user_id, s.key_binding, s.expires_at, a.password_hash,
                           {accounts.MEMBER_FIELDS}
                    {accounts.ACCOUNT_SOURCE} JOIN users u ON u.id=a.user_id
                    JOIN web_sessions s ON s.user_id=a.user_id
                    WHERE {accounts.ACTIVE} AND s.digest=? AND s.expires_at>?""",
                (digest, now),
            ).fetchone()

    def revoke_web_session(self, digest):
        with self._connection() as db:
            db.execute("DELETE FROM web_sessions WHERE digest=?", (digest,))

    def provision(self, users):
        """由部署清单提供稳定 ID，成员下线只撤销令牌，保留原数据。"""
        stamp = _now()
        with self._connection() as db:
            for user in users:
                db.execute(
                    """INSERT INTO users VALUES (?,?,?,?,?)
                                ON CONFLICT(id) DO NOTHING""",
                    (user, user, user, stamp, stamp),
                )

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

            self._pin_memory(connection, user_id, agent_name, conversation_id)

    @staticmethod
    def _pin_memory(db, user, agent, thread):
        from mercury_agent.application.memory_store import binding

        db.execute("INSERT INTO memory_threads VALUES (?,?,?)", (thread, *binding(db, user, agent)))

    async def get_or_create_for_chat(
        self,
        *,
        user_id: str,
        conversation_id: str | None,
        agent_name: str,
        message: str,
        memory_write: bool = True,
        session_review: bool = True,
        message_id: str | None = None,
        auto_capture: bool = True,
        attachments: list[dict[str, Any]] | None = None,
    ) -> str:
        resolved_id = conversation_id or str(uuid4())
        await asyncio.to_thread(
            self._get_or_create_for_chat,
            resolved_id,
            user_id,
            agent_name,
            message,
            memory_write,
            session_review,
            message_id or str(uuid4()),
            auto_capture,
            attachments,
        )
        return resolved_id

    def _get_or_create_for_chat(
        self,
        conversation_id: str,
        user_id: str,
        agent_name: str,
        message: str,
        memory_write: bool,
        session_review: bool,
        message_id: str,
        auto_capture: bool,
        attachments: list[dict[str, Any]] | None,
    ) -> None:
        from mercury_agent.application import memory_decisions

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
                self._pin_memory(connection, user_id, agent_name, conversation_id)
            elif row["user_id"] != user_id or row["agent_name"] != agent_name:
                raise ResourceConflictError("conversation_owner_or_agent_mismatch")
            else:
                connection.execute(
                    "UPDATE conversations SET updated_at = ? WHERE id = ?",
                    (now, conversation_id),
                )
            flags = {}
            if not memory_write:
                flags["memory_excluded"] = True
            if not session_review:
                flags["review_excluded"] = True
            if not auto_capture:
                flags["capture_excluded"] = True
            if attachments:
                flags["attachments"] = attachments
            connection.execute(
                """INSERT INTO conversation_messages
                   (id, conversation_id, user_id, role, content, status, metadata_json, created_at)
                   VALUES (?, ?, ?, 'user', ?, 'completed', ?, ?)""",
                (
                    message_id,
                    conversation_id,
                    user_id,
                    message,
                    json.dumps(flags),
                    now,
                ),
            )
            if attachments:
                image_catalog.link_images(connection, message_id, user_id, attachments)
            # 发言顺序在请求入口确定，审批或生成回复的耗时不会改变顺序。
            memory_decisions.register(connection, user_id, conversation_id, message_id)

    async def knowledge_history(
        self, thread_id: str, *, user_id: str, kb_id: str
    ) -> tuple[list[str], str, str | None, dict]:
        """只读取最近两轮问题及待补的条件，避免反序列化整段会话的原文快照。"""

        def load() -> tuple[list[str], str, str | None, dict]:
            with self._connection() as conn:
                owner = conn.execute(
                    "SELECT agent_name FROM conversations WHERE id=? AND user_id=?",
                    (thread_id, user_id),
                ).fetchone()
                if not owner:
                    raise ResourceNotFoundError("conversation_not_found")
                scalar = (
                    "json_unquote(json_extract(metadata_json, '{}'))"
                    if is_mysql(conn)
                    else ("json_extract(metadata_json, '{}')")
                )
                rows = conn.execute(
                    f"""SELECT id,role,content,{scalar.format("$.kb_id")} AS kb,
                        {scalar.format("$.status")} AS state,
                        json_extract(metadata_json,'$.pending_scope') AS pending
                        FROM conversation_messages WHERE conversation_id=? AND user_id=?
                        ORDER BY rowid DESC LIMIT 4""",
                    (thread_id, user_id),
                ).fetchall()
            if not rows and owner[0] == KNOWLEDGE_AGENT:
                return [], "", None, {}
            if (
                owner[0] not in {KNOWLEDGE_AGENT, "learning-agent"}
                or not rows
                or rows[0]["role"] != "assistant"
                or any(r["kb"] != kb_id for r in rows)
            ):
                raise ResourceConflictError("knowledge_thread_mismatch")
            questions = [r["content"] for r in reversed(rows) if r["role"] == "user"]
            clarification = rows[0]["content"] if rows[0]["state"] == "clarify" else ""
            pending = json.loads(rows[0]["pending"] or "{}") if clarification else {}
            return questions[-2:], clarification, rows[0]["id"], pending

        return await asyncio.to_thread(load)

    async def save_knowledge_turn(
        self,
        *,
        user_id: str,
        thread_id: str | None,
        query: str,
        answer: str,
        metadata: dict,
        previous_id: str | None = None,
        new_thread_id: str | None = None,
    ) -> str:
        """成对写入问题和引用回答，不把检索片段写入工具 Agent 的 checkpoint。"""

        def save() -> str:
            stamp = _now()
            thread = thread_id or new_thread_id or str(uuid4())
            with self._connection() as conn:
                conn.execute("BEGIN IMMEDIATE")
                if thread_id:
                    row = conn.execute(
                        """SELECT metadata_json,id,role FROM conversation_messages
                        WHERE conversation_id=? AND user_id=?
                        ORDER BY rowid DESC LIMIT 1""",
                        (thread, user_id),
                    ).fetchone()
                    if (row is None and previous_id is not None) or (
                        row is not None
                        and (
                            row["role"] != "assistant"
                            or row["id"] != previous_id
                            or json.loads(row[0]).get("kb_id") != metadata["kb_id"]
                        )
                    ):
                        raise ResourceConflictError("knowledge_thread_mismatch")
                    if not conn.execute(
                        "UPDATE conversations SET updated_at=?, agent_name=? "
                        "WHERE id=? AND user_id=?",
                        (stamp, KNOWLEDGE_AGENT, thread, user_id),
                    ).rowcount:
                        raise ResourceConflictError("knowledge_thread_mismatch")
                else:
                    conn.execute(
                        "INSERT INTO conversations VALUES (?, ?, ?, ?, ?, ?)",
                        (
                            thread,
                            user_id,
                            " ".join(query.split())[:48],
                            KNOWLEDGE_AGENT,
                            stamp,
                            stamp,
                        ),
                    )
                for role, content, meta in [
                    ("user", query, {"kb_id": metadata["kb_id"]}),
                    ("assistant", answer, metadata),
                ]:
                    conn.execute(
                        """INSERT INTO conversation_messages
                           (id,conversation_id,user_id,role,content,status,metadata_json,created_at)
                           VALUES (?,?,?,?,?,'completed',?,?)""",
                        (
                            str(uuid4()),
                            thread,
                            user_id,
                            role,
                            content,
                            json.dumps(meta, ensure_ascii=False),
                            stamp,
                        ),
                    )
            return thread

        return await asyncio.to_thread(save)

    @staticmethod
    def _pending_reply(db, user_id, conversation_id, interrupt_id):
        value = "json_extract(metadata_json,'$.approval.interrupt_id')"
        if is_mysql(db):
            value = f"json_unquote({value}) COLLATE utf8mb4_0900_bin"
        return db.execute(
            f"""SELECT * FROM conversation_messages
               WHERE conversation_id=? AND user_id=? AND role='assistant'
                 AND status='waiting_approval' AND {value}=?""",
            (conversation_id, user_id, interrupt_id),
        ).fetchone()

    async def approval_origin(
        self, conversation_id: str, *, user_id: str, agent_name: str, interrupt_id: str
    ) -> str:
        """从本地待审批记录取原始消息 ID。缺少配对时让记忆流程跳过这次恢复。"""

        def load():
            with self._connection() as db:
                if not db.execute(
                    "SELECT 1 FROM conversations WHERE id=? AND user_id=? AND agent_name=?",
                    (conversation_id, user_id, agent_name),
                ).fetchone():
                    raise ResourceNotFoundError("conversation_not_found")
                pending = self._pending_reply(db, user_id, conversation_id, interrupt_id)
                return (
                    json.loads(pending["metadata_json"]).get("user_message_id", "")
                    if pending
                    else ""
                )

        return await asyncio.to_thread(load)

    async def save_assistant_message(
        self,
        *,
        user_id: str,
        conversation_id: str,
        content: str,
        status: str = "completed",
        metadata: dict[str, Any] | None = None,
        user_message_id: str | None = None,
        resume_interrupt_id: str | None = None,
        can_write=None,
    ) -> dict[str, Any]:
        result, queued = await asyncio.to_thread(
            self._save_assistant_message,
            user_id,
            conversation_id,
            content,
            status,
            metadata or {},
            user_message_id,
            resume_interrupt_id,
            can_write,
        )
        # 写事务已提交，这里已回到 FastAPI 所在事件循环，可以安全通知消费者。
        if queued and self.memory_wake:
            try:
                self.memory_wake()
            except Exception as exc:
                # 唤醒只用于降低延迟。任务已持久化，轮询仍能消费，聊天回复无需重试。
                logger.warning("memory_wake_failed error=%s", type(exc).__name__)
        return result

    def _save_assistant_message(
        self,
        user_id: str,
        conversation_id: str,
        content: str,
        status: str,
        metadata: dict[str, Any],
        user_message_id: str | None,
        resume_interrupt_id: str | None,
        can_write,
    ) -> tuple[dict[str, Any], bool]:
        from mercury_agent.application import memory_decisions

        now = _now()
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if (
                connection.execute(
                    "SELECT 1 FROM conversations WHERE id = ? AND user_id = ?",
                    (conversation_id, user_id),
                ).fetchone()
                is None
            ):
                raise ResourceNotFoundError("conversation_not_found")
            metadata = dict(metadata)
            if user_message_id:
                metadata["user_message_id"] = user_message_id
            pending = None
            if resume_interrupt_id:
                # 只有审批恢复可以改写待审批回复。连续暂停仍使用原来的消息对。
                pending = self._pending_reply(
                    connection, user_id, conversation_id, resume_interrupt_id
                )
                if not pending:
                    # 审批期间原回复已删除，或旧记录没有配对依据，不补写孤立回复。
                    return {}, False
                saved = json.loads(pending["metadata_json"])
                if saved.get("user_message_id", "") != user_message_id:
                    return {}, False
                saved.pop("approval", None)
                if saved.get("activity"):
                    metadata["activity"] = saved["activity"] + metadata.get("activity", [])
                metadata = {**saved, **metadata}
            elif status == "waiting_approval" and (approval := metadata.get("approval")):
                # 尚有审批时再次发送，图会返回同一中断，不要替换其原始发言。
                origin = memory_decisions.current.get()
                if origin and origin.resumed_existing:
                    # 即使原回复已删除，也不能把旧中断配给图未处理的新发言。
                    flag = "CAST('true' AS JSON)" if is_mysql(connection) else "json('true')"
                    connection.execute(
                        f"""UPDATE conversation_messages
                           SET metadata_json=json_set(
                               metadata_json,'$.memory_excluded',{flag})
                           WHERE id=? AND conversation_id=? AND user_id=? AND role='user'""",
                        (user_message_id, conversation_id, user_id),
                    )
                    return {}, False
                existing = self._pending_reply(
                    connection, user_id, conversation_id, approval["interrupt_id"]
                )
                if existing:
                    return self._message_dict(existing), False
            memory_decisions.allow_remainder(connection, user_message_id, metadata)
            serialized_metadata = json.dumps(metadata, ensure_ascii=False)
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
            queued_job = None
            if (
                self.track_memory_sessions
                # 回复失败的轮次也登记：用户发言是有效输入，不能因回复失败丢掉记忆提取。
                # 失败轮必须有显式配对；完成轮维持旧行为，允许由登记逻辑补找上一条发言。
                and (status == "completed" or user_message_id)
                and content.strip()
                and user_message_id != ""
            ):
                from mercury_agent.application.memory_session import track_turn

                queued_job = track_turn(
                    connection,
                    user_id,
                    conversation_id,
                    message_id,
                    metadata,
                    now,
                    message_id=user_message_id,
                    can_write=can_write,
                    per_turn=self.memory_per_turn,
                )
            row = connection.execute(
                "SELECT * FROM conversation_messages WHERE id = ?", (message_id,)
            ).fetchone()
        return self._message_dict(row), queued_job is not None

    async def profile_fields(self, user_id: str) -> dict:
        def read():
            with self._connection() as db:
                rows = db.execute(
                    """SELECT field,value,source,updated_at,d.field IS NULL AS always_on
                       FROM user_profile LEFT JOIN profile_on_demand d USING(user_id,field)
                       WHERE user_id=? ORDER BY updated_at DESC, field""",
                    (user_id,),
                )
                return {
                    row["field"]: dict(row) | {"always_on": bool(row["always_on"])} for row in rows
                }

        return await asyncio.to_thread(read)

    async def set_profile(
        self,
        user_id: str,
        fields: dict[str, str],
        *,
        source: str,
        always_on: bool | None = None,
        create_only: bool = False,
        default_on_demand: bool = False,
        thread: str = "",
    ) -> None:
        """只改动明确提交的字段。同一条指令里的多项修改在一次事务里提交。"""

        def write():
            with self._connection() as db:
                db.execute("BEGIN IMMEDIATE")
                self.write_profile(
                    db,
                    user_id,
                    fields,
                    source=source,
                    thread=thread,
                    always_on=always_on,
                    create_only=create_only,
                    default_on_demand=default_on_demand,
                )

        await asyncio.to_thread(write)

    @staticmethod
    def write_profile(
        db,
        user_id,
        fields,
        *,
        source,
        thread,
        always_on=None,
        create_only=False,
        default_on_demand=False,
    ):
        """在调用方的写事务内校验、写入并记录变更，避免追加时覆盖并发编辑。"""
        from mercury_agent.application import memory_decisions
        from mercury_agent.application.profile import valid_field

        if any(not valid_field(key, value) for key, value in fields.items()):
            raise ValueError("不支持的个人偏好")
        now = _now()
        for key, value in fields.items():
            exists = db.execute(
                "SELECT value FROM user_profile WHERE user_id=? AND field=?", (user_id, key)
            ).fetchone()
            if create_only and exists:
                raise ResourceConflictError("profile_entry_exists")
            memory_decisions.change_profile(db, user_id, key, exists[0] if exists else "", value)
            db.execute(
                "INSERT INTO preference_changes VALUES (?,?,?,?,?,?)",
                (
                    user_id,
                    key,
                    "DELETE" if not value else "UPDATE" if exists else "ADD",
                    source,
                    now,
                    thread,
                ),
            )
            if not value:
                db.execute("DELETE FROM user_profile WHERE user_id=? AND field=?", (user_id, key))
                continue
            db.execute(
                """INSERT INTO user_profile(user_id,field,value,source,updated_at)
                VALUES (?,?,?,?,?) ON CONFLICT(user_id,field) DO UPDATE SET
                value=excluded.value,source=excluded.source,updated_at=excluded.updated_at""",
                (user_id, key, value, source, now),
            )
            if always_on is False or (not exists and default_on_demand and key.startswith("note:")):
                db.execute("INSERT OR IGNORE INTO profile_on_demand VALUES (?,?)", (user_id, key))
            elif always_on is True:
                db.execute(
                    "DELETE FROM profile_on_demand WHERE user_id=? AND field=?",
                    (user_id, key),
                )

    async def localized_memories(self, user_id: str, items: list[dict]) -> list[dict]:
        """历史记忆按用户、记录 ID 和原文摘要匹配，编辑后旧译文立即失效。"""
        import hashlib

        ids = [i["id"] for i in items if i.get("id")]
        if not ids:
            return items

        def read():
            with self._connection() as db:
                rows = db.execute(
                    "SELECT memory_id,original_digest,translated FROM memory_translations "
                    "WHERE user_id=? AND memory_id IN (SELECT value FROM json_each(?))",
                    (user_id, json.dumps(ids)),
                )
                return {row[0]: (row[1], row[2]) for row in rows}

        translations = await asyncio.to_thread(read)
        output = []
        for item in items:
            match = translations.get(item.get("id"))
            text = item.get("memory")
            if (
                match
                and isinstance(text, str)
                and hashlib.sha256(text.encode()).hexdigest() == match[0]
            ):
                item = {**item, "original_memory": text, "memory": match[1]}
            output.append(item)
        return output

    async def clear_translation(self, user_id: str, memory_id: str | None = None) -> None:
        from mercury_agent.application import memory_decisions

        def remove():
            with self._connection() as db:
                db.execute(
                    "DELETE FROM memory_translations WHERE user_id=? "
                    "AND (? IS NULL OR memory_id=?)",
                    (user_id, memory_id, memory_id),
                )
                if memory_id is None:
                    memory_decisions.clear(db, user_id)
                    db.execute("DELETE FROM user_profile WHERE user_id=?", (user_id,))
                    for table in (
                        "memory_cards",
                        "memory_session_turns",
                        "memory_jobs",
                        "preference_changes",
                        "memory_runs",
                    ):
                        db.execute(f"DELETE FROM {table} WHERE user_id=?", (user_id,))

        await asyncio.to_thread(remove)

    async def memory_preferences(self, user_id: str) -> dict:
        def read():
            with self._connection() as db:
                row = db.execute(
                    "SELECT * FROM memory_preferences WHERE user_id=?", (user_id,)
                ).fetchone()
            if not row:
                return {"weather_city": "", "recent_enabled": True, "recent_since": ""}
            return dict(row) | {"recent_enabled": bool(row["recent_enabled"])}

        return await asyncio.to_thread(read)

    @staticmethod
    def write_preferences(
        db, user_id, *, city=None, recent=None, source="manual", forget_recent=False
    ):
        """在当前事务内写入账号设置。页面与对话共用。"""
        now = _now()
        db.execute(
            """INSERT INTO memory_preferences
               (user_id,weather_city,recent_enabled,recent_since,source,updated_at)
               VALUES (?,coalesce(?,''),coalesce(?,1),?,?,?)
               ON CONFLICT(user_id) DO UPDATE SET
               weather_city=coalesce(?,weather_city),
               recent_since=CASE WHEN recent_enabled=0 AND ?=1 THEN excluded.updated_at
                                 WHEN recent_since>excluded.recent_since THEN recent_since
                                 ELSE excluded.recent_since END,
               recent_enabled=coalesce(?,recent_enabled),
               source=CASE WHEN ? IS NULL THEN source ELSE excluded.source END,
               updated_at=excluded.updated_at""",
            (
                user_id,
                city,
                recent,
                now if forget_recent or city == "" or recent is False else "",
                source,
                now,
                city,
                recent,
                recent,
                city,
            ),
        )

    async def change_memory_preferences(
        self,
        user_id: str,
        *,
        city: str | None = None,
        recent: bool | None = None,
        source: str = "manual",
        forget_recent: bool = False,
    ) -> dict:
        """局部更新。清空城市或关闭历史参考后，不再从旧消息自动找回。"""

        def save():
            with self._connection() as db:
                self.write_preferences(
                    db,
                    user_id,
                    city=city,
                    recent=recent,
                    source=source,
                    forget_recent=forget_recent,
                )

        await asyncio.to_thread(save)
        return await self.memory_preferences(user_id)

    async def weather_history(self, user_id: str, agent_name: str, since: str) -> list[dict]:
        """只读当前账号和 Agent 的最近短问句，不把回答、文档或工具输出送给记忆服务。"""

        def read():
            with self._connection() as db:
                rows = db.execute(
                    """SELECT m.conversation_id,m.content,m.created_at,m.id
                       FROM conversation_messages m JOIN conversations c ON c.id=m.conversation_id
                       WHERE c.user_id=? AND c.agent_name=? AND m.user_id=? AND m.role='user'
                       AND m.created_at>? AND length(m.content)<=80 AND m.status='completed'
                       AND coalesce(CAST(json_extract(m.metadata_json,'$.memory_excluded')
                                         AS SIGNED),0)=0
                       AND (SELECT r.role || ':' || r.status FROM conversation_messages r
                            WHERE r.conversation_id=m.conversation_id AND r.user_id=m.user_id
                            AND r.rowid>m.rowid
                            ORDER BY r.rowid LIMIT 1)='assistant:completed'
                       ORDER BY m.created_at DESC,m.rowid DESC LIMIT 80""",
                    (user_id, agent_name, user_id, since),
                ).fetchall()
            return [dict(row) for row in rows]

        return await asyncio.to_thread(read)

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

    async def start_eval_run(self, run_id: str, total_cases: int) -> None:
        """登记一次评估 run 的开始。"""
        await asyncio.to_thread(self._start_eval_run, run_id, total_cases)

    def _start_eval_run(self, run_id: str, total_cases: int) -> None:
        with self._connection() as connection:
            connection.execute(
                "INSERT INTO eval_runs VALUES (?, ?, ?, ?, ?)",
                (run_id, _now(), None, total_cases, "{}"),
            )

    async def finish_eval_run(self, run_id: str, total_cases: int) -> None:
        """补齐 run 的结束时间与实际 case 数。"""
        await asyncio.to_thread(self._finish_eval_run, run_id, total_cases)

    def _finish_eval_run(self, run_id: str, total_cases: int) -> None:
        with self._connection() as connection:
            connection.execute(
                "UPDATE eval_runs SET finished_at = ?, total_cases = ? WHERE run_id = ?",
                (_now(), total_cases, run_id),
            )

    async def insert_eval_result(self, record: dict[str, Any]) -> None:
        """写入单条评估结果；每条 case 完成即写，进程中断不丢已跑数据。"""
        await asyncio.to_thread(self._insert_eval_result, record)

    def _insert_eval_result(self, record: dict[str, Any]) -> None:
        with self._connection() as connection:
            connection.execute(
                """INSERT INTO eval_results
                   (id, run_id, case_id, question, answer, trap, tool_calls_json,
                    token_usage_json, scores_json, latency_ms, status, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    record["id"],
                    record["run_id"],
                    record["case_id"],
                    record["question"],
                    record["answer"],
                    int(record["trap"]),
                    json.dumps(record["tool_calls"], ensure_ascii=False),
                    json.dumps(record["token_usage"], ensure_ascii=False),
                    json.dumps(record["scores"], ensure_ascii=False),
                    record["latency_ms"],
                    record["status"],
                    _now(),
                ),
            )

    async def list_eval_run_ids(self, limit: int = 10) -> list[str]:
        """按开始时间倒序返回最近的评估 run ID。"""
        return await asyncio.to_thread(self._list_eval_run_ids, limit)

    def _list_eval_run_ids(self, limit: int) -> list[str]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT run_id FROM eval_runs ORDER BY started_at DESC, run_id LIMIT ?",
                (limit,),
            ).fetchall()
        return [row["run_id"] for row in rows]

    async def list_eval_results(self, run_id: str) -> list[dict[str, Any]]:
        """查询单次 run 的全部结果；单表查询不联表。"""
        return await asyncio.to_thread(self._list_eval_results, run_id)

    def _list_eval_results(self, run_id: str) -> list[dict[str, Any]]:
        with self._connection() as connection:
            rows = connection.execute(
                """SELECT * FROM eval_results WHERE run_id = ?
                   ORDER BY created_at, rowid""",
                (run_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    @staticmethod
    def _message_dict(row: sqlite3.Row) -> dict[str, Any]:
        result = dict(row)
        result["metadata"] = json.loads(result.pop("metadata_json"))
        return result
