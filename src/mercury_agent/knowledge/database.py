"""关系数据层。按知识库授权，读写都在确定访问范围之后进行。"""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from mercury_agent.agent_definitions.models import KNOWLEDGE_AGENT
from mercury_agent.infra.sql_store import MySQLDatabase, connect

from . import fulltext
from .config import Identity, Problem
from .setup_db import upgrade


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def uid() -> str:
    return uuid4().hex


def missing() -> Problem:
    return Problem(404, "not_found", "资源不存在或无权访问。")


def forbidden() -> Problem:
    return Problem(403, "forbidden", "当前身份没有此操作权限。")


def _agent_forbidden() -> Problem:
    return Problem(403, "agent_forbidden", "当前知识库未授权此 Agent 进行问答。")


def _agent_enabled(conn: sqlite3.Connection, kb_id: str, agent_name: str) -> bool:
    row = conn.execute(
        """SELECT l.agent_name,l.enabled,COALESCE(a.enabled,1) FROM bases b
           LEFT JOIN agent_libraries l ON l.kb_id=b.id
           LEFT JOIN agent_access a ON a.kb_id=b.id AND a.agent_name=?
           WHERE b.id=?""",
        (agent_name, kb_id),
    ).fetchone()
    if row is None:
        return False
    if row[0] is not None:
        return row[0] == agent_name and bool(row[1])
    return agent_name == KNOWLEDGE_AGENT and bool(row[2])


def require_agent_access(conn: sqlite3.Connection, kb_id: str, agent_name: str) -> None:
    """必须先由 db.scope 验证用户对指定库的访问权。额外授权只适用于只读问答。"""
    if not _agent_enabled(conn, kb_id, agent_name):
        raise _agent_forbidden()


def require_analysis_access(conn: sqlite3.Connection, kb_id: str) -> None:
    """资料管理者主动发起的字段建议沿用共享库的模型授权，专属库独立管理。"""
    if not conn.execute("SELECT 1 FROM agent_libraries WHERE kb_id=?", (kb_id,)).fetchone():
        require_agent_access(conn, kb_id, KNOWLEDGE_AGENT)


def audit(conn: sqlite3.Connection, actor: Identity, kb_id: str, action: str, target: str):
    # 从事务内已授权的库取租户，避免连接级自定义函数及租户会话变量。
    conn.execute(
        """INSERT INTO audit(tenant_id,actor,kb_id,action,target,created_at)
           SELECT tenant_id,?,id,?,?,? FROM bases WHERE id=?""",
        (actor.user_id, action, target, now(), kb_id),
    )


class Database:
    def __init__(self, path: Path | MySQLDatabase):
        self.mysql = path if isinstance(path, MySQLDatabase) else None
        self.path = self.mysql if self.mysql else path.expanduser().resolve()
        self.tenant = ""

    @property
    def lock_path(self) -> Path:
        if self.mysql:
            return self.mysql.data_dir / f"{self.mysql.name}.knowledge.lock"
        return self.path.with_suffix(self.path.suffix + ".lock")

    def initialize(self):
        if self.mysql:
            # DDL 在 MySQL 中隐式提交。只在启动时建表，不在发布、删库事务里执行。
            schema = Path(__file__).with_name("schema_mysql.sql").read_text(encoding="utf-8")
            with self.connect() as conn:
                conn.executescript(schema)
            return

        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.executescript(Path(__file__).with_name("schema.sql").read_text(encoding="utf-8"))

        with self.connect(write=True) as conn:
            upgrade(conn)

    @contextmanager
    def connect(self, write: bool = False) -> Iterator[sqlite3.Connection]:
        conn = connect(self.path)
        try:
            if not self.mysql:
                conn.execute("PRAGMA foreign_keys=ON")
            conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

    @contextmanager
    def scope(self, actor: Identity, kb_id: str, *, write=False, manage=False, log=False):
        """查询知识库与成员在同一个快照中完成。log 表示只需读权限但需记账。"""
        with self.connect(write=write or manage or log) as conn:
            row = conn.execute(
                """SELECT b.owner, m.access FROM bases b LEFT JOIN members m
                   ON m.kb_id=b.id AND m.user_id=? WHERE b.id=? AND b.tenant_id=?""",
                (actor.user_id, kb_id, (self.tenant or actor.tenant_id)),
            ).fetchone()
            if row is None:
                raise missing()
            manager = actor.role == "admin" or row["owner"] == actor.user_id
            if not manager and not row["access"]:
                raise missing()
            if manage and not manager:
                raise forbidden()
            if write or manage:
                if actor.role == "viewer" or (not manager and row["access"] != "write"):
                    raise forbidden()
            yield conn

    def bases(self, actor: Identity, *, fingerprint: str | None = None) -> list[dict]:
        with self.connect() as conn:
            rows = conn.execute(
                """SELECT b.*, m.access, l.agent_name owner_agent,
                          COALESCE(l.enabled,0) private_enabled,
                          (l.kb_id IS NULL AND COALESCE(a.enabled,1)) agent_enabled,
                          COUNT(d.id) document_count, COALESCE(SUM(v.chunk_count),0) chunk_count,
                          COUNT(CASE WHEN v.vector_state='ready' AND v.native_ready
                             AND (:model IS NULL OR v.embedding_model=:model) THEN 1 END)
                             AS hybrid_document_count
                   FROM bases b LEFT JOIN members m ON m.kb_id=b.id AND m.user_id=:user
                   LEFT JOIN agent_access a ON a.kb_id=b.id AND a.agent_name=:agent
                   LEFT JOIN agent_libraries l ON l.kb_id=b.id
                   LEFT JOIN documents d ON d.kb_id=b.id
                   LEFT JOIN versions v ON v.document_id=d.id AND v.version=d.active_version
                   WHERE b.tenant_id=:tenant AND
                       (:admin OR b.owner=:user OR m.access IS NOT NULL)
                   GROUP BY b.id,m.access,l.agent_name,l.enabled,l.kb_id,a.enabled
                   ORDER BY b.created_at DESC""",
                {
                    "user": actor.user_id,
                    "tenant": (self.tenant or actor.tenant_id),
                    "admin": actor.role == "admin",
                    "agent": KNOWLEDGE_AGENT,
                    "model": fingerprint,
                },
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["chunk_count"] = int(item["chunk_count"])
            item["semantic"] = bool(item["semantic"])
            item["agent_enabled"] = item["agent_enabled"] == 1
            item["private_enabled"] = bool(item["private_enabled"])
            access = item.pop("access")
            owner = actor.role == "admin" or row["owner"] == actor.user_id
            item["can_manage"] = actor.role != "viewer" and owner
            item["can_write"] = actor.role != "viewer" and (owner or access == "write")
            result.append(item)
        return result

    def require_bound_library_manager(self, actor: Identity, kb_id: str) -> None:
        """旧绑定只能由资料管理者调整。已物理删除的库允许从配置中移除。"""
        try:
            with self.scope(actor, kb_id, manage=True):
                pass
        except Problem as exc:
            if exc.status != 404:
                raise
            with self.connect() as conn:
                if conn.execute("SELECT 1 FROM bases WHERE id=?", (kb_id,)).fetchone():
                    raise

    def set_agent_access(self, actor: Identity, kb_id: str, agent_name: str, enabled: bool) -> dict:
        """管理权限、授权变更、在途问答的代次失效和审计在同一写事务中完成。"""
        with self.scope(actor, kb_id, manage=True) as conn:
            if (
                agent_name != KNOWLEDGE_AGENT
                or conn.execute("SELECT 1 FROM agent_libraries WHERE kb_id=?", (kb_id,)).fetchone()
            ):
                raise _agent_forbidden()
            current = _agent_enabled(conn, kb_id, agent_name)
            if type(enabled) is not bool:
                raise Problem(422, "invalid_access", "授权开关必须为布尔值。")
            if current != enabled:
                conn.execute(
                    """INSERT INTO agent_access(kb_id,agent_name,enabled) VALUES (?,?,?)
                       ON CONFLICT(kb_id,agent_name) DO UPDATE SET enabled=excluded.enabled""",
                    (kb_id, agent_name, int(enabled)),
                )
                conn.execute("UPDATE bases SET generation=generation+1 WHERE id=?", (kb_id,))
                # 权限视图变化影响组划分：整库图组停用，全部有效文档重建到新组。
                from . import graph_groups

                graph_groups.retire_groups(conn, kb_id, whole_kb=True)
                audit(
                    conn, actor, kb_id, "agent_enabled" if enabled else "agent_disabled", agent_name
                )
        return {"agent_enabled": enabled}

    def _insert_base(self, conn, actor, name, description="", semantic=True) -> str:
        if actor.role == "viewer":
            raise forbidden()
        kb_id = uid()
        conn.execute(
            """INSERT INTO bases(id,tenant_id,owner,name,description,created_at,
                                 semantic,index_policy)
               VALUES (?,?,?,?,?,?,?,?)""",
            (
                kb_id,
                (self.tenant or actor.tenant_id),
                actor.user_id,
                name,
                description,
                now(),
                int(semantic),
                "hybrid" if semantic else "local",
            ),
        )
        fulltext.create(conn, kb_id)
        audit(conn, actor, kb_id, "base_created", kb_id)
        return kb_id

    def create_base(
        self, actor: Identity, name: str, description: str = "", semantic: bool = True
    ) -> dict:
        try:
            with self.connect(write=True) as conn:
                kb_id = self._insert_base(conn, actor, name, description, semantic)
        except sqlite3.IntegrityError as exc:
            raise Problem(409, "name_taken", "该租户已存在同名知识库，请更换名称。") from exc
        return next(b for b in self.bases(actor) if b["id"] == kb_id)

    def agent_library_owners(self) -> dict[str, str]:
        """仅在启动时还原旧版个人 Agent 的创建者。停用专属库也不会改变归属。"""
        with self.connect() as conn:
            return dict(
                conn.execute(
                    """SELECT l.agent_name, b.owner
                   FROM agent_libraries l JOIN bases b ON b.id=l.kb_id"""
                )
            )

    def agent_library(self, actor: Identity, agent_name: str) -> str:
        """运行时按发布的 Agent 名称查库，调用者不能提供或覆盖专属库 ID。"""
        with self.connect() as conn:
            row = conn.execute(
                """SELECT l.kb_id,l.enabled FROM agent_libraries l JOIN bases b ON b.id=l.kb_id
                   LEFT JOIN members m ON m.kb_id=b.id AND m.user_id=?
                   WHERE l.agent_name=? AND b.tenant_id=? AND
                         (b.owner=? OR m.access IS NOT NULL OR ?)""",
                (
                    actor.user_id,
                    agent_name,
                    (self.tenant or actor.tenant_id),
                    actor.user_id,
                    actor.role == "admin",
                ),
            ).fetchone()
            if not row:
                raise missing()
            if not row["enabled"]:
                raise _agent_forbidden()
            return row["kb_id"]

    @contextmanager
    def configure_agent_library(
        self, actor: Identity, agent_name: str, enabled: bool, *, display_name: str | None = None
    ):
        """发布失败时回滚建库和授权。停用只收回调用权，保留已有资料。"""
        with self.connect(write=True) as conn:
            library = conn.execute(
                """SELECT l.*,b.owner,b.tenant_id FROM agent_libraries l
                   JOIN bases b ON b.id=l.kb_id WHERE l.agent_name=?""",
                (agent_name,),
            ).fetchone()
            if library:
                if library["tenant_id"] != (self.tenant or actor.tenant_id) or (
                    actor.user_id != library["owner"] and actor.role != "admin"
                ):
                    raise missing()
                if actor.role == "viewer":
                    raise forbidden()
                if bool(library["enabled"]) != enabled:
                    kb_id = library["kb_id"]
                    conn.execute(
                        "UPDATE agent_libraries SET enabled=? WHERE kb_id=?", (int(enabled), kb_id)
                    )
                    conn.execute("UPDATE bases SET generation=generation+1 WHERE id=?", (kb_id,))
                    audit(
                        conn,
                        actor,
                        kb_id,
                        "agent_enabled" if enabled else "agent_disabled",
                        agent_name,
                    )
            elif enabled:
                name = f"{display_name or agent_name} 专属知识库"
                if conn.execute(
                    "SELECT 1 FROM bases WHERE tenant_id=? AND name=?",
                    ((self.tenant or actor.tenant_id), name),
                ).fetchone():
                    name += f"（{uid()[:8]}）"
                kb_id = self._insert_base(conn, actor, name, semantic=True)
                conn.execute(
                    "INSERT INTO agent_libraries(agent_name,kb_id,enabled) VALUES (?,?,1)",
                    (agent_name, kb_id),
                )
                audit(conn, actor, kb_id, "agent_enabled", agent_name)
            yield

    def delete_base(self, actor: Identity, kb: str, confirm_name: str) -> None:
        with self.scope(actor, kb, manage=True) as conn:
            if conn.execute(
                "SELECT 1 FROM agent_libraries WHERE kb_id=? AND enabled=1", (kb,)
            ).fetchone():
                raise Problem(409, "library_in_use", "请先在所属 Agent 的配置中停用专属知识库。")
            if (
                conn.execute("SELECT name FROM bases WHERE id=?", (kb,)).fetchone()[0]
                != confirm_name
            ):
                raise Problem(409, "name_mismatch", "请输入完整的知识库名称。")
            # 删除版本之前记录清理任务，即使向量写入仍在进行也由同一消费者收尾。
            conn.execute(
                """INSERT OR IGNORE INTO vector_cleanup
                SELECT v.job_id,d.kb_id,? FROM versions v JOIN documents d ON d.id=v.document_id
                WHERE d.kb_id=? AND v.vector_state!='off'""",
                (now(), kb),
            )
            # 知识图谱 episode 全量排队补删；仅图谱开关开启时索引线程才会实际消费。
            conn.execute(
                """INSERT OR IGNORE INTO graph_cleanup
                SELECT e.episode_uuid,e.group_id,?,? FROM graph_episodes e
                JOIN graph_groups g ON g.group_id=e.group_id WHERE g.kb_id=?""",
                (kb, now(), kb),
            )
            if not self.mysql:
                conn.execute(f"DROP TABLE {fulltext.table(kb)}")
            audit(conn, actor, kb, "base_deleted", kb)
            conn.execute("DELETE FROM bases WHERE id=?", (kb,))
