"""本地数据层。按知识库授权，读写都在确定访问范围之后进行。"""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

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


def audit(conn: sqlite3.Connection, actor: Identity, kb_id: str, action: str, target: str):
    conn.execute(
        "INSERT INTO audit(tenant_id,actor,kb_id,action,target,created_at) VALUES (?,?,?,?,?,?)",
        (actor.tenant_id, actor.user_id, kb_id, action, target, now()),
    )


class Database:
    def __init__(self, path: Path):
        self.path = path.expanduser().resolve()

    def initialize(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.executescript(Path(__file__).with_name("schema.sql").read_text(encoding="utf-8"))

        with self.connect(write=True) as conn:
            upgrade(conn)

    @contextmanager
    def connect(self, write: bool = False) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=15)
        conn.row_factory = sqlite3.Row
        try:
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
                (actor.user_id, kb_id, actor.tenant_id),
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

    def bases(self, actor: Identity) -> list[dict]:
        with self.connect() as conn:
            rows = conn.execute(
                """SELECT b.*, m.access, COUNT(d.id) document_count,
                          COALESCE(SUM(v.chunk_count),0) chunk_count
                   FROM bases b LEFT JOIN members m ON m.kb_id=b.id AND m.user_id=:user
                   LEFT JOIN documents d ON d.kb_id=b.id
                   LEFT JOIN versions v ON v.document_id=d.id AND v.version=d.active_version
                   WHERE b.tenant_id=:tenant AND
                       (:admin OR b.owner=:user OR m.access IS NOT NULL)
                   GROUP BY b.id ORDER BY b.created_at DESC""",
                {"user": actor.user_id, "tenant": actor.tenant_id, "admin": actor.role == "admin"},
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["semantic"] = bool(item["semantic"])
            access = item.pop("access")
            owner = actor.role == "admin" or row["owner"] == actor.user_id
            item["can_manage"] = actor.role != "viewer" and owner
            item["can_write"] = actor.role != "viewer" and (owner or access == "write")
            result.append(item)
        return result

    def create_base(
        self, actor: Identity, name: str, description: str = "", semantic: bool = False
    ) -> dict:
        if actor.role == "viewer":
            raise forbidden()
        kb_id = uid()
        try:
            with self.connect(write=True) as conn:
                conn.execute(
                    """INSERT INTO bases(id,tenant_id,owner,name,description,created_at,semantic)
                    VALUES (?,?,?,?,?,?,?)""",
                    (
                        kb_id,
                        actor.tenant_id,
                        actor.user_id,
                        name,
                        description,
                        now(),
                        int(semantic),
                    ),
                )
                fulltext.create(conn, kb_id)
                audit(conn, actor, kb_id, "base_created", kb_id)
        except sqlite3.IntegrityError as exc:
            raise Problem(409, "name_taken", "该租户已存在同名知识库，请更换名称。") from exc
        return next(b for b in self.bases(actor) if b["id"] == kb_id)

    def delete_base(self, actor: Identity, kb: str, confirm_name: str) -> None:
        with self.scope(actor, kb, manage=True) as conn:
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
            conn.execute(f"DROP TABLE {fulltext.table(kb)}")
            conn.execute("DELETE FROM bases WHERE id=?", (kb,))
            audit(conn, actor, kb, "base_deleted", kb)
