"""个人图谱的持久化队列。调用方持有写事务，抽取和图数据库操作在事务外执行。"""

import sqlite3
import time
from uuid import uuid4

from mercury_agent.infra.sql_store import is_mysql

# 删除任务必须独立于用户、卡片和笔记的生命周期。只保留删除图所需的两个 ID，
# 以及领取和退避状态。撤销运行中的任务时，旧的领取凭证也一并作废。
_RETIRE = """UPDATE memory_graph_jobs
    SET op='delete',source=NULL,source_id=NULL,status='queued',attempts=0,
        due=0,token=NULL,error=NULL,entity_count=0,relation_count=0
    WHERE op='upsert'"""


def _triggers(table: str, source: str, key: str, columns: tuple[str, ...]) -> str:
    """两类来源复用相同规则。表名和列名只来自本模块常量。"""
    changed = " OR ".join(f"OLD.{name} IS NOT NEW.{name}" for name in columns)
    retire = f"{_RETIRE} AND source='{source}' AND source_id=OLD.{key} AND user_id=OLD.user_id;"
    enqueue = f"""
        INSERT INTO memory_graph_jobs(memory_id,user_id,source,source_id,op)
        SELECT lower(hex(randomblob(16))),user_id,source,source_id,'upsert'
        FROM memory_graph_sources WHERE source='{source}'
          AND user_id=NEW.user_id AND source_id=NEW.{key}
          AND (SELECT enabled FROM memory_graph_config)=1;
    """
    # REPLACE 的隐式删除不一定触发 DELETE。即使同一个主键被重用也要先注销旧图。
    replace = f"{_RETIRE} AND source='{source}' AND source_id=NEW.{key}"
    if source == "profile":
        replace += " AND user_id=NEW.user_id"
    return f"""
    CREATE TRIGGER IF NOT EXISTS graph_{source}_insert AFTER INSERT ON {table} BEGIN
        {replace};
        {enqueue}
    END;
    CREATE TRIGGER IF NOT EXISTS graph_{source}_update AFTER UPDATE OF {",".join(columns)}
    ON {table} WHEN {changed} BEGIN
        {retire}
        {enqueue}
    END;
    CREATE TRIGGER IF NOT EXISTS graph_{source}_delete AFTER DELETE ON {table} BEGIN
        {retire}
    END;
    """


SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS memory_graph_config(
        id INTEGER PRIMARY KEY CHECK(id=1), enabled INTEGER NOT NULL CHECK(enabled IN (0,1)));
    INSERT OR IGNORE INTO memory_graph_config VALUES (1,0);
    CREATE TABLE IF NOT EXISTS memory_graph_jobs(
        memory_id TEXT PRIMARY KEY NOT NULL, user_id TEXT NOT NULL,
        source TEXT, source_id TEXT, op TEXT NOT NULL CHECK(op IN ('upsert','delete')),
        status TEXT NOT NULL DEFAULT 'queued', attempts INTEGER NOT NULL DEFAULT 0,
        due REAL NOT NULL DEFAULT 0, token TEXT, error TEXT,
        entity_count INTEGER NOT NULL DEFAULT 0, relation_count INTEGER NOT NULL DEFAULT 0,
        UNIQUE(user_id,source,source_id));
    CREATE INDEX IF NOT EXISTS ix_graph_queue ON memory_graph_jobs(status,op,due);
    CREATE INDEX IF NOT EXISTS ix_graph_card ON memory_graph_jobs(source_id) WHERE source='card';

    -- 此视图不存副本。新版本登记、抽取前复核和查询共用同一准入条件。
    CREATE VIEW IF NOT EXISTS memory_graph_sources AS
        SELECT 'card' source,id source_id,user_id,coalesce(agent,'') agent,scope,target,
               kind,content,created
        FROM memory_cards WHERE state='active' AND trim(content)<>''
          AND (kind='fact' OR (kind='preference' AND topic LIKE 'note:%'))
          AND (scope='user' OR (scope IN ('agent','project') AND target<>''))
          AND (expires IS NULL OR julianday(expires)>julianday('now'))
        UNION ALL
        SELECT 'profile',field,user_id,'','user','','preference',value,updated_at
        FROM user_profile WHERE field LIKE 'note:%' AND trim(value)<>'';
    """
    + _triggers(
        "memory_cards",
        "card",
        "id",
        (
            "id",
            "user_id",
            "agent",
            "scope",
            "target",
            "kind",
            "topic",
            "content",
            "state",
            "expires",
        ),
    )
    + _triggers("user_profile", "profile", "field", ("user_id", "field", "value"))
)


def set_enabled(db: sqlite3.Connection, enabled: bool) -> None:
    """只控制新建图和领取抽取任务。关闭期间照常记录失效，不回填历史数据。"""
    db.execute("UPDATE memory_graph_config SET enabled=? WHERE id=1", (int(enabled),))


def recover(db: sqlite3.Connection) -> None:
    """单消费者启动时回收中断任务。新领取凭证防止旧回执覆盖新状态。"""
    db.execute(
        """UPDATE memory_graph_jobs SET status='queued',due=0,token=NULL
           WHERE status='running'"""
    )


def expire(db: sqlite3.Connection) -> int:
    """时钟跨过有效期时不一定发生卡片更新，定期将失效版本转成删除任务。"""
    return db.execute(
        _RETIRE
        + """ AND NOT EXISTS (
            SELECT 1 FROM memory_graph_sources s WHERE s.user_id=memory_graph_jobs.user_id
            AND s.source=memory_graph_jobs.source AND s.source_id=memory_graph_jobs.source_id)"""
    ).rowcount


def claim(db: sqlite3.Connection) -> dict | None:
    """优先清理已撤销的数据，再按到期顺序领取抽取任务。领取时不返回正文。"""
    if is_mysql(db):
        row = db.execute(
            """SELECT memory_id,user_id,op,attempts,source,source_id FROM memory_graph_jobs
               WHERE status='queued' AND due<=?
                 AND (op='delete' OR (SELECT enabled FROM memory_graph_config)=1)
               ORDER BY op,due,rowid LIMIT 1 FOR UPDATE SKIP LOCKED""",
            (time.time(),),
        ).fetchone()
        if not row:
            return None
        job = dict(row, attempts=row["attempts"] + 1, token=uuid4().hex)
        db.execute(
            """UPDATE memory_graph_jobs SET status='running',attempts=:attempts,token=:token
               WHERE memory_id=:memory_id""",
            job,
        )
    else:
        row = db.execute(
            """UPDATE memory_graph_jobs SET status='running',attempts=attempts+1,
                      token=lower(hex(randomblob(16)))
               WHERE memory_id=(
                   SELECT memory_id FROM memory_graph_jobs WHERE status='queued' AND due<=?
                     AND (op='delete' OR (SELECT enabled FROM memory_graph_config)=1)
                   ORDER BY op,due,rowid LIMIT 1)
               RETURNING memory_id,user_id,op,attempts,token,source,source_id""",
            (time.time(),),
        ).fetchone()
        if row is None:
            return None
        job = dict(row)
    agent = None
    if job.pop("source") == "card":
        agent = db.execute(
            "SELECT agent FROM memory_cards WHERE id=? AND user_id=?",
            (job["source_id"], job["user_id"]),
        ).fetchone()
    job.pop("source_id")
    job["agent"] = (agent[0] or "") if agent else ""
    return job


_SOURCES = """SELECT j.memory_id,j.user_id,j.status,j.attempts,j.error,
                     j.entity_count,j.relation_count,s.agent,s.scope,s.target,
                     s.kind,s.content,s.created
              FROM memory_graph_jobs j JOIN memory_graph_sources s
                USING(user_id,source,source_id)
              WHERE j.op='upsert' AND j.user_id=:user_id"""
_LEASE = """memory_id=:memory_id AND user_id=:user_id AND op=:op
            AND status='running' AND token=:token"""


def current(db: sqlite3.Connection, job: dict) -> dict | None:
    """仅当前领取者可读取仍生效的同一版本，不能用原卡片 ID 或笔记名追到新版。"""
    row = db.execute(
        _SOURCES
        + """ AND j.memory_id=:memory_id AND j.status='running' AND j.token=:token
              AND (SELECT enabled FROM memory_graph_config)=1""",
        job,
    ).fetchone()
    return dict(row) if row else None


def cancel(db: sqlite3.Connection, job: dict) -> bool:
    """撤权时丢弃抽取任务，清理可能已写出的数据。删除本身不能被取消。"""
    return bool(db.execute(f"{_RETIRE} AND {_LEASE}", job).rowcount)


def finish(
    db: sqlite3.Connection,
    job: dict,
    *,
    error=None,
    entity_count: int = 0,
    relation_count: int = 0,
) -> bool:
    """提交回执。抽取最多尝试三次，删除失败则持续退避到成功为止。"""
    remove = job["op"] == "delete"
    if not remove and not current(db, job):
        if not cancel(db, job):
            # 撤销后图写入才返回，之前的清理可能已执行。重新确保清理任务存在，
            # 但不能触碰已被另一消费者重新领取的有效版本。
            db.execute(
                """INSERT OR IGNORE INTO memory_graph_jobs(memory_id,user_id,op)
                   VALUES (:memory_id,:user_id,'delete')""",
                job,
            )
            db.execute(
                """UPDATE memory_graph_jobs SET status='queued',due=0,token=NULL
                   WHERE memory_id=:memory_id AND user_id=:user_id
                     AND op='delete' AND status='running'""",
                job,
            )
        return False
    if error is not None:
        attempts = job["attempts"]
        delay = min(3600, 5 * 2 ** min(attempts - 1, 10))
        values = {
            "status": "queued" if remove or attempts < 3 else "failed",
            "due": time.time() + delay,
            "error": "graph_delete_failed" if remove else "graph_build_failed",
        }
        changed = db.execute(
            f"""UPDATE memory_graph_jobs SET status=:status,due=:due,error=:error,
                token=NULL WHERE {_LEASE}""",
            job | values,
        )
    elif remove:
        changed = db.execute(f"DELETE FROM memory_graph_jobs WHERE {_LEASE}", job)
    else:
        changed = db.execute(
            f"""UPDATE memory_graph_jobs SET status='ready',error=NULL,token=NULL,due=0,
                entity_count=:entities,relation_count=:relations WHERE {_LEASE}""",
            job | {"entities": entity_count, "relations": relation_count},
        )
    return bool(changed.rowcount)


def retry(db: sqlite3.Connection, user_id: str, memory_id: str) -> bool:
    """仅重新提交本人仍有效且已经失败的抽取任务。"""
    return bool(
        db.execute(
            """UPDATE memory_graph_jobs SET status='queued',attempts=0,due=0,error=NULL
               WHERE memory_id=? AND user_id=? AND op='upsert' AND status='failed'
                 AND (SELECT enabled FROM memory_graph_config)=1
                 AND EXISTS (SELECT 1 FROM memory_graph_sources s
                    WHERE s.user_id=memory_graph_jobs.user_id
                      AND s.source=memory_graph_jobs.source
                      AND s.source_id=memory_graph_jobs.source_id)""",
            (memory_id, user_id),
        ).rowcount
    )


def visible(
    db: sqlite3.Connection, user_id: str, agent: str, project: str, *, thread: str = ""
) -> list[dict]:
    """项目参数只用于缩小范围，仍须符合服务端绑定，历史对话使用其固定绑定。"""
    from mercury_agent.application.memory_store import binding

    bound, _ = binding(db, user_id, agent, thread)
    rows = db.execute(
        _SOURCES
        + """ AND (s.scope='user' OR (s.scope='agent' AND s.target=:agent)
               OR (s.scope='project' AND s.target=:project AND s.target<>''))
              ORDER BY s.created DESC,j.rowid DESC""",
        {"user_id": user_id, "agent": agent, "project": project if bound == project else ""},
    )
    return [dict(row) for row in rows]
