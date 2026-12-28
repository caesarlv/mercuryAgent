"""记忆账本。SQLite 决定内容是否生效，向量仅用于找候选。"""

import asyncio
import json
import re
from datetime import UTC, datetime, timedelta
from uuid import uuid4

from mercury_agent.application import memory_decisions, memory_index, memory_suggestions
from mercury_agent.application.local_data import _now
from mercury_agent.application.memory_policy import safe_text
from mercury_agent.core.errors import MemoryNotFoundError, ResourceConflictError

SCHEMA = (
    """
CREATE TABLE IF NOT EXISTS memory_bindings(
 user_id TEXT REFERENCES users(id) ON DELETE CASCADE, agent TEXT, project TEXT,
 default_scope TEXT, PRIMARY KEY(user_id,agent));
CREATE TABLE IF NOT EXISTS memory_threads(
 thread_id TEXT PRIMARY KEY REFERENCES conversations(id) ON DELETE CASCADE,
 project TEXT, default_scope TEXT);
CREATE TABLE IF NOT EXISTS memory_cards(
 id TEXT PRIMARY KEY, user_id TEXT REFERENCES users(id) ON DELETE CASCADE,
 scope TEXT, target TEXT, kind TEXT, topic TEXT, content TEXT, state TEXT,
 source TEXT, agent TEXT, thread TEXT, created TEXT, expires TEXT, previous TEXT,
 hits INTEGER DEFAULT 0, importance REAL, confidence REAL, evidence TEXT);
CREATE INDEX IF NOT EXISTS ix_cards_owner ON memory_cards(user_id,state,scope,target,topic);
CREATE TABLE IF NOT EXISTS memory_jobs(
 id TEXT PRIMARY KEY, user_id TEXT REFERENCES users(id) ON DELETE CASCADE,
 agent TEXT, thread TEXT, payload TEXT, status TEXT, attempts INTEGER,
 due REAL, created TEXT, error TEXT, count INTEGER DEFAULT 0);
CREATE INDEX IF NOT EXISTS ix_memory_queue ON memory_jobs(status,due);
CREATE TABLE IF NOT EXISTS memory_session_turns(
 message_id TEXT PRIMARY KEY REFERENCES conversation_messages(id) ON DELETE CASCADE,
 reply_id TEXT UNIQUE NOT NULL REFERENCES conversation_messages(id) ON DELETE CASCADE,
 user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
 thread TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
 finished_ms INTEGER NOT NULL,
 job_id TEXT REFERENCES memory_jobs(id) ON DELETE CASCADE);
CREATE INDEX IF NOT EXISTS ix_session_pending ON memory_session_turns(job_id,thread,finished_ms);
CREATE TABLE IF NOT EXISTS memory_context_turns(
 message_id TEXT PRIMARY KEY REFERENCES memory_inputs(message_id) ON DELETE CASCADE,
 reply_id TEXT UNIQUE NOT NULL REFERENCES conversation_messages(id) ON DELETE CASCADE,
 thread TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE);
CREATE INDEX IF NOT EXISTS ix_context_thread ON memory_context_turns(thread);
CREATE TABLE IF NOT EXISTS memory_runs(
 user_id TEXT PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE, finished TEXT, report TEXT);
CREATE TABLE IF NOT EXISTS preference_changes(
 user_id TEXT REFERENCES users(id) ON DELETE CASCADE, field TEXT, action TEXT,
 source TEXT, created TEXT, thread TEXT);
"""
    + memory_decisions.SCHEMA
    + memory_index.SCHEMA
    + memory_suggestions.SCHEMA
)


def tool_subject(sequence):
    """把能力域翻成检索关键词。禁止在经验中保留参数、文件路径、查询原文。"""
    domains = {
        "weather": "天气 预报",
        "filesystem": "文件 目录",
        "knowledge": "知识库 资料",
        "library": "知识库 资料",
        "search": "搜索",
        "mail": "邮件",
        "count_words": "统计字数",
    }
    return " ".join(dict.fromkeys(v for k, v in domains.items() if k in sequence)) + " "


def normalized(text):
    # 保留 3.12、1,000 等数字间的标点，不能把 3.12 和 312 当成同一事实。
    return re.sub(r"[\s，。！？!?]+|(?<!\d)[,.]|[,.](?!\d)", "", text.casefold())


def binding(db, user, agent, thread=""):
    if thread:
        row = db.execute(
            """SELECT t.project,t.default_scope FROM conversations c
               LEFT JOIN memory_threads t ON c.id=t.thread_id
               WHERE c.id=? AND c.user_id=? AND c.agent_name=?""",
            (thread, user, agent),
        ).fetchone()
        if row:
            return row["project"] or "", row["default_scope"] or "user"
    row = db.execute(
        "SELECT project,default_scope FROM memory_bindings WHERE user_id=? AND agent=?",
        (user, agent),
    ).fetchone()
    return tuple(row) if row else ("", "user")


def target_for(scope, agent, project):
    if scope == "user":
        return ""
    if scope == "agent" and agent:
        return agent
    if scope == "project" and project:
        return project
    raise ResourceConflictError("memory_scope_unbound")


def candidates(db, user, agent, thread=""):
    project, _ = binding(db, user, agent, thread)
    return [
        dict(row)
        for row in db.execute(
            """SELECT * FROM memory_cards WHERE user_id=? AND state='active'
        AND (expires IS NULL OR expires>?) AND (
        scope='user' OR (scope='agent' AND target=?) OR
        (scope='project' AND target=? AND target<>'')) ORDER BY created DESC,rowid DESC""",
            (user, _now(), agent, project),
        )
    ]


def put(
    db,
    user,
    *,
    scope,
    target,
    kind,
    topic,
    content,
    agent,
    thread="",
    source="manual",
    state="active",
    days=None,
    expires_at=None,
    importance=0.8,
    confidence=1.0,
    evidence="",
    uid=None,
    created=None,
    previous_id=None,
):
    """事实按明确的上一版更新，偏好按主题更新。重复消费同一任务不覆盖新版本。"""
    uid = uid or str(uuid4())
    if not safe_text(content) or len(content) > 550 or not safe_text(topic):
        raise ValueError("记忆内容不合规")
    if db.execute("SELECT 1 FROM memory_cards WHERE id=?", (uid,)).fetchone():
        return uid
    previous = None
    if kind == "fact" and previous_id is not None:
        previous = db.execute(
            """SELECT * FROM memory_cards WHERE user_id=? AND scope=? AND target=?
            AND kind='fact' AND topic=? AND state='active' AND id=?""",
            (user, scope, target, topic, previous_id),
        ).fetchone()
        if not previous:
            raise ResourceConflictError("stale_memory_version")
    elif kind not in ("fact", "episode"):
        previous = db.execute(
            """SELECT * FROM memory_cards WHERE user_id=? AND scope=? AND target=?
            AND kind=? AND topic=? AND state=? ORDER BY rowid DESC LIMIT 1""",
            (user, scope, target, kind, topic, state),
        ).fetchone()
    now = created or _now()
    expiry = expires_at or (
        (datetime.fromisoformat(now) + timedelta(days=days)).isoformat(timespec="milliseconds")
        if days
        else None
    )
    if kind == "preference" and state == "active":
        memory_decisions.change(
            db, user, scope, target, topic, previous["content"] if previous else "", content
        )
    if previous:
        if previous["content"] == content and previous["expires"] == expiry:
            return previous["id"]
        db.execute("UPDATE memory_cards SET state='superseded' WHERE id=?", (previous["id"],))
    db.execute(
        """INSERT INTO memory_cards
      (id,user_id,scope,target,kind,topic,content,state,source,agent,thread,created,expires,
       previous,importance,confidence,evidence) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            uid,
            user,
            scope,
            target,
            kind,
            topic,
            content,
            state,
            source,
            agent,
            thread,
            now,
            expiry,
            previous["id"] if previous else None,
            importance,
            confidence,
            evidence,
        ),
    )
    return uid


class MemoryStore:
    def __init__(self, records):
        self.records = records

    async def run(self, fn, *args, write=False, **kwargs):
        def execute():
            with self.records._connection() as db:
                if write:
                    db.execute("BEGIN IMMEDIATE")
                return fn(db, *args, **kwargs)

        return await asyncio.to_thread(execute)

    async def bind(self, user, agent, project, default_scope):
        target_for(default_scope, agent, project)

        def save(db):
            db.execute(
                "INSERT OR REPLACE INTO memory_bindings VALUES (?,?,?,?)",
                (user, agent, project, default_scope),
            )

        await self.run(save, write=True)

    async def dashboard(self, user, agent):
        def load(db):
            project, scope = binding(db, user, agent)
            cards = [
                dict(r)
                for r in db.execute(
                    """SELECT * FROM memory_cards WHERE user_id=?
              AND (scope='user' OR (scope='agent' AND target=?) OR
                (scope='project' AND target=?)) ORDER BY rowid DESC LIMIT 120""",
                    (user, agent, project),
                )
            ]
            for card in cards:
                if (
                    card["expires"]
                    and card["expires"] <= _now()
                    and card["state"] in ("pending", "active")
                ):
                    card["state"] = "expired"
            jobs = [
                dict(r)
                for r in db.execute(
                    """SELECT id,agent,status,created,attempts,error,count,
                CASE WHEN id LIKE 'session:%' THEN 'session' ELSE 'turn' END AS kind
                FROM memory_jobs WHERE user_id=? AND agent=? ORDER BY rowid DESC LIMIT 15""",
                    (user, agent),
                )
            ]
            for job in jobs:
                row = db.execute(
                    "SELECT stats FROM memory_job_stats WHERE job_id=?", (job["id"],)
                ).fetchone()
                job["stats"] = json.loads(row[0]) if row else {}
            waiting = db.execute(
                """SELECT count(*) FROM (
                SELECT t.thread FROM memory_session_turns t JOIN conversations c ON c.id=t.thread
                JOIN memory_inputs i ON i.message_id=t.message_id AND i.user_id=t.user_id
                WHERE t.user_id=? AND c.user_id=? AND c.agent_name=? AND t.job_id IS NULL
                GROUP BY t.thread) AS pending_threads""",
                (user, user, agent),
            ).fetchone()[0]
            last = db.execute("SELECT * FROM memory_runs WHERE user_id=?", (user,)).fetchone()
            changes = [
                dict(r)
                for r in db.execute(
                    """SELECT field,action,source,created,thread
                FROM preference_changes WHERE user_id=? ORDER BY rowid DESC LIMIT 20""",
                    (user,),
                )
            ]
            return {
                "project": project,
                "default_scope": scope,
                "cards": cards,
                "jobs": jobs,
                "waiting_sessions": waiting,
                "index_sync": memory_index.status(db, user, agent),
                "changes": changes,
                "dream": json.loads(last["report"]) | {"finished": last["finished"]}
                if last
                else None,
            }

        return await self.run(load)

    @staticmethod
    def review_card(db, user, uid, action):
        """页面与记忆工具共用删除与撤销逻辑，可嵌入同一版本校验事务。"""
        card = db.execute(
            "SELECT * FROM memory_cards WHERE user_id=? AND id=?", (user, uid)
        ).fetchone()
        if not card:
            raise MemoryNotFoundError
        if (
            card["kind"] in ("fact", "preference")
            and card["state"] == "active"
            and action in ("delete", "invalidate")
        ):
            if card["kind"] == "fact":
                memory_decisions.withdraw_fact(
                    db, user, card["scope"], card["target"], card["topic"], card["content"], uid
                )
            else:
                memory_decisions.change(
                    db, user, card["scope"], card["target"], card["topic"], card["content"], ""
                )
        if action == "delete":
            if card["kind"] != "fact" or card["state"] != "active":
                memory_decisions.exclude_sources(db, uid)
            if card["kind"] == "procedure":
                # 用户主动删除经验后，旧记录不应使它重新出现。
                db.execute(
                    """UPDATE memory_cards SET evidence='dismissed' WHERE user_id=?
                     AND agent=? AND kind='episode' AND topic=?""",
                    (user, card["agent"], card["topic"]),
                )
            db.execute("DELETE FROM memory_cards WHERE id=?", (uid,))
            return
        if action == "invalidate" and card["state"] == "active":
            db.execute("UPDATE memory_cards SET state='invalid' WHERE id=?", (uid,))
            return
        if (
            card["state"] != "pending"
            or action not in ("approve", "reject")
            or (card["expires"] and card["expires"] <= _now())
        ):
            raise ResourceConflictError("stale_review")
        if action == "approve":
            if card["source"] == "suggestion" and not memory_suggestions.valid(db, card):
                raise ResourceConflictError("stale_review")
            db.execute(
                """UPDATE memory_cards SET state='superseded' WHERE user_id=?
             AND scope=? AND target=? AND kind=? AND topic=? AND state='active'""",
                (user, card["scope"], card["target"], card["kind"], card["topic"]),
            )
        db.execute(
            "UPDATE memory_cards SET state=? WHERE id=?",
            ("active" if action == "approve" else "rejected", uid),
        )

    async def review(self, user, uid, action):
        await self.run(self.review_card, user, uid, action, write=True)

    async def dream(self, user):
        """离线清理过期项、失效建议和旧任务。只合并同范围且有效期相同的重复事实。"""

        def compact(db):
            now = _now()
            for row in db.execute(
                """SELECT id FROM memory_cards WHERE user_id=? AND kind='fact'
                   AND state='active' AND expires<=?""",
                (user, now),
            ).fetchall():
                memory_decisions.exclude_sources(db, row[0])
            expired = db.execute(
                """UPDATE memory_cards SET state='expired' WHERE user_id=?
             AND state IN ('active','pending') AND expires<=?""",
                (user, now),
            ).rowcount
            for card in db.execute(
                """SELECT * FROM memory_cards WHERE user_id=? AND source='suggestion'
                   AND state='pending'""",
                (user,),
            ).fetchall():
                if not memory_suggestions.valid(db, card):
                    db.execute("UPDATE memory_cards SET state='invalid' WHERE id=?", (card["id"],))
            seen = {}
            merged = 0
            for row in db.execute(
                """SELECT * FROM memory_cards WHERE user_id=? AND state='active'
                AND kind='fact' ORDER BY created DESC,rowid DESC""",
                (user,),
            ).fetchall():
                key = (row["scope"], row["target"], row["expires"], normalized(row["content"]))
                if key in seen:
                    db.execute(
                        "UPDATE OR IGNORE memory_sources SET card_id=? WHERE card_id=?",
                        (seen[key], row["id"]),
                    )
                    db.execute("UPDATE memory_cards SET state='merged' WHERE id=?", (row["id"],))
                    db.execute(
                        "UPDATE memory_cards SET hits=hits+? WHERE id=?", (row["hits"], seen[key])
                    )
                    merged += 1
                else:
                    seen[key] = row["id"]
            purged = db.execute(
                """DELETE FROM memory_jobs WHERE user_id=? AND status IN ('done','failed')
                 AND created<?""",
                (user, (datetime.now(UTC) - timedelta(days=7)).isoformat()),
            ).rowcount
            # 工具调用完成无法证明用户的目标达成。暂停自动提议流程，保留旧接口计数。
            report = dict(expired=expired, merged=merged, proposed=0, purged=purged)
            db.execute(
                "INSERT OR REPLACE INTO memory_runs VALUES (?,?,?)", (user, now, json.dumps(report))
            )
            return report

        return await self.run(compact, write=True)
