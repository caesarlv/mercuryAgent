"""把用户的操作和原消息关联。按发言顺序判断新旧，拒绝不误伤同句其他事实。"""

import re
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from hashlib import sha256

from mercury_agent.application.profile import INSTRUCTIONS, note_key

SCHEMA = """
CREATE TABLE IF NOT EXISTS memory_clock(
 user_id TEXT PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE, seq INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS memory_inputs(
 message_id TEXT PRIMARY KEY REFERENCES conversation_messages(id) ON DELETE CASCADE,
 user_id TEXT REFERENCES users(id) ON DELETE CASCADE, thread TEXT, seq INTEGER NOT NULL,
 UNIQUE(user_id,seq));
CREATE INDEX IF NOT EXISTS ix_memory_inputs_thread ON memory_inputs(user_id,thread,seq);
CREATE TABLE IF NOT EXISTS memory_guards(
 user_id TEXT REFERENCES users(id) ON DELETE CASCADE, scope TEXT,target TEXT,
 signature TEXT, seq INTEGER, blocked INTEGER NOT NULL,
 PRIMARY KEY(user_id,scope,target,signature));
CREATE TABLE IF NOT EXISTS memory_exclusions(
 message_id TEXT REFERENCES memory_inputs(message_id) ON DELETE CASCADE,
 start INTEGER,stop INTEGER,decision TEXT, PRIMARY KEY(message_id,start,stop));
CREATE TABLE IF NOT EXISTS memory_sources(
 card_id TEXT REFERENCES memory_cards(id) ON DELETE CASCADE,
 message_id TEXT, start INTEGER,stop INTEGER, evidence_group TEXT, seq INTEGER,
 PRIMARY KEY(card_id,message_id,start,stop,evidence_group));
CREATE INDEX IF NOT EXISTS ix_memory_sources ON memory_sources(message_id);
CREATE TABLE IF NOT EXISTS memory_job_stats(
 job_id TEXT PRIMARY KEY REFERENCES memory_jobs(id) ON DELETE CASCADE, stats TEXT NOT NULL);
-- 只存不透明的上下文标识。删会话、撤销原话或删除自动事实后，不能继续使用旧的 SDK 上文。
CREATE TABLE IF NOT EXISTS memory_native_runs(
 user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
 agent TEXT NOT NULL, thread TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
 token TEXT NOT NULL, PRIMARY KEY(user_id,agent,thread));
CREATE TRIGGER IF NOT EXISTS memory_forget_input AFTER DELETE ON memory_inputs BEGIN
 DELETE FROM memory_native_runs WHERE user_id=old.user_id AND thread=old.thread;
END;
CREATE TRIGGER IF NOT EXISTS memory_forget_exclusion AFTER INSERT ON memory_exclusions BEGIN
 DELETE FROM memory_native_runs WHERE (user_id,thread) IN
 (SELECT user_id,thread FROM memory_inputs WHERE message_id=new.message_id);
END;
CREATE TRIGGER IF NOT EXISTS memory_forget_version AFTER UPDATE OF state ON memory_cards
 WHEN old.kind='fact' AND old.state='active' AND new.state<>'active' BEGIN
 DELETE FROM memory_native_runs WHERE user_id=old.user_id AND thread=old.thread;
END;
CREATE TRIGGER IF NOT EXISTS memory_forget_card AFTER DELETE ON memory_cards
 WHEN old.kind='fact' AND old.state='active' BEGIN
 DELETE FROM memory_native_runs WHERE user_id=old.user_id AND thread=old.thread;
END;
"""


@dataclass
class Origin:
    message_id: str | None
    tools: list = field(default_factory=list)
    resumed_existing: bool = False


current: ContextVar[Origin | None] = ContextVar("memory_origin", default=None)


@contextmanager
def origin(message_id):
    """同轮生产者和保存回复的请求共享工具名与成功状态，不传递工具内容。"""
    token = current.set(Origin(message_id) if message_id is not None else None)
    try:
        yield
    finally:
        current.reset(token)


def tick(db, user):
    # 写事务持有该用户的时钟行锁，读取的序号属于本次递增。
    db.execute(
        """INSERT INTO memory_clock VALUES (?,1) ON CONFLICT(user_id)
           DO UPDATE SET seq=seq+1""",
        (user,),
    )
    return db.execute("SELECT seq FROM memory_clock WHERE user_id=?", (user,)).fetchone()[0]


def register(db, user_id, thread_id, message_id):
    # 仅随新发言保存当时的会话范围，不填补历史消息或缺失的会话绑定。
    db.execute(
        """UPDATE conversation_messages AS m
           SET metadata_json=json_set(m.metadata_json,'$.memory_binding',
               (SELECT json_array(c.agent_name,t.default_scope,t.project)
                FROM conversations c JOIN memory_threads t ON t.thread_id=c.id
                WHERE c.id=m.conversation_id AND c.user_id=m.user_id))
           WHERE m.conversation_id=? AND m.user_id=? AND m.id=? AND m.role='user'
             AND EXISTS (SELECT 1 FROM memory_threads WHERE thread_id=m.conversation_id)""",
        (thread_id, user_id, message_id),
    )
    db.execute(
        "INSERT INTO memory_inputs VALUES (?,?,?,?)",
        (message_id, user_id, thread_id, tick(db, user_id)),
    )


def clear(db, user_id):
    from mercury_agent.application import memory_index, memory_suggestions

    memory_index.reset(db, user_id)
    db.execute("DELETE FROM memory_native_runs WHERE user_id=?", (user_id,))
    memory_suggestions.clear(db, user_id)
    db.execute("DELETE FROM memory_inputs WHERE user_id=?", (user_id,))
    db.execute("DELETE FROM memory_guards WHERE user_id=?", (user_id,))
    tick(db, user_id)


def signature(value):
    text = re.sub(r"[\s，。？！,!?]", "", value.casefold())
    return sha256(text.encode()).hexdigest()


def signatures(topic, text):
    """只存主题、内容指纹。删除标记不复制记忆正文。"""
    return {signature(v) for v in (topic, text, note_key(text)) if v}


def _clause(text, start, stop):
    """扩大到本分句，避免仅遮住“不加糖”后把残留的“我喝咖啡”再次送去整理。"""
    ends = "，,。！？!?；;\n"
    while start > 0 and text[start - 1] not in ends:
        start -= 1
    while stop < len(text) and text[stop] not in ends:
        stop += 1
    return start, stop


def exclude_sources(db, card_id, *, keep=()):
    """在删除或撤回前留下原话区间，不把已失效的片段借给下一批。"""
    rows = db.execute(
        """SELECT s.message_id,s.start,s.stop,m.content FROM memory_sources s
           JOIN memory_inputs i ON s.message_id=i.message_id
           JOIN conversation_messages m ON m.id=s.message_id WHERE s.card_id=?""",
        (card_id,),
    ).fetchall()
    removed = []
    for msg, start, stop, text in rows:
        left, right = _clause(text, start, stop)
        if not any(m == msg and a < right and b > left for m, a, b, _ in keep):
            removed.append((msg, left, right))
    db.executemany("INSERT OR IGNORE INTO memory_exclusions VALUES (?,?,?,'withdrawn')", removed)
    # 一句「小林和小周是后端」可支撑两条事实。删除其中一条后，另一条仍生效，
    # 但展示证据时不能顺带显示已删除的姓名。保留来源位置用于后续核验。
    db.executemany(
        """UPDATE memory_cards SET evidence='' WHERE kind='fact' AND state='active'
           AND id<>? AND id IN (
               SELECT card_id FROM memory_sources WHERE message_id=? AND stop>? AND start<?)""",
        [(card_id, *span) for span in removed],
    )


def change_profile(db, user, field, old_value, new_value):
    if field != INSTRUCTIONS:
        change(db, user, "user", "", field, old_value, new_value)


def withdraw_fact(db, user, scope, target, topic, content, card_id):
    """撤下指定条目。阻止旧任务重写已删除内容，不永久封禁同一主题的其他成员。"""
    seq = tick(db, user)
    exclude_sources(db, card_id)
    # 无来源的历史条目只能用主题序号挡住已排队的旧发言，后续同题新发言不受影响。
    if not db.execute("SELECT 1 FROM memory_sources WHERE card_id=?", (card_id,)).fetchone():
        db.execute(
            "INSERT OR REPLACE INTO memory_guards VALUES (?,?,?,?,?,0)",
            (user, scope, target, signature(topic), seq),
        )
    db.execute(
        "INSERT OR REPLACE INTO memory_guards VALUES (?,?,?,?,?,1)",
        (user, scope, target, signature(content), seq),
    )


def change(db, user, scope, target, topic, old_value, new_value):
    """删除优先于自动提取。后续主动添加同主题可以解除屏蔽。"""
    seq = tick(db, user)
    old = signatures(topic, old_value) if old_value else set()
    new = signatures(topic, new_value) if new_value else set()
    db.executemany(
        "INSERT OR REPLACE INTO memory_guards VALUES (?,?,?,?,?,?)",
        [(user, scope, target, key, seq, int(key not in new)) for key in old | new],
    )
    # 同主题手工条目优先，尤其不能在删掉手工条目后露出旧自动副本。
    for row in db.execute(
        """SELECT id,topic,content FROM memory_cards WHERE user_id=? AND scope=?
           AND target=? AND state='active' AND kind='fact'""",
        (user, scope, target),
    ).fetchall():
        if signatures(row["topic"], row["content"]) & (old | new):
            exclude_sources(db, row["id"])
            db.execute("UPDATE memory_cards SET state='superseded' WHERE id=?", (row["id"],))


def blocked(db, owner, topic, text, seq):
    for key in signatures(topic, text):
        row = db.execute(
            """SELECT seq,blocked FROM memory_guards
               WHERE user_id=? AND scope=? AND target=? AND signature=?""",
            (*owner, key),
        ).fetchone()
        if row and (row["blocked"] or row["seq"] >= seq):
            return True
    return False


def mask(db, message_id, text):
    # 保留位置，便于校验模型引用的原文。排除的片段不能再次作为上文。
    chars = list(text)
    for start, stop in db.execute(
        "SELECT start,stop FROM memory_exclusions WHERE message_id=?", (message_id,)
    ):
        chars[start:stop] = " " * (stop - start)
    return "".join(chars)


def _matches(text, quotes):
    # 优先直接定位逐字引用。一个来源含多个事实时仅遮住命中的部分。
    for quote in quotes:
        if len(quote) >= 2 and quote in text:
            for match in re.finditer(re.escape(quote), text):
                yield _clause(text, *match.span())
            continue
        for part in re.finditer(r"[^，,。！？!?\n；;]+", text):
            phrase = part.group().strip()
            if len(phrase) >= 3 and phrase in quote:
                yield part.span()


def mask_current(db, turn, text):
    """只在本轮能逐字定位到操作对象时，才允许另一句独立自述参加自动整理。"""
    ctx = current.get()
    if not ctx or not ctx.message_id or len(text) < 2:
        return
    row = db.execute(
        """SELECT m.content FROM memory_inputs i JOIN conversation_messages m ON m.id=i.message_id
           WHERE i.message_id=? AND i.user_id=? AND i.thread=?""",
        (ctx.message_id, turn.user, turn.thread),
    ).fetchone()
    if not row or text not in row[0]:
        return
    db.executemany(
        "INSERT OR IGNORE INTO memory_exclusions VALUES (?,?,?,?)",
        [(ctx.message_id, a, b, ctx.message_id) for a, b in _matches(row[0], [text])],
    )


def allow_remainder(db, message_id, metadata):
    if not message_id or not metadata.get("memory_excluded"):
        return
    operations = [
        e["data"]
        for e in metadata.get("activity", [])
        if e.get("data", {}).get("source") == "explicit"
    ]
    if len(operations) != 1 or operations[0].get("status") not in (
        "saved",
        "rejected",
        "unchanged",
    ):
        return
    if db.execute(
        "SELECT 1 FROM memory_exclusions WHERE message_id=? AND decision=?",
        (message_id, message_id),
    ).fetchone():
        metadata.pop("memory_excluded")
        metadata["memory_remainder"] = True


def hold(db, turn, preview, source_quotes):
    """审批前定位引用过的原话。只接受同一账号、同一会话中确实存在的引用。"""
    ctx = current.get()
    if not ctx or not ctx.message_id or preview["action"] == "delete":
        return
    owner = (turn.user, turn.thread)
    record = db.execute(
        "SELECT seq FROM memory_inputs WHERE user_id=? AND thread=? AND message_id=?",
        (*owner, ctx.message_id),
    ).fetchone()
    if not record:
        return
    part = preview["after"].removeprefix(preview["before"]).strip()
    mask_current(db, turn, part)
    # 只有引用前文的操作才可能影响过去的自动提取。
    if not source_quotes and part and part in turn.message:
        return
    rows = db.execute(
        """SELECT i.message_id,m.content FROM memory_inputs i
           JOIN conversation_messages m ON m.id=i.message_id
           WHERE i.user_id=? AND i.thread=? AND i.seq<? AND m.role='user'
           AND coalesce(CAST(json_extract(m.metadata_json,'$.memory_excluded') AS SIGNED),0)=0
           ORDER BY i.seq DESC LIMIT 48""",
        (*owner, record[0]),
    ).fetchall()
    # 仅在服务端定位原句，不会把其他轮次发送给仅写模型。
    quotes = [q.strip() for q in source_quotes if 2 <= len(q.strip()) <= 500]
    if not quotes:
        quotes = [preview["after"].removeprefix(preview["before"]).strip()]
    spans = []
    for quote in quotes:
        for row in rows:
            found = list(_matches(row["content"], [quote]))
            if found:
                spans.extend((row["message_id"], a, b) for a, b in found)
                break
    # 无法逐字对齐的“把刚才这个记下来”，保守冻结被指代的上一轮。
    if not spans and rows and re.search("刚才|上面|前面|之前|这些|这条|上述|以上", turn.message):
        spans = [(rows[0]["message_id"], 0, len(rows[0]["content"]))]
    db.executemany(
        "INSERT OR IGNORE INTO memory_exclusions VALUES (?,?,?,?)",
        [(*part, ctx.message_id) for part in spans],
    )


def resolve(db, turn):
    """拒绝或接管自动内容时移除同源候选。保留其他事实及独立证据。"""
    ctx = current.get()
    if not ctx or not ctx.message_id:
        return
    rows = db.execute(
        """SELECT DISTINCT s.card_id,s.evidence_group FROM memory_exclusions e
           JOIN memory_inputs i ON i.message_id=e.message_id
           JOIN memory_sources s ON s.message_id=e.message_id
           WHERE i.user_id=? AND i.thread=? AND e.decision=?
           AND s.start<e.stop AND s.stop>e.start""",
        (turn.user, turn.thread, ctx.message_id),
    ).fetchall()
    for card, group in rows:
        db.execute("DELETE FROM memory_sources WHERE card_id=? AND evidence_group=?", (card, group))
        remaining = db.execute("SELECT 1 FROM memory_sources WHERE card_id=?", (card,)).fetchone()
        if not remaining:
            db.execute(
                """DELETE FROM memory_cards
                   WHERE id=? AND user_id=? AND kind='fact' AND state='active'""",
                (card, turn.user),
            )
        else:
            db.execute(
                "UPDATE memory_cards SET evidence='' WHERE id=? AND user_id=?", (card, turn.user)
            )


def verified(db, user, thread, sources):
    for message, start, stop, seq in sources:
        if not db.execute(
            """SELECT 1 FROM memory_inputs i JOIN conversation_messages m ON i.message_id=m.id
               WHERE i.message_id=? AND i.user_id=? AND i.thread=? AND i.seq=?
               AND coalesce(CAST(json_extract(m.metadata_json,'$.memory_excluded') AS SIGNED),0)=0
               AND NOT EXISTS(SELECT 1 FROM memory_exclusions e
                 WHERE e.message_id=i.message_id AND e.start<? AND e.stop>?)""",
            (message, user, thread, seq, stop, start),
        ).fetchone():
            return False
    return True


def remember(db, card, group, sources):
    db.executemany(
        "INSERT OR IGNORE INTO memory_sources VALUES (?,?,?,?,?,?)",
        [(card, msg, start, stop, group, seq) for msg, start, stop, seq in sources],
    )
