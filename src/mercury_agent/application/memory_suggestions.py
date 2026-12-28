"""同范围内的重复偏好只形成待确认建议，不写个人指令或自动事实。"""

import json
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from hashlib import sha256

from mercury_agent.application import memory_decisions as decisions
from mercury_agent.application.local_data import _now
from mercury_agent.application.profile import INSTRUCTIONS, valid_field

# 每个会话只计最后一次。同一主题若出现相反要求，不能把两种要求凑够三次。
# 弱信号仅存指纹与消息位置。用户删除待审或已拒绝的卡片时保留防重标记。
SCHEMA = """
CREATE TABLE IF NOT EXISTS memory_suggestion_signals(
    user_id TEXT REFERENCES users(id) ON DELETE CASCADE,scope TEXT,target TEXT,topic_key TEXT,
    thread TEXT REFERENCES conversations(id) ON DELETE CASCADE,
    value_key TEXT,spoken TEXT,seq INTEGER,refs TEXT,
    PRIMARY KEY(user_id,scope,target,topic_key,thread));
CREATE TABLE IF NOT EXISTS memory_suggestion_reviews(
    user_id TEXT REFERENCES users(id) ON DELETE CASCADE,scope TEXT,target TEXT,topic_key TEXT,
    card_id TEXT REFERENCES memory_cards(id) ON DELETE SET NULL,
    PRIMARY KEY(user_id,scope,target,topic_key));
"""


def clear(db, user):
    db.execute("DELETE FROM memory_suggestion_signals WHERE user_id=?", (user,))
    db.execute("DELETE FROM memory_suggestion_reviews WHERE user_id=?", (user,))


def _key(text):
    from mercury_agent.application.memory_store import normalized

    return sha256(normalized(text).encode()).hexdigest()


def _cutoff():
    return (datetime.now(UTC) - timedelta(days=30)).isoformat(timespec="milliseconds")


def _protected(db, owner, topic, text):
    if topic.casefold() == INSTRUCTIONS or not valid_field(topic, text):
        return True
    return (
        db.execute(
            """SELECT 1 FROM user_profile WHERE user_id=? AND (field=? OR value=?)
           UNION ALL SELECT 1 FROM memory_cards WHERE user_id=? AND scope=? AND target=?
             AND kind IN ('preference','fact') AND state='active'
             AND (expires IS NULL OR expires>?) AND (topic=? OR content=?) LIMIT 1""",
            (owner[0], topic, text, *owner, _now(), topic, text),
        ).fetchone()
        is not None
    )


def _verified(db, owner, topic, text, thread, sources):
    """登记、跨会话汇总、最终批准三处均检查原话和用户后来的决定。"""
    user, scope, target = owner
    if not sources or not decisions.verified(db, user, thread, sources):
        return None
    if decisions.blocked(db, owner, topic, text, min(ref[3] for ref in sources)):
        return None
    cutoff, now = _cutoff(), _now()
    for msg, start, stop, _ in sources:
        row = db.execute(
            """SELECT m.created_at FROM conversation_messages m
               JOIN conversations c ON c.id=m.conversation_id AND c.user_id=m.user_id
               JOIN memory_threads t ON t.thread_id=c.id
               WHERE m.id=? AND c.id=? AND c.user_id=? AND m.role='user' AND m.status='completed'
               AND t.default_scope=? AND CASE t.default_scope WHEN 'agent' THEN c.agent_name
                 WHEN 'project' THEN t.project WHEN 'user' THEN '' END=?
               AND coalesce(CAST(json_extract(m.metadata_json,'$.review_excluded') AS SIGNED),0)=0
               AND m.created_at BETWEEN ? AND ? AND length(m.content)>=?""",
            (msg, thread, user, scope, target, cutoff, now, stop),
        ).fetchone()
        if not row or not 0 <= start < stop:
            return None
    return row[0]


def valid(db, card) -> bool:
    """批准只认最初展示时的三组依据，不能拿后来发来的消息替补。"""
    if card["source"] != "suggestion" or card["state"] != "pending":
        return False
    owner = (card["user_id"], card["scope"], card["target"])
    topic, text = card["topic"], card["content"]
    if _protected(db, owner, topic, text):
        return False
    groups = defaultdict(list)
    for thread, msg, start, stop, seq in db.execute(
        """SELECT evidence_group,message_id,start,stop,seq FROM memory_sources
           WHERE card_id=? ORDER BY seq""",
        (card["id"],),
    ):
        groups[thread].append((msg, start, stop, seq))
    return len(groups) == 3 and all(
        _verified(db, owner, topic, text, thread, refs) for thread, refs in groups.items()
    )


def propose(db, job, payload, fact, sources) -> bool:
    """仅在新增一条待确认建议时返回 True。由抽取任务的提交事务调用。"""
    from mercury_agent.application.memory_store import put

    owner = (job["user_id"], payload["scope"], payload["target"])
    thread, topic, text = job["thread"], fact.topic, fact.text
    if (
        fact.action != "suggest"
        or payload.get("single")
        or fact.days
        or _protected(db, owner, topic, text)
    ):
        return False
    spoken = _verified(db, owner, topic, text, thread, sources)
    if not spoken:
        return False
    key, value = (*owner, _key(topic)), _key(text)
    prior = db.execute(
        """SELECT r.card_id,c.state,c.content FROM memory_suggestion_reviews r
           LEFT JOIN memory_cards c ON c.id=r.card_id
           WHERE r.user_id=? AND r.scope=? AND r.target=? AND r.topic_key=?""",
        key,
    ).fetchone()
    if prior and (not prior["card_id"] or prior["state"] in ("rejected", "active")):
        return False
    db.execute(
        "DELETE FROM memory_suggestion_signals WHERE user_id=? AND spoken<?",
        (owner[0], _cutoff()),
    )
    # 更新只允许向前推进序号。结合唯一键，重复信号或较早的任务不能覆盖新值。
    seq, refs = sources[-1][3], json.dumps(sources)
    changed = db.execute(
        """UPDATE memory_suggestion_signals SET value_key=?,spoken=?,seq=?,refs=?
           WHERE user_id=? AND scope=? AND target=? AND topic_key=? AND thread=? AND seq<?""",
        (value, spoken, seq, refs, *key, thread, seq),
    )
    if not changed.rowcount:
        inserted = db.execute(
            "INSERT OR IGNORE INTO memory_suggestion_signals VALUES (?,?,?,?,?,?,?,?,?)",
            (*key, thread, value, spoken, seq, refs),
        )
        if not inserted.rowcount:
            return False
    if prior and prior["state"] == "pending":
        card = db.execute("SELECT * FROM memory_cards WHERE id=?", (prior["card_id"],)).fetchone()
        if _key(card["content"]) == value and valid(db, card):
            return False
        db.execute("UPDATE memory_cards SET state='invalid' WHERE id=?", (card["id"],))
    groups = {}
    for tid, candidate, raw in db.execute(
        """SELECT thread,value_key,refs FROM memory_suggestion_signals
           WHERE user_id=? AND scope=? AND target=? AND topic_key=? ORDER BY seq DESC""",
        key,
    ):
        refs = json.loads(raw)
        if not _verified(db, owner, topic, text, tid, refs):
            continue
        if candidate != value:
            return False
        groups[tid] = refs
        if len(groups) == 3:
            break
    if len(groups) < 3:
        return False
    uid = put(
        db,
        owner[0],
        scope=owner[1],
        target=owner[2],
        agent=job["agent"],
        thread=thread,
        kind="preference",
        state="pending",
        source="suggestion",
        topic=topic,
        content=text,
        evidence="近 30 天内，3 个不同会话提出了相同偏好",
    )
    for tid, refs in groups.items():
        decisions.remember(db, uid, tid, refs)
    db.execute("INSERT OR REPLACE INTO memory_suggestion_reviews VALUES (?,?,?,?,?)", (*key, uid))
    return True
