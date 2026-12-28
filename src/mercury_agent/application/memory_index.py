"""事实索引的持久化队列。SQLite 卡片在索引完成前就可供本地检索。"""

import asyncio
import logging
import time

from mercury_agent.application.local_data import _now
from mercury_agent.application.memory_policy import safe_text
from mercury_agent.core.errors import MemoryUnavailableError

logger = logging.getLogger(__name__)
trace = logging.getLogger("mercury_agent.memory_jobs")

# 一张卡片对应一个不可变版本。保留同步完成的标记，用于发现索引丢失。
# 没有登记的历史卡片不补建。删除卡片时一并移除任务，不另存正文、证据或模型输出。
SCHEMA = """
CREATE TABLE IF NOT EXISTS memory_index_jobs(
    card_id TEXT PRIMARY KEY REFERENCES memory_cards(id) ON DELETE CASCADE,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    agent TEXT NOT NULL, scope TEXT NOT NULL, target TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'queued', attempts INTEGER NOT NULL DEFAULT 0,
    due REAL NOT NULL DEFAULT 0, error TEXT);
CREATE INDEX IF NOT EXISTS ix_index_queue ON memory_index_jobs(status,due);
CREATE INDEX IF NOT EXISTS ix_index_owner ON memory_index_jobs(user_id,agent);
"""

_ACTIVE = """c.state='active' AND c.kind='fact' AND (c.expires IS NULL OR c.expires>?)"""
_JOIN = """FROM memory_index_jobs j JOIN memory_cards c
    ON c.id=j.card_id AND c.user_id=j.user_id AND c.agent=j.agent
       AND c.scope=j.scope AND c.target=j.target"""


def enqueue(db, user, card_id, *, indexed=False):
    """在提交新事实的同一事务中调用。重复登记不重置退避时间。"""
    db.execute(
        f"""INSERT INTO memory_index_jobs(card_id,user_id,agent,scope,target,status)
            SELECT c.id,c.user_id,c.agent,c.scope,c.target,? FROM memory_cards c
            WHERE c.id=? AND c.user_id=? AND {_ACTIVE}
            ON CONFLICT(card_id) DO NOTHING""",
        ("done" if indexed else "queued", card_id, user, _now()),
    )


def reset(db, user):
    db.execute("DELETE FROM memory_index_jobs WHERE user_id=?", (user,))


def recover(db):
    db.execute("UPDATE memory_index_jobs SET status='queued',due=0 WHERE status='running'")


def status(db, user, agent):
    rows = db.execute(
        f"""SELECT j.status,count(*) {_JOIN}
            WHERE j.user_id=? AND j.agent=? AND {_ACTIVE} GROUP BY j.status""",
        (user, agent, _now()),
    )
    counts = dict(rows)
    return {
        "pending": counts.get("queued", 0) + counts.get("running", 0),
        "failed": counts.get("failed", 0),
        "done": counts.get("done", 0),
    }


def _claim(db):
    row = db.execute(
        """SELECT card_id,user_id,agent,attempts FROM memory_index_jobs
           WHERE status='queued' AND due<=? ORDER BY due,rowid LIMIT 1""",
        (time.time(),),
    ).fetchone()
    if not row:
        return None
    db.execute(
        """UPDATE memory_index_jobs SET status='running',attempts=attempts+1
           WHERE card_id=?""",
        (row["card_id"],),
    )
    return dict(row, id="index:" + row["card_id"])


def _current(db, job):
    # 始终按原范围处理。项目来自该会话创建时固定的绑定，不能退回账号范围。
    return db.execute(
        f"""SELECT c.content,c.created {_JOIN}
            WHERE j.card_id=? AND j.user_id=? AND j.status='running' AND {_ACTIVE}
              AND ((c.scope='user' AND c.target='')
                OR (c.scope='agent' AND c.target=c.agent AND c.target<>'')
                OR (c.scope='project' AND c.target<>'' AND EXISTS(
                    SELECT 1 FROM memory_threads t JOIN conversations v ON v.id=t.thread_id
                    WHERE v.id=c.thread AND v.user_id=c.user_id AND v.agent_name=c.agent
                      AND t.project=c.target)))""",
        (job["card_id"], job["user_id"], _now()),
    ).fetchone()


def _finish(db, job, allowed, error=None):
    params = (job["card_id"], job["user_id"])
    if not allowed or not _current(db, job):
        db.execute(
            """DELETE FROM memory_index_jobs
               WHERE card_id=? AND user_id=? AND status='running'""",
            params,
        )
        return False
    state, due = "done", 0
    if error:
        state = "queued" if job["attempts"] < 2 else "failed"
        due = time.time() + (5 if job["attempts"] == 0 else 10)
    db.execute(
        """UPDATE memory_index_jobs SET status=?,due=?,error=?
           WHERE card_id=? AND user_id=? AND status='running'""",
        (state, due, error, *params),
    )
    return True


def _owned_key(mem, row):
    meta = row.get("metadata") or {}
    if row.get("user_id") != mem.user_id or meta.get("app_id") != mem.app_id or not row.get("id"):
        return None
    if meta.get("source") == "inferred":
        return row["id"]
    if meta.get("source") == "ledger" and isinstance(meta.get("ledger_id"), str):
        return meta["ledger_id"]
    return None


async def _sync(worker, mem, job):
    """返回是否仍应同步，以及本次新建的向量 ID。"""
    from mercury_agent.application.memory import _results, memory_time

    if not worker.allowed(job) or not await worker.store.run(_current, job):
        return False, None
    # SDK 请求超时或进程退出时，向量可能已写入。按版本查重后再补写。
    key = job["card_id"]
    metadata = {"source": "ledger", "app_id": mem.app_id, "ledger_id": key}
    prior = await mem._call(
        mem._client.get_all,
        filters={"user_id": mem.user_id, **metadata},
        top_k=1,
    )
    if any(_owned_key(mem, row) == key for row in _results(prior)):
        return True, None
    card = await worker.store.run(_current, job)
    if not card or not safe_text(card["content"]) or not worker.allowed(job):
        return False, None
    result = await mem._call(
        mem._client.add,
        card["content"],
        user_id=mem.user_id,
        infer=False,
        run_id="ledger-v3",
        metadata={**metadata, **memory_time(card["created"])},
    )
    added = next((r["id"] for r in _results(result) if r.get("id")), None)
    if not added:
        raise MemoryUnavailableError
    return True, added


async def process_one(worker) -> bool:
    """只领取一条。远程读写时不占用 SQLite 写事务或账号锁。"""
    # 冷启动仍在建立连接时保留排队状态，避免耗尽重试次数后再等六小时。
    if getattr(worker.memory._client, "connecting", False) is True:
        return False
    job = await worker.store.run(_claim, write=True)
    if not job:
        return False
    mem = worker.memory.for_user(job["user_id"])
    started = time.monotonic()
    trace.info("index_start card=%s attempt=%d", job["card_id"], job["attempts"] + 1)
    try:
        async with asyncio.timeout(40):
            accepted, added = await _sync(worker, mem, job)
    except Exception as exc:
        error = type(exc).__name__
        await worker.store.run(_finish, job, worker.allowed(job), error, write=True)
        trace.warning(
            "memory_index_sync_failed card=%s elapsed_ms=%d error=%s",
            job["card_id"],
            round((time.monotonic() - started) * 1000),
            error,
        )
        return True
    valid = await worker.store.run(_finish, job, accepted and worker.allowed(job), write=True)
    trace.info(
        "index_done card=%s elapsed_ms=%d valid=%s",
        job["card_id"],
        round((time.monotonic() - started) * 1000),
        valid,
    )
    if added and not valid:
        # 写入期间被撤销，尽快清掉这次新建的向量。清理失败由定期维护兜底。
        try:
            async with asyncio.timeout(40):
                await mem._call(mem._client.delete, added)
        except (TimeoutError, MemoryUnavailableError):
            logger.warning("memory_index_delete_deferred")
    return True


async def clean_index(worker, user):
    """清理孤立或重复向量，只重新调度本队列登记过的有效版本。"""
    from mercury_agent.application.memory import _results

    mem = worker.memory.for_user(user)
    # 远端清单只是一次快照，不能用它判定拉取过程中才完成的写入丢失。
    before = await worker.store.run(
        lambda db: {
            row[0]
            for row in db.execute(
                "SELECT card_id FROM memory_index_jobs WHERE user_id=? AND status='done'", (user,)
            )
        }
    )
    if mem._catalog:
        # 生产环境复用 milvus_catalog 的 query_iterator，每页 256 条。
        rows = await mem._call(mem._catalog, user)
        complete = True
    else:
        rows = _results(
            await mem._call(
                mem._client.get_all,
                filters={"user_id": user, "app_id": mem.app_id},
                top_k=4096,
                show_expired=True,
            )
        )
        # 独立 SDK 没有提供游标，结果可能截断，不能据此认定索引丢失。
        complete = len(rows) < 4096
    seen, remove, native = {}, set(), {}
    for row in rows:
        if key := _owned_key(mem, row):
            if row["metadata"].get("source") == "inferred":
                native[key] = row["metadata"].get("job_id")
            if seen.setdefault(key, row["id"]) != row["id"]:
                remove.add(row["id"])

    def reconcile(db):
        # 超时后可能已有回执。保留到重试完成、用户清空或失败记录被清理为止。
        pending = {
            row[0]
            for row in db.execute(
                """SELECT id FROM memory_jobs WHERE user_id=?
                   AND status IN ('queued','running','failed')""",
                (user,),
            )
        }
        active = {
            row[0]
            for row in db.execute(
                f"SELECT c.id FROM memory_cards c WHERE c.user_id=? AND {_ACTIVE}",
                (user, _now()),
            )
        }
        db.execute(
            f"""DELETE FROM memory_index_jobs WHERE user_id=? AND card_id NOT IN
                (SELECT c.id FROM memory_cards c WHERE c.user_id=? AND {_ACTIVE})""",
            (user, user, _now()),
        )
        missing = [
            (row[0],)
            for row in db.execute(
                """SELECT card_id,status FROM memory_index_jobs
                   WHERE user_id=? AND status IN ('failed','done')""",
                (user,),
            )
            if row[1] == "failed" or (complete and row[0] in before and row[0] not in seen)
        ]
        db.executemany(
            """UPDATE memory_index_jobs SET status='queued',attempts=0,due=0,error=NULL
               WHERE card_id=?""",
            missing,
        )
        return active | {key for key, job in native.items() if job in pending}, bool(missing)

    active, queued = await worker.store.run(reconcile, write=True)
    if queued:
        worker.index_wake.set()
    remove.update(seen[key] for key in seen.keys() - active)
    for uid in remove:
        await mem._call(mem._client.delete, uid)
