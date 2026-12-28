"""图组生命周期：按租户、知识库、相同访问权限与适用范围划分，组 ID 由服务端生成。

所有函数都在调用方的写事务内执行；换版、删除、范围或权限变化时先停用受影响旧组，
再把组内其余有效文档的建图任务重新排队，让它们落到新组重建。
"""

import json
import sqlite3
from hashlib import sha256

from .database import now, uid


def _permission_token(conn: sqlite3.Connection, kb: str) -> str:
    """库级权限视图：owner、成员授权和 Agent 授权任一变化都改变令牌。"""
    owner = conn.execute("SELECT owner FROM bases WHERE id=?", (kb,)).fetchone()[0]
    members = sorted(
        (row["user_id"], row["access"])
        for row in conn.execute("SELECT user_id,access FROM members WHERE kb_id=?", (kb,))
    )
    agents = sorted(
        (row["agent_name"], row["enabled"])
        for row in conn.execute("SELECT agent_name,enabled FROM agent_access WHERE kb_id=?", (kb,))
    )
    material = json.dumps([owner, members, agents], ensure_ascii=False, separators=(",", ":"))
    return sha256(material.encode()).hexdigest()


def scope_key(conn: sqlite3.Connection, kb: str, doc_id: str) -> str:
    """文档适用范围：维度与生效窗口一致才允许进入同组互相建边。"""
    row = conn.execute(
        "SELECT dimensions,valid_from,valid_to FROM document_metadata WHERE doc_id=?", (doc_id,)
    ).fetchone()
    if row is None or (row["dimensions"] == "{}" and not row["valid_from"] and not row["valid_to"]):
        return "default"
    material = json.dumps(
        [row["dimensions"], row["valid_from"], row["valid_to"]],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return sha256(material.encode()).hexdigest()


def group_key(conn: sqlite3.Connection, kb: str, doc_id: str) -> str:
    tenant = conn.execute("SELECT tenant_id FROM bases WHERE id=?", (kb,)).fetchone()[0]
    return sha256(
        f"{tenant}|{kb}|{_permission_token(conn, kb)}|{scope_key(conn, kb, doc_id)}".encode()
    ).hexdigest()


def ensure_group(conn: sqlite3.Connection, kb: str, doc_id: str) -> str:
    """返回可写的组：旧组已停用就新开一组，同键的构建中或生效组直接复用。"""
    key = group_key(conn, kb, doc_id)
    row = conn.execute(
        """SELECT group_id FROM graph_groups WHERE kb_id=? AND group_key=? AND status!='retired'
           ORDER BY created_at DESC LIMIT 1""",
        (kb, key),
    ).fetchone()
    if row:
        return row[0]
    group_id = uid()
    stamp = now()
    conn.execute(
        """INSERT INTO graph_groups(group_id,kb_id,group_key,status,created_at,updated_at)
           VALUES (?,?,?,'building',?,?)""",
        (group_id, kb, key, stamp, stamp),
    )
    return group_id


def assign_job(conn: sqlite3.Connection, job_id: str, group_id: str) -> None:
    """同组追加时继续提供已完成的来源。新组、整组重建仍需等到完成才可见。"""
    conn.execute("UPDATE graph_jobs SET group_id=? WHERE job_id=?", (group_id, job_id))
    conn.execute(
        """UPDATE graph_groups SET status='building',updated_at=?
           WHERE group_id=? AND status='active' AND NOT EXISTS (
             SELECT 1 FROM graph_jobs j JOIN versions v ON j.job_id=v.job_id
             JOIN documents d ON d.id=v.document_id AND d.active_version=v.version
             WHERE j.group_id=? AND j.status='ready' AND j.job_id!=?
           )""",
        (now(), group_id, group_id, job_id),
    )


def complete_job(conn: sqlite3.Connection, group_id: str) -> None:
    """组内没有排队或处理中的任务即可生效；失败任务不阻塞，可手动重试。"""
    pending = conn.execute(
        """SELECT 1 FROM graph_jobs WHERE group_id=? AND status IN ('queued','processing')
           LIMIT 1""",
        (group_id,),
    ).fetchone()
    if not pending:
        conn.execute(
            """UPDATE graph_groups SET status='active',updated_at=?
               WHERE group_id=? AND status='building'""",
            (now(), group_id),
        )


def queue_current(conn: sqlite3.Connection, kb: str, doc_id: str) -> bool:
    """为文档当前生效版本登记建图任务，已有排队或处理中的任务保持不变。"""
    row = conn.execute(
        """SELECT v.job_id FROM documents d JOIN versions v
           ON v.document_id=d.id AND v.version=d.active_version
           WHERE d.id=? AND d.kb_id=? AND v.status='ready'""",
        (doc_id, kb),
    ).fetchone()
    if row is None:
        return False
    return queue_job(conn, row[0])


def queue_job(conn: sqlite3.Connection, job: str) -> bool:
    """调用方持有写事务锁。重复请求不改变原任务，不关闭已有快照。"""
    current = conn.execute("SELECT status FROM graph_jobs WHERE job_id=?", (job,)).fetchone()
    if current and current[0] in ("queued", "processing"):
        return False
    stamp = now()
    if current:
        conn.execute(
            """UPDATE graph_jobs SET status='queued',entity_count=0,relation_count=0,
               error=NULL,updated_at=? WHERE job_id=?""",
            (stamp, job),
        )
        conn.execute(
            "UPDATE graph_snapshots SET ended=? WHERE job=? AND ended IS NULL", (stamp, job)
        )
    else:
        conn.execute(
            "INSERT INTO graph_jobs(job_id,status,updated_at) VALUES (?,'queued',?)", (job, stamp)
        )
    return True


def retire_groups(
    conn: sqlite3.Connection, kb: str, doc_ids: tuple[str, ...] = (), *, whole_kb: bool = False
) -> int:
    """停用受影响的图组：登记 episode 清理，并把组内其余有效文档重新排队到新组。

    whole_kb 用于权限视图变化（成员或 Agent 授权调整），此时库里全部组一起停用；
    doc_ids 用于文档级变化（换版、删除、适用范围调整），只停用包含这些文档的组。
    返回停用的组数。
    """
    if whole_kb:
        rows = conn.execute(
            "SELECT group_id FROM graph_groups WHERE kb_id=? AND status!='retired'", (kb,)
        ).fetchall()
    else:
        rows = conn.execute(
            """SELECT DISTINCT j.group_id FROM graph_jobs j
               JOIN graph_groups g ON g.group_id=j.group_id AND g.status!='retired'
               JOIN versions v ON v.job_id=j.job_id JOIN documents d ON d.id=v.document_id
               WHERE d.kb_id=? AND d.id IN (SELECT value FROM json_each(?))""",
            (kb, json.dumps(list(doc_ids))),
        ).fetchall()
    groups = [row[0] for row in rows]
    if not groups:
        return 0
    stamp = now()
    placeholders = ",".join("?" * len(groups))
    conn.execute(
        f"UPDATE graph_groups SET status='retired',updated_at=? WHERE group_id IN ({placeholders})",
        (stamp, *groups),
    )
    conn.execute(
        f"""UPDATE graph_snapshots SET ended=?
            WHERE group_id IN ({placeholders}) AND ended IS NULL""",
        (stamp, *groups),
    )
    # 受影响组的全部 episode 登记异步清理；映射行等 Neo4j 删除后再移除。
    conn.execute(
        f"""INSERT OR IGNORE INTO graph_cleanup
            SELECT episode_uuid, group_id, ?, ? FROM graph_episodes
            WHERE group_id IN ({placeholders})""",
        (kb, stamp, *groups),
    )
    # 组内其余文档（不在本次变化范围内）的当前版本任务重新排队，重建时自然落入新组。
    conn.execute(
        f"""UPDATE graph_jobs SET status='queued',updated_at=?
            WHERE group_id IN ({placeholders}) AND status IN ('ready','failed')
              AND job_id IN (
                  SELECT v.job_id FROM documents d JOIN versions v
                  ON v.document_id=d.id AND v.version=d.active_version
                  WHERE d.kb_id=? AND v.status='ready'
                    AND d.id NOT IN (SELECT value FROM json_each(?)))""",
        (stamp, *groups, kb, json.dumps(list(doc_ids))),
    )
    return len(groups)
