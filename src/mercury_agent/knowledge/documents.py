"""原件、任务和版本保存在一个事务中，下载和重建都按版本 ID 寻址。"""

import hashlib
import sqlite3
import unicodedata
from pathlib import PurePath

from mercury_agent.infra.sql_store import is_mysql

from . import fulltext, graph_groups, metadata
from .config import Identity, Problem
from .database import Database, audit, missing, now, uid
from .parsing import SUPPORTED_EXTENSIONS

MAX_UPLOAD = 10 * 1024 * 1024


def validate(filename: str, data: bytes) -> str:
    name = unicodedata.normalize("NFC", filename).strip()
    if not name or len(name) > 200 or "/" in name or "\\" in name or not name.isprintable():
        raise Problem(422, "invalid_filename", "文件名应为不含路径的 1 至 200 个可打印字符。")
    if PurePath(name).suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise Problem(415, "unsupported", "暂不支持此文件格式。")
    if not data or len(data) > MAX_UPLOAD:
        raise Problem(413, "size", "文件不能为空或超过 10 MiB。")
    return name


def enqueue(
    conn: sqlite3.Connection,
    actor: Identity,
    kb: str,
    filename: str,
    payload: bytes,
    model: str,
    *,
    force: bool = False,
    size: int = 650,
    overlap: int = 100,
) -> dict:
    name = validate(filename, payload)
    if not 160 <= size <= 2000 or not 0 <= overlap < size / 2:
        raise Problem(422, "chunk_size", "片段长度需在 160 到 2000 之间，重叠需小于片段的一半。")
    sha = hashlib.sha256(payload).hexdigest()
    semantic = conn.execute("SELECT index_policy!='local' FROM bases WHERE id=?", (kb,)).fetchone()[
        0
    ]
    if not semantic:
        model = "mysql-bm25-v1" if is_mysql(conn) else "fts5-v1"
    stamp = now()
    conn.execute(
        """INSERT OR IGNORE INTO documents(id,kb_id,filename,updated_at)
                    VALUES (?,?,?,?)""",
        (uid(), kb, name, stamp),
    )
    doc_id, active = conn.execute(
        "SELECT id,active_version FROM documents WHERE kb_id=? AND filename=?", (kb, name)
    ).fetchone()
    last = conn.execute(
        """SELECT version,status,sha256,job_id,chunk_size,overlap,embedding_model
                         FROM versions WHERE document_id=? ORDER BY version DESC LIMIT 1""",
        (doc_id,),
    ).fetchone()
    if last:
        busy = last["status"] in ("processing", "pending")
        candidate = last["version"] if busy else active
        if not force and candidate is not None:
            same = conn.execute(
                """SELECT job_id FROM versions WHERE document_id=? AND version=? AND sha256=?
                   AND chunk_size=? AND overlap=? AND embedding_model=?""",
                (doc_id, candidate, sha, size, overlap, model),
            ).fetchone()
            if same:
                return {"id": same[0], "doc_id": doc_id, "deduplicated": True}
        if busy:
            raise Problem(409, "busy", "同名文档正在建立索引，请稍后再试。")
    job = uid()
    conn.execute(
        """INSERT INTO versions(job_id,document_id,version,status,payload,sha256,tags,
                    chunk_size,overlap,embedding_model,actor,created_at,updated_at,vector_state)
                    VALUES (?,?,?,'pending',?,?,'[]',?,?,?,?,?,?,?)""",
        (
            job,
            doc_id,
            1 if not last else last["version"] + 1,
            payload,
            sha,
            size,
            overlap,
            model,
            actor.user_id,
            stamp,
            stamp,
            "pending" if semantic else "off",
        ),
    )
    conn.execute("UPDATE documents SET updated_at=? WHERE id=?", (stamp, doc_id))
    audit(conn, actor, kb, "reindex" if force else "upload", job)
    return {"id": job, "doc_id": doc_id, "deduplicated": False}


def version(conn: sqlite3.Connection, kb: str, job: str, *, original: bool = False) -> sqlite3.Row:
    projection = "v.payload," if original else ""
    row = conn.execute(
        f"""SELECT {projection} v.document_id,d.filename,v.status,v.version,
      v.chunk_count,v.chunk_size,v.overlap FROM versions v JOIN documents d ON d.id=v.document_id
      WHERE d.kb_id=? AND v.job_id=?""",
        (kb, job),
    ).fetchone()
    if row is None:
        raise missing()
    return row


def list_documents(
    db: Database, actor: Identity, kb: str, *, fingerprint: str | None = None
) -> list[dict]:
    with db.scope(actor, kb) as conn:
        docs = {}
        rules = metadata.catalog(conn, kb)
        for row in conn.execute(
            """SELECT d.id doc_id,d.filename,d.active_version,v.job_id id,
          v.version,v.status,v.vector_state,v.native_ready,v.embedding_model,v.chunk_count,
          v.error,v.created_at,v.sha256,
          v.chunk_size,v.overlap,v.reused_count,length(v.payload) size_bytes,
          (SELECT count(*) FROM section_scopes s WHERE s.job_id=v.job_id) scoped_sections
          FROM documents d
          JOIN versions v ON v.document_id=d.id WHERE d.kb_id=?
          ORDER BY d.updated_at DESC,d.id,v.version DESC""",
            (kb,),
        ):
            item = dict(row)
            key, filename = item.pop("doc_id"), item.pop("filename")
            doc = docs.setdefault(
                key,
                dict(
                    id=key,
                    filename=filename,
                    active_version_id=None,
                    versions=[],
                    metadata=rules.get(key),
                ),
            )
            if item.pop("active_version") == item["version"]:
                doc["active_version_id"] = item["id"]
            state = item.pop("status")
            model = item.pop("embedding_model")
            item["native_ready"] = bool(item["native_ready"])
            item["state"] = {"pending": "queued", "processing": "indexing"}.get(state, state)
            item["index_status"] = item["state"]
            if state == "ready":
                hybrid = (
                    item["native_ready"]
                    and item["vector_state"] == "ready"
                    and (fingerprint is None or model == fingerprint)
                )
                item["index_status"] = "hybrid_ready" if hybrid else "keyword_only"
            doc["versions"].append(item)
        return list(docs.values())


def publish(conn, kb, doc, version, *, graph_enabled):
    """自动发布和手动回滚走同一个事务。旧版先退出查询，再异步回收。"""
    last = conn.execute(
        "SELECT active_version FROM documents WHERE id=? AND kb_id=?", (doc, kb)
    ).fetchone()[0]
    fulltext.publish(conn, kb, doc, version)
    if last is not None and last != version:
        graph_groups.retire_groups(conn, kb, (doc,))
    if graph_enabled:
        graph_groups.queue_current(conn, kb, doc)


def activate(
    db: Database, actor: Identity, kb: str, job: str, *, graph_enabled: bool = False
) -> None:
    with db.scope(actor, kb, write=True) as conn:
        row = version(conn, kb, job)
        doc = row["document_id"]
        if (
            row["status"] != "ready"
            or conn.execute(
                """SELECT 1 FROM versions WHERE document_id=?
                AND status IN ('pending','processing')""",
                (doc,),
            ).fetchone()
        ):
            raise Problem(409, "busy", "只能在索引任务结束后切换到已就绪的版本。")
        publish(conn, kb, doc, row["version"], graph_enabled=graph_enabled)
        conn.execute("UPDATE documents SET updated_at=? WHERE id=?", (now(), doc))
        audit(conn, actor, kb, "version_activated", job)


def remove(db: Database, actor: Identity, kb: str, doc: str) -> None:
    with db.scope(actor, kb, write=True) as conn:
        if not conn.execute("SELECT 1 FROM documents WHERE id=? AND kb_id=?", (doc, kb)).fetchone():
            raise missing()
        fulltext.unpublish(conn, kb, doc)
        conn.execute(
            """INSERT OR IGNORE INTO vector_cleanup
          SELECT job_id,?,? FROM versions WHERE document_id=? AND vector_state!='off'""",
            (kb, now(), doc),
        )
        # 删除前先停用所在图组并登记 episode 清理，组内其余文档随后重建到新组。
        graph_groups.retire_groups(conn, kb, (doc,))
        conn.execute("DELETE FROM documents WHERE id=? AND kb_id=?", (doc, kb))
        conn.execute("UPDATE bases SET generation=generation+1 WHERE id=?", (kb,))
        audit(conn, actor, kb, "document_deleted", doc)
