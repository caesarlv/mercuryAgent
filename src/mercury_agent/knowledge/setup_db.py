"""兼容独立版 mercuryRAG 的本地 SQLite 快照，按版本一次性构建全文索引。"""

import sqlite3

from . import fulltext


def upgrade(conn: sqlite3.Connection) -> None:
    """schema.sql 已补建可选的 document_metadata 表。旧文档无需回填或重建索引。"""
    # 固定的显式整数主键保证 VACUUM 之后仍能从 FTS5 定位原文。
    if "fts_id" not in {row[1] for row in conn.execute("PRAGMA table_info(chunks)")}:
        conn.execute("ALTER TABLE chunks RENAME TO legacy_chunks")
        conn.execute("""CREATE TABLE chunks (
            fts_id INTEGER PRIMARY KEY, chunk_id TEXT UNIQUE NOT NULL,
            job_id TEXT NOT NULL REFERENCES versions ON DELETE CASCADE,
            position INTEGER NOT NULL, section TEXT NOT NULL, page INTEGER,
            text TEXT NOT NULL, vector BLOB NOT NULL, content_key TEXT,
            UNIQUE(job_id, position))""")
        conn.execute("""INSERT INTO chunks(chunk_id,job_id,position,section,page,text,vector)
            SELECT chunk_id,job_id,position,section,page,text,vector FROM legacy_chunks""")
        conn.execute("DROP TABLE legacy_chunks")
        conn.execute("CREATE INDEX chunk_cache ON chunks(content_key)")
        conn.execute("ALTER TABLE bases ADD COLUMN semantic INTEGER NOT NULL DEFAULT 0")
        conn.execute("ALTER TABLE bases ADD COLUMN generation INTEGER NOT NULL DEFAULT 0")
        conn.execute("ALTER TABLE versions ADD COLUMN vector_state TEXT NOT NULL DEFAULT 'off'")
        conn.execute("ALTER TABLE versions ADD COLUMN reused_count INTEGER NOT NULL DEFAULT 0")
        # 原服务未配置登录时的本地身份只映射至当前电脑的默认用户。
        conn.execute(
            "UPDATE bases SET owner='local-user' WHERE tenant_id='local' AND owner='learner'"
        )
        for (kb_id,) in conn.execute("SELECT id FROM bases").fetchall():
            fulltext.create(conn, kb_id)
            for doc, active in conn.execute(
                """SELECT id,active_version FROM documents
                   WHERE kb_id=? AND active_version IS NOT NULL""",
                (kb_id,),
            ).fetchall():
                fulltext.publish(conn, kb_id, doc, active)

    # 向量模型指纹未变，旧集合的稠密向量仍可复用。新集合写完前不参与原生查询。
    if "native_ready" not in {row[1] for row in conn.execute("PRAGMA table_info(versions)")}:
        conn.execute("ALTER TABLE versions ADD COLUMN native_ready INTEGER NOT NULL DEFAULT 0")
    if "index_policy" not in {row[1] for row in conn.execute("PRAGMA table_info(bases)")}:
        conn.execute(
            "ALTER TABLE bases ADD COLUMN index_policy TEXT NOT NULL DEFAULT 'legacy' "
            "CHECK(index_policy IN ('legacy','local','hybrid'))"
        )
        conn.execute("UPDATE bases SET index_policy='hybrid' WHERE semantic=1")
    conn.execute("""CREATE INDEX IF NOT EXISTS native_backfill ON versions(embedding_model)
        WHERE status='ready' AND vector_state='ready' AND native_ready=0""")

    # GraphRAG 升级：graph_jobs 增加组归属；旧版按文档清理的队列改为按 episode 清理。
    # v1 自研抽取写入的实体没有 episode 映射，新代码不识别，旧任务保持原状等待重建。
    if "group_id" not in {row[1] for row in conn.execute("PRAGMA table_info(graph_jobs)")}:
        conn.execute("ALTER TABLE graph_jobs ADD COLUMN group_id TEXT")
    if "doc_id" in {row[1] for row in conn.execute("PRAGMA table_info(graph_cleanup)")}:
        conn.execute("DROP TABLE graph_cleanup")
        conn.execute("""CREATE TABLE graph_cleanup (
            episode_uuid TEXT PRIMARY KEY, group_id TEXT NOT NULL,
            kb_id TEXT NOT NULL, queued_at TEXT NOT NULL)""")
