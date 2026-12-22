"""兼容独立版 mercuryRAG 的本地 SQLite 快照，按版本一次性构建全文索引。"""

import sqlite3

from . import fulltext


def upgrade(conn: sqlite3.Connection) -> None:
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
