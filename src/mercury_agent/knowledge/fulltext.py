"""分库 FTS5。词频和文档长度统计只覆盖该库已发布的片段。"""

import re
import sqlite3
from pathlib import PurePath

from .ranking import match_query, terms


def table(kb_id: str) -> str:
    if not re.fullmatch(r"[a-f0-9]{32}", kb_id):
        raise ValueError("无效知识库 ID")
    return f"kbfts_{kb_id}"


def create(conn: sqlite3.Connection, kb_id: str) -> None:
    name = table(kb_id)
    conn.execute(f"CREATE VIRTUAL TABLE {name} USING fts5(title,section,body,tokenize='unicode61')")


def unpublish(conn: sqlite3.Connection, kb_id: str, doc_id: str) -> None:
    conn.execute(
        f"""DELETE FROM {table(kb_id)} WHERE rowid IN (
        SELECT c.rowid FROM chunks c JOIN versions v ON v.job_id=c.job_id
        JOIN documents d ON d.id=v.document_id AND d.active_version=v.version
        WHERE d.id=? AND d.kb_id=?)""",
        (doc_id, kb_id),
    )


def publish(conn: sqlite3.Connection, kb_id: str, doc_id: str, version: int) -> None:
    unpublish(conn, kb_id, doc_id)
    rows = conn.execute(
        """SELECT c.rowid,d.filename,c.section,c.text FROM chunks c
        JOIN versions v ON v.job_id=c.job_id JOIN documents d ON d.id=v.document_id
        WHERE d.id=? AND d.kb_id=? AND v.version=? AND v.status='ready'""",
        (doc_id, kb_id, version),
    )

    def tokenize(value: str) -> str:
        return " ".join(terms(value))

    conn.executemany(
        f"INSERT INTO {table(kb_id)}(rowid,title,section,body) VALUES (?,?,?,?)",
        ((i, tokenize(PurePath(f).stem), tokenize(s), tokenize(text)) for i, f, s, text in rows),
    )
    conn.execute("UPDATE documents SET active_version=? WHERE id=?", (version, doc_id))
    conn.execute("UPDATE bases SET generation=generation+1 WHERE id=?", (kb_id,))


def recall(conn: sqlite3.Connection, kb_id: str, query: str, limit: int) -> list[tuple[str, float]]:
    expr = match_query(query)
    if not expr:
        return []
    name = table(kb_id)
    return [
        (key, -score)
        for key, score in conn.execute(
            f"""SELECT c.chunk_id, bm25({name},1.25,1.65,1.0) AS cost FROM {name}
            JOIN chunks c ON c.rowid={name}.rowid
            WHERE {name} MATCH ? ORDER BY cost,c.chunk_id LIMIT ?""",
            (expr, limit),
        )
    ]
