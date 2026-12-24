"""分库 FTS5。词频和文档长度统计只覆盖该库已发布的片段。"""

import json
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


def document_filter(allowed_docs: frozenset[str] | None) -> tuple[str, tuple[str, ...]]:
    """供使用 documents d 的查询复用。空列表匹配零行，大范围只占一个 SQL 占位符。"""
    if allowed_docs is None:
        return "", ()
    return " AND d.id IN (SELECT value FROM json_each(?))", (json.dumps(tuple(allowed_docs)),)


def recall(
    conn: sqlite3.Connection,
    kb_id: str,
    query: str,
    limit: int,
    *,
    versions: list[str] | None = None,
    allowed_docs: frozenset[str] | None = None,
    excluded_chunks: frozenset[str] = frozenset(),
) -> list[tuple[str, float]]:
    expr = match_query(query)
    if not expr or versions == [] or allowed_docs == frozenset():
        return []
    name = table(kb_id)
    # 文档、章节与补召回版本都在截断前筛选，防止范围外的高分片段占满名额。
    joins = scope = ""
    args = []
    if allowed_docs is not None:
        joins = """JOIN versions v ON v.job_id=c.job_id
                   JOIN documents d ON d.id=v.document_id AND d.active_version=v.version"""
        condition, params = document_filter(allowed_docs)
        scope = " AND d.kb_id=? AND v.status='ready'" + condition
        args.extend((kb_id, *params))
    if versions is not None:
        scope += " AND c.job_id IN (SELECT value FROM json_each(?))"
        args.append(json.dumps(versions))
    if excluded_chunks:
        scope += " AND c.chunk_id NOT IN (SELECT value FROM json_each(?))"
        args.append(json.dumps(tuple(excluded_chunks)))
    return [
        (key, -score)
        for key, score in conn.execute(
            f"""SELECT c.chunk_id, bm25({name},1.25,1.65,1.0) AS cost FROM {name}
            JOIN chunks c ON c.rowid={name}.rowid {joins}
            WHERE {name} MATCH ?{scope} ORDER BY cost,c.chunk_id LIMIT ?""",
            (expr, *args, limit),
        )
    ]
