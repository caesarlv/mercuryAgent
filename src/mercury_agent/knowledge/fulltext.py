"""分库 BM25。MySQL 维护事务内倒排表，旧快照仍使用原 FTS5。"""

import json
import re
import sqlite3
from collections import Counter
from itertools import batched
from pathlib import PurePath

from mercury_agent.infra.sql_store import is_mysql

from .ranking import bm25_text, match_query, terms


def table(kb_id: str) -> str:
    if not re.fullmatch(r"[a-f0-9]{32}", kb_id):
        raise ValueError("无效知识库 ID")
    return f"kbfts_{kb_id}"


def create(conn: sqlite3.Connection, kb_id: str) -> None:
    if is_mysql(conn):
        return
    name = table(kb_id)
    conn.execute(f"CREATE VIRTUAL TABLE {name} USING fts5(title,section,body,tokenize='unicode61')")


def unpublish(conn: sqlite3.Connection, kb_id: str, doc_id: str) -> None:
    if is_mysql(conn):
        conn.execute("DELETE FROM published_chunks WHERE kb_id=? AND doc_id=?", (kb_id, doc_id))
        return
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
        """SELECT c.fts_id,d.filename,c.section,c.text FROM chunks c
        JOIN versions v ON v.job_id=c.job_id JOIN documents d ON d.id=v.document_id
        WHERE d.id=? AND d.kb_id=? AND v.version=? AND v.status='ready'""",
        (doc_id, kb_id, version),
    )

    if is_mysql(conn):
        _publish_mysql(conn, kb_id, doc_id, rows)
    else:

        def tokenize(value: str) -> str:
            return " ".join(terms(value))

        conn.executemany(
            f"INSERT INTO {table(kb_id)}(rowid,title,section,body) VALUES (?,?,?,?)",
            ((i, tokenize(PurePath(f).stem), tokenize(s), tokenize(t)) for i, f, s, t in rows),
        )
    conn.execute("UPDATE documents SET active_version=? WHERE id=?", (version, doc_id))
    conn.execute("UPDATE bases SET generation=generation+1 WHERE id=?", (kb_id,))


def _publish_mysql(conn, kb: str, doc: str, rows) -> None:
    """保留中文二元组、短词及完整技术编号，不依赖 MySQL 全局分词或停词设置。"""

    def postings():
        for fts_id, filename, section, text in rows:
            frequencies = Counter()
            length = 0
            for field, weight in ((PurePath(filename).stem, 1.25), (section, 1.65), (text, 1.0)):
                tokens = terms(field)
                length += len(tokens)
                for term in tokens:
                    frequencies[term] += weight
            conn.execute(
                "INSERT INTO published_chunks(fts_id,kb_id,doc_id,token_count) VALUES (?,?,?,?)",
                (fts_id, kb, doc, length),
            )
            for token, tf in frequencies.items():
                yield fts_id, token.encode(), tf

    # 大文档不在进程内保存整份倒排表。
    for batch in batched(postings(), 1024):
        conn.executemany("INSERT INTO keyword_postings(fts_id,token,tf) VALUES (?,?,?)", batch)


def _recall_mysql(conn, kb: str, tokens: list[bytes], limit: int, scope: str, args: list):
    # 词频和长度只统计本库已发布片段。文档/章节限制在 LIMIT 前执行。
    marks = ",".join("?" for _ in tokens)
    rows = conn.execute(
        f"""WITH hits AS (
              SELECT p.fts_id,p.tf,h.token_count,
                     COUNT(*) OVER (PARTITION BY p.token) AS df
              FROM keyword_postings p JOIN published_chunks h ON h.fts_id=p.fts_id
              WHERE h.kb_id=? AND p.token IN ({marks})
            ), corpus AS (
              SELECT COUNT(*) AS n,AVG(token_count) AS avg_len
              FROM published_chunks WHERE kb_id=?
            )
            SELECT c.chunk_id,
                   SUM(GREATEST(1e-6,LN((corpus.n-hits.df+0.5)/(hits.df+0.5)))
                      * 2.2*hits.tf/(hits.tf+1.2*(0.25+0.75*hits.token_count/corpus.avg_len)))
                      AS score
            FROM hits CROSS JOIN corpus JOIN chunks c ON c.fts_id=hits.fts_id
            JOIN versions v ON v.job_id=c.job_id
            JOIN documents d ON d.id=v.document_id AND d.active_version=v.version
            WHERE d.kb_id=? AND v.status='ready'{scope}
            GROUP BY c.chunk_id ORDER BY score DESC,c.chunk_id LIMIT ?""",
        (kb, *tokens, kb, kb, *args, limit),
    )
    return [(key, float(score)) for key, score in rows]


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
    if versions == [] or allowed_docs == frozenset():
        return []
    # 文档、章节与补召回版本都在截断前筛选，防止范围外的高分片段占满名额。
    scope, params = document_filter(allowed_docs)
    args = list(params)
    if versions is not None:
        scope += " AND c.job_id IN (SELECT value FROM json_each(?))"
        args.append(json.dumps(versions))
    if excluded_chunks:
        scope += " AND c.chunk_id NOT IN (SELECT value FROM json_each(?))"
        args.append(json.dumps(tuple(excluded_chunks)))
    if is_mysql(conn):
        tokens = bm25_text(query, query=True).encode().split()
        return _recall_mysql(conn, kb_id, tokens, limit, scope, args) if tokens else []

    expr = match_query(query)
    if not expr:
        return []
    name = table(kb_id)
    joins = ""
    if allowed_docs is not None:
        joins = """JOIN versions v ON v.job_id=c.job_id
                   JOIN documents d ON d.id=v.document_id AND d.active_version=v.version"""
        scope = " AND d.kb_id=? AND v.status='ready'" + scope
        args.insert(0, kb_id)
    return [
        (key, -score)
        for key, score in conn.execute(
            f"""SELECT c.chunk_id, bm25({name},1.25,1.65,1.0) AS cost FROM {name}
            JOIN chunks c ON c.rowid={name}.rowid {joins}
            WHERE {name} MATCH ?{scope} ORDER BY cost,c.chunk_id LIMIT ?""",
            (expr, *args, limit),
        )
    ]
