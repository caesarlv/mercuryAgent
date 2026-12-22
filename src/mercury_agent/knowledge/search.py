"""双路候选召回。向量计算不持有 SQLite 事务，使用发布代次检测跨库快照变化。"""

import sqlite3
from time import perf_counter

from .config import Identity, Problem
from .database import Database
from .fulltext import recall
from .ranking import fuse
from .vectors import KnowledgeVectors


def elapsed(start: float) -> float:
    return round(1000 * (perf_counter() - start), 2)


def hydrate(conn: sqlite3.Connection, kb: str, ids: set[str]) -> dict[str, dict]:
    if not ids:
        return {}
    params = ",".join("?" for _ in ids)
    rows = conn.execute(
        f"""SELECT c.chunk_id,c.text,c.section,c.page,c.position-1 ordinal,
        d.id doc_id,d.filename,v.version,v.job_id version_id,v.sha256
        FROM chunks c JOIN versions v ON c.job_id=v.job_id
        JOIN documents d ON d.id=v.document_id AND v.version=d.active_version
        WHERE d.kb_id=? AND v.status='ready' AND c.chunk_id IN ({params})""",
        (kb, *ids),
    )
    return {r["chunk_id"]: dict(r) for r in rows}


def search(
    db: Database,
    vectors: KnowledgeVectors,
    actor: Identity,
    kb: str,
    query: str,
    *,
    mode: str = "hybrid",
    top_k: int = 5,
) -> dict:
    start = perf_counter()
    limit = max(24, top_k * 6)
    query_vector = None
    for _ in range(2):
        t = perf_counter()
        with db.scope(actor, kb) as conn:
            semantic, gen = conn.execute(
                "SELECT semantic,generation FROM bases WHERE id=?", (kb,)
            ).fetchone()
            lexical = recall(conn, kb, query, limit) if mode != "dense" else []
            active = []
            if semantic and mode != "lexical":
                active = conn.execute(
                    """SELECT v.job_id,v.vector_state,v.embedding_model FROM versions v
                 JOIN documents d ON d.id=v.document_id AND d.active_version=v.version
                 WHERE d.kb_id=? AND v.status='ready'""",
                    (kb,),
                ).fetchall()
        clocks = {"lexical": elapsed(t)}
        dense = []
        warning = None
        t = perf_counter()
        if mode != "lexical":
            usable = [
                job
                for job, state, signature in active
                if state == "ready" and signature == vectors.fingerprint
            ]
            if not semantic:
                warning = "此库仅启用了关键词检索。"
            elif not usable:
                warning = "暂无可用的向量索引，请检查文档状态并按需重建。"
            else:
                try:
                    if query_vector is None:
                        query_vector = vectors.embed(query, query=True)
                    dense = vectors.search(kb, usable, query_vector, limit)
                    if len(usable) < len(active):
                        warning = "部分版本没有可用向量，语义召回仅覆盖已就绪的版本。"
                except Exception:
                    warning = "目前无法使用语义检索。"
            if mode == "dense" and (not usable or (warning and not dense)):
                raise Problem(503, "dense_unavailable", warning or "无法使用语义检索。")
            if semantic and warning and mode == "hybrid" and not dense:
                warning += " 本次使用关键词检索。"
        clocks["dense"] = elapsed(t)
        t = perf_counter()
        with db.scope(actor, kb) as conn:
            if gen != conn.execute("SELECT generation FROM bases WHERE id=?", (kb,)).fetchone()[0]:
                continue
            chunks = hydrate(conn, kb, {cid for cid, _ in lexical + dense})
        hits = fuse(query, lexical, dense, chunks, top_k=top_k, mode=mode)
        clocks.update(rank=elapsed(t), total=elapsed(start))
        return dict(
            hits=hits,
            mode=mode,
            warning=warning,
            timings_ms=clocks,
            generation=gen,
            candidates=dict(lexical=len(lexical), dense=len(dense), unique=len(chunks)),
        )
    raise Problem(409, "index_changed", "索引正在切换，请稍后重试。")
