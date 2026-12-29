"""优先使用 Milvus 原生混合召回。网络调用期间释放数据库连接，回表时再次校验发布代次。"""

import logging
import sqlite3
from array import array
from time import perf_counter

from mercury_agent.infra.bailian import BailianReranker

from .config import Identity, Problem
from .database import Database
from .fulltext import document_filter, recall
from .ranking import cosine, fuse
from .vectors import KnowledgeVectors

_log = logging.getLogger(__name__)


def elapsed(start: float) -> float:
    return round(1000 * (perf_counter() - start), 2)


def hydrate(
    conn: sqlite3.Connection,
    kb: str,
    ids: set[str],
    *,
    with_vector: bool = False,
    allowed_docs: frozenset[str] | None = None,
    excluded_chunks: frozenset[str] = frozenset(),
) -> dict[str, dict]:
    # 外部索引可能返回范围外的主键。只用再次核对过的 ID 回表取原文和向量。
    if excluded_chunks:
        ids = ids.difference(excluded_chunks)
    if not ids:
        return {}
    params = ",".join("?" for _ in ids)
    projection = ",c.vector" if with_vector else ""
    condition, doc_args = document_filter(allowed_docs)
    rows = conn.execute(
        f"""SELECT c.chunk_id,c.text,c.section,c.page,c.position-1 ordinal,
        d.id doc_id,d.filename,v.version,v.job_id version_id,v.sha256{projection}
        FROM chunks c JOIN versions v ON c.job_id=v.job_id
        JOIN documents d ON d.id=v.document_id AND v.version=d.active_version
        WHERE d.kb_id=? AND v.status='ready' AND c.chunk_id IN ({params}){condition}""",
        (kb, *ids, *doc_args),
    )
    return {r["chunk_id"]: dict(r) for r in rows}


def _snapshot(
    db: Database, actor: Identity, kb: str, signature: str, allowed_docs: frozenset[str] | None
):
    with db.scope(actor, kb) as conn:
        semantic, gen = conn.execute(
            "SELECT semantic,generation FROM bases WHERE id=?", (kb,)
        ).fetchone()
        ready, missing = [], []
        if semantic or allowed_docs is not None:
            condition, doc_args = document_filter(allowed_docs)
            for job, state, model, native in conn.execute(
                f"""SELECT v.job_id,v.vector_state,v.embedding_model,v.native_ready FROM versions v
                   JOIN documents d ON d.id=v.document_id AND d.active_version=v.version
                   WHERE d.kb_id=? AND v.status='ready'{condition}""",
                (kb, *doc_args),
            ):
                target = ready if native and state == "ready" and model == signature else missing
                target.append(job)
        return semantic, gen, ready, missing


def _rerank_hits(
    reranker: BailianReranker, query: str, hits: list[dict], top_k: int
) -> tuple[list[dict], str | None]:
    """融合分决定候选池，百炼相关性分决定最终顺序；失败时按原融合顺序降级。"""
    try:
        # 重排文本带上下文头，与建索引用的口径一致。
        documents = [
            f"{hit.get('filename') or ''} {hit.get('section') or ''}\n{hit['text']}" for hit in hits
        ]
        scores = reranker.rerank(query, documents)
    except Exception as exc:
        _log.warning("bailian rerank 降级为本地融合顺序 (%s)", type(exc).__name__)
        return hits[:top_k], "重排服务暂不可用，本次使用本地融合排序。"
    ranked = sorted(zip(hits, scores, strict=True), key=lambda pair: -pair[1])
    result = []
    for hit, score in ranked[:top_k]:
        result.append({**hit, "rerank_score": score})
    return result, None


def search(
    db: Database,
    vectors: KnowledgeVectors,
    actor: Identity,
    kb: str,
    query: str,
    *,
    mode: str = "hybrid",
    top_k: int = 5,
    allowed_docs: frozenset[str] | None = None,
    excluded_chunks: frozenset[str] = frozenset(),
    reranker: BailianReranker | None = None,
) -> dict:
    start = perf_counter()
    limit = max(24, top_k * 6)
    # 检索是知识库链路的核心入口，问题、模式、范围都在这里落一次日志。
    _log.info(
        "检索开始 kb=%s mode=%s top_k=%d 范围=%s 问题=%r",
        kb,
        mode,
        top_k,
        "不限" if allowed_docs is None else len(allowed_docs),
        query[:200],
    )
    restrictions = {"excluded_chunks": excluded_chunks} if excluded_chunks else {}
    query_vector = None
    for _ in range(2):
        t = perf_counter()
        semantic, gen, ready, missing = _snapshot(db, actor, kb, vectors.fingerprint, allowed_docs)
        # 空范围也必须先通过知识库授权，但所有模式都不需要访问向量服务。
        if allowed_docs is not None and not (ready or missing):
            _log.info("检索结束 kb=%s backend=none 命中=0 原因=范围为空", kb)
            return dict(
                hits=[],
                mode=mode,
                backend="none",
                warning="指定范围内没有可检索的生效版本。",
                timings_ms=dict(retrieval=elapsed(t), rank=0.0, total=elapsed(start)),
                generation=gen,
                candidates=dict(lexical=0, dense=0, unique=0),
            )
        lexical, dense = [], []
        native = None
        keyword_backend = "mysql_bm25" if db.mysql else "sqlite_fts5"
        backend = keyword_backend
        warning = None
        if not semantic:
            if mode != "lexical":
                warning = "此库仅启用了关键词检索。"
        elif not ready:
            warning = "原生索引尚未就绪，请查看文档状态。"
        elif mode == "lexical" and missing:
            # BM25 依赖语料统计，不能直接比较两套索引算出的原始分数。
            warning = "部分文档缺少原生索引，统一使用本地关键词索引。"
        else:
            try:
                if mode != "lexical" and query_vector is None:
                    try:
                        query_vector = vectors.embed(query, query=True)
                    except Exception:
                        if mode == "dense" or missing or not vectors.available():
                            raise
                        warning = "查询向量生成失败，本次使用 Milvus BM25。"
                if mode == "lexical" or query_vector is None:
                    lexical = vectors.bm25(kb, ready, query, limit, **restrictions)
                    backend = "milvus_bm25"
                elif mode == "dense":
                    dense = vectors.search(kb, ready, query_vector, limit, **restrictions)
                    backend = "milvus_dense"
                    if missing:
                        warning = "部分文档的语义索引未就绪，语义检索只覆盖已就绪的版本。"
                else:
                    native = vectors.hybrid(kb, ready, query, query_vector, limit, **restrictions)
                    backend = "mixed" if missing else "milvus_hybrid"
                    if missing:
                        warning = "部分文档缺少原生索引，已为这些版本补充本地关键词检索。"
            except Exception as exc:
                _log.warning("原生检索暂不可用 (%s)", type(exc).__name__)
                warning = "暂时无法使用原生检索。"

        if mode == "dense" and backend != "milvus_dense":
            raise Problem(503, "dense_unavailable", warning or "语义检索不可用。")

        with db.scope(actor, kb) as conn:
            if gen != conn.execute("SELECT generation FROM bases WHERE id=?", (kb,)).fetchone()[0]:
                # 片段主键绑定具体版本，切换版本后需重新计算章节范围。
                if excluded_chunks:
                    raise Problem(409, "index_changed", "资料已变化，请重新检索。")
                continue
            if backend == keyword_backend:
                lexical = recall(conn, kb, query, limit, allowed_docs=allowed_docs, **restrictions)
                if semantic and mode == "hybrid":
                    warning = (warning or "") + " 本次使用本地关键词检索。"
            elif backend == "mixed":
                lexical = recall(
                    conn,
                    kb,
                    query,
                    limit,
                    versions=missing,
                    allowed_docs=allowed_docs,
                    **restrictions,
                )
            ids = {cid for cid, _ in lexical + dense + (native or [])}
            chunks = hydrate(
                conn,
                kb,
                ids,
                with_vector=native is not None,
                allowed_docs=allowed_docs,
                **restrictions,
            )

        retrieval = elapsed(t)
        t = perf_counter()
        if backend != keyword_backend:
            # 拒绝后端意外返回的其他版本，即使它也属于当前用户。
            allowed = set(ready)
            supplement = {cid for cid, _ in lexical} if backend == "mixed" else set()
            chunks = {
                cid: row
                for cid, row in chunks.items()
                if row["version_id"] in allowed or cid in supplement
            }
        if allowed_docs is not None or excluded_chunks:
            # 即使外部索引返回了错误主键，限定检索的分数与统计也只计算校验通过的候选。
            lexical = [pair for pair in lexical if pair[0] in chunks]
            dense = [pair for pair in dense if pair[0] in chunks]
            if native is not None:
                native = [pair for pair in native if pair[0] in chunks]
        if native is not None:
            native = [(cid, score) for cid, score in native if cid not in supplement]
            for cid, row in chunks.items():
                packed = row.pop("vector")
                if cid not in supplement and packed:
                    dense.append((cid, cosine(query_vector, array("f", packed).tolist())))

        hits = fuse(
            query,
            lexical,
            dense,
            chunks,
            top_k=max(top_k, min(16, top_k * 3)) if reranker and reranker.enabled else top_k,
            mode=mode,
            native=native,
        )
        reranked = False
        if reranker and reranker.enabled and hits:
            hits, downgrade = _rerank_hits(reranker, query, hits, top_k)
            reranked = True
            if downgrade:
                warning = (warning + " " if warning else "") + downgrade
        else:
            hits = hits[:top_k]
        candidates = dict(lexical=len(lexical), dense=len(dense), unique=len(chunks))
        if native is not None:
            candidates.update(
                lexical=None, dense=None, fused=len(native), supplemental=len(lexical)
            )
        _log.info(
            "检索结束 kb=%s backend=%s 命中=%d 重排=%s 候选=%s 耗时=%.1fms 提示=%s",
            kb,
            backend,
            len(hits),
            reranked,
            candidates,
            elapsed(start),
            warning,
        )
        return dict(
            hits=hits,
            mode=mode,
            backend=backend,
            reranked=reranked,
            warning=warning,
            timings_ms=dict(retrieval=retrieval, rank=elapsed(t), total=elapsed(start)),
            generation=gen,
            candidates=candidates,
        )
    raise Problem(409, "index_changed", "索引正在切换，请稍后重试。")
