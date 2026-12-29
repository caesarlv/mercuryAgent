"""单进程知识库生命周期。元数据、版本和检索由同一实例管理。"""

import fcntl
import json
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from threading import Lock
from time import monotonic
from typing import Any

from mercury_agent.core.request_context import request_id_context
from mercury_agent.infra.sql_store import MySQLDatabase

from . import documents, graph_groups, graph_log
from .config import Identity, Problem
from .database import Database, audit, now, require_agent_access, uid
from .evaluation import summarize
from .indexer import Indexer
from .search import hydrate, search
from .vectors import KnowledgeVectors

_DEMO = {
    "支付接口.md": """# 支付接口
## 处理超时与重复扣款
支付接口超时后先按商户订单号查询支付状态，不要直接重新下单。确需重试时复用同一幂等键，避免重复扣款。
服务端对商户号和幂等键建立唯一约束。同一键对应的请求参数不一致时，返回 PAY-409。

## 退款
退款请求使用独立退款单号，原支付的幂等键不能代替退款单号。""",
    "通知重试.md": """# 回调通知
## 重复通知
回调接口以事件 ID 去重，先持久化事件再应答。请求超时后，通知服务最多重试 5 次。
收到重复通知不能直接发起扣款。""",
    "运行手册.md": """# 值班手册
## PAY-409
同一幂等键关联了不同参数。核对原订单金额和币种，修正后以原请求参数重试。
## PAY-4090
对账文件格式不正确，重新导出 UTF-8 格式的文件。""",
}


class KnowledgeService:
    # 检索结果缓存：同一问题重复检索（多 Agent 同问、评测重跑）不再重打
    # embedding 与向量库。命中后轻量复核 generation，换版即作废，不会引用旧数据。
    _CACHE_TTL = 300.0
    _CACHE_LIMIT = 256
    _CACHEABLE = ("mode", "top_k", "allowed_docs", "excluded_chunks")

    def __init__(
        self,
        path: Path | MySQLDatabase,
        vectors: KnowledgeVectors,
        model: Any,
        graph=None,
        reranker=None,
        graph_max_hops: int = 2,
    ):
        self.db = Database(path)
        self.vectors = vectors
        self.model = model
        self.graph = graph
        self.reranker = reranker
        self.graph_max_hops = graph_max_hops
        self.instructions = ""
        self.indexer = Indexer(self.db, vectors, graph=graph)
        self._lock = None
        self._turn_lock = Lock()
        self._running: set[tuple[str, str]] = set()
        self._search_cache: dict[tuple, tuple[float, dict]] = {}
        self._cache_lock = Lock()

    @contextmanager
    def question_slot(self, actor: Identity, thread_id: str | None):
        """同一会话串行，单进程限制同时在途的问答。只在登记、释放时持锁。"""
        key = (actor.user_id, thread_id or uid())
        with self._turn_lock:
            if key in self._running:
                raise Problem(409, "turn_busy", "上一轮问答还在处理，请稍后再试。")
            if len(self._running) >= 6:
                raise Problem(429, "busy", "当前问答量较大，请稍后再试。")
            self._running.add(key)
        try:
            yield
        finally:
            with self._turn_lock:
                self._running.remove(key)

    def start(self) -> None:
        path = self.db.lock_path
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = path.open("a")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.db.initialize()
            self.indexer.start()
        except BaseException:
            handle.close()
            raise
        self._lock = handle

    def close(self) -> None:
        try:
            self.indexer.stop()
            self.vectors.close()
        finally:
            if self._lock:
                self._lock.close()
                self._lock = None

    def catalog(self, actor: Identity) -> dict:
        return {
            "bases": self.db.bases(actor, fingerprint=self.vectors.fingerprint),
            "vector_available": self.vectors.available(),
            "vector_configured": self.vectors.configured,
        }

    def demo(self, actor: Identity) -> dict:
        key = "builtin-retrieval-experiment-v1"
        for kb in self.db.bases(actor):
            if kb["description"] == key:
                return kb
        kb = self.db.create_base(actor, "检索实验", key, semantic=True)
        with self.db.scope(actor, kb["id"], write=True) as conn:
            for filename, text in _DEMO.items():
                documents.enqueue(
                    conn, actor, kb["id"], filename, text.encode(), self.vectors.fingerprint
                )
        self.indexer.wake()
        return kb

    def enable_semantic(self, actor: Identity, kb: str) -> dict:
        """仅在用户显式请求后处理现有资料。升级标记与全库任务一次提交。"""
        with self.db.scope(actor, kb, manage=True) as conn:
            policy = conn.execute("SELECT index_policy FROM bases WHERE id=?", (kb,)).fetchone()[0]
            busy = conn.execute(
                """SELECT 1 FROM documents d JOIN versions v ON d.id=v.document_id
                   WHERE d.kb_id=? AND v.status IN ('pending','processing') LIMIT 1""",
                (kb,),
            ).fetchone()
            if busy and policy != "hybrid":
                raise Problem(409, "busy", "此库有索引任务正在处理，请完成后再升级。")
            # SQL 内直接复制原件，避免一次把所有文件读进内存。
            rows = conn.execute(
                """SELECT v.job_id,d.id,MAX(w.version)+1 FROM documents d
                   JOIN versions v ON v.document_id=d.id AND v.version=d.active_version
                   JOIN versions w ON w.document_id=d.id WHERE d.kb_id=?
                   AND (v.vector_state!='ready' OR v.native_ready=0 OR v.embedding_model!=?)
                   AND NOT EXISTS (SELECT 1 FROM versions n WHERE n.document_id=d.id
                                   AND n.status IN ('pending','processing'))
                   GROUP BY d.id,v.job_id""",
                (kb, self.vectors.fingerprint),
            ).fetchall()
            if not rows and policy == "hybrid":
                return {"queued": 0}
            if not self.vectors.available():
                raise Problem(409, "offline", "请先启动 Milvus 并检查方舟配置。")
            conn.execute(
                """UPDATE bases SET semantic=1,index_policy='hybrid',generation=generation+1
                   WHERE id=? AND index_policy!='hybrid'""",
                (kb,),
            )
            for current, doc, number in rows:
                job = uid()
                stamp = now()
                conn.execute(
                    """INSERT INTO versions(job_id,document_id,version,status,payload,sha256,tags,
                       chunk_size,overlap,embedding_model,actor,created_at,updated_at,vector_state)
                       SELECT ?,?,?,'pending',payload,sha256,tags,chunk_size,overlap,
                              ?,?,?,?,'pending' FROM versions WHERE job_id=?""",
                    (
                        job,
                        doc,
                        number,
                        self.vectors.fingerprint,
                        actor.user_id,
                        stamp,
                        stamp,
                        current,
                    ),
                )
                audit(conn, actor, kb, "semantic_reindex", job)
        self.indexer.wake()
        return {"queued": len(rows)}

    def upload(self, actor: Identity, kb: str, name: str, data: bytes, **options: Any) -> dict:
        with self.db.scope(actor, kb, write=True) as conn:
            result = documents.enqueue(
                conn, actor, kb, name, data, self.vectors.fingerprint, **options
            )
        self.indexer.wake()
        return result

    def remove(self, actor: Identity, kb: str, doc_id: str) -> None:
        """删除与清理任务一起提交，索引线程按顺序完成在途写入和清理。"""
        documents.remove(self.db, actor, kb, doc_id)
        self.indexer.wake()

    def enqueue_graph(self, actor: Identity, kb: str, job: str) -> dict:
        """只为已发布的当前版本排队建图，复用该版本的切片和任务 ID。"""
        with self.db.scope(actor, kb, write=True) as conn:
            if self.graph is None:
                raise Problem(409, "graph_disabled", "当前服务未启用知识图谱。")
            version = documents.version(conn, kb, job)
            if (
                version["status"] != "ready"
                or not conn.execute(
                    "SELECT 1 FROM documents WHERE id=? AND active_version=?",
                    (version["document_id"], version["version"]),
                ).fetchone()
            ):
                raise Problem(409, "version_not_active", "只能为已就绪的当前版本建图。")
            # 并发点击或自动建图已入队时，已有任务和审计记录均不受影响。
            if not graph_groups.queue_job(conn, job):
                raise Problem(409, "busy", "此版本已在排队或正在建图。")
            # 显式重新建图强制重新抽取；普通换版使用可核验的片段缓存。
            conn.execute("UPDATE graph_extracts SET digest='' WHERE job=?", (job,))
            audit(conn, actor, kb, "graph_rebuild", job)
        graph_log.event(
            "job.queued", job=job, kb=kb, trigger="manual", request_id=request_id_context.get()
        )
        self.indexer.wake()
        return {"job_id": job, "status": "queued"}

    def retry(self, actor: Identity, kb: str, job: str) -> dict:
        with self.db.scope(actor, kb, write=True) as conn:
            v = documents.version(conn, kb, job, original=True)
            result = documents.enqueue(
                conn,
                actor,
                kb,
                v["filename"],
                v["payload"],
                self.vectors.fingerprint,
                force=True,
                size=v["chunk_size"],
                overlap=v["overlap"],
            )
        self.indexer.wake()
        return result

    def search(self, actor: Identity, kb: str, query: str, **options: Any) -> dict:
        options.setdefault("reranker", self.reranker)
        # 未知的检索参数直接旁路缓存，防止语义变化后命中到过期口径。
        if not isinstance(query, str) or set(options) - {"reranker", *self._CACHEABLE}:
            return search(self.db, self.vectors, actor, kb, query, **options)
        reranker = options.get("reranker")
        key = (
            actor.user_id,
            actor.agent_name,
            kb,
            query,
            options.get("mode", "hybrid"),
            options.get("top_k", 5),
            options.get("allowed_docs"),
            options.get("excluded_chunks", frozenset()),
            bool(getattr(reranker, "enabled", False)),
        )
        moment = monotonic()
        with self._cache_lock:
            hit = self._search_cache.get(key)
        if hit and hit[0] > moment:
            # 命中也要复核权限与代次：换版后旧结果立即作废，不能靠 TTL 兜底。
            try:
                with self.db.scope(actor, kb) as conn:
                    current = conn.execute(
                        "SELECT generation FROM bases WHERE id=?", (kb,)
                    ).fetchone()[0]
            except Problem:
                return search(self.db, self.vectors, actor, kb, query, **options)
            if current == hit[1]["generation"]:
                # 调用方会就地改写 result（如澄清流程清空 hits），命中必须给副本。
                return deepcopy(hit[1])
            with self._cache_lock:
                self._search_cache.pop(key, None)
        result = search(self.db, self.vectors, actor, kb, query, **options)
        # 降级路径（warning 非空）不写缓存：原生索引恢复后同参数要能立即重新路由，
        # 而不是把"部分文档补本地检索/原生暂不可用"的降级结果固化到 TTL 过期。
        if result.get("warning"):
            return result
        with self._cache_lock:
            if len(self._search_cache) >= self._CACHE_LIMIT:
                # 过期条目优先清理；仍超限则整表清空，缓存本身允许被重建。
                self._search_cache = {k: v for k, v in self._search_cache.items() if v[0] > moment}
                if len(self._search_cache) >= self._CACHE_LIMIT:
                    self._search_cache.clear()
            # 存副本而不是原引用，防止调用方的就地修改污染缓存内容。
            self._search_cache[key] = (moment + self._CACHE_TTL, deepcopy(result))
        return result

    def verify_and_record(
        self, actor: Identity, kb: str, query: str, revision: int, answer: dict
    ) -> None:
        with self.db.scope(actor, kb, log=True) as conn:
            if (
                conn.execute("SELECT generation FROM bases WHERE id=?", (kb,)).fetchone()[0]
                != revision
            ):
                raise Problem(409, "index_changed", "资料在回答期间发生了变更，请重新提问。")
            require_agent_access(conn, kb, actor.agent_name)
            ids = [x["chunk_id"] for x in answer["sources"]]
            live = hydrate(conn, kb, set(ids))
            for source in answer["sources"]:
                row = live.get(source["chunk_id"])
                if not row or any(source.get(k) != v for k, v in row.items()):
                    raise Problem(409, "stale_source", "引用的资料已变更，请重新提问。")
            agentic = answer.get("strategy") == "agentic"
            entry = uid()
            conn.execute(
                """INSERT INTO answers(id,kb_id,actor,query_hash,model,grounded,evidence,
              elapsed_ms,created_at) VALUES (?,?,?,?,?,?,?,?,?)""",
                (
                    entry,
                    kb,
                    actor.user_id,
                    sha256(query.encode()).hexdigest(),
                    "agentic-verified-v1" if agentic else "verified-quotes-v1",
                    int(answer["grounded"]),
                    json.dumps(ids),
                    round(answer["timings_ms"]["total"]),
                    now(),
                ),
            )
            audit(conn, actor, kb, "answer", entry)

    def evaluate(self, actor: Identity, kb: str, cases: list[dict], **options: Any) -> dict:
        runs = [self.search(actor, kb, c["query"], **options) for c in cases]
        if len({r["generation"] for r in runs}) != 1:
            raise Problem(409, "index_changed", "评测中索引版本发生了变化，请重试。")
        report = summarize(cases, [r["hits"] for r in runs])
        for item, run in zip(report["results"], runs, strict=True):
            item["backend"] = run["backend"]
        report.update(
            settings=options,
            backends=dict(Counter(r["backend"] for r in runs)),
            generation=runs[0]["generation"],
            warnings=sorted({r["warning"] for r in runs if r["warning"]}),
            mean_ms=round(sum(r["timings_ms"]["total"] for r in runs) / len(runs), 2),
        )
        with self.db.scope(actor, kb, write=True) as conn:
            if (
                conn.execute("SELECT generation FROM bases WHERE id=?", (kb,)).fetchone()[0]
                != report["generation"]
            ):
                raise Problem(409, "index_changed", "评测中索引版本发生了变化，请重试。")
            run_id = uid()
            conn.execute(
                """INSERT INTO evaluations(id,kb_id,actor,settings,result,created_at)
                         VALUES (?,?,?,?,?,?)""",
                (
                    run_id,
                    kb,
                    actor.user_id,
                    json.dumps(options),
                    json.dumps(report, ensure_ascii=False),
                    now(),
                ),
            )
            audit(conn, actor, kb, "evaluation", run_id)
        return {"id": run_id, **report}
