"""单进程知识库生命周期。元数据、版本和检索由同一实例管理。"""

import fcntl
import json
from hashlib import sha256
from pathlib import Path
from typing import Any

from . import documents
from .config import Identity, Problem
from .database import Database, audit, now, uid
from .evaluation import summarize
from .indexer import Indexer
from .search import search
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
    def __init__(self, path: Path, vectors: KnowledgeVectors, model: Any):
        self.db = Database(path)
        self.vectors = vectors
        self.model = model
        self.indexer = Indexer(self.db, vectors)
        self._lock = None

    def start(self) -> None:
        path = self.db.path
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = path.with_suffix(path.suffix + ".lock").open("a")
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
            "bases": self.db.bases(actor),
            "vector_available": self.vectors.available(),
            "vector_configured": self.vectors.configured,
        }

    def demo(self, actor: Identity) -> dict:
        key = "builtin-retrieval-experiment-v1"
        for kb in self.db.bases(actor):
            if kb["description"] == key:
                return kb
        kb = self.db.create_base(actor, "检索实验", key)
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
            if conn.execute("SELECT semantic FROM bases WHERE id=?", (kb,)).fetchone()[0]:
                return {"queued": 0}
        if not self.vectors.available():
            raise Problem(409, "offline", "请先启动 Milvus 并检查方舟配置。")
        with self.db.scope(actor, kb, manage=True) as conn:
            changed = conn.execute(
                """UPDATE bases SET semantic=1,generation=generation+1
                   WHERE id=? AND semantic=0""",
                (kb,),
            ).rowcount
            if not changed:
                return {"queued": 0}
            busy = conn.execute(
                """SELECT 1 FROM documents d JOIN versions v ON d.id=v.document_id
                   WHERE d.kb_id=? AND v.status IN ('pending','processing') LIMIT 1""",
                (kb,),
            ).fetchone()
            if busy:
                raise Problem(409, "busy", "此库有索引任务正在处理，请完成后再升级。")
            # SQL 内直接复制原件，避免一次把所有文件读进内存。
            rows = conn.execute(
                """SELECT v.job_id,d.id,MAX(w.version)+1 FROM documents d
                   JOIN versions v ON v.document_id=d.id AND v.version=d.active_version
                   JOIN versions w ON w.document_id=d.id WHERE d.kb_id=? GROUP BY d.id""",
                (kb,),
            ).fetchall()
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
        return search(self.db, self.vectors, actor, kb, query, **options)

    def verify_and_record(
        self, actor: Identity, kb: str, query: str, revision: int, answer: dict
    ) -> None:
        with self.db.scope(actor, kb, log=True) as conn:
            if (
                conn.execute("SELECT generation FROM bases WHERE id=?", (kb,)).fetchone()[0]
                != revision
            ):
                raise Problem(409, "index_changed", "资料在回答期间发生了变更，请重新提问。")
            ids = [x["chunk_id"] for x in answer["sources"]]
            entry = uid()
            conn.execute(
                """INSERT INTO answers(id,kb_id,actor,query_hash,model,grounded,evidence,
              elapsed_ms,created_at) VALUES (?,?,?,?,?,?,?,?,?)""",
                (
                    entry,
                    kb,
                    actor.user_id,
                    sha256(query.encode()).hexdigest(),
                    "verified-quotes-v1",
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
        report.update(
            settings=options,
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
