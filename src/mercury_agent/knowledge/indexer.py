"""单进程的持久化索引队列。SQLite 保存任务，Event 只负责唤醒线程。"""

import logging
import sqlite3
from array import array
from hashlib import sha256
from pathlib import PurePath
from threading import Event, Thread

from . import fulltext
from .database import Database, now
from .parsing import parse_document
from .vectors import KnowledgeVectors

_log = logging.getLogger(__name__)
_BATCH_SIZE = 64


def _content(title: str, section: str, text: str) -> str:
    return "\n".join(filter(None, (title, section, text)))


class _IndexError(Exception):
    """仅保存可向用户展示的自定义错误。"""


class Indexer:
    def __init__(self, db: Database, vectors: KnowledgeVectors):
        self.db = db
        self.vectors = vectors
        self._thread: Thread | None = None
        self._wakeup = Event()
        self._stopping = Event()

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._recover()
        self._stopping.clear()
        self._thread = Thread(target=self._run, name="mercury-indexer", daemon=True)
        self._thread.start()

    def wake(self) -> None:
        """上传事务提交后调用。即使进程先退出，下次启动也会主动扫描队列。"""
        self._wakeup.set()

    def stop(self) -> None:
        if self._thread:
            self._stopping.set()
            self.wake()
            self._thread.join()
            self._thread = None
            self._recover()

    def _recover(self) -> None:
        # 仅适用于同一数据库有一个消费者的部署。多进程需要按持有者和超时回收任务。
        with self.db.connect(write=True) as conn:
            conn.execute(
                "UPDATE versions SET status='pending',updated_at=? WHERE status='processing'",
                (now(),),
            )

    def _claim(self) -> str | None:
        # BEGIN IMMEDIATE 覆盖查找和领取，原文件在释放写锁后读取。
        with self.db.connect(write=True) as conn:
            row = conn.execute(
                """SELECT job_id FROM versions WHERE status='pending'
                   ORDER BY created_at,rowid LIMIT 1"""
            ).fetchone()
            if row is None:
                return None
            conn.execute(
                "UPDATE versions SET status='processing',error=NULL,updated_at=? WHERE job_id=?",
                (now(), row["job_id"]),
            )
            return row["job_id"]

    def _run(self) -> None:
        recover = False
        while not self._stopping.is_set():
            # 先清信号再查队列，避免查询和等待之间发生的上传通知被覆盖。
            self._wakeup.clear()
            try:
                if recover:
                    self._recover()
                    recover = False
                job_id = self._claim()
                if job_id:
                    self._process(job_id)
                elif not self._stopping.is_set():
                    self._drain_cleanup()
                    self._backfill()
                    self._wakeup.wait(timeout=15)
            except sqlite3.Error as exc:
                # 连失败状态也无法写入时，稍后收回中断的任务，避免队列永久停摆。
                _log.error("索引队列暂时不可用，稍后重试 (%s)", type(exc).__name__)
                recover = True
                self._stopping.wait(timeout=2)

    def _process(self, job_id: str) -> None:
        try:
            self._build(job_id)
            return
        except _IndexError as exc:
            message = str(exc)
        except sqlite3.Error as exc:
            _log.error("保存索引任务 %s 失败 (%s)", job_id, type(exc).__name__)
            message = "无法保存索引，请检查数据库和磁盘空间。"
        except Exception as exc:
            # 网络异常可能带有请求正文、地址或凭据，不直接写进任务详情或日志。
            _log.error("生成索引任务 %s 失败 (%s)", job_id, type(exc).__name__)
            message = "生成索引失败，请检查向量模型配置和服务可用性。"

        with self.db.connect(write=True) as conn:
            timestamp = now()
            changed = conn.execute(
                """UPDATE versions SET status='failed',error=?,updated_at=?
                   WHERE job_id=? AND status='processing'""",
                (message, timestamp, job_id),
            ).rowcount
            if changed:
                self._queue_cleanup(conn, job_id)
                conn.execute(
                    """UPDATE documents SET updated_at=?
                       WHERE id=(SELECT document_id FROM versions WHERE job_id=?)""",
                    (timestamp, job_id),
                )

    @staticmethod
    def _queue_cleanup(conn: sqlite3.Connection, job: str) -> None:
        conn.execute(
            """INSERT OR IGNORE INTO vector_cleanup
            SELECT job_id,kb_id,? FROM versions JOIN documents ON document_id=documents.id
            WHERE job_id=? AND vector_state!='off'""",
            (now(), job),
        )

    def _drain_cleanup(self) -> None:
        # 同一消费者负责写和清理。即使删除发生在远程写入途中，也会先写完再清理。
        with self.db.connect() as conn:
            pending = conn.execute(
                "SELECT job_id,kb_id FROM vector_cleanup ORDER BY queued_at LIMIT 25"
            ).fetchall()
        for job, kb in pending:
            if self._stopping.is_set() or not self.vectors.available():
                return
            try:
                self.vectors.delete_version(kb, job)
            except Exception as exc:
                _log.warning("向量清理稍后重试 (%s)", type(exc).__name__)
                return
            with self.db.connect(write=True) as conn:
                conn.execute("DELETE FROM vector_cleanup WHERE job_id=?", (job,))

    def _backfill(self) -> None:
        """先补当前版本，再补历史版本。只使用本机缓存，不重算向量或切换文档版本。"""
        with self.db.connect() as conn:
            pending = conn.execute(
                """SELECT v.job_id,d.kb_id,d.filename,v.chunk_count
                FROM versions v JOIN documents d ON d.id=v.document_id
                JOIN bases b ON b.id=d.kb_id
                WHERE b.semantic=1 AND v.status='ready' AND v.vector_state='ready'
                  AND v.native_ready=0 AND v.embedding_model=? AND v.chunk_count>0
                ORDER BY (d.active_version=v.version) DESC,v.rowid""",
                (self.vectors.fingerprint,),
            ).fetchall()
        for job, kb, filename, count in pending:
            if self._stopping.is_set() or self._wakeup.is_set() or not self.vectors.available():
                return
            try:
                self._replay(job, kb, PurePath(filename).stem, count)
            except sqlite3.Error:
                raise
            except Exception as exc:
                # 未发布的版本可在下一轮用相同主键重放；单个损坏的缓存不阻塞其他文档。
                _log.warning("原生索引补建稍后重试 (%s)", type(exc).__name__)

    def _replay(self, job: str, kb: str, title: str, count: int) -> None:
        for offset in range(0, count, _BATCH_SIZE):
            if self._stopping.is_set():
                return
            with self.db.connect() as conn:
                rows = conn.execute(
                    """SELECT chunk_id,vector,section,text FROM chunks
                    WHERE job_id=? AND position>? ORDER BY position LIMIT ?""",
                    (job, offset, _BATCH_SIZE),
                ).fetchall()
            if len(rows) != min(_BATCH_SIZE, count - offset):
                return  # 版本已被删除，关联的向量清理也由本线程处理。
            batch = [
                (key, array("f", packed).tolist(), _content(title, section, text))
                for key, packed, section, text in rows
            ]
            self.vectors.upsert(kb, job, batch)
        with self.db.connect(write=True) as conn:
            changed = conn.execute(
                """UPDATE versions SET native_ready=1 WHERE job_id=? AND native_ready=0
                   AND status='ready' AND vector_state='ready' AND embedding_model=?""",
                (job, self.vectors.fingerprint),
            ).rowcount
            if changed:
                conn.execute("UPDATE bases SET generation=generation+1 WHERE id=?", (kb,))

    def _build(self, job_id: str) -> None:
        with self.db.connect() as conn:
            job = conn.execute(
                """SELECT v.*,d.filename,d.kb_id FROM versions v
                JOIN documents d ON d.id=v.document_id
                WHERE v.job_id=? AND v.status='processing'""",
                (job_id,),
            ).fetchone()
        if job is None or self._stopping.is_set():
            return
        try:
            chunks = parse_document(
                job["filename"],
                job["payload"],
                chunk_size=job["chunk_size"],
                overlap=job["overlap"],
            )
        except ValueError as exc:
            raise _IndexError(str(exc)) from exc
        if len(chunks) > 2000:
            raise _IndexError("单文档超过 2000 个片段，请拆分或加大片段长度。")
        kb = job["kb_id"]
        title = PurePath(job["filename"]).stem
        # 按入队时确定的方式处理。升级库的默认值不会触发旧的本地任务外发文本。
        use_vectors = job["vector_state"] != "off"
        dense = (
            use_vectors
            and self.vectors.configured
            and job["embedding_model"] == self.vectors.fingerprint
            and self.vectors.available()
        )
        warning = None
        if use_vectors and not dense:
            if not self.vectors.configured:
                warning = "尚未配置 Milvus 地址或向量模型，配置完成后可重建。"
            elif job["embedding_model"] != self.vectors.fingerprint:
                warning = "向量模型配置已变化，请重新建立索引。"
            else:
                warning = "Milvus 暂不可用，恢复服务后可重建。"
        rows = []
        batch = []
        reused = 0
        for pos, chunk in enumerate(chunks, 1):
            if self._stopping.is_set():
                return
            # 重启重放同一任务时覆盖相同主键，未发布版本不会进入查询范围。
            key = sha256(f"{job_id}/{pos}".encode()).hexdigest()
            content = _content(title, chunk.section, chunk.text)
            digest = sha256(content.encode()).hexdigest()
            packed = b""
            if dense:
                with self.db.connect() as conn:
                    if not conn.execute(
                        "SELECT 1 FROM versions WHERE job_id=?", (job_id,)
                    ).fetchone():
                        return
                    existing = conn.execute(
                        """SELECT c.vector FROM chunks c
                     JOIN versions v ON c.job_id=v.job_id JOIN documents d ON d.id=v.document_id
                     WHERE c.content_key=? AND d.kb_id=? AND v.embedding_model=?
                     AND length(c.vector)>0 LIMIT 1""",
                        (digest, kb, self.vectors.fingerprint),
                    ).fetchone()
                try:
                    if existing:
                        packed = existing[0]
                        vector = array("f", packed).tolist()
                        reused += 1
                    else:
                        vector = self.vectors.embed(content)
                        packed = array("f", vector).tobytes()
                    batch.append((key, vector, content))
                    if len(batch) >= _BATCH_SIZE or pos == len(chunks):
                        self.vectors.upsert(kb, job_id, batch)
                        batch.clear()
                except Exception as exc:
                    _log.warning("向量降级，仍构建全文索引 (%s)", type(exc).__name__)
                    warning = "向量生成或 Milvus 写入失败，请恢复服务后重建。"
                    dense = False
            rows.append((key, job_id, pos, chunk.section, chunk.page, chunk.text, packed, digest))
        if self._stopping.is_set():
            return
        state = "ready" if dense else ("degraded" if use_vectors else "off")
        with self.db.connect(write=True) as conn:
            if not conn.execute(
                "SELECT 1 FROM versions WHERE job_id=? AND status='processing'", (job_id,)
            ).fetchone():
                return
            if state == "degraded":
                self._queue_cleanup(conn, job_id)
            if use_vectors:
                conn.execute(
                    """UPDATE bases SET semantic=1,index_policy='hybrid'
                       WHERE id=? AND index_policy='legacy'""",
                    (kb,),
                )
            conn.executemany(
                """INSERT INTO chunks(chunk_id,job_id,position,section,page,text,
                vector,content_key) VALUES (?,?,?,?,?,?,?,?)""",
                rows,
            )
            stamp = now()
            conn.execute(
                """UPDATE versions SET status='ready',vector_state=?,native_ready=?,chunk_count=?,
                reused_count=?,updated_at=?,error=? WHERE job_id=?""",
                (state, int(dense), len(rows), reused, stamp, warning, job_id),
            )
            fulltext.publish(conn, kb, job["document_id"], job["version"])
            conn.execute(
                "UPDATE documents SET updated_at=? WHERE id=?", (stamp, job["document_id"])
            )
