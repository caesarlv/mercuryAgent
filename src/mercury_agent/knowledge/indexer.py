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

    def _build(self, job_id: str) -> None:
        with self.db.connect() as conn:
            job = conn.execute(
                """SELECT v.*,d.filename,d.kb_id,b.semantic FROM versions v
                JOIN documents d ON d.id=v.document_id JOIN bases b ON b.id=d.kb_id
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
        use_vectors = bool(job["semantic"])
        dense = (
            use_vectors
            and job["embedding_model"] == self.vectors.fingerprint
            and self.vectors.available()
        )
        rows = []
        batch = []
        reused = 0
        for pos, chunk in enumerate(chunks, 1):
            if self._stopping.is_set():
                return
            # 重启重放同一任务时覆盖相同主键，未发布版本不会进入查询范围。
            key = sha256(f"{job_id}/{pos}".encode()).hexdigest()
            content = "\n".join(filter(None, [title, chunk.section, chunk.text]))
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
                    batch.append((key, vector))
                    if len(batch) >= 64 or pos == len(chunks):
                        self.vectors.upsert(kb, job_id, batch)
                        batch.clear()
                except Exception as exc:
                    _log.warning("向量降级，仍构建全文索引 (%s)", type(exc).__name__)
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
            conn.executemany(
                """INSERT INTO chunks(chunk_id,job_id,position,section,page,text,
                vector,content_key) VALUES (?,?,?,?,?,?,?,?)""",
                rows,
            )
            stamp = now()
            conn.execute(
                """UPDATE versions SET status='ready',vector_state=?,chunk_count=?,
                reused_count=?,updated_at=? WHERE job_id=?""",
                (state, len(rows), reused, stamp, job_id),
            )
            fulltext.publish(conn, kb, job["document_id"], job["version"])
            conn.execute(
                "UPDATE documents SET updated_at=? WHERE id=?", (stamp, job["document_id"])
            )
