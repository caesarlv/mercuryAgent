"""单进程的持久化索引队列。关系库保存任务，Event 只负责唤醒线程。"""

import logging
import sqlite3
from array import array
from hashlib import sha256
from pathlib import PurePath
from threading import Event, Thread
from time import monotonic
from uuid import uuid4

from . import documents, graph_facts, graph_groups, graph_insights, graph_log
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
    def __init__(self, db: Database, vectors: KnowledgeVectors, graph=None):
        self.db = db
        self.vectors = vectors
        self.graph = graph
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
            recovered = conn.execute(
                "SELECT job_id FROM graph_jobs WHERE status='processing'"
            ).fetchall()
            if recovered:
                conn.execute(
                    "UPDATE graph_jobs SET status='queued',updated_at=? WHERE status='processing'",
                    (now(),),
                )
        for row in recovered:
            graph_log.event("job.recovered", job=row[0])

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
                # 每轮也领取一个手动或中断恢复的建图任务，避免持续上传导致饥饿。
                built_graph = self._process_graph()
                repaired = self._process_repair()
                # 每轮都推进旧图清理，避免持续上传/建图时停用组数据长期滞留。
                self._drain_graph_cleanup()
                if not job_id and not built_graph and not repaired and not self._stopping.is_set():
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
        except _IndexError as exc:
            message = str(exc)
        except sqlite3.Error as exc:
            _log.error("保存索引任务 %s 失败 (%s)", job_id, type(exc).__name__)
            message = "无法保存索引，请检查数据库和磁盘空间。"
        except Exception as exc:
            # 网络异常可能带有请求正文、地址或凭据，不直接写进任务详情或日志。
            _log.error("生成索引任务 %s 失败 (%s)", job_id, type(exc).__name__)
            message = "生成索引失败，请检查向量模型配置和服务可用性。"
        else:
            # 图谱独立于已发布的索引，状态写入故障交由外层队列恢复。
            self._process_graph(job_id)
            return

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

    def _drain_graph_cleanup(self) -> None:
        """同一消费者串行写图和删图，避免文档已删除时迟到的写入留下孤立数据。"""
        if self.graph is None:
            return
        with self.db.connect() as conn:
            pending = conn.execute(
                "SELECT episode_uuid,group_id FROM graph_cleanup ORDER BY queued_at LIMIT 25"
            ).fetchall()
        for episode, group in pending:
            if self._stopping.is_set():
                return
            try:
                self.graph.remove_episode(episode, group)
            except Exception as exc:
                # 单条清理失败不阻塞后续条目，下一轮继续重试。
                graph_log.failure("cleanup.deferred", exc, episode=episode, group=group)
                continue
            with self.db.connect(write=True) as conn:
                conn.execute("DELETE FROM graph_cleanup WHERE episode_uuid=?", (episode,))
                conn.execute("DELETE FROM graph_episodes WHERE episode_uuid=?", (episode,))
                # 组内 episode 与清理队列都空了，停用状态的组行一并回收。
                if (
                    not conn.execute(
                        "SELECT 1 FROM graph_episodes WHERE group_id=? LIMIT 1", (group,)
                    ).fetchone()
                    and not conn.execute(
                        "SELECT 1 FROM graph_cleanup WHERE group_id=? LIMIT 1", (group,)
                    ).fetchone()
                ):
                    conn.execute(
                        "DELETE FROM graph_groups WHERE group_id=? AND status='retired'", (group,)
                    )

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
            documents.publish(
                conn, kb, job["document_id"], job["version"], graph_enabled=self.graph is not None
            )
            conn.execute(
                "UPDATE documents SET updated_at=? WHERE id=?", (stamp, job["document_id"])
            )
        if self.graph is not None:
            graph_log.event("job.queued", job=job_id, kb=kb, trigger="index", chunks=len(rows))

    def _process_graph(self, job_id: str | None = None) -> bool:
        """领取指定版本或最早排队的建图任务。只读切片，不触发解析和向量生成。"""
        if self.graph is None or self._stopping.is_set():
            return False
        with self.db.connect(write=True) as conn:
            job = conn.execute(
                """SELECT g.job_id,d.id doc_id,d.kb_id,d.filename,d.active_version,
                          v.status,v.version,v.chunk_count
                   FROM graph_jobs g JOIN versions v ON g.job_id=v.job_id
                   JOIN documents d ON d.id=v.document_id
                   WHERE g.status='queued' AND g.job_id=COALESCE(?, (
                       SELECT job_id FROM graph_jobs WHERE status='queued'
                       ORDER BY updated_at,rowid LIMIT 1
                   ))""",
                (job_id,),
            ).fetchone()
            if job is None:
                return False
            job_id = job["job_id"]
            if job["status"] != "ready" or job["version"] != job["active_version"]:
                conn.execute(
                    """UPDATE graph_jobs SET status='failed',error=?,updated_at=?
                       WHERE job_id=?""",
                    ("待建图版本已失效，请选择当前版本。", now(), job_id),
                )
                graph_log.event("job.skipped", job=job_id, reason="inactive_version")
                return True
            # 组的划分随当前权限与适用范围计算；追加新文档时保留同组已就绪的来源。
            group_id = graph_groups.ensure_group(conn, job["kb_id"], job["doc_id"])
            graph_groups.assign_job(conn, job_id, group_id)
            conn.execute(
                "UPDATE graph_jobs SET status='processing',updated_at=? WHERE job_id=?",
                (now(), job_id),
            )
        # 一个版本可以多次重建，每次领取生成独立 run，跨线程传给 SDK 日志。
        with graph_log.scope(
            job=job_id, run=uuid4().hex[:12], kb=job["kb_id"], doc=job["doc_id"], group=group_id
        ):
            with graph_log.stage("worker"):
                self._build_graph(job, group_id)
        return True

    def _process_repair(self) -> bool:
        """原地重投影单个切片：删掉旧 episode 后按当前审核结果重新写入。

        单条事实审核只影响一个切片，整组或整库重建代价过高；这里只动这一段，
        其余来源的边保持原样。投影失败或该版本尚无生效图组时退回整份文档重建。
        """
        if self.graph is None or self._stopping.is_set():
            return False
        with self.db.connect(write=True) as conn:
            repair = conn.execute(
                """SELECT r.job,r.chunk,v.status,v.version,d.id doc_id,d.kb_id,d.filename,
                          d.active_version,c.position,c.section,c.text
                   FROM graph_repairs r JOIN versions v ON v.job_id=r.job
                   JOIN documents d ON d.id=v.document_id
                   LEFT JOIN chunks c ON c.job_id=r.job AND c.chunk_id=r.chunk
                   ORDER BY r.queued_at,r.rowid LIMIT 1"""
            ).fetchone()
            if repair is None:
                return False
            conn.execute(
                "DELETE FROM graph_repairs WHERE job=? AND chunk=?",
                (repair["job"], repair["chunk"]),
            )
            if (
                repair["status"] != "ready"
                or repair["version"] != repair["active_version"]
                or repair["position"] is None
            ):
                graph_log.event(
                    "repair.skipped", job=repair["job"], chunk=repair["chunk"], reason="stale"
                )
                return True
            target = conn.execute(
                """SELECT e.group_id FROM graph_episodes e
                   JOIN graph_groups g ON g.group_id=e.group_id
                   WHERE e.job_id=? AND g.status!='retired' LIMIT 1""",
                (repair["job"],),
            ).fetchone()
            if target is None:
                # 该版本还没有生效图，单段投影无处安放，按整份文档排队。
                graph_groups.queue_current(conn, repair["kb_id"], repair["doc_id"])
                graph_log.event(
                    "repair.fallback", job=repair["job"], chunk=repair["chunk"], reason="no_group"
                )
                return True
            group_id = target[0]
            old = conn.execute(
                "SELECT episode_uuid FROM graph_episodes WHERE job_id=? AND chunk_id=?",
                (repair["job"], repair["chunk"]),
            ).fetchone()
        with graph_log.scope(
            job=repair["job"], kb=repair["kb_id"], doc=repair["doc_id"], group=group_id
        ):
            with graph_log.stage("repair"):
                try:
                    if old is not None:
                        self.graph.remove_episode(old[0], group_id)
                        with self.db.connect(write=True) as conn:
                            conn.execute(
                                "DELETE FROM graph_episodes WHERE episode_uuid=?", (old[0],)
                            )
                    name = f"{repair['filename']} #{repair['position']}"
                    body = _content(
                        PurePath(repair["filename"]).stem, repair["section"] or "", repair["text"]
                    )
                    episode_uuid, nodes, edges = graph_facts.build_chunk(
                        self.db,
                        self.graph,
                        {
                            "job_id": repair["job"],
                            "doc_id": repair["doc_id"],
                            "kb_id": repair["kb_id"],
                            "filename": repair["filename"],
                        },
                        group_id,
                        repair["chunk"],
                        name,
                        body,
                    )
                    with self.db.connect(write=True) as conn:
                        conn.execute(
                            """INSERT INTO graph_episodes(episode_uuid,group_id,job_id,chunk_id,
                            created_at) VALUES (?,?,?,?,?)""",
                            (
                                episode_uuid,
                                group_id,
                                repair["job"],
                                repair["chunk"],
                                now(),
                            ),
                        )
                        conn.execute(
                            "DELETE FROM graph_cleanup WHERE episode_uuid=?", (episode_uuid,)
                        )
                        # 审核改变了生效事实：结束当前快照并重新冻结，旧快照仍可按时点回查。
                        conn.execute(
                            "UPDATE graph_snapshots SET ended=? WHERE job=? AND ended IS NULL",
                            (now(), repair["job"]),
                        )
                        graph_insights.capture(conn, group_id)
                    graph_log.event("repair.saved", chunk=repair["chunk"], nodes=nodes, edges=edges)
                    # 投影期间图组可能被停用，补登记清理单，避免遗留孤儿边。
                    if self._group_retired(group_id):
                        with self.db.connect(write=True) as conn:
                            conn.execute(
                                "INSERT OR IGNORE INTO graph_cleanup VALUES (?,?,?,?)",
                                (episode_uuid, group_id, repair["kb_id"], now()),
                            )
                        graph_log.event("repair.retired", group=group_id)
                except Exception as exc:
                    # 单段修复失败不该让这段事实凭空消失，退回整份文档重建兜底。
                    graph_log.failure("repair.failed", exc, chunk=repair["chunk"])
                    with self.db.connect(write=True) as conn:
                        graph_groups.queue_current(conn, repair["kb_id"], repair["doc_id"])
        return True

    def _build_graph(self, job: sqlite3.Row, group_id: str) -> None:
        started = monotonic()
        job_id = job["job_id"]
        total = job["chunk_count"]
        completed = entities = relations = 0
        step = "load_chunks"
        graph_log.event("job.start", version=job["version"], chunks=total)
        try:
            title = PurePath(job["filename"]).stem
            with self.db.connect() as conn:
                chunks = [
                    (chunk_id, _content(title, section, text))
                    for chunk_id, section, text in conn.execute(
                        "SELECT chunk_id,section,text FROM chunks WHERE job_id=? ORDER BY position",
                        (job_id,),
                    )
                ]
            if not chunks or len(chunks) != total:
                raise ValueError("版本切片缺失")
            step = "clear_previous"
            self._clear_job_episodes(job_id)
            superseded = False
            for position, (chunk_id, body) in enumerate(chunks, 1):
                # 构建途中图组可能因换版、删文档或权限变化被停用，及时止损避免写入已停用组。
                if self._group_retired(group_id):
                    superseded = True
                    break
                with graph_log.scope(chunk=f"{position}/{total}", chunk_id=chunk_id):
                    with graph_log.stage("chunk", chars=len(body)):
                        step = "project_chunk"
                        name = f"{job['filename']} #{position}"
                        if hasattr(type(self.graph), "extract_chunk"):
                            episode_uuid, nodes, edges = graph_facts.build_chunk(
                                self.db, self.graph, job, group_id, chunk_id, name, body
                            )
                        else:
                            episode_uuid, nodes, edges = self.graph.add_episode(
                                name=name,
                                body=body,
                                group_id=group_id,
                                source_description=f"知识库文档 {job['filename']}",
                            )
                        step = "save_mapping"
                        with self.db.connect(write=True) as conn:
                            if not conn.execute(
                                "SELECT 1 FROM versions WHERE job_id=?", (job_id,)
                            ).fetchone():
                                conn.execute(
                                    "INSERT OR IGNORE INTO graph_cleanup VALUES (?,?,?,?)",
                                    (episode_uuid, group_id, job["kb_id"], now()),
                                )
                                superseded = True
                                break
                            conn.execute(
                                """INSERT INTO graph_episodes(episode_uuid,group_id,job_id,chunk_id,
                                created_at) VALUES (?,?,?,?,?)""",
                                (episode_uuid, group_id, job_id, chunk_id, now()),
                            )
                            # 若换版已经停用该组，保留清理单，交给同一个消费者。
                            conn.execute(
                                """DELETE FROM graph_cleanup WHERE episode_uuid=?
                                AND EXISTS(SELECT 1 FROM graph_groups
                                WHERE group_id=? AND status!='retired')""",
                                (episode_uuid, group_id),
                            )
                        completed += 1
                        entities += nodes
                        relations += edges
                        graph_log.event(
                            "chunk.saved", episode=episode_uuid, nodes=nodes, edges=edges
                        )
            if not superseded and self._group_retired(group_id):
                superseded = True
            if superseded:
                self._retire_during_build(job, group_id, completed, total, started)
                return
            status, error = "ready", None
        except Exception as exc:
            graph_log.failure(
                "job.failed",
                exc,
                step=step,
                completed=completed,
                total=total,
                elapsed_ms=graph_log.elapsed(started),
            )
            entities = relations = 0
            status = "failed"
            error = (
                f"{type(exc).__name__}: 建图失败，已完成 {completed}/{total} 段。"
                "详见 graph-jobs.log。"
            )
        # 最后一次状态检查与发布同事务，覆盖最后一段写完至提交之间的换版。
        with self.db.connect(write=True) as conn:
            live = conn.execute(
                "SELECT 1 FROM graph_groups WHERE group_id=? AND status!='retired'", (group_id,)
            ).fetchone()
            if live:
                changed = conn.execute(
                    """UPDATE graph_jobs SET status=?,entity_count=?,relation_count=?,
                              error=?,updated_at=? WHERE job_id=? AND status='processing'""",
                    (status, entities, relations, error, now(), job_id),
                ).rowcount
                if changed:
                    graph_groups.complete_job(conn, group_id)
                    graph_insights.capture(conn, group_id)
        if not live:
            self._retire_during_build(job, group_id, completed, total, started)
            return
        graph_log.event(
            "job.finish",
            status=status if changed else "superseded",
            completed=completed,
            total=total,
            nodes=entities,
            edges=relations,
            elapsed_ms=graph_log.elapsed(started),
        )

    def _group_retired(self, group_id: str) -> bool:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT status FROM graph_groups WHERE group_id=?", (group_id,)
            ).fetchone()
        return row is None or row[0] == "retired"

    def _retire_during_build(
        self, job: sqlite3.Row, group_id: str, completed: int, total: int, started: float
    ) -> None:
        """构建途中图组被停用：清掉本次写入，按版本是否仍生效决定重排队或标记失效。"""
        job_id = job["job_id"]
        self._clear_job_episodes(job_id)
        with self.db.connect(write=True) as conn:
            version = conn.execute(
                "SELECT document_id FROM versions WHERE job_id=?", (job_id,)
            ).fetchone()
            document = (
                conn.execute(
                    "SELECT active_version FROM documents WHERE id=?", (version[0],)
                ).fetchone()
                if version
                else None
            )
            if document is not None and document[0] != job["version"]:
                changed = conn.execute(
                    """UPDATE graph_jobs SET status='failed',entity_count=0,relation_count=0,
                       error=?,updated_at=? WHERE job_id=? AND status='processing'""",
                    ("待建图版本已失效，请选择当前版本。", now(), job_id),
                ).rowcount
                status = "stale"
            else:
                changed = conn.execute(
                    """UPDATE graph_jobs SET status='queued',entity_count=0,relation_count=0,
                       error=NULL,updated_at=? WHERE job_id=? AND status='processing'""",
                    (now(), job_id),
                ).rowcount
                status = "requeued"
        graph_log.event(
            "job.finish",
            status=status if changed else "superseded",
            completed=completed,
            total=total,
            elapsed_ms=graph_log.elapsed(started),
            reason="group_retired",
        )

    def _clear_job_episodes(self, job_id: str) -> None:
        """重试前清理本任务上一次尝试写入的 episode，保证只有一次构建结果可见。"""
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT episode_uuid,group_id FROM graph_episodes WHERE job_id=?", (job_id,)
            ).fetchall()
        for episode, group in rows:
            self.graph.remove_episode(episode, group)
        if rows:
            with self.db.connect(write=True) as conn:
                placeholders = ",".join("?" * len(rows))
                conn.execute(
                    f"DELETE FROM graph_cleanup WHERE episode_uuid IN ({placeholders})",
                    tuple(row[0] for row in rows),
                )
                conn.execute("DELETE FROM graph_episodes WHERE job_id=?", (job_id,))
            graph_log.event("cleanup.done", episodes=len(rows))
