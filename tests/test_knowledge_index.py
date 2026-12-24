"""SQLite 真库、真实解析和 FTS5，向量端只用内存替身。所有测试数据都位于 tmp_path。"""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Barrier, Event

import pytest

from mercury_agent.knowledge import documents, fulltext
from mercury_agent.knowledge.config import Identity, Problem
from mercury_agent.knowledge.database import Database
from mercury_agent.knowledge.indexer import Indexer
from mercury_agent.knowledge.search import search


class Vectors:
    """可观察写入、重放、搜索范围和恢复清理，不加载任何模型。"""

    def __init__(self):
        self.configured = True
        self.online = True
        self.fingerprint = "model-a"
        self.embeddings = []
        self.queries = []
        self.searches = []
        self.rows = {}

    def available(self):
        return self.online

    def embed(self, text, *, query=False):
        if not self.available():
            raise ConnectionError
        (self.queries if query else self.embeddings).append(text)
        return [1.0, 0.25]

    def upsert(self, kb, job, rows):
        self.rows.setdefault((kb, job), {}).update(
            (cid, (vector, content)) for cid, vector, content in rows
        )

    def search(self, kb, jobs, vector, limit):
        self.searches.append((kb, set(jobs)))
        return [(cid, 0.88) for job in jobs for cid in self.rows.get((kb, job), {})][:limit]

    def hybrid(self, kb, jobs, query, vector, limit):
        return [(cid, 2 / 33) for cid, _ in self.search(kb, jobs, vector, limit)]

    def bm25(self, kb, jobs, query, limit):
        return [
            (cid, 1.0)
            for job in jobs
            for cid, (_, text) in self.rows.get((kb, job), {}).items()
            if query in text
        ][:limit]

    def delete_version(self, kb, job):
        self.rows.pop((kb, job), None)


class Store:
    def __init__(self, path):
        self.db = Database(path)
        self.db.initialize()
        self.owner = Identity("alice")
        self.kb = self.db.create_base(self.owner, "手册", semantic=True)["id"]
        self.vectors = Vectors()
        self.worker = Indexer(self.db, self.vectors)

    def enqueue(self, text, *, kb=None, name="指南.md", **kwargs):
        kb = kb or self.kb
        with self.db.scope(self.owner, kb, write=True) as conn:
            return documents.enqueue(
                conn, self.owner, kb, name, text.encode(), self.vectors.fingerprint, **kwargs
            )

    def process(self, job):
        # 让测试决定领取时机，覆盖重启和发布前后的状态，不依赖 sleep。
        assert self.worker._claim() == job
        self.worker._process(job)

    def publish(self, text, **kwargs):
        task = self.enqueue(text, **kwargs)
        self.process(task["id"])
        return task

    def lookup(self, query, *, mode="hybrid", kb=None):
        return search(self.db, self.vectors, self.owner, kb or self.kb, query, mode=mode)

    def doc(self, kb=None):
        return documents.list_documents(self.db, self.owner, kb or self.kb)[0]

    def pending_cleanup(self):
        with self.db.connect() as conn:
            return {tuple(r) for r in conn.execute("SELECT kb_id,job_id FROM vector_cleanup")}


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "sandbox.sqlite3")


def test_delete_base_queues_all_its_versions_and_drops_only_its_fts(store):
    other = store.db.create_base(store.owner, "保留", semantic=True)["id"]
    first = store.publish("第一次发布")
    second = store.publish("第二次发布")
    kept = store.publish("保留内容", kb=other)
    store.vectors.online = False
    store.db.delete_base(store.owner, store.kb, "手册")
    store.worker._drain_cleanup()
    assert store.pending_cleanup() == {(store.kb, v["id"]) for v in (first, second)}
    with store.db.connect() as conn:
        assert not conn.execute(
            "SELECT 1 FROM sqlite_master WHERE name=?", (fulltext.table(store.kb),)
        ).fetchone()
    store.vectors.online = True
    store.worker._drain_cleanup()
    assert set(store.vectors.rows) == {(other, kept["id"])}
    assert store.lookup("保留内容", kb=other)["hits"][0]["version_id"] == kept["id"]


def test_tenant_boundary_precedes_recall_and_checks_candidate_ids(store, monkeypatch):
    bob = Identity("bob", role="admin")
    db, kb, vectors = store.db, store.kb, store.vectors
    entry = store.publish("甲方的共享协议")
    other = db.create_base(bob, "手册", semantic=True)["id"]
    with db.scope(bob, other, write=True) as conn:
        task = documents.enqueue(
            conn, bob, other, "指南.md", "乙方的共享协议".encode(), vectors.fingerprint
        )
    store.process(task["id"])
    assert [b["id"] for b in db.bases(bob)] == [other]
    assert [b["id"] for b in db.bases(store.owner)] == [kb]
    with pytest.raises(Problem) as denied:
        search(db, vectors, bob, kb, "共享协议")
    assert denied.value.status == 404 and vectors.queries == []
    with pytest.raises(Problem) as denied:
        with db.scope(Identity("alice", role="viewer"), kb, write=True):
            pytest.fail("viewer 不允许写入")
    assert denied.value.status == 403
    with pytest.raises(Problem):
        documents.remove(db, bob, other, entry["doc_id"])
    with db.scope(bob, other) as conn, pytest.raises(Problem):
        documents.version(conn, other, entry["id"], original=True)

    # 即使向量后端意外混入别的库的主键，回表也必须二次限定范围。
    foreign = next(iter(vectors.rows[other, task["id"]]))
    real = vectors.search
    monkeypatch.setattr(vectors, "search", lambda *args: [(foreign, 1.0), *real(*args)])
    result = store.lookup("共享协议")
    assert vectors.searches == [(kb, {entry["id"]})]
    assert result["candidates"] == {
        "lexical": None,
        "dense": None,
        "unique": 1,
        "fused": 2,
        "supplemental": 0,
    }
    assert result["backend"] == "milvus_hybrid"
    assert [h["text"] for h in result["hits"]] == ["甲方的共享协议"]


def test_simultaneous_uploads_claim_once_and_reject_competing_versions(store):
    barrier = Barrier(2)

    def upload(name):
        barrier.wait(timeout=5)
        return store.enqueue("安装说明", name=name)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.map(upload, ["Café.md", "Cafe\u0301.md"])
    job = first["id"]
    assert job == second["id"]
    assert first["deduplicated"] != second["deduplicated"]
    assert len(store.doc()["versions"]) == 1
    assert store.worker._claim() == job and store.worker._claim() is None
    assert store.enqueue("安装说明", name="Café.md")["deduplicated"]
    with pytest.raises(Problem) as busy:
        store.enqueue("冲突的新正文", name="Café.md")
    assert busy.value.code == "busy"
    store.worker._process(job)
    assert store.enqueue("安装说明", name="Café.md")["id"] == job
    assert store.enqueue("安装说明", name="Café.md", size=400)["id"] != job


@pytest.mark.parametrize("rollback", ["failed_upload", "reactivated"])
def test_dedup_uses_active_even_when_it_is_not_the_latest_version(store, rollback):
    first = store.publish("稳定版本")
    if rollback == "reactivated":
        store.publish("临时版本")
        documents.activate(store.db, store.owner, store.kb, first["id"])
    else:
        store.publish("   ")
        assert store.doc()["versions"][0]["state"] == "failed"
    repeat = store.enqueue("稳定版本")
    assert repeat["deduplicated"] and repeat["id"] == first["id"]
    assert len(store.doc()["versions"]) == 2
    assert store.worker._claim() is None
    forced = store.publish("稳定版本", force=True)
    assert not forced["deduplicated"] and forced["id"] != first["id"]
    assert store.doc()["versions"][0]["version"] == 3


def test_rollback_restores_old_fts_and_active_pointer_after_publication_error(store, monkeypatch):
    first = store.publish("旧版快照")
    original = fulltext.publish
    old_generation = store.lookup("旧版快照")["generation"]

    def failed_publish(*args):
        original(*args)
        raise sqlite3.OperationalError("synthetic private payload")

    with monkeypatch.context() as patch:
        patch.setattr(fulltext, "publish", failed_publish)
        failed = store.publish("新版清单")
    doc = store.doc()
    assert doc["active_version_id"] == first["id"]
    assert doc["versions"][0]["state"] == "failed"
    assert "synthetic" not in doc["versions"][0]["error"]
    assert store.pending_cleanup() == {(store.kb, failed["id"])}
    assert not store.lookup("新版清单", mode="lexical")["hits"]
    old = store.lookup("旧版快照")
    assert old["hits"][0]["version_id"] == first["id"]
    assert old["generation"] == old_generation
    with pytest.raises(Problem):
        documents.activate(store.db, store.owner, store.kb, failed["id"])

    latest = store.publish("新版清单")
    assert store.doc()["active_version_id"] == latest["id"]
    assert not store.lookup("旧版快照", mode="lexical")["hits"]
    documents.activate(store.db, store.owner, store.kb, first["id"])
    assert store.lookup("旧版快照", mode="lexical")["hits"][0]["version_id"] == first["id"]
    assert not store.lookup("新版清单", mode="lexical")["hits"]


def test_partial_embedding_reuse_respects_model_and_kb(store):
    first = "# 稳定章节\n连接池配置\n# 修订章节\n旧参数"
    second = first.replace("旧参数", "新参数")
    store.publish(first)
    assert len(store.vectors.embeddings) == 2
    store.publish(second)
    assert store.doc()["versions"][0]["reused_count"] == 1
    assert len(store.vectors.embeddings) == 3
    store.vectors.fingerprint = "model-b"
    assert store.lookup("新参数")["candidates"]["dense"] == 0
    store.publish(second)
    assert store.doc()["versions"][0]["reused_count"] == 0
    assert len(store.vectors.embeddings) == 5
    store.publish(second, force=True)
    assert store.doc()["versions"][0]["reused_count"] == 2
    other = store.db.create_base(store.owner, "隔离空间", semantic=True)["id"]
    store.publish(second, kb=other)
    assert store.doc(other)["versions"][0]["reused_count"] == 0
    assert len(store.vectors.embeddings) == 7


@pytest.mark.parametrize("model_changed", [False, True])
def test_process_crash_between_vector_write_and_commit(store, monkeypatch, model_changed):
    class Interrupted(BaseException):
        pass

    def interrupt(*args):
        raise Interrupted

    job = store.enqueue("可恢复任务")["id"]
    with monkeypatch.context() as patch, pytest.raises(Interrupted):
        patch.setattr(fulltext, "publish", interrupt)
        store.process(job)
    key = (store.kb, job)
    ids = set(store.vectors.rows[key])
    assert ids and store.doc()["active_version_id"] is None
    assert not store.lookup("可恢复任务", mode="lexical")["hits"]

    if model_changed:
        store.vectors.fingerprint = "model-b"
    store.worker = Indexer(store.db, store.vectors)
    store.worker._recover()
    store.process(job)
    hits = store.lookup("可恢复任务")["hits"]
    assert {h["chunk_id"] for h in hits} == ids
    if model_changed:
        assert store.doc()["versions"][0]["vector_state"] == "degraded"
        assert store.pending_cleanup() == {key}
        store.worker._drain_cleanup()
        assert key not in store.vectors.rows
    else:
        assert store.doc()["versions"][0]["vector_state"] == "ready"
        assert set(store.vectors.rows[key]) == ids
        assert not store.pending_cleanup()


@pytest.mark.parametrize("semantic", [False, True])
def test_offline_indexing_still_serves_real_bm25(store, semantic):
    store.vectors.online = False
    kb = (
        store.kb
        if semantic
        else store.db.create_base(store.owner, "关键词库", semantic=False)["id"]
    )
    store.publish("向量服务停机时仍可查询手册", kb=kb)
    state = store.doc(kb)["versions"][0]
    assert state["state"] == "ready"
    assert state["vector_state"] == ("degraded" if semantic else "off")
    result = store.lookup("查询手册", kb=kb)
    assert result["warning"] and result["hits"][0]["lexical_score"] > 0
    assert result["hits"][0]["dense_score"] is None
    assert not store.vectors.queries and not store.vectors.embeddings
    with pytest.raises(Problem) as unavailable:
        store.lookup("查询手册", kb=kb, mode="dense")
    assert unavailable.value.status == 503 and unavailable.value.code == "dense_unavailable"


def test_partial_upsert_failure_is_searchable_by_fts_and_rebuild_is_isolated(store, monkeypatch):
    keep = store.publish("文档甲", name="完整.md")
    write = store.vectors.upsert

    def dropped_ack(*args):
        write(*args)
        raise ConnectionError("synthetic private payload")

    with monkeypatch.context() as patch:
        patch.setattr(store.vectors, "upsert", dropped_ack)
        failed = store.publish("文档乙")
    assert store.pending_cleanup() == {(store.kb, failed["id"])}
    mixed = store.lookup("文档乙")
    assert mixed["warning"] and "synthetic" not in mixed["warning"]
    assert store.vectors.searches[-1] == (store.kb, {keep["id"]})
    assert mixed["hits"][0]["version_id"] == failed["id"]
    assert mixed["hits"][0]["dense_score"] is None
    assert mixed["backend"] == "mixed"
    assert mixed["hits"][0]["rrf_score"] is None
    assert mixed["candidates"]["supplemental"] == 1

    rebuilt = store.publish("文档乙", force=True)
    store.worker._drain_cleanup()
    assert set(store.vectors.rows) == {(store.kb, keep["id"]), (store.kb, rebuilt["id"])}
    assert not store.lookup("文档乙")["warning"]


def test_fts_keeps_the_same_source_after_vacuum_and_reopen(store):
    removed = store.publish("过期条款", name="废止.md")
    kept = store.publish("有效条款", name="当前.md")
    documents.remove(store.db, store.owner, store.kb, removed["doc_id"])
    with closing(sqlite3.connect(store.db.path)) as conn:
        conn.execute("VACUUM")
    reopened = Database(store.db.path)
    reopened.initialize()
    with reopened.scope(store.owner, store.kb) as conn:
        assert not fulltext.recall(conn, store.kb, "过期", 5)
        matches = fulltext.recall(conn, store.kb, "有效", 5)
        assert [cid for cid, _ in matches] == list(store.vectors.rows[store.kb, kept["id"]])


def test_delete_keeps_other_documents_and_defers_vector_cleanup_until_recovery(store, monkeypatch):
    one, two = store.publish("版本甲"), store.publish("版本乙")
    keep = store.publish("保留记录", name="另一份.md")
    store.vectors.online = False
    offline = store.lookup("版本乙")
    assert offline["warning"] and offline["hits"][0]["version_id"] == two["id"]
    documents.remove(store.db, store.owner, store.kb, one["doc_id"])
    assert not store.lookup("版本乙", mode="lexical")["hits"]
    assert store.doc()["active_version_id"] == keep["id"]
    store.worker._drain_cleanup()
    pending = {(store.kb, row["id"]) for row in [one, two]}
    assert store.pending_cleanup() == pending

    def fail(*args):
        raise ConnectionError

    store.vectors.online = True
    with monkeypatch.context() as patch:
        patch.setattr(store.vectors, "delete_version", fail)
        store.worker._drain_cleanup()
    assert store.pending_cleanup() == pending
    store.worker._drain_cleanup()
    assert not store.pending_cleanup()
    assert set(store.vectors.rows) == {(store.kb, keep["id"])}
    assert store.lookup("保留记录")["hits"][0]["version_id"] == keep["id"]


def test_delete_while_upserting_cannot_republish_a_removed_document(store, monkeypatch):
    entry = store.enqueue("不能复活")
    write = store.vectors.upsert

    def concurrent_delete(*args):
        documents.remove(store.db, store.owner, store.kb, entry["doc_id"])
        write(*args)

    monkeypatch.setattr(store.vectors, "upsert", concurrent_delete)
    store.process(entry["id"])
    assert not documents.list_documents(store.db, store.owner, store.kb)
    assert not store.lookup("不能复活")["hits"]
    assert store.vectors.rows
    store.worker._drain_cleanup()
    assert not store.vectors.rows and not store.pending_cleanup()


def test_retry_on_generation_change_reuses_query_and_never_mixes_snapshots(store, monkeypatch):
    old, new = store.publish("手册旧版"), store.publish("手册新版")
    started, resume = Event(), Event()
    read = store.vectors.search

    def blocked_search(*args):
        result = read(*args)
        if not started.is_set():
            started.set()
            resume.wait(timeout=5)
        return result

    monkeypatch.setattr(store.vectors, "search", blocked_search)
    with ThreadPoolExecutor(max_workers=1) as pool:
        task = pool.submit(store.lookup, "手册")
        try:
            assert started.wait(timeout=5)
            documents.activate(store.db, store.owner, store.kb, old["id"])
        finally:
            resume.set()
        result = task.result(timeout=5)
    assert store.vectors.queries == ["手册"]
    assert store.vectors.searches == [(store.kb, {new["id"]}), (store.kb, {old["id"]})]
    assert [h["version_id"] for h in result["hits"]] == [old["id"]]
    assert result["hits"][0]["dense_rank"] is result["hits"][0]["lexical_rank"] is None
    assert result["hits"][0]["rrf_score"] == pytest.approx(2 / 33)
    assert result["generation"] == store.db.bases(store.owner)[0]["generation"]

    changes = iter([new, old])

    def always_changing(*args):
        documents.activate(store.db, store.owner, store.kb, next(changes)["id"])
        return read(*args)

    monkeypatch.setattr(store.vectors, "search", always_changing)
    with pytest.raises(Problem) as busy:
        store.lookup("手册")
    assert busy.value.code == "index_changed" and busy.value.status == 409


def native_states(store):
    with store.db.connect() as conn:
        return dict(conn.execute("SELECT job_id,native_ready FROM versions"))


def test_native_upgrade_replays_cached_title_section_and_versions_once(store):
    previous = store.publish("# 服务部署\n旧的服务配置")["id"]
    active = store.publish("# 服务部署\n新的服务配置")["id"]
    assert native_states(store) == {previous: 1, active: 1}
    original = store.vectors.rows.copy()
    assert [v[1] for v in original[store.kb, active].values()] == store.vectors.embeddings[-1:]
    assert "指南\n服务部署\n" in store.vectors.embeddings[-1]
    doc = store.doc()
    before = store.db.bases(store.owner)[0]["generation"]
    # 模拟升级前已有 SQLite 向量缓存、旧 Milvus 尚无 BM25 字段的情况。
    with store.db.connect(write=True) as conn:
        conn.execute("DROP INDEX native_backfill")
        conn.execute("ALTER TABLE versions DROP COLUMN native_ready")
    store.vectors.rows.clear()
    store.vectors.embeddings.clear()
    store.db.initialize()
    assert native_states(store) == {previous: 0, active: 0}
    store.vectors.online = False
    store.worker._backfill()
    assert not store.vectors.rows
    store.vectors.online = True
    store.worker._backfill()
    assert list(store.vectors.rows) == [(store.kb, active), (store.kb, previous)]
    assert store.vectors.rows == original
    assert native_states(store) == {previous: 1, active: 1}
    store.db.initialize()
    store.worker._backfill()
    assert store.db.bases(store.owner)[0]["generation"] == before + 2
    assert store.doc() == doc and not store.vectors.embeddings


def test_native_backfill_skips_incompatible_local_and_degraded(store):
    local = store.db.create_base(store.owner, "保留本地", semantic=False)["id"]
    local_id = store.publish("离线全文", kb=local)["id"]
    old = store.publish("其他模型缓存")["id"]
    store.vectors.fingerprint = "model-b"
    store.vectors.online = False
    degraded = store.publish("缺失向量")["id"]
    store.vectors.online = True
    store.vectors.rows.clear()
    store.vectors.embeddings.clear()
    with store.db.connect(write=True) as conn:
        conn.execute("UPDATE versions SET native_ready=0 WHERE job_id=?", (old,))
    store.worker._backfill()
    assert native_states(store) == {old: 0, local_id: 0, degraded: 0}
    assert not store.vectors.rows and not store.vectors.embeddings


def test_native_backfill_lost_ack_replays_same_ids_only_after_complete_batch(store, monkeypatch):
    job = store.publish("\n".join(f"# 章节 {i}\n内容 {i}" for i in range(65)))["id"]
    original = store.vectors.rows.copy()
    store.vectors.rows.clear()
    store.vectors.embeddings.clear()
    with store.db.connect(write=True) as conn:
        conn.execute("UPDATE versions SET native_ready=0")
    generation = store.db.bases(store.owner)[0]["generation"]
    write = store.vectors.upsert

    def interrupted(kb, job, rows):
        write(kb, job, rows)
        raise ConnectionError

    with monkeypatch.context() as patch:
        patch.setattr(store.vectors, "upsert", interrupted)
        store.worker._backfill()
    assert len(store.vectors.rows[store.kb, job]) == 64
    assert native_states(store)[job] == 0
    assert store.db.bases(store.owner)[0]["generation"] == generation
    Indexer(store.db, store.vectors)._backfill()
    assert native_states(store)[job] == 1
    assert store.vectors.rows == original and not store.vectors.embeddings
    assert store.db.bases(store.owner)[0]["generation"] == generation + 1


def test_native_backfill_cannot_republish_deleted_version(store, monkeypatch):
    doc = store.publish("手册")
    with store.db.connect(write=True) as conn:
        conn.execute("UPDATE versions SET native_ready=0")
    write = store.vectors.upsert

    def deleted_during_rpc(*args):
        documents.remove(store.db, store.owner, store.kb, doc["doc_id"])
        write(*args)

    monkeypatch.setattr(store.vectors, "upsert", deleted_during_rpc)
    store.worker._backfill()
    assert not native_states(store)
    assert store.pending_cleanup() == {(store.kb, doc["id"])}
    store.worker._drain_cleanup()
    assert not store.vectors.rows and not store.pending_cleanup()


def test_native_search_does_not_read_fts_or_recompute_fusion(store, monkeypatch):
    task = store.publish("命中原生索引的知识片段")
    assert store.doc()["versions"][0]["native_ready"]

    def forbidden(*args, **kwargs):
        pytest.fail("完整原生索引不应再调用 SQLite BM25")

    monkeypatch.setattr("mercury_agent.knowledge.search.recall", forbidden)
    lexical = store.lookup("原生索引", mode="lexical")
    assert lexical["backend"] == "milvus_bm25" and lexical["hits"][0]["lexical_rank"] == 1
    assert not store.vectors.queries
    native = store.lookup("原生索引")
    assert native["backend"] == "milvus_hybrid"
    (hit,) = native["hits"]
    assert hit["version_id"] == task["id"] and "vector" not in hit
    assert hit["rrf_score"] == pytest.approx(2 / 33)
    assert hit["lexical_score"] is None and hit["dense_score"] == pytest.approx(1.0)
    assert store.lookup("原生索引", mode="dense")["backend"] == "milvus_dense"


def test_embedding_outage_keeps_milvus_bm25_and_rpc_failure_uses_fts(store, monkeypatch):
    store.publish("进程健康检查")

    def fail(*args, **kwargs):
        raise RuntimeError("private service detail")

    monkeypatch.setattr(store.vectors, "embed", fail)
    result = store.lookup("健康检查")
    assert result["backend"] == "milvus_bm25" and result["warning"] and result["hits"]
    assert "private" not in result["warning"]
    with pytest.raises(Problem) as unavailable:
        store.lookup("健康检查", mode="dense")
    assert unavailable.value.status == 503
    monkeypatch.setattr(store.vectors, "bm25", fail)
    for mode in ["lexical", "hybrid"]:
        local = store.lookup("健康检查", mode=mode)
        assert local["backend"] == "sqlite_fts5" and local["hits"]
        assert local["warning"] and "private" not in local["warning"]


def test_hybrid_rpc_failure_never_uses_an_old_version(store, monkeypatch):
    store.publish("历史版本", name="测试.md")
    active = store.publish("生效版本", name="测试.md")

    def fail(*args, **kwargs):
        raise ConnectionError

    monkeypatch.setattr(store.vectors, "hybrid", fail)
    result = store.lookup("生效版本")
    assert result["backend"] == "sqlite_fts5" and result["warning"]
    assert [h["version_id"] for h in result["hits"]] == [active["id"]]
