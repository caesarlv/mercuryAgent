"""SQLite 临时库验证建图队列。向量、抽取模型和图数据库均不连接真实服务。"""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
from unittest.mock import Mock

import pytest
from test_knowledge_graph import FakeGraphiti

from mercury_agent.knowledge import documents
from mercury_agent.knowledge.config import Identity, Problem
from mercury_agent.knowledge.service import KnowledgeService

OWNER = Identity("alice")


@pytest.fixture
def library(tmp_path):
    vectors = Mock(configured=True, fingerprint="test")
    vectors.available.return_value = True
    vectors.embed.return_value = [1.0, 0.5]
    graph = FakeGraphiti()
    service = KnowledgeService(tmp_path / "library.sqlite3", vectors, None, graph)
    service.db.initialize()
    kb = service.db.create_base(OWNER, "手册")["id"]
    return service, kb


def publish(service, kb, text="张三负责工单系统。"):
    task = service.upload(OWNER, kb, "指南.md", text.encode())
    assert service.indexer._claim() == task["id"]
    service.indexer._process(task["id"])
    return task["id"]


def state(service, job):
    with service.db.connect() as conn:
        return conn.execute("SELECT * FROM graph_jobs WHERE job_id=?", (job,)).fetchone()


def episodes(service, job):
    with service.db.connect() as conn:
        return [
            row[0]
            for row in conn.execute(
                "SELECT episode_uuid FROM graph_episodes WHERE job_id=?", (job,)
            )
        ]


def test_retry_failed_graph_and_rebuild_ready_version_only(library, caplog):
    service, kb = library
    service.graph.failures = 99
    job = publish(service, kb)
    failed = state(service, job)
    assert failed["status"] == "failed"
    assert "模型调用失败" not in failed["error"] + caplog.text
    service.graph.failures = 0
    service.vectors.reset_mock()

    for _ in range(2):
        assert service.enqueue_graph(OWNER, kb, job) == {"job_id": job, "status": "queued"}
        queued = state(service, job)
        assert queued["status"] == "queued" and queued["error"] is None
        assert not queued["entity_count"] and not queued["relation_count"]
        assert service.indexer._process_graph()
        ready = state(service, job)
        assert ready["status"] == "ready"
        assert ready["entity_count"] == 2 and ready["relation_count"] == 1
        assert not service.indexer._process_graph()

    # 第一次失败没有写入；第二次重建先删唯一旧 episode 再写，最终只有一份结果。
    assert len(service.graph.episodes) == 1
    assert len(service.graph.removed) == 1
    assert not service.vectors.mock_calls
    with service.db.connect() as conn:
        versions = conn.execute("SELECT job_id,status,vector_state FROM versions").fetchall()
        assert [tuple(row) for row in versions] == [(job, "ready", "ready")]


def test_unbuilt_version_recovered_by_index_thread(library):
    service, kb = library
    offline = KnowledgeService(service.db.path, service.vectors, None)
    job = publish(offline, kb)
    assert state(service, job) is None
    with pytest.raises(Problem) as err:
        offline.enqueue_graph(OWNER, kb, job)
    assert err.value.code == "graph_disabled"
    service.enqueue_graph(OWNER, kb, job)
    # 模拟进程在登记 processing 后退出。重新启动同一后台线程应能找回任务。
    with service.db.connect(write=True) as conn:
        conn.execute("UPDATE graph_jobs SET status='processing' WHERE job_id=?", (job,))
    started = Event()
    original = service.graph.add_episode

    def extract(*, name, body, group_id, source_description):
        started.set()
        return original(
            name=name, body=body, group_id=group_id, source_description=source_description
        )

    service.graph.add_episode = extract
    service.indexer.start()
    try:
        assert started.wait(timeout=5)
    finally:
        service.indexer.stop()
    assert state(service, job)["status"] == "ready"


def test_write_access_and_current_version_required(library):
    service, kb = library
    first = publish(service, kb)
    other = service.db.create_base(OWNER, "另一个库")["id"]
    waiting = service.upload(OWNER, kb, "指南.md", "李四负责工单系统。".encode())["id"]
    for actor, target, job, status in [
        (Identity("alice", role="viewer"), kb, first, 403),
        (Identity("bob", role="admin"), kb, first, 404),
        (OWNER, other, first, 404),
        (OWNER, kb, "unknown", 404),
        (OWNER, kb, waiting, 409),
    ]:
        with pytest.raises(Problem) as err:
            service.enqueue_graph(actor, target, job)
        assert err.value.status == status
    assert service.indexer._claim() == waiting
    service.indexer._process(waiting)
    with pytest.raises(Problem) as err:
        service.enqueue_graph(OWNER, kb, first)
    assert err.value.code == "version_not_active"
    assert state(service, first)["status"] == "ready"
    assert not service.indexer._process_graph()


def test_automatic_and_concurrent_manual_requests_do_not_overlap(library):
    service, kb = library
    job = service.upload(OWNER, kb, "指南.md", "张三负责工单系统。".encode())["id"]
    assert service.indexer._claim() == job
    service.indexer._build(job)
    assert state(service, job)["status"] == "queued"
    with pytest.raises(Problem) as err:
        service.enqueue_graph(OWNER, kb, job)
    assert err.value.code == "busy"
    assert service.indexer._process_graph()

    barrier = Barrier(2)

    def enqueue():
        barrier.wait(timeout=5)
        try:
            return service.enqueue_graph(OWNER, kb, job)["status"]
        except Problem as exc:
            return exc.code

    with ThreadPoolExecutor(max_workers=2) as pool:
        requests = [pool.submit(enqueue) for _ in range(2)]
        assert sorted(f.result() for f in requests) == ["busy", "queued"]

    original = service.graph.add_episode

    def extract(*, name, body, group_id, source_description):
        assert state(service, job)["status"] == "processing"
        with pytest.raises(Problem) as exc:
            service.enqueue_graph(OWNER, kb, job)
        assert exc.value.code == "busy"
        return original(
            name=name, body=body, group_id=group_id, source_description=source_description
        )

    service.graph.add_episode = extract
    assert service.indexer._process_graph()
    assert state(service, job)["status"] == "ready"
    assert not service.indexer._process_graph()
    with service.db.connect() as conn:
        entries = conn.execute(
            "SELECT actor,target FROM audit WHERE action='graph_rebuild'"
        ).fetchall()
        assert [tuple(row) for row in entries] == [(OWNER.user_id, job)]


def test_switch_version_while_queued_and_while_building(library):
    service, kb = library
    first = publish(service, kb)
    second = publish(service, kb, "李四负责工单系统。")
    service.enqueue_graph(OWNER, kb, second)
    documents.activate(service.db, OWNER, kb, first)
    assert service.indexer._process_graph()
    assert state(service, second)["status"] == "failed"
    assert "待建图版本已失效" in state(service, second)["error"]

    original = service.graph.add_episode
    switch_back = {"done": False}

    def extract(*, name, body, group_id, source_description):
        if not switch_back["done"]:
            documents.activate(service.db, OWNER, kb, second)
            switch_back["done"] = True
        return original(
            name=name, body=body, group_id=group_id, source_description=source_description
        )

    service.enqueue_graph(OWNER, kb, first)
    service.graph.add_episode = extract
    assert service.indexer._process_graph()
    # 切换发生在模型返回前，失效版本不能再发布成功。
    assert state(service, first)["status"] == "failed"
    assert not episodes(service, first)
    assert state(service, second)["status"] == "failed"
    assert documents.list_documents(service.db, OWNER, kb)[0]["active_version_id"] == second


def test_deleted_queue_is_skipped_and_cleanup_survives_disabled_graph(library):
    service, kb = library
    built = publish(service, kb)
    with service.db.connect() as conn:
        doc_id = conn.execute(
            "SELECT document_id FROM versions WHERE job_id=?", (built,)
        ).fetchone()[0]
    built_episodes = episodes(service, built)
    service.enqueue_graph(OWNER, kb, built)
    offline = KnowledgeService(service.db.path, service.vectors, None)
    offline.remove(OWNER, kb, doc_id)
    task = offline.upload(OWNER, kb, "未建图.md", "说明".encode())
    offline.remove(OWNER, kb, task["doc_id"])
    offline.indexer._drain_graph_cleanup()
    # 图谱关闭的服务不动清理队列；只有开启图谱的消费者能补删。
    with service.db.connect() as conn:
        assert conn.execute("SELECT count(*) FROM graph_cleanup").fetchone()[0] == 1
    assert not service.indexer._process_graph()
    service.indexer._drain_graph_cleanup()
    assert service.graph.removed == [(built_episodes[0], service.graph.removed[0][1])]
    with service.db.connect() as conn:
        assert conn.execute("SELECT count(*) FROM graph_cleanup").fetchone()[0] == 0


@pytest.mark.parametrize("remove_base", [False, True])
def test_delete_during_build_cleans_all_episodes_after_write(library, remove_base):
    service, kb = library
    first = publish(service, kb)
    second = publish(service, kb, "李四负责工单系统。")
    with service.db.connect() as conn:
        doc_id = conn.execute(
            "SELECT document_id FROM versions WHERE job_id=?", (first,)
        ).fetchone()[0]
    original = service.graph.add_episode

    def delete_in_flight(*, name, body, group_id, source_description):
        if remove_base:
            service.db.delete_base(OWNER, kb, "手册")
        else:
            service.remove(OWNER, kb, doc_id)
        return original(
            name=name, body=body, group_id=group_id, source_description=source_description
        )

    service.enqueue_graph(OWNER, kb, second)
    service.graph.add_episode = delete_in_flight
    assert service.indexer._process_graph()
    assert state(service, first) is None and state(service, second) is None
    for _ in range(3):
        service.indexer._drain_graph_cleanup()
    with service.db.connect() as conn:
        assert conn.execute("SELECT count(*) FROM graph_cleanup").fetchone()[0] == 0
        assert conn.execute("SELECT count(*) FROM graph_episodes").fetchone()[0] == 0


def test_graph_logs_show_distinct_attempts_and_progress(library, tmp_path):
    from mercury_agent.knowledge import graph_log

    service, kb = library
    handler = graph_log.start(tmp_path)
    try:
        service.graph.failures = 99
        job = publish(service, kb)
        service.graph.failures = 0
        service.enqueue_graph(OWNER, kb, job)
        assert service.indexer._process_graph()
    finally:
        graph_log.stop(handler)
    logs = (tmp_path / "graph-jobs.log").read_text()
    assert f"job.failed job={job}" in logs and "completed=0 total=1" in logs
    assert f"chunk.saved job={job}" in logs and "chunk=1/1" in logs
    finishes = [line for line in logs.splitlines() if "job.finish " in line]
    assert len(finishes) == 2
    assert "status=failed" in finishes[0] and "status=ready" in finishes[1]
    assert len({line.split("run=")[1].split()[0] for line in finishes}) == 2


def test_append_keeps_previous_graph_readable(library):
    from mercury_agent.knowledge.graph_search import _readable
    from mercury_agent.knowledge.graph_view import read

    service, kb = library
    first = publish(service, kb)
    second = service.upload(OWNER, kb, "第二份.md", "李四维护工单系统。".encode())["id"]
    assert read(service, OWNER, kb, None, "").index_tasks[0].job_id == second
    assert service.indexer._claim() == second
    original = service.graph.add_episode
    visible = []

    def observe(**kwargs):
        with service.db.connect() as conn:
            visible.append(_readable(conn, kb))
        return original(**kwargs)

    service.graph.add_episode = observe
    service.indexer._process(second)
    group = state(service, first)["group_id"]
    assert visible == [{group: [first]}]
    with service.db.connect() as conn:
        assert set(_readable(conn, kb)[group]) == {first, second}
    assert not read(service, OWNER, kb, None, "").index_tasks
