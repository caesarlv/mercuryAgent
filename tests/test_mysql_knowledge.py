"""真实 MySQL 8.4 集成。仅对显式配置的专用测试库运行，模型和向量请求使用替身。"""

import os
from unittest.mock import Mock
from uuid import uuid4

import pytest

from mercury_agent.infra.sql_store import MySQLDatabase
from mercury_agent.knowledge import (
    documents,
    field_schema,
    fulltext,
    graph_groups,
    metadata,
    sections,
)
from mercury_agent.knowledge.config import Identity, Problem
from mercury_agent.knowledge.database import now
from mercury_agent.knowledge.service import KnowledgeService
from mercury_agent.knowledge.vectors import KnowledgeVectors


@pytest.fixture
def library(tmp_path):
    name = os.getenv("MERCURY_TEST_MYSQL_DATABASE")
    if not name:
        pytest.skip("未指定隔离的 MySQL 测试库")
    assert name.startswith("mercury_test_"), "请使用独立的 mercury_test_ 测试库"
    target = MySQLDatabase(
        host=os.getenv("MERCURY_TEST_MYSQL_HOST", "127.0.0.1"),
        port=int(os.getenv("MERCURY_TEST_MYSQL_PORT", "3306")),
        user=os.environ["MERCURY_TEST_MYSQL_USER"],
        password=os.environ["MERCURY_TEST_MYSQL_PASSWORD"],
        name=name,
        data_dir=tmp_path,
    )
    vectors = Mock(spec=KnowledgeVectors, configured=True, fingerprint="mysql-test")
    vectors.available.return_value = False
    service = KnowledgeService(target, vectors, None)
    service.db.initialize()
    actor = Identity("test-" + uuid4().hex)
    service.db.tenant = "tenant-" + uuid4().hex
    kb = service.db.create_base(actor, "中文与技术编号 🧩", semantic=False)["id"]
    try:
        yield service, actor, kb
    finally:
        service.db.delete_base(actor, kb, "中文与技术编号 🧩")
        service.close()
    assert not list(tmp_path.rglob("*.sqlite*"))
    with service.db.connect() as conn:
        assert not conn.execute("SELECT 1 FROM published_chunks WHERE kb_id=?", (kb,)).fetchone()
        assert (
            conn.execute(
                "SELECT tenant_id FROM audit WHERE kb_id=? AND action='base_deleted'", (kb,)
            ).fetchone()[0]
            == service.db.tenant
        )
        for table in ("audit", "graph_cleanup", "vector_cleanup"):
            conn.execute(f"DELETE FROM {table} WHERE kb_id=?", (kb,))


def publish(service, actor, kb, text, filename="手册.md"):
    task = service.upload(actor, kb, filename, text.encode())
    assert service.indexer._claim() == task["id"]
    service.indexer._build(task["id"])
    return task


def test_mysql_keyword_scope_versions_and_audit(library):
    service, actor, kb = library
    original = publish(service, actor, kb, "# 故障\n支付失败 PAY-409 请核对订单。")
    doc = original["doc_id"]
    publish(service, actor, kb, "支付失败 PAY-4090 请稍后重试。", "其他.md")
    with pytest.raises(Problem, match="无权"):
        service.search(Identity("stranger"), kb, "支付失败")
    reply = service.search(
        actor, kb, "支付失败 PAY-409", allowed_docs=frozenset((doc,)), mode="lexical"
    )
    assert reply["backend"] == "mysql_bm25"
    assert [hit["doc_id"] for hit in reply["hits"]] == [doc]
    chunk = reply["hits"][0]["chunk_id"]
    with service.db.scope(actor, kb) as conn:
        assert not fulltext.recall(
            conn, kb, "PAY-409", 1, versions=[original["id"]], excluded_chunks=frozenset((chunk,))
        )
    updated = publish(service, actor, kb, "订单已生效，错误码 PAY-999。")
    assert updated["doc_id"] == doc
    assert not service.search(actor, kb, "PAY-409", mode="lexical")["hits"]
    documents.activate(service.db, actor, kb, original["id"])
    hit = service.search(actor, kb, "PAY-409", mode="lexical")["hits"][0]
    assert hit["chunk_id"] == chunk
    assert service.catalog(actor)["bases"][0]["document_count"] == 2
    service.remove(actor, kb, doc)
    assert not service.search(actor, kb, "PAY-409", mode="lexical")["hits"]


def test_mysql_metadata_rollback_and_graph_queue(library):
    service, actor, kb = library
    task = publish(service, actor, kb, "# 版本\n只允许已登记用户使用。")
    job = task["id"]
    doc = task["doc_id"]
    first = metadata.Metadata(dimensions={"地区": ["杭州"]})
    metadata.update(service.db, actor, kb, doc, first)
    new = metadata.Metadata(dimensions={"地区": ["北京"]}, revision=1)
    metadata.update(service.db, actor, kb, doc, new)
    assert field_schema.read(service.db, actor, kb)["observed"] == {"地区": ["北京"]}
    with pytest.raises(RuntimeError):
        with service.db.scope(actor, kb, write=True) as conn:
            assert graph_groups.queue_job(conn, job)
            raise RuntimeError("模拟回滚")
    with service.db.scope(actor, kb, write=True) as conn:
        assert graph_groups.queue_current(conn, kb, doc)
        assert not graph_groups.queue_job(conn, job)
        group = graph_groups.ensure_group(conn, kb, doc)
        graph_groups.assign_job(conn, job, group)
        conn.execute("UPDATE graph_jobs SET status='processing' WHERE job_id=?", (job,))
    service.indexer._recover()
    with service.db.scope(actor, kb, write=True) as conn:
        assert (
            conn.execute("SELECT status FROM graph_jobs WHERE job_id=?", (job,)).fetchone()[0]
            == "queued"
        )
        conn.execute("UPDATE graph_jobs SET status='ready' WHERE job_id=?", (job,))
        conn.execute(
            """INSERT INTO graph_snapshots(job,group_id,started,facts) VALUES (?,?,?,?)""",
            (job, group, now(), "[]"),
        )
        assert graph_groups.retire_groups(conn, kb, (doc,)) == 1
        assert conn.execute("SELECT ended FROM graph_snapshots WHERE job=?", (job,)).fetchone()[0]


def test_mysql_vector_cache_and_graph_workflow(library):
    service, actor, kb = library
    old = publish(service, actor, kb, "# 支付\n支付网关由杭州团队维护。")
    vectors = service.vectors
    vectors.available.return_value = True
    vectors.embed.return_value = [-0.75, 0.125]
    graph = Mock(spec=["add_episode", "remove_episode"])
    graph.add_episode.return_value = (uuid4().hex, 2, 1)
    service.graph = service.indexer.graph = graph
    assert service.enable_semantic(actor, kb) == {"queued": 1}
    job = service.indexer._claim()
    assert job and job != old["id"]
    service.indexer._build(job)
    assert service.indexer._process_graph()
    with service.db.scope(actor, kb) as conn:
        chunks = conn.execute(
            "SELECT chunk_id,vector FROM chunks WHERE job_id=?", (job,)
        ).fetchall()
        assert len(chunks) == 1
        assert (
            conn.execute("SELECT status FROM graph_jobs WHERE job_id=?", (job,)).fetchone()[0]
            == "ready"
        )
    vectors.hybrid.return_value = [(chunks[0][0], 2.0 / 33)]
    reply = service.search(actor, kb, "支付网关")
    assert reply["backend"] == "milvus_hybrid" and reply["hits"][0]["version_id"] == job
    vectors.hybrid.side_effect = ConnectionError
    reply = service.search(actor, kb, "支付网关")
    assert reply["backend"] == "mysql_bm25" and reply["hits"][0]["version_id"] == job
    service.enqueue_graph(actor, kb, job)
    with pytest.raises(Problem, match="排队"):
        service.enqueue_graph(actor, kb, job)
    assert service.indexer._process_graph()
    graph.remove_episode.assert_called_once()


def test_mysql_long_section_path_and_empty_batch(library):
    service, actor, kb = library
    headings = ["章" * 150 + str(i) for i in range(1, 7)]
    text = "\n".join("#" * n + " " + title for n, title in enumerate(headings, 1))
    task = publish(service, actor, kb, text + "\n异地报销规则。")
    job = task["id"]
    field_schema.update(
        service.db,
        actor,
        kb,
        field_schema.FieldSchema(
            fields=[field_schema.FieldDefinition(name="地区", values=["杭州"])]
        ),
    )
    path = " > ".join(headings)
    body = sections.SectionEdit(
        revision=0,
        schema_revision=1,
        sections=[sections.SectionScope(section=path, dimensions={"地区": ["杭州"]})],
    )
    sections.update(service.db, actor, kb, job, body)
    assert field_schema.read(service.db, actor, kb)["observed"] == {"地区": ["杭州"]}
    sections.update(
        service.db, actor, kb, job, body.model_copy(update={"sections": [], "revision": 1})
    )
    assert field_schema.read(service.db, actor, kb)["observed"] == {}
