"""在临时的旧版 mercuryRAG 数据库上验证可选语义升级与版本切换。"""

import asyncio
import sqlite3
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from mercury_agent.application.local_data import LocalDataService
from mercury_agent.application.services import ApplicationServices
from mercury_agent.core.config import Settings
from mercury_agent.knowledge import database
from mercury_agent.knowledge.service import KnowledgeService
from mercury_agent.knowledge.vectors import KnowledgeVectors
from mercury_agent.main import create_app

KB = "a" * 32
BASES = "/api/v1/knowledge/bases"
PATH = f"{BASES}/{KB}"
ACTIVE = "JOB-201 调度重试间隔为 30 秒。"


def seed_legacy(path):
    """旧库已回退到第 1 版，最高版本号不是正在使用的原件。"""
    schema = Path(database.__file__).with_name("schema.sql").read_text(encoding="utf-8")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript(schema)
        conn.execute("INSERT INTO bases VALUES (?, 'local','learner','调度手册','','t')", (KB,))
        conn.execute("INSERT INTO documents VALUES ('doc',?,'手册.txt',1,'t')", (KB,))
        for version, text in enumerate([ACTIVE, "JOB-999 该方案已经停用。"], 1):
            job = f"legacy-{version}"
            body = text.encode()
            conn.execute(
                """INSERT INTO versions VALUES
                (?,'doc',?,'ready',NULL,?,?,'[]',480,60,1,'local-v1','learner','t','t')""",
                (job, version, body, sha256(body).hexdigest()),
            )
            conn.execute(
                "INSERT INTO chunks VALUES (?,?,1,'',NULL,?,X'')",
                (f"chunk-{version}", job, text),
            )


@pytest.fixture
def legacy(tmp_path):
    path = tmp_path / "legacy.sqlite3"
    seed_legacy(path)
    records = LocalDataService(tmp_path / "records.sqlite3")
    asyncio.run(records.initialize())
    vectors = Mock(spec=KnowledgeVectors, fingerprint="offline-test-v1", configured=True)
    vectors.available.return_value = True
    vectors.embed.return_value = [0.1, 0.8]
    entries = {}

    def upsert(kb, job, rows):
        entries.setdefault((kb, job), {}).update(
            (cid, (vector, content)) for cid, vector, content in rows
        )

    def search(kb, jobs, vector, limit):
        return [(key, 0.97) for job in jobs for key in entries.get((kb, job), {})][:limit]

    vectors.upsert.side_effect = upsert
    vectors.search.side_effect = search
    service = KnowledgeService(path, vectors, Mock())
    # 手动领取队列任务，精确覆盖提交、索引中和完成三个状态。
    service.db.initialize()
    services = ApplicationServices(
        langchain=Mock(), agent=Mock(), records=records, knowledge=service
    )
    app = create_app(Settings(_env_file=None, memory_enabled=False), services_override=services)
    try:
        with TestClient(app) as client:
            yield client, service
    finally:
        service.close()
    assert not service.model.mock_calls


def test_upgrade_reindexes_active_original_once_and_allows_rollback(legacy):
    client, service = legacy
    base = client.get(BASES).json()["bases"][0]
    assert base["owner"] == "local-user" and base["semantic"] is False
    assert not service.vectors.embed.called

    def search(mode):
        return client.post(f"{PATH}/search", json={"query": "JOB-201", "mode": mode})

    upgrade = client.post(f"{PATH}/semantic")
    assert upgrade.status_code == 202 and upgrade.json() == {"queued": 1}
    assert client.post(f"{PATH}/semantic").json() == {"queued": 0}
    doc = client.get(f"{PATH}/documents").json()["documents"][0]
    assert doc["active_version_id"] == "legacy-1" and len(doc["versions"]) == 3
    pending = doc["versions"][0]
    assert pending["version"] == 3 and pending["state"] == "queued"
    assert pending["chunk_size"] == 480 and pending["overlap"] == 60
    job = pending["id"]
    assert client.get(f"{PATH}/versions/{job}/download").content == ACTIVE.encode()
    assert service.indexer._claim() == job
    assert search("lexical").json()["hits"][0]["version_id"] == "legacy-1"
    assert search("dense").status_code == 503

    service.indexer._process(job)
    doc = client.get(f"{PATH}/documents").json()["documents"][0]
    assert doc["active_version_id"] == job
    assert doc["versions"][0]["vector_state"] == "ready"
    assert client.post(f"{PATH}/semantic").json() == {"queued": 0}
    assert service.indexer._claim() is None
    service.vectors.upsert.assert_called_once()
    assert service.vectors.upsert.call_args.args[:2] == (KB, job)
    assert search("dense").json()["hits"][0]["version_id"] == job
    assert service.vectors.search.call_args.args[:2] == (KB, [job])

    assert client.post(f"{PATH}/versions/legacy-1/activate").is_success
    assert search("lexical").json()["hits"][0]["version_id"] == "legacy-1"
    assert search("dense").status_code == 503
    assert client.post(f"{PATH}/versions/{job}/activate").is_success
    assert search("dense").json()["hits"][0]["version_id"] == job


def test_new_upload_in_legacy_base_uses_both_indexes_without_reembedding_history(legacy):
    client, service = legacy
    assert client.get(BASES).json()["bases"][0]["index_policy"] == "legacy"
    assert service.indexer._claim() is None
    uploaded = client.post(
        f"{PATH}/documents", files={"file": ("新的流程.md", "月槐登记".encode())}
    )
    job = uploaded.json()["id"]
    assert service.indexer._claim() == job
    service.indexer._process(job)
    assert service.indexer._claim() is None
    service.vectors.embed.assert_called_once()
    assert "月槐登记" in service.vectors.embed.call_args.args[0]
    base = client.get(BASES).json()["bases"][0]
    assert base["index_policy"] == "hybrid" and base["hybrid_document_count"] == 1
    docs = client.get(f"{PATH}/documents").json()["documents"]
    states = {v["id"]: v["index_status"] for doc in docs for v in doc["versions"]}
    assert states[job] == "hybrid_ready" and states["legacy-1"] == "keyword_only"
    cid = client.get(f"{PATH}/versions/{job}/chunks").json()["chunks"][0]["chunk_id"]
    service.vectors.hybrid.return_value = [(cid, 0.03)]
    result = client.post(f"{PATH}/search", json={"query": "月槐登记"}).json()
    assert result["mode"] == "hybrid" and result["backend"] == "mixed"
    assert service.vectors.hybrid.call_args.args[:2] == (KB, [job])
    assert client.post(f"{PATH}/semantic").json() == {"queued": 1}
    assert client.post(f"{PATH}/semantic").json() == {"queued": 0}


def test_hybrid_default_local_opt_out_and_retry_after_vectors_configured(legacy):
    client, service = legacy
    service.vectors.configured = False
    hybrid = client.post(BASES, json={"name": "默认资料"}).json()
    local = client.post(BASES, json={"name": "本地资料", "semantic": False}).json()
    assert hybrid["index_policy"] == "hybrid" and local["index_policy"] == "local"
    for base in [hybrid, local]:
        url = f"{BASES}/{base['id']}"
        upload = client.post(url + "/documents", files={"file": ("手册.txt", b"JOB-201")})
        job = upload.json()["id"]
        assert service.indexer._claim() == job
        service.indexer._process(job)
        v = client.get(url + "/documents").json()["documents"][0]["versions"][0]
        assert v["index_status"] == "keyword_only" and not v["native_ready"]
        assert v["vector_state"] == ("off" if base == local else "degraded")
        if base == hybrid:
            assert "配置" in v["error"]
        dense = client.post(url + "/search", json={"query": "JOB-201", "mode": "dense"})
        assert dense.status_code == 503 and dense.json()["error"]["code"] == "dense_unavailable"
    service.vectors.embed.assert_not_called()
    service.vectors.configured = True
    url = f"{BASES}/{hybrid['id']}"
    assert client.post(url + "/semantic").json() == {"queued": 1}
    service.indexer._process(service.indexer._claim())
    v = client.get(url + "/documents").json()["documents"][0]["versions"][0]
    assert v["index_status"] == "hybrid_ready" and v["native_ready"]
    service.vectors.embed.assert_called_once()
    service.vectors.bm25.return_value = []
    debug = client.post(url + "/search", json={"mode": "lexical", "query": "JOB-201"})
    assert debug.json()["backend"] == "milvus_bm25"
    service.vectors.embed.assert_called_once()


@pytest.mark.parametrize("condition", ["offline", "pending", "processing"])
def test_upgrade_rejection_keeps_generation_versions_and_queue(legacy, condition):
    client, service = legacy
    if condition == "offline":
        service.vectors.available.return_value = False
    else:
        response = client.post(f"{PATH}/documents", files={"file": ("补充.txt", b"EX-100")})
        assert response.status_code == 202
        if condition == "processing":
            assert service.indexer._claim() == response.json()["id"]

    def snapshot():
        return client.get(BASES).json()["bases"][0], client.get(f"{PATH}/documents").json()

    before = snapshot()
    response = client.post(f"{PATH}/semantic")
    assert response.status_code == 409
    assert response.json()["error"]["code"] == ("offline" if condition == "offline" else "busy")
    assert not before[0]["semantic"] and snapshot() == before
    with service.db.connect() as conn:
        assert (
            conn.execute("SELECT 1 FROM audit WHERE action='semantic_reindex'").fetchone() is None
        )
    service.vectors.embed.assert_not_called()
    service.vectors.upsert.assert_not_called()
