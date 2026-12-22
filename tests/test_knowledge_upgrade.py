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
        entries.setdefault((kb, job), {}).update(rows)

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
