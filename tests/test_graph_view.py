"""图谱管理 API 离线测试。实际访问知识库 SQLite，用替身模拟 Graphiti 查询。"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import SecretStr

from mercury_agent.api.identity import credential_error
from mercury_agent.api.v1.router import router
from mercury_agent.connectors.credentials import CredentialError
from mercury_agent.knowledge import documents, fulltext
from mercury_agent.knowledge.config import Identity, Problem
from mercury_agent.knowledge.graph_view import ready_jobs
from mercury_agent.knowledge.routes import problem_handler
from mercury_agent.knowledge.service import KnowledgeService

OWNER = Identity("local-user")
BASES = "/api/v1/knowledge/bases"


@pytest.fixture
def api(tmp_path):
    graph = Mock()
    service = KnowledgeService(tmp_path / "kb.sqlite3", Mock(), None, graph=graph)
    service.db.initialize()
    kb = service.db.create_base(OWNER, "运维知识", semantic=False)["id"]
    app = FastAPI()
    app.include_router(router)
    app.add_exception_handler(Problem, problem_handler)
    app.add_exception_handler(CredentialError, credential_error)
    app.state.services = SimpleNamespace(
        knowledge=service, records=SimpleNamespace(get_user=AsyncMock())
    )
    app.state.connector_settings = SimpleNamespace(
        connector_access_keys={"local-user": SecretStr("test"), "other": SecretStr("other")},
        connector_admins=[],
    )
    with TestClient(app, headers={"Authorization": "Bearer test"}) as client:
        yield SimpleNamespace(
            service=service, kb=kb, client=client, url=f"{BASES}/{kb}/graph", view=graph.browse
        )


_SEQ = {"n": 0}
_GROUP_OF = {}


def publish(api, name="文档", status="ready", *, kb=None):
    """不启动后台索引线程，显式控制当前版本、图组与建图状态。"""
    kb = kb or api.kb
    with api.service.db.scope(OWNER, kb, write=True) as conn:
        job = documents.enqueue(conn, OWNER, kb, name + ".md", b"test", "demo", force=True)
        doc_id, job_id = job["doc_id"], job["id"]
        if status != "indexing":
            conn.execute("UPDATE versions SET status='ready' WHERE job_id=?", (job_id,))
            version = documents.version(conn, kb, job_id)["version"]
            fulltext.publish(conn, kb, doc_id, version)
        if status not in ("unbuilt", "indexing"):
            _SEQ["n"] += 1
            group = f"grp-{_SEQ['n']}"
            _GROUP_OF[job_id] = group
            stamp = "2026-05-10T10:00:00Z"
            conn.execute(
                """INSERT INTO graph_groups(group_id,kb_id,group_key,status,created_at,updated_at)
                   VALUES (?,?,?,?,?,?)""",
                (group, kb, f"key-{job_id}", "active", stamp, stamp),
            )
            conn.execute(
                """INSERT INTO graph_jobs(job_id,status,entity_count,relation_count,error,
                   updated_at,group_id) VALUES (?,?,?,?,?,?,?)""",
                (job_id, status, 2, 1, "不应公开的错误详情", stamp, group),
            )
            conn.execute(
                "INSERT INTO graph_episodes(episode_uuid,group_id,job_id,chunk_id,created_at)"
                " VALUES (?,?,?,?,?)",
                (f"ep-{job_id}", group, job_id, f"chunk-{job_id}", stamp),
            )
        return doc_id, job_id


def graph(doc, jobs):
    """browse 替身的返回：关系携带 episode 出处，实体无独立来源。"""
    episodes = [f"ep-{job}" for job in jobs]
    return {
        "entities": [
            {"name": "小张", "type": "人物", "episodes": []},
            {"name": "订单平台", "type": "系统", "episodes": []},
        ],
        "relations": [
            {
                "head": "小张",
                "relation": "负责",
                "tail": "订单平台",
                "fact": "小张负责订单平台",
                "episodes": episodes,
            }
        ],
        "truncated": True,
    }


def test_read_current_graph_and_independent_job_status(api):
    doc, old = publish(api)
    _, current = publish(api)
    for state in ("unbuilt", "queued", "processing", "failed", "indexing"):
        publish(api, name=state, status=state)
    api.view.return_value = graph(doc, [current])
    response = api.client.get(api.url, params={"q": "  订单  "})
    assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
    assert old not in response.text and "不应公开" not in response.text
    body = response.json()
    assert body["enabled"] and not body["unavailable"]
    assert body["relations"] == [
        {
            "head": "小张",
            "relation": "负责",
            "tail": "订单平台",
            "fact": "小张负责订单平台",
            "document_ids": [doc],
        }
    ]
    assert {e["name"] for e in body["entities"]} == {"小张", "订单平台"}
    states = {d["status"]: d for d in body["documents"]}
    assert set(states) == {"ready", "unbuilt", "queued", "processing", "failed", "indexing"}
    assert states["indexing"]["version"] is None and states["indexing"]["job_id"] is None
    assert states["ready"] == {
        "id": doc,
        "filename": "文档.md",
        "version": 2,
        "job_id": current,
        "status": "ready",
        "entity_count": 2,
        "relation_count": 1,
        "updated_at": "2026-05-10T10:00:00Z",
    }
    with api.service.db.scope(OWNER, api.kb) as conn:
        assert ready_jobs(conn, api.kb) == {doc: current}
    api.view.assert_called_once()


def test_document_filter_limits_groups_and_sources(api):
    doc, job = publish(api)
    publish(api, name="第二份")
    api.view.return_value = graph(doc, [job])
    response = api.client.get(api.url, params={"document_id": doc})
    assert len(response.json()["documents"]) == 2
    # 只查该文档 episode 所在的生效组。
    groups = api.view.call_args.args[0]
    assert groups == [_GROUP_OF[job]]


def test_access_control_and_unknown_document(api):
    publish(api)
    other_kb = api.service.db.create_base(OWNER, "其他库", semantic=False)["id"]
    foreign, _ = publish(api, kb=other_kb)
    assert api.client.get(api.url, params={"document_id": foreign}).status_code == 404
    assert api.client.get(api.url, params={"user_id": "other"}).status_code == 403
    assert api.client.get(api.url, headers={"sec-fetch-site": "cross-site"}).status_code == 403
    other = {"params": {"user_id": "other"}, "headers": {"Authorization": "Bearer other"}}
    assert api.client.get(api.url, **other).status_code == 404
    assert api.client.get(api.url, params={"q": "a" * 201}).status_code == 422
    api.view.assert_not_called()


def test_no_ready_versions_or_graph_disabled(api):
    publish(api, status="unbuilt")
    assert api.client.get(api.url).json()["entities"] == []
    publish(api)
    api.service.graph = None
    data = api.client.get(api.url).json()
    assert not data["enabled"] and not data["unavailable"]
    assert data["documents"][0]["status"] == "ready"
    api.view.assert_not_called()


def test_backend_failure_or_foreign_episode_omits_graph(api):
    """图服务异常或 episode 出处不在当前版本内时，只展示建图状态。"""
    doc, job = publish(api)
    api.view.return_value = graph(doc, ["外部任务"])
    assert api.client.get(api.url).json()["relations"] == []
    api.view.side_effect = OSError("不应公开的连接信息")
    response = api.client.get(api.url)
    assert response.status_code == 200
    assert "不应公开" not in response.text
    data = response.json()
    assert data["enabled"] and data["unavailable"] and data["documents"]
    assert not data["entities"] and not data["relations"]


@pytest.mark.parametrize("change", ["version", "rebuild", "revoke"])
def test_access_and_snapshot_rechecked_after_graphiti(api, change):
    doc, job = publish(api)

    def delayed(*args, **kwargs):
        if change == "version":
            publish(api)
        elif change == "rebuild":
            with api.service.db.connect(write=True) as conn:
                conn.execute("UPDATE graph_jobs SET status='queued' WHERE job_id=?", (job,))
        else:
            with api.service.db.connect(write=True) as conn:
                conn.execute("UPDATE bases SET owner='other' WHERE id=?", (api.kb,))
            raise OSError("撤权期间连接失败")
        return graph(doc, [job])

    api.view.side_effect = delayed
    response = api.client.get(api.url)
    assert response.status_code == (404 if change == "revoke" else 409)
    assert "小张" not in response.text and "文档.md" not in response.text


def test_post_rebuild_queues_current_version_once_and_checks_write_access(api):
    _, old = publish(api)
    _, job = publish(api, status="failed")
    url = f"{BASES}/{api.kb}/versions/{job}/graph"
    stale = api.client.post(f"{BASES}/{api.kb}/versions/{old}/graph")
    assert stale.status_code == 409 and stale.json()["error"]["code"] == "version_not_active"
    response = api.client.post(url)
    assert response.status_code == 202 and response.json() == {"job_id": job, "status": "queued"}
    repeated = api.client.post(url)
    assert repeated.status_code == 409 and repeated.json()["error"]["code"] == "busy"

    with api.service.db.connect(write=True) as conn:
        conn.execute("UPDATE bases SET owner='manager' WHERE id=?", (api.kb,))
        conn.execute("INSERT INTO members VALUES (?,?,'read')", (api.kb, OWNER.user_id))
    data = api.client.get(api.url).json()
    assert data["documents"][0]["status"] == "queued"
    assert api.client.post(url).status_code == 403
    api.view.assert_not_called()


def test_browse_uses_graphiti_driver_and_keeps_both_endpoints(api):
    """走真实 browse 和来源过滤，只替换驱动的网络请求。"""
    import asyncio

    from mercury_agent.knowledge.graphiti_graph import GraphitiGraph

    doc, job = publish(api)
    with api.service.db.connect() as conn:
        episode, group = conn.execute(
            "SELECT episode_uuid,group_id FROM graph_episodes WHERE job_id=?", (job,)
        ).fetchone()
    edge = {
        "head": "研发部",
        "head_labels": ["Entity", "组织"],
        "tail": "工单系统",
        "tail_labels": ["Entity"],
        "relation": "维护",
        "fact": "研发部维护工单系统",
        "episodes": [episode],
    }
    query = AsyncMock(return_value=SimpleNamespace(records=[edge]))
    graph = GraphitiGraph.__new__(GraphitiGraph)
    graph._graphiti = SimpleNamespace(driver=SimpleNamespace(execute_query=query))
    graph._run = asyncio.run
    api.service.graph = graph
    response = api.client.get(api.url, params={"q": "维护", "document_id": doc})
    data = response.json()
    assert not data["unavailable"]
    assert [e["name"] for e in data["entities"]] == ["研发部", "工单系统"]
    assert data["relations"][0]["document_ids"] == [doc]
    assert query.await_args.kwargs["params"]["groups"] == [group]
    assert "labels(a)" in query.await_args.args[0]
    assert "toLower(r.name)" in query.await_args.args[0]
