"""正式 HTTP 路由、临时 SQLite 和真实切片，模型与向量服务均不联网。"""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.testclient import TestClient

from mercury_agent.agent_definitions.models import KNOWLEDGE_AGENT
from mercury_agent.application.local_data import LocalDataService
from mercury_agent.application.services import ApplicationServices
from mercury_agent.core.config import Settings
from mercury_agent.knowledge.config import Identity
from mercury_agent.knowledge.service import KnowledgeService
from mercury_agent.knowledge.vectors import KnowledgeVectors
from mercury_agent.main import create_app

BASES = "/api/v1/knowledge/bases"
ENV = {"name": "运行环境", "values": ["生产", "测试"], "aliases": {"生产": ["prod"]}}
VERSION = {"name": "Python 版本", "kind": "version", "values": ["3.9", "3.10"]}
DEFINITION = {"fields": [ENV, VERSION], "revision": 0}
QUOTE = "本手册仅适用于 Python 版本 3.10。"
TEXT = f"运行环境：prod。\n{QUOTE}"
PROPOSAL = {"field": "Python 版本", "value": "3.10", "source": 1, "quote": QUOTE}
SCOPED = {"运行环境": ["生产"], "Python 版本": ["3.10"]}


def upload(client, kb, base, text, *, publish=True):
    response = client.post(f"{base}/documents", files={"file": ("部署.md", text.encode())})
    assert response.status_code == 202, response.text
    job = response.json()
    if publish:
        assert kb.indexer._claim() == job["id"]
        kb.indexer._process(job["id"])
    return job


@pytest.fixture
def api(tmp_path):
    records = LocalDataService(tmp_path / "chat.db")
    asyncio.run(records.initialize())
    vectors = Mock(spec=KnowledgeVectors, configured=False, fingerprint="offline")
    vectors.available.return_value = False
    invoke = AsyncMock(
        return_value=SimpleNamespace(content=json.dumps({"suggestions": [PROPOSAL]}))
    )
    kb = KnowledgeService(tmp_path / "knowledge.db", vectors, SimpleNamespace(ainvoke=invoke))
    kb.db.initialize()
    services = ApplicationServices(
        agent=Mock(), langchain=Mock(), memory=Mock(), knowledge=kb, records=records
    )
    app = create_app(Settings(_env_file=None, memory_enabled=False), services_override=services)
    with TestClient(app) as client:
        reply = client.post(BASES, json={"name": "文档范围回归"})
        assert reply.status_code == 201
        base = f"{BASES}/{reply.json()['id']}"
        job = upload(client, kb, base, TEXT)
        meta = f"{base}/documents/{job['doc_id']}/metadata"
        yield SimpleNamespace(
            client=client,
            kb=kb,
            base=base,
            schema=f"{base}/metadata-schema",
            meta=meta,
            suggest=f"{meta}/suggest",
            invoke=invoke,
            version=job["id"],
            doc_id=job["doc_id"],
            base_id=reply.json()["id"],
        )
    assert not services.agent.mock_calls and not services.memory.mock_calls
    vectors.search.assert_not_called()
    vectors.embed.assert_not_called()


def problem(response, status, code):
    assert response.status_code == status, response.text
    assert response.json()["error"]["code"] == code, response.text


def configure(api):
    result = api.client.put(api.schema, json=DEFINITION)
    assert result.status_code == 200, result.text
    return result.json()


def test_discovery_preview_requires_fresh_evidence_to_accept(api):
    client = api.client
    upload(api.client, api.kb, api.base, "# 首签\n商户类型：单店\n# 续签\n商户类型：连锁")
    api.invoke.return_value = SimpleNamespace(content='```json\n{"suggestions":[]}\n```')
    response = client.post(api.schema + "/discover")
    assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
    preview = response.json()
    assert preview["warning"] is None
    assert client.get(api.schema).json()["fields"] == []
    (item,) = preview["suggestions"]
    assert item["field"]["values"] == ["单店", "连锁"]
    assert item["documents"] == 1 and len(item["evidence"]) == 2
    body = {
        "revision": preview["revision"],
        "expected_generation": preview["generation"],
        "fields": [item["field"]],
    }
    upload(api.client, api.kb, api.base, "# 更新后\n商户类型：单店")
    problem(client.put(api.schema, json=body), 409, "index_changed")
    assert client.get(api.schema).json()["fields"] == []


def confirmation(result):
    dimensions = {}
    for suggestion in result["suggestions"]:
        dimensions.setdefault(suggestion["field"], []).append(suggestion["value"])
    return {
        "dimensions": dimensions,
        **{key: result[key] for key in ("revision", "schema_revision", "version_id")},
    }


def test_review_suggestions_then_persist_canonical_metadata(api):
    client = api.client
    assert client.get(api.schema).json() == {"fields": [], "revision": 0, "observed": {}}
    problem(client.post(api.suggest), 409, "schema_required")
    api.invoke.assert_not_awaited()
    configured = configure(api)
    assert configured["revision"] == 1 and configured == client.get(api.schema).json()
    assert configured["fields"][0]["kind"] == "enum"
    response = client.post(api.suggest)
    assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
    result = response.json()
    assert result["warning"] is None
    assert (result["revision"], result["schema_revision"], result["version_id"]) == (
        0,
        1,
        api.version,
    )
    assert {i["origin"] for i in result["suggestions"]} == {"rule", "model"}
    api.invoke.assert_awaited_once()
    data = json.loads(api.invoke.await_args.args[0][-1].content)
    assert [f["name"] for f in data["fields"]] == ["Python 版本"]
    chunks = client.get(f"{api.base}/versions/{api.version}/chunks").json()["chunks"]
    for item in result["suggestions"]:
        source = chunks[item["ordinal"]]
        assert source["chunk_id"] == item["chunk_id"] and item["quote"] in source["text"]
    assert client.get(api.meta).json()["dimensions"] == {}
    assert client.get(api.schema).json()["observed"] == {}
    body = confirmation(result)
    assert body["dimensions"] == SCOPED
    saved = client.put(api.meta, json=body)
    assert saved.status_code == 200
    assert saved.json() == {
        "revision": 1,
        "dimensions": SCOPED,
        "valid_from": None,
        "valid_to": None,
    }
    assert client.get(api.meta).json() == saved.json()
    assert client.get(api.schema).json()["observed"] == SCOPED
    assert client.get(f"{api.base}/documents").json()["documents"][0]["metadata"] == saved.json()
    problem(client.put(api.meta, json=body), 409, "metadata_changed")
    problem(client.put(api.schema, json=DEFINITION), 409, "field_schema_changed")
    problem(
        client.put(api.schema, json={"revision": 1, "fields": [ENV]}), 409, "field_schema_in_use"
    )
    changes = [event["action"] for event in client.get(f"{api.base}/audit").json()["events"]]
    assert changes.count("field_schema_updated") == changes.count("metadata_updated") == 1
    assert "answer" not in changes


@pytest.mark.parametrize("change", ["schema", "version", "label"])
def test_stale_review_is_rejected_without_overwriting_new_metadata(api, change):
    client = api.client
    configure(api)
    original = confirmation(client.post(api.suggest).json())
    if change == "schema":
        updated = {**ENV, "description": "只选实际部署环境"}
        assert (
            client.put(api.schema, json={"revision": 1, "fields": [updated, VERSION]}).status_code
            == 200
        )
    elif change == "version":
        latest = upload(client, api.kb, api.base, "运行环境：测试。")
        assert latest["doc_id"] == api.doc_id and latest["id"] != api.version
    else:
        assert client.put(api.meta, json={"dimensions": {"运行环境": ["测试"]}}).status_code == 200
    snapshot = client.get(api.meta).json()
    problem(
        client.put(api.meta, json=original),
        409,
        "metadata_changed" if change == "label" else "stale_suggestion",
    )
    assert client.get(api.meta).json() == snapshot


def test_only_authorized_owner_can_access_a_library_schema_or_preview(api):
    client = api.client
    configure(api)
    other = client.post("/api/v1/users", json={"username": "other", "display_name": "另一个用户"})
    assert other.status_code == 201
    requests = [
        ("GET", api.schema, None),
        ("PUT", api.schema, DEFINITION),
        ("POST", api.suggest, None),
        ("PUT", api.meta, {"dimensions": SCOPED}),
    ]
    for method, path, body in requests:
        response = client.request(method, path, params={"user_id": other.json()["id"]}, json=body)
        problem(response, 404, "not_found")
        assert QUOTE not in response.text
        rejected = client.request(method, path, headers={"sec-fetch-site": "cross-site"}, json=body)
        assert rejected.status_code == 403
    second = client.post(BASES, json={"name": "隔离资料"}).json()["id"]
    problem(client.post(api.suggest.replace(api.base_id, second)), 404, "not_found")
    assert client.get(f"{BASES}/{second}/metadata-schema").json()["fields"] == []
    api.invoke.assert_not_awaited()


def test_agent_permission_blocks_extraction_but_not_human_editing(api):
    client = api.client
    access = f"{api.base}/agent-access"
    assert client.put(access, json={"enabled": False}).status_code == 200
    configure(api)
    problem(client.post(api.suggest), 403, "agent_forbidden")
    api.invoke.assert_not_awaited()
    assert client.put(api.meta, json={"dimensions": SCOPED}).status_code == 200
    assert client.get(api.schema).json()["observed"] == SCOPED
    assert client.put(access, json={"enabled": True}).status_code == 200
    assert client.post(api.suggest).json()["revision"] == 1
    api.invoke.assert_awaited_once()


def test_revocation_during_extraction_returns_no_suggestions(api):
    configure(api)

    def revoke(messages):
        api.kb.db.set_agent_access(Identity("local-user"), api.base_id, KNOWLEDGE_AGENT, False)
        return SimpleNamespace(content=json.dumps({"suggestions": [PROPOSAL]}))

    api.invoke.side_effect = revoke
    result = api.client.post(api.suggest)
    problem(result, 403, "agent_forbidden")
    assert "suggestions" not in result.json() and QUOTE not in result.text
    assert api.client.get(api.meta).json()["revision"] == 0
    api.invoke.assert_awaited_once()


def test_reject_unknown_or_ambiguous_settings_at_http_boundary(api):
    client = api.client
    for invalid in [
        {"fields": [ENV, ENV]},
        {"revision": True},
        {"fields": [{**ENV, "aliases": {"生产": ["测试"]}}]},
        {"fields": [{**VERSION, "values": ["3.10beta"]}]},
        {"fields": [{**ENV, "kb_id": "different"}]},
        {"fields": [ENV], "observed": {}},
    ]:
        assert client.put(api.schema, json=invalid).status_code == 422
    assert client.get(api.schema).json()["revision"] == 0
    configure(api)
    for invalid in [{"schema_revision": True}, {"version_id": ""}, {"doc_id": "untrusted"}]:
        assert client.put(api.meta, json=invalid).status_code == 422
    for field, value in [("运行环境", "prod"), ("未知", "生产"), ("Python 版本", "3.1")]:
        problem(
            client.put(api.meta, json={"dimensions": {field: [value]}}), 422, "invalid_metadata"
        )
    assert client.get(api.meta).json()["revision"] == 0
    api.invoke.assert_not_awaited()


def test_unpublished_document_cannot_supply_suggestion_evidence(api):
    client = api.client
    base = f"{BASES}/{client.post(BASES, json={'name': '尚未索引'}).json()['id']}"
    assert client.put(f"{base}/metadata-schema", json=DEFINITION).status_code == 200
    task = upload(client, api.kb, base, TEXT, publish=False)
    url = f"{base}/documents/{task['doc_id']}/metadata"
    problem(client.post(f"{url}/suggest"), 409, "document_not_ready")
    problem(
        client.put(url, json={"version_id": task["id"], "dimensions": SCOPED}),
        409,
        "stale_suggestion",
    )
    api.invoke.assert_not_awaited()
