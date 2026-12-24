"""在真实索引版本、临时数据库和 HTTP 接口上检查章节范围。"""

import asyncio
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from mercury_agent.application.local_data import LocalDataService
from mercury_agent.application.services import ApplicationServices
from mercury_agent.core.config import Settings
from mercury_agent.knowledge import sections
from mercury_agent.knowledge.config import Identity, Problem
from mercury_agent.knowledge.service import KnowledgeService
from mercury_agent.knowledge.vectors import KnowledgeVectors
from mercury_agent.main import create_app

BASES = "/api/v1/knowledge/bases"
OWNER = Identity("local-user")
ENV = {"name": "环境", "values": ["生产", "测试"], "aliases": {"生产": ["prod"]}}
FIELDS = [{**ENV, "required": True}, {"name": "主题", "values": ["接入"], "catalog_only": True}]
TEXT = """未分节的前言。
# 标准版
## 认证
凭证可用一天。
### 重试
重试三次。
## 认证增强
需要二次认证。
## 认证
认证有效期从签发时计算。
# 专业版
## 认证
凭证可用两天。
"""
PROD = {"环境": ["生产"]}
TEST = {"环境": ["测试"]}


def upload(api, text, *, ready=True):
    response = api.client.post(f"{api.base}/documents", files={"file": ("手册.md", text.encode())})
    assert response.status_code == 202, response.text
    job = response.json()
    if ready:
        assert api.service.indexer._claim() == job["id"]
        api.service.indexer._process(job["id"])
    return job["doc_id"], job["id"]


@pytest.fixture
def api(tmp_path):
    records = LocalDataService(tmp_path / "chat.db")
    asyncio.run(records.initialize())
    vectors = Mock(spec=KnowledgeVectors, configured=False, fingerprint="offline")
    service = KnowledgeService(tmp_path / "knowledge.db", vectors, Mock())
    service.db.initialize()
    services = ApplicationServices(
        agent=Mock(), langchain=Mock(), memory=Mock(), knowledge=service, records=records
    )
    app = create_app(Settings(_env_file=None, memory_enabled=False), services_override=services)
    with TestClient(app) as client:
        kb = client.post(BASES, json={"name": "章节范围"}).json()["id"]
        base = f"{BASES}/{kb}"
        data = SimpleNamespace(
            client=client, kb=kb, base=base, service=service, schema=f"{base}/metadata-schema"
        )
        data.doc, data.job = upload(data, TEXT)
        data.url = f"{base}/versions/{data.job}/section-scopes"
        yield data
    assert not service.model.mock_calls
    vectors.embed.assert_not_called()


def configure(api):
    result = api.client.put(api.schema, json={"fields": FIELDS})
    assert result.status_code == 200, result.text
    assert result.json()["fields"][0]["required"] is True
    assert result.json()["fields"][1]["catalog_only"] is True


def body(*items, rev=0, schema=1):
    return {
        "revision": rev,
        "schema_revision": schema,
        "sections": [{"section": section, "dimensions": dims} for section, dims in items],
    }


def snapshot(api):
    with api.service.db.scope(OWNER, api.kb) as conn:
        gen = conn.execute("SELECT generation FROM bases WHERE id=?", (api.kb,)).fetchone()[0]
        return gen, sections.catalog(conn, api.kb)


def problem(response, status, code):
    assert response.status_code == status, response.text
    assert response.json()["error"]["code"] == code, response.text


def test_parent_paths_counts_replace_clear_and_both_revision_guards(api):
    client = api.client
    empty = client.get(api.url).json()
    assert empty == {
        "revision": 0,
        "schema_revision": 0,
        "sections": [
            {"section": section, "dimensions": {}, "chunk_count": n}
            for section, n in [
                ("标准版", 4),
                ("标准版 > 认证", 3),
                ("标准版 > 认证 > 重试", 1),
                ("标准版 > 认证增强", 1),
                ("专业版", 1),
                ("专业版 > 认证", 1),
            ]
        ],
    }
    problem(client.put(api.url, json=body(schema=0)), 409, "schema_required")
    configure(api)
    gen, rules = snapshot(api)
    assert rules == {}
    problem(client.put(api.url, json=body(schema=0)), 409, "field_schema_changed")
    request = body(("标准版", PROD), ("标准版 > 认证", TEST), ("专业版", {}))
    response = client.put(api.url, json=request)
    assert response.status_code == 200, response.text
    saved = response.json()
    assert saved["revision"] == saved["schema_revision"] == 1
    assert saved == client.get(api.url).json()
    explicit = {"标准版": PROD, "标准版 > 认证": TEST}
    assert all(row["dimensions"] == explicit.get(row["section"], {}) for row in saved["sections"])
    assert client.put(api.url, json={**request, "revision": 1}).json() == saved
    problem(client.put(api.url, json=request), 409, "section_scopes_changed")
    assert snapshot(api) == (gen + 1, {api.doc: explicit})
    events = client.get(f"{api.base}/audit").json()["events"]
    assert [e["target"] for e in events if e["action"] == "section_scopes_updated"] == [api.job]
    assert client.put(api.url, json=body(("专业版", TEST), rev=1)).json()["revision"] == 2
    assert snapshot(api) == (gen + 2, {api.doc: {"专业版": TEST}})
    assert client.put(api.url, json=body(rev=2)).json()["revision"] == 3
    assert snapshot(api) == (gen + 3, {})
    problem(client.put(api.url, json=request), 409, "section_scopes_changed")
    assert client.put(api.schema, json={"revision": 1, "fields": []}).status_code == 200


def test_history_stays_separate_and_protects_observed_values_until_document_deleted(api):
    client = api.client
    configure(api)
    assert client.put(api.url, json=body(("标准版", PROD))).status_code == 200
    doc, newer = upload(api, TEXT + "更新专业版凭证。")
    assert doc == api.doc and newer != api.job
    current = client.get(api.url.replace(api.job, newer)).json()
    assert current["revision"] == 0 and all(not r["dimensions"] for r in current["sections"])
    history = body(("专业版", PROD), ("标准版 > 认证", PROD), rev=1)
    assert client.put(api.url, json=history).json()["revision"] == 2
    assert snapshot(api)[1] == {}
    versions = client.get(f"{api.base}/documents").json()["documents"][0]["versions"]
    assert {v["id"]: v["scoped_sections"] for v in versions} == {newer: 0, api.job: 2}
    metadata = f"{api.base}/documents/{doc}/metadata"
    assert client.put(metadata, json={"dimensions": TEST}).status_code == 200
    assert client.get(api.schema).json()["observed"] == {"环境": sorted(["测试", "生产"])}
    for fields in ([], [{"name": "环境", "values": ["测试"]}]):
        problem(
            client.put(api.schema, json={"revision": 1, "fields": fields}),
            409,
            "field_schema_in_use",
        )
    api.service.db.initialize()
    assert client.post(f"{api.base}/versions/{api.job}/activate").status_code == 200
    assert snapshot(api)[1] == {api.doc: {"专业版": PROD, "标准版 > 认证": PROD}}
    assert client.delete(f"{api.base}/documents/{doc}").status_code == 200
    assert client.get(api.schema).json()["observed"] == {}
    with api.service.db.connect() as conn:
        assert conn.execute("SELECT count(*) FROM section_scopes").fetchone()[0] == 0
        assert conn.execute("SELECT count(*) FROM section_scope_revisions").fetchone()[0] == 0


def test_scoped_search_inherits_parent_then_overrides_only_the_child_field(api):
    configure(api)
    client = api.client

    def search(env, query):
        scope = {"dimensions": {"环境": env}}
        result = client.post(
            f"{api.base}/search", json={"query": query, "mode": "lexical", "scope": scope}
        )
        assert result.status_code == 200, result.text
        return result.json()["hits"]

    assert not search("生产", "凭证可用")
    labels = body(("标准版", {**PROD, "主题": ["接入"]}), ("标准版 > 认证", TEST))
    assert client.put(api.url, json=labels).status_code == 200
    saved = search("测试", "凭证可用")
    assert saved and {row["section"] for row in saved} == {"标准版 > 认证"}
    assert saved[0]["applicability"]["dimensions"] == {**TEST, "主题": ["接入"]}
    assert not search("生产", "凭证可用")
    assert search("测试", "重试三次")[0]["section"] == "标准版 > 认证 > 重试"
    assert search("生产", "二次认证")[0]["section"] == "标准版 > 认证增强"


def test_reject_invalid_or_incomplete_changes_without_partial_writes(api):
    client = api.client
    for key in ("required", "catalog_only"):
        invalid = {"fields": [{**ENV, key: "true"}]}
        assert client.put(api.schema, json=invalid).status_code == 422
    configure(api)
    before = snapshot(api)
    for invalid in [
        body(("标准版", TEST), ("标准版", {})),
        body(("标准版", TEST), ("认证", PROD)),
        body(("标准版 > 认证 ", TEST)),
        body(("", PROD)),
        body(("标准版", {"环境": ["生产", "生产"]})),
        body(("标准版", {"环境": ["prod"]})),
        body(("标准版", {"其他": ["生产"]})),
        body(("标准版", {"环境": []})),
        body(rev=True),
        body(schema=False),
        {"revision": 0, "sections": []},
        {"revision": 0, "schema_revision": 1},
        {**body(), "job": api.job},
    ]:
        assert client.put(api.url, json=invalid).status_code == 422
    assert snapshot(api) == before
    assert client.get(api.url).json()["revision"] == 0


def test_only_authorized_readers_and_writers_on_ready_versions(api):
    client = api.client
    configure(api)
    payload = body(("标准版", TEST))
    other = client.post(BASES, json={"name": "另一个库"}).json()["id"]
    stranger = client.post("/api/v1/users", json={"username": "other", "display_name": "他人"})
    _, pending = upload(api, "等待索引", ready=False)
    for method, value in [("GET", None), ("PUT", payload)]:
        mismatch = client.request(method, api.url.replace(api.kb, other), json=value)
        problem(mismatch, 404, "not_found")
        outsider = client.request(
            method, api.url, json=value, params={"user_id": stranger.json()["id"]}
        )
        problem(outsider, 404, "not_found")
        unready = client.request(method, api.url.replace(api.job, pending), json=value)
        problem(unready, 409, "document_not_ready")
    with api.service.db.scope(OWNER, api.kb, manage=True) as conn:
        conn.execute("UPDATE bases SET owner='manager' WHERE id=?", (api.kb,))
        conn.execute("INSERT INTO members VALUES (?, ?, 'read')", (api.kb, OWNER.user_id))
    assert client.get(api.url).status_code == 200
    problem(client.put(api.url, json=payload), 403, "forbidden")
    with api.service.db.connect(write=True) as conn:
        conn.execute("UPDATE members SET access='write' WHERE kb_id=?", (api.kb,))
    assert client.put(api.url, json=payload).status_code == 200


def test_concurrent_saves_and_failed_audit_are_atomic(api, monkeypatch):
    configure(api)
    db = api.service.db
    barrier = Barrier(2)

    def update(dims):
        request = sections.SectionEdit(**body(("专业版", dims)))
        barrier.wait(timeout=5)
        try:
            return sections.update(db, OWNER, api.kb, api.job, request)["revision"]
        except Problem as exc:
            return exc.code

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert set(pool.map(update, (PROD, TEST))) == {1, "section_scopes_changed"}
    before = snapshot(api)
    monkeypatch.setattr(sections, "audit", Mock(side_effect=sqlite3.IntegrityError))
    with pytest.raises(sqlite3.IntegrityError):
        sections.update(db, OWNER, api.kb, api.job, sections.SectionEdit(**body(rev=1)))
    assert snapshot(api) == before
    assert api.client.get(api.url).json()["revision"] == 1


def test_section_preview_is_version_bound_and_distinct_from_document_labels(api):
    fields = [
        {"name": "签约类型", "values": ["首签", "续签"]},
        {"name": "商户类型", "values": ["单店", "连锁"]},
    ]
    assert api.client.put(api.schema, json={"fields": fields}).status_code == 200
    doc, job = upload(
        api,
        "商户类型：连锁\n# 甲\n签约类型：首签\n商户类型：单店\n签约类型：首签\n"
        "# 乙\n签约类型：续签\n商户类型：单店",
    )
    url = api.url.replace(api.job, job)
    problem(api.client.post(api.url + "/suggest"), 409, "stale_suggestion")
    assert api.client.put(url, json=body(("乙", {"商户类型": ["连锁"]}))).status_code == 200
    before = snapshot(api)
    response = api.client.post(url + "/suggest")
    assert response.status_code == 200 and response.headers["Cache-Control"] == "no-store"
    data = response.json()
    assert data["version_id"] == job and data["schema_revision"] == data["revision"] == 1
    assert len(data["suggestions"]) == 4 and not data["warning"]
    assert {(r["section"], r["field"], r["value"], r["quote"]) for r in data["suggestions"]} == {
        ("甲", "签约类型", "首签", "签约类型：首签"),
        ("甲", "商户类型", "单店", "商户类型：单店"),
        ("乙", "签约类型", "续签", "签约类型：续签"),
        ("乙", "商户类型", "单店", "商户类型：单店"),
    }
    whole = api.client.post(f"{api.base}/documents/{doc}/metadata/suggest").json()
    assert (
        whole["revision"] == 0 and "签约类型" in whole["warning"] and "章节范围" in whole["warning"]
    )
    assert snapshot(api) == before
    other = api.client.post(BASES, json={"name": "其他库"}).json()["id"]
    problem(api.client.post(url.replace(api.kb, other) + "/suggest"), 404, "not_found")
    api.client.put(api.base + "/agent-access", json={"enabled": False})
    problem(api.client.post(url + "/suggest"), 403, "agent_forbidden")
