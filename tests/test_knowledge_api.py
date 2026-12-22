"""离线贯通上传、后台索引、引用核对与普通对话历史。"""

import asyncio
import json
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from urllib.parse import quote

import pytest
from fastapi.testclient import TestClient

from mercury_agent.application.local_data import LocalDataService
from mercury_agent.application.services import ApplicationServices
from mercury_agent.core.config import Settings
from mercury_agent.knowledge.service import KnowledgeService
from mercury_agent.knowledge.vectors import KnowledgeVectors
from mercury_agent.main import create_app

BASES = "/api/v1/knowledge/bases"
CHAT = "/api/v1/conversations"
FILE = "任务重试.txt"
QUOTE = "SYNC-317 重试上限为 3 次。"
CONTENT = (QUOTE + "仍未完成时，转入人工审核。\r\n").encode()
QUERY = "SYNC-317 重试上限"
UNKNOWN = "ASTRO-995"


def model_response(index=1, text=QUOTE):
    return SimpleNamespace(content=json.dumps({"quotes": [{"source": index, "text": text}]}))


@pytest.fixture
def api(tmp_path):
    records = LocalDataService(tmp_path / "records.sqlite3")
    asyncio.run(records.initialize())
    vectors = Mock(spec=KnowledgeVectors, configured=False, fingerprint="offline")
    vectors.available.return_value = False
    model = SimpleNamespace(ainvoke=AsyncMock(return_value=model_response()))
    knowledge = KnowledgeService(tmp_path / "knowledge.sqlite3", vectors, model)
    services = ApplicationServices(
        langchain=Mock(), agent=Mock(), memory=Mock(), records=records, knowledge=knowledge
    )
    app = create_app(Settings(_env_file=None, memory_enabled=False), services_override=services)
    knowledge.start()
    try:
        with TestClient(app) as client:
            yield client, model.ainvoke
    finally:
        knowledge.close()
    vectors.embed.assert_not_called()
    vectors.search.assert_not_called()
    assert not services.agent.mock_calls
    assert not services.langchain.mock_calls
    assert not services.memory.mock_calls


def create_base(client, name):
    response = client.post(BASES, json={"name": name})
    assert response.status_code == 201, response.text
    return f"{BASES}/{response.json()['id']}"


@pytest.fixture
def indexed(api):
    client, _ = api
    path = create_base(client, "运维资料")
    response = client.post(f"{path}/documents", files={"file": (FILE, CONTENT, "text/plain")})
    assert response.status_code == 202, response.text
    version = response.json()["id"]
    deadline = monotonic() + 5
    while monotonic() < deadline:
        doc = client.get(f"{path}/documents").json()["documents"][0]
        assert doc["versions"][0]["state"] != "failed", doc
        if doc["active_version_id"] == version:
            return path, version
        sleep(0.02)
    pytest.fail("后台索引未能按时发布测试文档")


def test_search_and_download_original(api, indexed):
    client, model = api
    path, version = indexed
    base = client.get(BASES).json()["bases"][0]
    assert base["document_count"] == base["chunk_count"] == 1
    assert base["semantic"] is False
    duplicate = client.post(f"{path}/documents", files={"file": (FILE, CONTENT)})
    assert duplicate.json()["deduplicated"] and duplicate.json()["id"] == version
    result = client.post(f"{path}/search", json={"query": QUERY, "mode": "lexical"})
    assert result.status_code == 200
    (hit,) = result.json()["hits"]
    assert hit["version_id"] == version and hit["filename"] == FILE
    assert hit["ordinal"] == 0 and QUOTE in hit["text"]
    version_path = f"{path}/versions/{version}"
    chunk = client.get(f"{version_path}/chunks").json()["chunks"][hit["ordinal"]]
    assert chunk["chunk_id"] == hit["chunk_id"]
    original = client.get(f"{version_path}/download")
    assert original.content == CONTENT
    assert quote(FILE) in original.headers["content-disposition"]
    assert original.headers["cache-control"] == "no-store"
    assert client.post(f"{path}/search", json={"query": QUERY, "mode": "dense"}).status_code == 503
    model.assert_not_awaited()


def test_no_hits_skip_model_and_persist_refusal(api, indexed):
    client, model = api
    path, _ = indexed
    response = client.post(f"{path}/ask", json={"query": UNKNOWN})
    assert response.status_code == 200
    result = response.json()
    assert result["grounded"] is False and result["sources"] == []
    assert QUOTE not in result["answer"]
    model.assert_not_awaited()
    history = client.get(f"{CHAT}/{result['thread_id']}/messages").json()["messages"]
    assert history[-1]["metadata"]["grounded"] is False


def test_verified_quotes_and_follow_up_history(api, indexed):
    client, model = api
    path, version = indexed
    first = client.post(f"{path}/ask", json={"query": QUERY}).json()
    thread = first["thread_id"]
    assert first["answer"] == f"{QUOTE} [1]" and first["grounded"]
    (source,) = first["sources"]
    assert source["version_id"] == version and QUOTE in source["text"]
    follow = client.post(f"{path}/ask", json={"query": "具体呢", "thread_id": thread})
    assert follow.json()["thread_id"] == thread
    assert model.await_count == 2
    prompt = json.loads(model.await_args.args[0][-1].content)
    assert prompt["prior_questions"] == [QUERY]
    assert prompt["sources"][0]["text"] == source["text"]
    (conversation,) = client.get(CHAT).json()["conversations"]
    assert conversation["id"] == thread and conversation["agent_name"] == "learning-agent"
    messages = client.get(f"{CHAT}/{thread}/messages").json()["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant"] * 2
    assert all(m["metadata"]["kb_id"] == first["kb_id"] for m in messages)
    assert messages[1]["metadata"]["sources"] == first["sources"]
    assert messages[1]["content"] == first["answer"]


@pytest.mark.parametrize("index,text", [(1, QUOTE.replace("3", "9")), (2, QUOTE)])
def test_wrong_quote_or_number_falls_back_to_verbatim_text(api, indexed, index, text):
    client, model = api
    path, _ = indexed
    model.return_value = model_response(index, text)
    result = client.post(f"{path}/ask", json={"query": QUERY}).json()
    model.assert_awaited_once()
    assert "引文校验" in result["warning"]
    assert result["answer"] == f"{QUOTE} [1]"
    assert QUOTE in result["sources"][0]["text"]


def test_cross_user_and_cross_base_rejected_before_model_call(api, indexed):
    client, model = api
    path, version = indexed
    thread = client.post(f"{path}/ask", json={"query": QUERY}).json()["thread_id"]
    model.reset_mock()
    other = create_base(client, "另一套资料")
    user = client.post("/api/v1/users", json={"username": "other", "display_name": "另一用户"})
    params = {"user_id": user.json()["id"]}
    assert client.get(BASES, params=params).json()["bases"] == []
    assert client.post(f"{path}/ask", params=params, json={"query": QUERY}).status_code == 404
    assert client.get(f"{CHAT}/{thread}/messages", params=params).status_code == 404
    for action in ("chunks", "download"):
        suffix = f"/versions/{version}/{action}"
        assert client.get(path + suffix, params=params).status_code == 404
        assert client.get(other + suffix).status_code == 404
    assert client.post(f"{other}/search", json={"query": QUERY}).json()["hits"] == []
    result = client.post(f"{other}/ask", json={"query": QUERY, "thread_id": thread})
    assert result.status_code == 409
    assert len(client.get(f"{CHAT}/{thread}/messages").json()["messages"]) == 2
    model.assert_not_awaited()


def test_evaluation_measures_retrieval_without_generation(api, indexed):
    client, model = api
    path, _ = indexed
    cases = [
        {"query": QUERY, "expected_filenames": [FILE, "缺失.txt"]},
        {"query": UNKNOWN, "expected_filenames": [FILE]},
        {"query": UNKNOWN, "expected_filenames": []},
        {"query": QUERY, "expected_filenames": []},
    ]
    report = client.post(f"{path}/evaluate", json={"cases": cases, "mode": "lexical"}).json()
    assert report["answerable_count"] == report["unanswerable_count"] == 2
    assert report["hit_rate"] == report["mrr"] == 0.5
    assert report["recall"] == 0.25 and report["full_recall_rate"] == 0
    assert report["rejection_accuracy"] == 0.5 and report["false_positive_count"] == 1
    assert report["results"][0]["missing_filenames"] == ["缺失.txt"]
    saved = client.get(f"{path}/evaluations").json()["evaluations"]
    assert saved[0]["id"] == report["id"] and saved[0]["result"]["results"] == report["results"]
    events = client.get(f"{path}/audit").json()["events"]
    assert events[0]["action"] == "evaluation"
    older = client.get(f"{path}/audit", params={"before": events[0]["id"]}).json()["events"]
    assert older == events[1:]
    model.assert_not_awaited()


def test_remove_base_requires_correct_name_keeps_saved_turn(api, indexed):
    client, _ = api
    path, version = indexed
    first = client.post(f"{path}/ask", json={"query": QUERY}).json()
    assert client.request("DELETE", path, json={"confirm_name": "运维"}).status_code == 409
    assert client.get(f"{path}/versions/{version}/download").content == CONTENT
    assert client.request("DELETE", path, json={"confirm_name": "运维资料"}).json() == {
        "deleted": True
    }
    assert client.get(BASES).json()["bases"] == []
    assert client.get(f"{path}/versions/{version}/download").status_code == 404
    history = client.get(f"{CHAT}/{first['thread_id']}/messages").json()["messages"]
    assert history[-1]["content"] == first["answer"]
    new = create_base(client, "运维资料")
    assert new != path and client.post(f"{new}/search", json={"query": QUERY}).json()["hits"] == []
