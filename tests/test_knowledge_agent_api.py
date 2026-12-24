"""真实 Agent 装配和 HTTP 路由，使用临时 SQLite 与离线模型。"""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from mercury_agent.application.local_data import LocalDataService
from mercury_agent.application.memory import MemoryService
from mercury_agent.core.config import Settings
from mercury_agent.infra.runtime import build_application_services
from mercury_agent.knowledge.config import Identity
from mercury_agent.knowledge.service import KnowledgeService
from mercury_agent.knowledge.vectors import KnowledgeVectors
from mercury_agent.main import create_app

AGENT = "knowledge-agent"
CHAT = "/api/v1/agent/chat"
STREAM = CHAT + "/stream"
BASES = "/api/v1/knowledge/bases"
THREADS = "/api/v1/conversations"
QUERY = "月槐备案需要几份清单？"
QUOTE = "月槐备案需要七份清单。"


def reply(messages):
    payload = json.loads(messages[-1].content)
    if "draft" in payload:
        data = {"action": "supported"}
    elif "can_search" in payload:
        claim = {"text": QUOTE, "citations": [{"source": 1, "quote": QUOTE}]}
        data = {"action": "answer", "claims": [claim]}
    else:
        data = {"quotes": [{"source": 1, "text": QUOTE}]}
    return SimpleNamespace(content=json.dumps(data))


@pytest.fixture
def api(tmp_path):
    settings = Settings(_env_file=None, openai_api_key="offline", memory_enabled=False)
    records = LocalDataService(tmp_path / "records.sqlite3")
    asyncio.run(records.initialize())
    vectors = Mock(spec=KnowledgeVectors, configured=False, fingerprint="offline")
    vectors.available.return_value = False
    invoke = AsyncMock(side_effect=reply)
    kb = KnowledgeService(tmp_path / "knowledge.sqlite3", vectors, SimpleNamespace(ainvoke=invoke))
    kb.db.initialize()
    actor = Identity("local-user")
    base = kb.db.create_base(actor, "离线问答")["id"]
    version = kb.upload(actor, base, "备案.txt", QUOTE.encode())["id"]
    assert kb.indexer._claim() == version
    kb.indexer._process(version)

    # 即便应用为其他 Agent 配有记忆服务，知识库问答也不能调用它。
    memory = Mock(spec=MemoryService)
    saver = InMemorySaver()
    services = build_application_services(
        settings, saver, knowledge=kb, records=records, memory_service=memory
    )
    with TestClient(create_app(settings, services_override=services)) as client:
        yield SimpleNamespace(
            client=client,
            invoke=invoke,
            base=base,
            db=kb.db,
            version=version,
            request={"agent_name": AGENT, "kb_id": base, "message": QUERY},
            model=settings.openai_model,
        )
    assert not memory.mock_calls
    assert not saver.storage
    vectors.embed.assert_not_called()
    vectors.search.assert_not_called()


def messages(api, thread):
    return api.client.get(f"{THREADS}/{thread}/messages").json()["messages"]


def stream_events(response):
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream")
    return [json.loads(line[6:]) for line in response.iter_lines() if line.startswith("data: ")]


def assert_answer(api, result):
    assert result["status"] == "completed"
    assert result["answer"] == f"{QUOTE} [1]"
    info = result["knowledge"]
    assert info["kb_id"] == api.base and info["strategy"] == "agentic"
    assert info["status"] == "answered" and info["grounded"]
    assert info["backend"] == "sqlite_fts5"
    (source,) = info["sources"]
    assert source["version_id"] == api.version and source["quotes"] == [QUOTE]
    assert QUOTE in source["text"]


def test_catalog_and_default_json_chat(api):
    catalog = api.client.get("/api/v1/agents").json()
    assert catalog["default_agent"] == AGENT
    assert AGENT in catalog["agents"] and "learning-agent" not in catalog["agents"]
    (definition,) = [d for d in catalog["definitions"] if d["name"] == AGENT]
    assert definition["runtime_type"] == "agentic_rag" and definition["model"] == api.model
    assert definition["tool_names"] == definition["skill_names"] == []
    assert definition["approval_required_tools"] == []

    response = api.client.post(CHAT, json={"kb_id": api.base, "message": QUERY})
    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == "no-store"
    result = response.json()
    assert_answer(api, result)
    assert api.invoke.await_count == 2
    for call in api.invoke.await_args_list:
        assert definition["system_prompt"].strip() in call.args[0][0].content
        assert "tools" not in call.kwargs
    thread = result["thread_id"]
    user, answer = messages(api, thread)
    assert user["content"] == QUERY and user["metadata"]["kb_id"] == api.base
    assert answer["content"] == result["answer"]
    assert answer["metadata"]["sources"] == result["knowledge"]["sources"]

    direct = api.client.post(CHAT, json={**api.request, "thread_id": thread, "strategy": "direct"})
    assert direct.json()["knowledge"]["strategy"] == "direct"
    assert direct.json()["answer"] == result["answer"]
    assert api.invoke.await_count == 3 and len(messages(api, thread)) == 4


@pytest.mark.parametrize("precreate", [False, True], ids=["new", "empty"])
def test_stream_one_pair_per_turn_and_reuse(api, precreate):
    thread = None
    if precreate:
        empty = api.client.post(THREADS, json={}).json()
        assert empty["agent_name"] == AGENT
        thread = empty["id"]
        assert not messages(api, thread)
    for number in (1, 2):
        response = api.client.post(STREAM, json={**api.request, "thread_id": thread})
        events = stream_events(response)
        kinds = [e["type"] for e in events]
        assert kinds[0] == "turn_started" and kinds[-2:] == ["assistant_message", "turn_finished"]
        assert set(kinds[1:-2]) == {"knowledge_step"}
        assert "verify" in [e["data"]["stage"] for e in events[1:-2]]
        assert all(QUOTE not in str(e["data"]) for e in events[:-2])
        thread = thread or events[0]["thread_id"]
        assert {e["thread_id"] for e in events} == {thread}
        assert {e["run_id"] for e in events} == {response.headers["X-Agent-Run-ID"]}
        result = events[-1]["data"]
        assert_answer(api, result)
        assert events[-2]["data"]["delta"] == result["answer"]
        history = messages(api, thread)
        assert [m["role"] for m in history] == ["user", "assistant"] * number
        assert history[-1]["metadata"]["sources"] == result["knowledge"]["sources"]
    (saved,) = api.client.get(THREADS).json()["conversations"]
    assert saved["id"] == thread and saved["agent_name"] == AGENT
    events = api.client.get(f"{BASES}/{api.base}/audit").json()["events"]
    assert sum(e["action"] == "answer" for e in events) == 2
    prompt = json.loads(api.invoke.await_args.args[0][-1].content)
    assert prompt["prior_questions"] == [QUERY]


@pytest.mark.parametrize("endpoint", [CHAT, STREAM])
def test_bad_agent_or_missing_fields_never_create_thread(api, endpoint):
    for body, status in [
        ({"message": QUERY, "agent_name": "learning-agent"}, 404),
        ({"message": QUERY, "agent_name": AGENT}, 422),
        ({"kb_id": api.base, "agent_name": AGENT}, 422),
        ({**api.request, "message": "  "}, 422),
        ({**api.request, "agent_name": "python-coach"}, 422),
        ({**api.request, "strategy": "unsupported"}, 422),
    ]:
        response = api.client.post(endpoint, json=body)
        assert response.status_code == status, response.text
    assert not api.client.get(THREADS).json()["conversations"]
    api.invoke.assert_not_awaited()


@pytest.mark.parametrize("endpoint", [CHAT, STREAM])
def test_user_base_and_agent_authorization_checked_before_call(api, endpoint):
    client = api.client
    thread = client.post(CHAT, json=api.request).json()["thread_id"]
    api.invoke.reset_mock()
    user = client.post("/api/v1/users", json={"username": "other", "display_name": "其他人"})
    other_user = user.json()["id"]
    other_base = client.post(BASES, json={"name": "另一个库"}).json()["id"]
    ordinary = client.post(THREADS, json={"agent_name": "python-coach"}).json()["id"]
    for changes, status in [
        ({"user_id": other_user}, 404),
        ({"user_id": other_user, "thread_id": thread}, 404),
        ({"kb_id": other_base, "thread_id": thread}, 409),
        ({"thread_id": ordinary}, 409),
    ]:
        response = client.post(endpoint, json={**api.request, **changes})
        assert response.status_code == status, response.text
    path = f"{BASES}/{api.base}/agent-access"
    assert client.put(path, json={"enabled": False}).json()["agent_enabled"] is False
    for strategy in ("direct", "agentic"):
        body = {**api.request, "thread_id": thread, "strategy": strategy}
        response = client.post(endpoint, json=body)
        assert response.status_code == 403 and response.json()["error"]["code"] == "agent_forbidden"
    assert len(messages(api, thread)) == 2
    assert not messages(api, ordinary)
    api.invoke.assert_not_awaited()


@pytest.mark.parametrize("endpoint", [CHAT, STREAM])
def test_revocation_during_verification_discards_unpublished_answer(api, endpoint):
    def revoke(messages):
        if "draft" in json.loads(messages[-1].content):
            api.db.set_agent_access(Identity("local-user"), api.base, AGENT, False)
        return reply(messages)

    api.invoke.side_effect = revoke
    response = api.client.post(endpoint, json=api.request)
    assert api.invoke.await_count == 2
    if endpoint == STREAM:
        events = stream_events(response)
        assert events[-1]["type"] == "turn_failed"
        assert events[-1]["data"]["code"] == "index_changed"
        assert not any(e["type"] in {"assistant_message", "turn_finished"} for e in events)
    else:
        assert response.status_code == 409 and response.json()["error"]["code"] == "index_changed"
    assert QUOTE not in response.text
    assert not api.client.get(THREADS).json()["conversations"]
    audit = api.client.get(f"{BASES}/{api.base}/audit").json()["events"]
    assert not any(e["action"] == "answer" for e in audit)
