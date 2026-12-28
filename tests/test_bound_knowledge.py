"""多库绑定走真实发布、检索和撤权流程，数据库和模型均为测试实例。"""

import asyncio
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from test_web_search import ScriptModel, call

from mercury_agent.application.local_data import LocalDataService
from mercury_agent.core.config import Settings
from mercury_agent.infra import runtime
from mercury_agent.knowledge.bound_search import build_knowledge_search
from mercury_agent.knowledge.config import Identity
from mercury_agent.knowledge.service import KnowledgeService
from mercury_agent.main import create_app

OWNER = Identity("local-user")
PATH = "/api/v1/agents"
CHAT = "/api/v1/agent/chat"


def library(tmp_path):
    kb = KnowledgeService(tmp_path / "knowledge.db", Mock(fingerprint="offline"), None)
    kb.db.initialize()
    ids = []
    for title, fact in [
        ("销售制度", "报销需要两张发票。"),
        ("财务手册", "报销需要主管审批。"),
        ("其他", "报销需要专用备注。"),
    ]:
        key = kb.db.create_base(OWNER, title, semantic=False)["id"]
        ids.append(key)
        job = kb.upload(OWNER, key, title + ".md", fact.encode())["id"]
        assert kb.indexer._claim() == job
        kb.indexer._process(job)
    return kb, ids


def test_bind_two_libraries_publish_restart_edit_and_revoke(tmp_path, monkeypatch):
    path = tmp_path / "definitions"
    shutil.copytree(Path(__file__).resolve().parents[1] / "agent_definitions", path)
    settings = Settings(
        _env_file=None, openai_api_key="test", agent_definitions_dir=str(path), memory_enabled=False
    )
    records = LocalDataService(tmp_path / "data.db")
    asyncio.run(records.initialize())
    kb, ids = library(tmp_path)
    model = ScriptModel(steps=[])
    monkeypatch.setattr(runtime, "_create_chat_model", lambda *args: model)

    def client():
        svc = runtime.build_application_services(
            settings, InMemorySaver(), knowledge=kb, records=records, graph=Mock()
        )
        return TestClient(create_app(settings, services_override=svc))

    config = dict(
        name="direct-sales",
        runtime_type="deepagents",
        model="offline",
        version="1",
        system_prompt="核对资料",
        tool_names=["graph_search"],
        skill_names=[],
        knowledge_base_ids=ids[:2],
    )
    with client() as c:
        assert c.post(PATH, json={**config, "knowledge_base_ids": ids[:1] * 2}).status_code == 422
        assert c.post(PATH, json={**config, "knowledge_base_ids": ["missing"]}).status_code == 404
        assert c.post(PATH, json={**config, "retrieval_mode": "dense"}).status_code == 422
        assert (
            c.post(
                PATH, json={**config, "name": "direct-support", "knowledge_base_ids": ids[:1]}
            ).status_code
            == 201
        )
        response = c.post(PATH, json=config)
        assert response.status_code == 201, response.text
        saved = response.json()
    with client() as c:
        for agent in ["direct-sales", "direct-support"]:
            model.steps.extend(
                [call("knowledge_search", query="报销"), AIMessage(content="核对完成")]
            )
            r = c.post(CHAT, json={"agent_name": agent, "message": "报销"})
            assert r.status_code == 200, r.text
            assert "销售制度" in model.seen[-1], model.seen[-1]
            assert ("财务手册" in model.seen[-1]) == (agent == "direct-sales")
            assert "其他.md" not in model.seen[-1]
            assert {"knowledge_search", "graph_search"} <= model.tools_seen[-1]
        edit = {
            k: saved[k]
            for k in (
                "model",
                "system_prompt",
                "skill_names",
                "tool_names",
                "approval_required_tools",
            )
        }
        r = c.put(
            PATH + "/direct-sales",
            json={
                **edit,
                "original": saved,
                "knowledge_base_ids": [ids[1]],
                "retrieval_mode": "lexical",
            },
        )
        assert r.status_code == 200, r.text
        assert r.json()["knowledge_base_ids"] == ids[1:2]
        kb.db.set_agent_access(OWNER, ids[1], "knowledge-agent", False)
        assert (
            c.post(CHAT, json={"agent_name": "direct-sales", "message": "报销"}).status_code == 403
        )
        assert (
            c.put(
                PATH + "/direct-sales",
                json={**edit, "original": r.json(), "knowledge_base_ids": []},
            ).status_code
            == 200
        )
        assert len(kb.db.bases(OWNER)) == 3


def test_recheck_before_returning_any_content(tmp_path):
    kb, ids = library(tmp_path)
    search = kb.search

    def revoke(*args, **kwargs):
        result = search(*args, **kwargs)
        if args[1] == ids[1]:
            kb.db.set_agent_access(OWNER, ids[0], "knowledge-agent", False)
        return result

    kb.search = revoke
    tool = build_knowledge_search(kb, ids[:2], "hybrid")
    ctx = SimpleNamespace(
        context={
            "user_id": OWNER.user_id,
            "graph_scopes": [(i, "knowledge-agent") for i in ids[:2]],
        }
    )
    assert "无权" in tool.func("报销", ctx)
