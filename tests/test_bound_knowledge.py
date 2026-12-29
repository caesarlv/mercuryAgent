"""多库绑定走真实发布、检索和撤权流程，数据库和模型均为测试实例。"""

import asyncio
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from script_model import ScriptModel, call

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


def test_tool_catalog_exposes_knowledge_search(tmp_path, monkeypatch):
    """知识库检索是常备工具：无论是否绑定，都出现在工具目录里可选。"""
    path = tmp_path / "definitions"
    shutil.copytree(Path(__file__).resolve().parents[1] / "agent_definitions", path)
    settings = Settings(
        _env_file=None, openai_api_key="test", agent_definitions_dir=str(path), memory_enabled=False
    )
    records = LocalDataService(tmp_path / "data.db")
    asyncio.run(records.initialize())
    kb, _ = library(tmp_path)
    monkeypatch.setattr(runtime, "_create_chat_model", lambda *args: ScriptModel(steps=[]))
    services = runtime.build_application_services(
        settings, InMemorySaver(), knowledge=kb, records=records, graph=Mock()
    )
    names = {tool.name for tool in services.tool_registry.describe()}
    assert {"knowledge_search", "graph_search"} <= names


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


def test_multi_library_search_merges_and_degrades(tmp_path):
    """多库并行召回后统一合并；单库故障只降级为提示，不影响其他库的结果。"""
    kb, ids = library(tmp_path)
    tool = build_knowledge_search(kb)
    ctx = SimpleNamespace(
        context={
            "user_id": OWNER.user_id,
            "knowledge_scopes": [(i, "knowledge-agent") for i in ids[:2]],
            "retrieval_mode": "hybrid",
        }
    )
    text = tool.func("报销", ctx)
    assert "销售制度" in text and "财务手册" in text
    search = kb.search

    def flaky(actor, library_id, *args, **kwargs):
        if library_id == ids[1]:
            raise RuntimeError("milvus unavailable")
        return search(actor, library_id, *args, **kwargs)

    kb.search = flaky
    degraded = tool.func("报销", ctx)
    assert "销售制度" in degraded and "检索暂时不可用" in degraded


def test_recheck_before_returning_any_content(tmp_path):
    kb, ids = library(tmp_path)
    search = kb.search

    def revoke(*args, **kwargs):
        result = search(*args, **kwargs)
        if args[1] == ids[1]:
            kb.db.set_agent_access(OWNER, ids[0], "knowledge-agent", False)
        return result

    kb.search = revoke
    tool = build_knowledge_search(kb)
    ctx = SimpleNamespace(
        context={
            "user_id": OWNER.user_id,
            "knowledge_scopes": [(i, "knowledge-agent") for i in ids[:2]],
            "retrieval_mode": "hybrid",
        }
    )
    assert "无权" in tool.func("报销", ctx)
    # 没有绑定时工具仍常备可用，只是明确告知缺少绑定。
    assert "没有绑定" in tool.func("报销", SimpleNamespace(context={"user_id": OWNER.user_id}))


def _turn_context(kb_id, calls):
    """带本轮消息历史的运行时：历史里有 N 次已完成的同工具调用记录。"""
    messages = [HumanMessage(content="报销")]
    for i in range(calls):
        messages.append(
            ToolMessage(content="结果", name="knowledge_search", tool_call_id=f"call-{i}")
        )
    return SimpleNamespace(
        context={
            "user_id": OWNER.user_id,
            "knowledge_scopes": [(kb_id, "knowledge-agent")],
            "retrieval_mode": "hybrid",
        },
        state={"messages": messages},
    )


def test_knowledge_search_turn_limit(tmp_path):
    """与 memory_search 同机制：单轮调用超过上限后直接终止，不再执行检索。"""
    kb, ids = library(tmp_path)
    tool = build_knowledge_search(kb)
    assert "已达上限" in tool.func("报销", _turn_context(ids[0], calls=3))
    # 没有状态（旧运行时/测试替身）不设限，两次以内照常检索。
    assert "销售制度" in tool.func("报销", _turn_context(ids[0], calls=2))


def test_search_result_cache_hit_and_invalidation(tmp_path, monkeypatch):
    """同一问题二次检索命中缓存；换版立即失效；命中给副本防止调用方就地改写污染缓存。"""
    import mercury_agent.knowledge.service as service_module

    kb, ids = library(tmp_path)
    calls = []
    real = service_module.search

    def counting(db, vectors, actor, kb_id, query, **options):
        calls.append(query)
        return real(db, vectors, actor, kb_id, query, **options)

    monkeypatch.setattr(service_module, "search", counting)
    # library() 建的是纯关键词库，hybrid 会带"仅关键词检索"降级提示而不缓存；
    # 用 lexical 走无告警路径验证缓存本体。
    first = kb.search(OWNER, ids[0], "报销", mode="lexical")
    assert len(calls) == 1
    second = kb.search(OWNER, ids[0], "报销", mode="lexical")
    assert len(calls) == 1 and second == first
    # 调用方清空 hits 不影响缓存里的内容（澄清流程会就地改 result["hits"]）。
    second["hits"] = []
    third = kb.search(OWNER, ids[0], "报销", mode="lexical")
    assert len(calls) == 1 and third["hits"]
    # 换版后旧结果立即作废，重新走底层检索。
    with kb.db.scope(OWNER, ids[0], write=True) as conn:
        conn.execute("UPDATE bases SET generation=generation+1 WHERE id=?", (ids[0],))
    kb.search(OWNER, ids[0], "报销", mode="lexical")
    assert len(calls) == 2
