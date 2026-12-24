"""从创建 API 到真实 DeepAgents 和知识库检索，共用临时数据库与离线模型。"""

import asyncio
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from test_knowledge_agent_api import QUERY, QUOTE, reply, stream_events
from test_web_search import ScriptModel, call

from mercury_agent.application.local_data import LocalDataService
from mercury_agent.core.config import Settings
from mercury_agent.infra import runtime
from mercury_agent.knowledge.config import Identity
from mercury_agent.knowledge.service import KnowledgeService
from mercury_agent.knowledge.vectors import KnowledgeVectors
from mercury_agent.main import create_app


def test_publish_rebuild_and_delegate(tmp_path, monkeypatch):
    definitions = tmp_path / "defs"
    shutil.copytree(Path(__file__).resolve().parents[1] / "agent_definitions", definitions)
    settings = Settings(
        _env_file=None,
        openai_api_key="offline",
        memory_enabled=False,
        agent_definitions_dir=str(definitions),
    )
    records = LocalDataService(tmp_path / "records.sqlite3")
    asyncio.run(records.initialize())
    vectors = Mock(spec=KnowledgeVectors, configured=False, fingerprint="offline")
    vectors.available.return_value = False
    invoke = AsyncMock(side_effect=reply)
    kb = KnowledgeService(tmp_path / "kb.sqlite3", vectors, SimpleNamespace(ainvoke=invoke))
    kb.db.initialize()
    owner = Identity("local-user")
    base = kb.db.create_base(owner, "试验销售库")["id"]
    version = kb.upload(owner, base, "备案.txt", QUOTE.encode())["id"]
    assert kb.indexer._claim() == version
    kb.indexer._process(version)
    model = ScriptModel(
        steps=[call("ask_knowledge_agent", question=QUERY), AIMessage(content="已核对。")] * 2
    )
    monkeypatch.setattr(runtime, "_create_chat_model", lambda *args: model)

    executed = []
    memory = AsyncMock()

    @tool("workspace_record")
    def record(label: str) -> str:
        """记录一次测试操作。"""
        executed.append(label)
        return label

    def app():
        services = runtime.build_application_services(
            settings,
            InMemorySaver(),
            knowledge=kb,
            records=records,
            mcp_tools=[record],
            mcp_server_names=["workspace"],
            memory_service=memory,
        )
        return TestClient(create_app(settings, services_override=services))

    body = dict(
        memory_mode="off",
        name="sales-assistant",
        system_prompt="根据知识库回答",
        version="1.0.0",
        model="offline",
        runtime_type="deepagents",
        tool_names=["count_words", "workspace_record"],
        approval_required_tools=["workspace_record"],
        skill_names=["sales-policy"],
        knowledge_delegate=dict(kb_id=base, description="查销售政策"),
    )
    chat = dict(agent_name="sales-assistant", message=QUERY)
    with app() as client:
        assert client.get("/agents/new").status_code == 200
        assert client.post("/api/v1/agents?user_id=outsider", json=body).status_code == 404
        assert (
            client.post("/api/v1/agents", json={**body, "skill_names": ["missing"]}).status_code
            == 422
        )
        assert not (definitions / "sales-assistant.toml").exists()
        response = client.post("/api/v1/agents", json=body)
        assert response.status_code == 201, response.text
        assert client.post("/api/v1/agents", json=body).status_code == 409
        res = client.post("/api/v1/agent/chat", json=chat)
        assert res.status_code == 200, res.text
        assert all(t in res.json()["answer"] for t in ["试验销售库", QUOTE, "备案.txt"])
        assert model.tools_seen[0] == {
            "ask_knowledge_agent",
            "count_words",
            "workspace_record",
            "read_file",
        }
    with app() as client:
        assert "sales-assistant" in client.get("/api/v1/agents").json()["agents"]
        events = stream_events(client.post("/api/v1/agent/chat/stream", json=chat))
        final = events[-1]
        assert final["type"] == "turn_finished", final
        assert "备案.txt" in final["data"]["answer"]
        assert [e["data"]["tool_name"] for e in events if e["type"] == "tool_started"] == [
            "ask_knowledge_agent"
        ]
        hist = client.get(f"/api/v1/conversations/{final['thread_id']}/messages").json()
        assert QUOTE in hist["messages"][-1]["content"]
        # 委派发生在审批前或审批后时，都保留当前用户、来源和逐工具审批。
        for decision in ("approve", "reject"):
            lookup = call("ask_knowledge_agent", question=QUERY)
            action = call("workspace_record", label=decision)
            model.steps.extend(
                ([lookup, action] if decision == "approve" else [action, lookup])
                + [AIMessage(content="已完成。")]
            )
            waiting = client.post("/api/v1/agent/chat", json=chat).json()
            assert waiting["status"] == "waiting_approval"
            approval = dict(
                agent_name=chat["agent_name"],
                thread_id=waiting["thread_id"],
                interrupt_id=waiting["approval"]["interrupt_id"],
                decision=decision,
            )
            kb.db.set_agent_access(owner, base, "knowledge-agent", False)
            assert client.post("/api/v1/agent/approval", json=approval).status_code == 403
            kb.db.set_agent_access(owner, base, "knowledge-agent", True)
            resumed = client.post("/api/v1/agent/approval", json=approval)
            assert resumed.status_code == 200, resumed.text
            assert resumed.json()["status"] == "completed"
            assert "备案.txt" in resumed.json()["answer"]
        assert executed == ["approve"]
        memory.for_user.assert_not_called()
        memory.remember_turn.assert_not_called()
        kb.db.set_agent_access(owner, base, "knowledge-agent", False)
        assert (
            client.post(
                "/api/v1/agent/chat", json={**chat, "thread_id": final["thread_id"]}
            ).status_code
            == 403
        )
        assert not model.steps


def test_edit_live_definitions_and_reload(tmp_path, monkeypatch):
    directory = tmp_path / "defs"
    shutil.copytree(Path(__file__).resolve().parents[1] / "agent_definitions", directory)
    settings = Settings(
        _env_file=None,
        openai_api_key="offline",
        memory_enabled=False,
        agent_definitions_dir=str(directory),
    )
    model = ScriptModel(steps=[AIMessage(content="已按新配置回答")])
    monkeypatch.setattr(runtime, "_create_chat_model", lambda *args: model)
    records = LocalDataService(tmp_path / "records.sqlite3")
    asyncio.run(records.initialize())
    kb = KnowledgeService(tmp_path / "kb.sqlite3", Mock(spec=KnowledgeVectors), model)
    kb.db.initialize()

    def client():
        services = runtime.build_application_services(
            settings,
            InMemorySaver(),
            knowledge=kb,
            records=records,
            skill_bindings={"python-coach": ["python-concept-tutor"]},
        )
        return TestClient(create_app(settings, services_override=services))

    def get(c, name):
        return next(d for d in c.get("/api/v1/agents").json()["definitions"] if d["name"] == name)

    def edit(c, original, **changes):
        fields = (
            "model",
            "system_prompt",
            "tool_names",
            "skill_names",
            "approval_required_tools",
            "knowledge_delegate",
        )
        payload = {"original": original, **{key: original[key] for key in fields}, **changes}
        return c.put("/api/v1/agents/" + original["name"], json=payload)

    builtin = (directory / "python-coach.toml").read_bytes()
    with client() as c:
        assert c.get("/agents/edit?name=python-coach").status_code == 200
        original = get(c, "python-coach")
        assert edit(c, original, tool_names=["missing"]).status_code == 422
        assert get(c, "python-coach") == original
        r = edit(c, original, system_prompt="新的提示词", skill_names=[], tool_names=[])
        assert r.status_code == 200, r.text
        saved = r.json()
        assert edit(c, original, system_prompt="覆盖").status_code == 409
        assert edit(c, saved).json() == saved
        assert (
            c.post(
                "/api/v1/agent/chat", json={"agent_name": "python-coach", "message": "你好"}
            ).status_code
            == 200
        )
        assert not model.steps and not any(model.tools_seen)
        knowledge = get(c, "knowledge-agent")
        assert edit(c, knowledge, model="other").status_code == 422
        assert edit(c, knowledge, system_prompt="核对原文").status_code == 200
        assert kb.instructions == "核对原文"
    assert (directory / "python-coach.toml").read_bytes() == builtin
    with client() as c:
        assert get(c, "python-coach") == saved
        assert kb.instructions == "核对原文"


def test_private_agents_are_scoped_to_one_parent_and_resume(tmp_path, monkeypatch):
    directory = tmp_path / "defs"
    shutil.copytree(Path(__file__).resolve().parents[1] / "agent_definitions", directory)
    settings = Settings(
        _env_file=None,
        openai_api_key="offline",
        memory_enabled=False,
        agent_definitions_dir=str(directory),
    )
    records = LocalDataService(tmp_path / "records.sqlite3")
    asyncio.run(records.initialize())
    parent = ScriptModel(steps=[])
    worker = ScriptModel(steps=[])
    monkeypatch.setattr(
        runtime, "_create_chat_model", lambda _, name: worker if name == "worker-model" else parent
    )

    def client():
        services = runtime.build_application_services(settings, InMemorySaver(), records=records)
        return TestClient(create_app(settings, services_override=services))

    spec = dict(
        name="复核员",
        description="核对文本",
        system_prompt="按要求统计词数",
        model="worker-model",
        tool_names=["count_words"],
        approval_required_tools=["count_words"],
        skill_names=["sales-policy"],
    )
    definition = dict(
        name="sales",
        version="1.0",
        model="parent-model",
        runtime_type="deepagents",
        system_prompt="委派核对任务",
        tool_names=[],
        approval_required_tools=[],
        skill_names=[],
        private_agents=[spec],
    )
    path = "/api/v1/agents"
    with client() as c:
        assert c.post(path, json={**definition, "private_agents": [spec, spec]}).status_code == 422
        for invalid in (
            {"tool_names": []},  # 审批工具未绑定到子级
            {"approval_required_tools": ["count_words", "count_words"]},
            {"tool_names": ["count_words", "count_words"]},
            {"tool_names": ["count_words", "unknown"]},
            {"tool_names": ["count_words", "delegate_private_agent"]},
            {"tool_names": ["count_words", "search_web"]},
        ):
            body = {**definition, "private_agents": [{**spec, **invalid}]}
            assert c.post(path, json=body).status_code == 422
        assert c.post(path, json=definition).status_code == 201
        second = {
            **spec,
            "description": "核对另一份资料",
            "model": "other-worker",
            "approval_required_tools": [],
            "skill_names": [],
        }
        support = {
            **definition,
            "name": "support",
            "tool_names": ["count_words"],
            "approval_required_tools": ["count_words"],
            "private_agents": [second],
        }
        assert c.post(path, json=support).status_code == 201

    with client() as c:
        catalog = c.get(path).json()
        sales = next(d for d in catalog["definitions"] if d["name"] == "sales")
        assert sales["private_agents"][0]["description"] == spec["description"]
        assert sales["skill_names"] == []
        assert sales["private_agents"][0]["skill_names"] == ["sales-policy"]
        assert sales["private_agents"][0]["approval_required_tools"] == ["count_words"]
        assert "复核员" not in catalog["agents"]
        assert all(t["name"] != "delegate_private_agent" for t in c.get("/api/v1/tools").json())
        assert (
            c.post(
                "/api/v1/agent/chat", json={"agent_name": "复核员", "message": "test"}
            ).status_code
            == 404
        )

        def delegate():
            from uuid import uuid4

            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "delegate_private_agent",
                        "id": str(uuid4()),
                        "args": {"name": "复核员", "task": "核对 one two"},
                    }
                ],
            )

        parent.steps.extend([delegate(), AIMessage(content="父级答复")])
        worker.steps.extend([call("count_words", text="one two"), AIMessage(content="子级答复")])
        chat = c.post("/api/v1/agent/chat", json={"agent_name": "sales", "message": "开始核对"})
        assert chat.status_code == 200, chat.text
        turn = chat.json()
        assert turn["status"] == "waiting_approval", turn
        # 只有绑定了 Skill 的子级可读取自己的 SKILL.md。
        assert worker.tools_seen == [{"count_words", "read_file"}]
        assert parent.tools_seen[-1] == {"delegate_private_agent"}
        result = c.post(
            "/api/v1/agent/approval",
            json={
                "agent_name": "sales",
                "thread_id": turn["thread_id"],
                "interrupt_id": turn["approval"]["interrupt_id"],
                "decision": "approve",
            },
        )
        assert result.status_code == 200, result.text
        assert result.json()["answer"] == "父级答复"
        assert "子级答复" in parent.seen and not worker.steps
        # 同名工具在父级需审批，子级无需审批，流式委派可直接完成。
        parent.steps.extend(
            [
                delegate(),
                call("count_words", text="one two"),
                AIMessage(content="另一位子级"),
                AIMessage(content="支持答复"),
            ]
        )
        events = stream_events(
            c.post("/api/v1/agent/chat/stream", json={"agent_name": "support", "message": "核对"})
        )
        assert events[-1]["type"] == "turn_finished", events
        assert "另一位子级" in parent.seen
        assert not any(
            "另一位子级" in str(e["data"]) for e in events if e["type"] == "assistant_message"
        )
        assert not parent.steps

        editable = {
            key: sales[key]
            for key in (
                "model",
                "system_prompt",
                "tool_names",
                "skill_names",
                "approval_required_tools",
                "knowledge_delegate",
            )
        }
        # 仅编辑子级审批，父级仍然不启用工具，运行时立即按新规则执行。
        changed = {**spec, "approval_required_tools": []}
        response = c.put(
            path + "/sales", json={"original": sales, **editable, "private_agents": [changed]}
        )
        assert response.status_code == 200, response.text
        sales = response.json()
        assert not sales["tool_names"] and not sales["private_agents"][0]["approval_required_tools"]
        parent.steps.extend([delegate(), AIMessage(content="已完成复核")])
        worker.steps.extend([call("count_words", text="one two"), AIMessage(content="复核完成")])
        chat = c.post("/api/v1/agent/chat", json={"agent_name": "sales", "message": "重新核对"})
        assert chat.json()["answer"] == "已完成复核", chat.text
        assert not worker.steps

        # 从父级移除子 Agent 不影响另一个同名子 Agent，也不允许直接挂载内部委派工具。
        edit = {"original": sales, **editable, "private_agents": [], "tool_names": ["count_words"]}
        assert (
            c.put(
                path + "/sales", json={**edit, "tool_names": ["delegate_private_agent"]}
            ).status_code
            == 422
        )
        assert c.put(path + "/sales", json=edit).status_code == 200
        parent.steps.append(AIMessage(content="自行回答"))
        assert (
            c.post(
                "/api/v1/agent/chat", json={"agent_name": "sales", "message": "再试一次"}
            ).status_code
            == 200
        )
        assert parent.tools_seen[-1] == {"count_words"}
    with client() as c:
        children = {d["name"]: d["private_agents"] for d in c.get(path).json()["definitions"]}
        assert children["sales"] == []
        assert children["support"][0]["name"] == "复核员"
        assert children["support"][0]["approval_required_tools"] == []


def test_legacy_child_approvals_are_snapshotted_on_save(tmp_path):
    from mercury_agent.agent_definitions.loader import load_agent_definitions, publish_definition

    definitions = Path(__file__).resolve().parents[1] / "agent_definitions"
    shutil.copy(definitions / "knowledge-agent.toml", tmp_path)
    path = tmp_path / "legacy.toml"
    path.write_text(
        """
name = "legacy"
runtime_type = "deepagents"
version = "1"
model = "offline"
system_prompt = "test"
tool_names = ["count_words"]
skill_names = []
approval_required_tools = ["count_words"]
[[private_agents]]
name = "旧配置"
description = "统计"
system_prompt = "统计"
tool_names = ["count_words"]
""",
        encoding="utf-8",
    )
    definition = load_agent_definitions(tmp_path)["legacy"]
    assert definition.private_agents[0].approval_required_tools == ["count_words"]
    updated = definition.model_copy(update={"approval_required_tools": [], "edit_revision": 1})
    publish_definition(tmp_path, updated)
    saved = load_agent_definitions(tmp_path)["legacy"]
    assert saved.approval_required_tools == []
    assert saved.private_agents[0].approval_required_tools == ["count_words"]
