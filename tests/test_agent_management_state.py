"""从管理入口验证配置修复、Skill 快捷保存和重启后的有效声明。"""

import asyncio
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from mercury_agent.agent_definitions.loader import load_agent_definitions
from mercury_agent.application.local_data import LocalDataService
from mercury_agent.application.skills import SkillManagementService
from mercury_agent.core.config import Settings
from mercury_agent.core.errors import AgentEditConflict
from mercury_agent.infra.runtime import build_application_services
from mercury_agent.knowledge.config import Identity
from mercury_agent.knowledge.service import KnowledgeService
from mercury_agent.main import create_app

AGENTS = "/api/v1/agents"
SKILLS = "/api/v1/skills/agents"


@pytest.fixture
def workspace(tmp_path):
    directory = tmp_path / "definitions"
    shutil.copytree(Path(__file__).resolve().parents[1] / "agent_definitions", directory)
    settings = Settings(
        _env_file=None,
        openai_api_key="offline",
        agent_definitions_dir=str(directory),
        sqlite_db_path=str(tmp_path / "records.db"),
    )
    records = LocalDataService(tmp_path / "records.db")
    asyncio.run(records.initialize())
    kb = KnowledgeService(tmp_path / "knowledge.db", Mock(), model=None)
    kb.db.initialize()

    def app(*, knowledge=True):
        services = build_application_services(
            settings,
            InMemorySaver(),
            knowledge=kb if knowledge else None,
            records=records,
            skill_bindings=asyncio.run(records.list_agent_skill_binding_sets()),
        )
        services.skills = SkillManagementService(
            records=records,
            storage=Mock(),
            registry=services.skill_registry,
            cache_root=tmp_path / "skills",
            agents=services.agent,
        )
        return TestClient(create_app(settings, services_override=services)), services.agent

    return app, kb, records, directory


def get(c, name):
    return next(d for d in c.get(AGENTS).json()["definitions"] if d["name"] == name)


def test_chinese_display_name_preserves_execution_identity_and_old_edits(workspace):
    app, kb, _, directory = workspace
    actor = Identity("local-user")
    name = "agent-b74d"
    body = dict(
        name=name,
        display_name=" 通用agent ",
        version="1.0",
        model="offline",
        system_prompt="协助工作",
        runtime_type="deepagents",
        tool_names=[],
        skill_names=[],
        private_knowledge=True,
    )
    c, _ = app()
    with c:
        for invalid in ("  ", "上下\n两行", "名" * 65):
            assert c.post(AGENTS, json={**body, "display_name": invalid}).status_code == 422
        assert c.post(AGENTS, json={**body, "name": "web-search-agent"}).status_code == 409
        response = c.post(AGENTS, json=body)
        assert response.status_code == 201, response.text
        created = response.json()
        assert created["display_name"] == "通用agent" and created["name"] == name
        base = kb.db.agent_library(actor, name)
        owned = next(b for b in kb.db.bases(actor) if b["id"] == base)
        assert owned["name"] == "通用agent 专属知识库" and owned["index_policy"] == "hybrid"
        renamed = edit(c, created, display_name="个人工作助手")
        assert renamed.status_code == 200, renamed.text
        assert edit(c, created, display_name="过期修改").status_code == 409
        old_client = {k: v for k, v in renamed.json().items() if k != "display_name"}
        assert edit(c, old_client, model="offline-v2").json()["display_name"] == "个人工作助手"
    c, _ = app()
    with c:
        reloaded = get(c, name)
        assert (
            reloaded["display_name"] == "个人工作助手" and kb.db.agent_library(actor, name) == base
        )
        assert load_agent_definitions(directory)[name].context_revision == 0
        cleared = edit(c, reloaded, display_name=None)
        assert cleared.status_code == 200 and cleared.json()["display_name"] is None
        assert "display_name" not in (directory / "overrides" / f"{name}.toml").read_text()


def edit(c, original, *, user="local-user", **changes):
    body = {
        k: original[k]
        for k in (
            "system_prompt",
            "model",
            "tool_names",
            "approval_required_tools",
            "skill_names",
            "private_knowledge",
            "private_agents",
            "knowledge_delegate",
        )
    }
    return c.put(
        f"{AGENTS}/{original['name']}",
        params={"user_id": user},
        json={**body, "original": original, **changes},
    )


def test_unready_declarations_can_be_repaired_without_chatting(workspace):
    app, _, records, directory = workspace
    asyncio.run(records.replace_agent_skill_bindings("python-coach", ["retired-skill"]))
    (directory / "catalog-audit.toml").write_text(
        'name="catalog-audit"\nversion="1"\nruntime_type="deepagents"\nmanaged=true\n'
        'owner_id="local-user"\n'
        'model="offline"\nsystem_prompt="核对"\ntool_names=["missing_mcp"]\nskill_names=[]\n'
    )
    c, _ = app(knowledge=False)
    with c:
        for name in ["catalog-audit", "python-coach", "knowledge-agent", "web-search-agent"]:
            assert name not in c.get(AGENTS).json()["agents"]
            assert get(c, name)["name"] == name
        coach = get(c, "python-coach")
        assert coach["skill_names"] == ["retired-skill"]
        assert edit(c, coach, skill_names=["python-concept-tutor"]).status_code == 200
        assert "python-coach" in c.get(AGENTS).json()["agents"]
        repaired = edit(
            c, get(c, "catalog-audit"), tool_names=["count_words"], model="offline-updated"
        )
        assert repaired.status_code == 200, repaired.text
        assert repaired.json()["edit_revision"] == 1
        for name in ["knowledge-agent", "web-search-agent"]:
            result = edit(c, get(c, name), system_prompt="补充内部作业说明")
            assert result.status_code == 200, result.text
            assert name not in c.get(AGENTS).json()["agents"]
        assert "catalog-audit" in c.get(AGENTS).json()["agents"]
    c, _ = app(knowledge=False)
    with c:
        assert get(c, "catalog-audit") == repaired.json()
        assert get(c, "knowledge-agent")["system_prompt"] == "补充内部作业说明"
        assert "catalog-audit" in c.get(AGENTS).json()["agents"]


def test_legacy_skill_shortcut_and_editor_share_revision_and_persistence(workspace):
    app, _, records, directory = workspace
    name = "python-coach"
    asyncio.run(records.replace_agent_skill_bindings(name, ["sales-policy"]))
    c, agents = app()
    with c:
        original = get(c, name)
        assert original["skill_names"] == ["sales-policy"]
        url = f"{SKILLS}/{name}"
        payload = {"skill_names": [], "expected_revision": 0}
        assert c.put(url, json=payload, headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
        saved = c.put(url, json=payload)
        assert saved.status_code == 200 and saved.json()["edit_revision"] == 1
        assert c.get(url).json() == saved.json()
        assert edit(c, original, model="old-edit").status_code == 409
        assert c.put(url, json={**payload, "skill_names": ["sales-policy"]}).status_code == 409
        updated = edit(c, get(c, name), model="saved-model", tool_names=["count_words"])
        assert updated.status_code == 200 and updated.json()["edit_revision"] == 2
        current = agents.definition(name)
        gate = Barrier(2)

        def race(model):
            gate.wait(timeout=3)
            try:
                agents.update_definition(current.model_copy(update={"model": model}))
                return "saved"
            except AgentEditConflict:
                return "conflict"

        with ThreadPoolExecutor(max_workers=2) as pool:
            assert sorted(pool.map(race, ["model-a", "model-b"])) == ["conflict", "saved"]
        final = get(c, name)
        assert final["edit_revision"] == 3 and final["skill_names"] == []
        assert final["model"] == load_agent_definitions(directory)[name].model
    c, _ = app()
    with c:
        assert get(c, name) == final


def test_detach_deleted_library_and_protect_existing_binding(workspace):
    app, kb, _, _ = workspace
    actor = Identity("local-user")
    base = kb.db.create_base(actor, "资料")
    c, _ = app()
    with c:
        current = get(c, "python-coach")
        bound = edit(
            c, current, knowledge_delegate={"kb_id": base["id"], "description": "核验资料"}
        )
        assert bound.status_code == 200, bound.text
        assert edit(c, bound.json(), user="outsider", knowledge_delegate=None).status_code == 404
        assert (
            c.put(f"{SKILLS}/python-coach?user_id=outsider", json={"skill_names": []}).status_code
            == 404
        )
        kb.db.delete_base(actor, base["id"], base["name"])
        detached = edit(c, bound.json(), knowledge_delegate=None)
        assert detached.status_code == 200 and detached.json()["knowledge_delegate"] is None
        private = edit(c, detached.json(), private_knowledge=True)
        assert private.status_code == 200, private.text
        assert (
            c.put(f"{SKILLS}/python-coach?user_id=outsider", json={"skill_names": []}).status_code
            == 404
        )


def test_run_settings_follow_components_and_support_scoped_overrides(workspace):
    app, _, _, _ = workspace
    c, _ = app()
    path = AGENTS + "/runtime/settings"

    def publish(c, name):
        b = {
            "name": name,
            "version": "1",
            "model": "offline",
            "runtime_type": "deepagents",
            "system_prompt": "测试",
            "tool_names": [],
            "skill_names": [],
            "private_agents": [{"name": "reader", "description": "阅读", "system_prompt": "阅读"}],
        }
        r = c.post(AGENTS, json=b)
        assert r.status_code == 201, r.text

    with c:
        publish(c, "travel-desk")
        publish(c, "service-desk")
        root = c.get(path).json()

        def save(query, values, revision=None):
            rev = c.get(path + query).json()["revision"] if revision is None else revision
            return c.put(path + query, json={"revision": rev, "overrides": values})

        assert save("", {"tool_calls": 7}).status_code == 200
        target = "?agent=travel-desk"
        other = "?agent=service-desk"
        assert c.get(path + target).json()["fields"] == c.get(path + other).json()["fields"]
        assert "search_calls" not in c.get(path + target).json()["fields"]
        assert save(target, {"search_calls": 2}).status_code == 422
        assert save(target, {"tool_calls": 0}).status_code == 422
        assert save(target, {"tool_calls": 5}, root["revision"]).status_code == 409
        assert save(target, {"tool_calls": 5}).status_code == 200
        child = target + "&child=reader"
        assert c.get(path + child).json()["inherited"]["tool_calls"] == 5
        assert save(child, {"tool_calls": 3}).status_code == 200
        assert c.get(path + other + "&child=reader").json()["inherited"]["tool_calls"] == 7
        assert save(target + "&user_id=other", {"tool_calls": 4}, 0).status_code in (403, 404)
        assert c.get("/admin/runtime").status_code == 200
    reopened, _ = app()
    with reopened:
        assert reopened.get(path + target).json()["overrides"] == {"tool_calls": 5}
        result = reopened.get(path + child).json()
        assert result["overrides"] == {"tool_calls": 3}
        response = reopened.put(
            path + child, json={"revision": result["revision"], "overrides": {}}
        )
        assert response.json()["inherited"]["tool_calls"] == 5 and not response.json()["overrides"]
