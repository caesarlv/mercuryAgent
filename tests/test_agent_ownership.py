"""本地多用户、Bearer 账号和旧版 Agent 的创建者隔离测试。"""

import asyncio
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from mercury_agent.agent_definitions.loader import load_agent_definitions, publish_definition
from mercury_agent.agent_definitions.models import AgentDefinition
from mercury_agent.application.local_data import LocalDataService
from mercury_agent.application.services import AgentService
from mercury_agent.connectors.context import as_user
from mercury_agent.core.config import Settings
from mercury_agent.core.errors import AgentNotFoundError
from mercury_agent.knowledge.config import Identity, Problem
from mercury_agent.knowledge.database import Database
from mercury_agent.main import create_app

AGENTS = "/api/v1/agents"
SKILLS = "/api/v1/skills/agents"
PERSONAL = dict(
    name="personal",
    version="1",
    model="offline",
    runtime_type="deepagents",
    system_prompt="仅创建人可读",
    tool_names=["count_words"],
    skill_names=[],
)


@pytest.fixture
def workspace(tmp_path):
    directory = tmp_path / "definitions"
    directory.mkdir()
    publish_definition(
        directory,
        AgentDefinition.model_validate(
            PERSONAL
            | {
                "name": "knowledge-agent",
                "runtime_type": "agentic_rag",
                "tool_names": [],
                "system_prompt": "知识库助手",
            }
        ),
    )
    publish_definition(
        directory,
        AgentDefinition.model_validate(
            PERSONAL
            | {
                "name": "shared",
                "managed": True,
                "shared": True,
                "system_prompt": "共享助手",
            }
        ),
    )
    db = tmp_path / "app.sqlite3"
    records = LocalDataService(db)
    asyncio.run(records.initialize())
    owner = asyncio.run(records.create_user(username="alice", display_name="测试用户"))["id"]
    settings = Settings(
        _env_file=None,
        openai_api_key="offline",
        memory_enabled=False,
        sqlite_db_path=str(db),
        mcp_filesystem_root=str(tmp_path / "files"),
        agent_definitions_dir=str(directory),
    )
    return settings, owner, directory


def _edit(original):
    return {
        "original": original,
        "model": original["model"],
        "system_prompt": "已编辑",
        "tool_names": original["tool_names"],
        "skill_names": original["skill_names"],
        "approval_required_tools": [],
    }


def test_private_agent_hidden_before_execution_and_after_restart(workspace):
    settings, owner, folder = workspace
    actor = {"user_id": owner}
    with TestClient(create_app(settings)) as client:
        created = client.post(AGENTS, params=actor, json=PERSONAL)
        assert created.status_code == 201 and created.json()["owner_id"] == owner
        assert client.post(AGENTS, json=PERSONAL).status_code == 409
        assert client.post(AGENTS, json=PERSONAL | {"private_knowledge": True}).status_code == 409
        assert not client.get("/api/v1/knowledge/bases").json()["bases"]
        assert client.post(AGENTS, json=PERSONAL | {"owner_id": owner}).status_code == 422
        assert client.post(AGENTS, json=PERSONAL | {"shared": True}).status_code == 422
        path = f"{AGENTS}/personal"
        edit = _edit(created.json())
        assert client.put(path, json=edit).status_code == 404
        assert (
            client.put(path, params=actor, json=edit | {"owner_id": "local-user"}).status_code
            == 422
        )
        assert client.put(path, params=actor, json=edit).status_code == 200
        binding = f"{SKILLS}/personal"
        data = {"skill_names": ["python-concept-tutor"]}
        assert client.put(binding, params=actor, json=data).status_code == 200
        assert client.get(binding).status_code == client.put(binding, json=data).status_code == 404
        assert "personal" not in client.get("/api/v1/skills").text
        assert "personal" in client.get("/api/v1/skills", params=actor).text
        assert client.put(f"{SKILLS}/shared", params=actor, json=data).status_code == 403
        assert load_agent_definitions(folder)["personal"].owner_id == owner
    with TestClient(create_app(settings)) as client:
        shared = client.get(AGENTS).json()
        mine = client.get(AGENTS, params=actor).json()
        assert shared["can_manage_shared"] and not mine["can_manage_shared"]
        assert "personal" in mine["agents"] and "personal" not in shared["agents"]
        assert all(d["owner_id"] is None for d in shared["definitions"])
        assert "personal" not in {d["name"] for d in shared["definitions"]}
        assert (
            client.put(
                f"{AGENTS}/shared",
                params=actor,
                json=_edit(next(d for d in mine["definitions"] if d["name"] == "shared")),
            ).status_code
            == 403
        )
        turn = dict(agent_name="personal", message="不应发给模型")
        approval = dict(agent_name="personal", thread_id="sample")
        for method, endpoint, kwargs in [
            ("POST", "chat", {"json": turn}),
            ("POST", "chat/stream", {"json": turn}),
            ("GET", "pending-approval", {"params": approval}),
            ("POST", "approval", {"json": approval | {"decision": "approve", "interrupt_id": "i"}}),
        ]:
            response = client.request(method, "/api/v1/agent/" + endpoint, **kwargs)
            assert response.status_code == 404
            assert "切换用户" in response.json()["error"]["message"]
        assert not client.get("/api/v1/conversations").json()["conversations"]


def test_old_agent_owner_from_library_and_no_first_visitor_claim(workspace):
    settings, owner, folder = workspace
    db = Database(folder.parent / "knowledge.sqlite3")
    db.initialize()
    publish_definition(
        folder, AgentDefinition(**(PERSONAL | {"name": "unknown-author", "managed": True}))
    )
    for name in ("agent-common", "orphan"):
        publish_definition(
            folder,
            AgentDefinition(
                **(
                    PERSONAL
                    | {
                        "name": name,
                        "managed": True,
                        "private_knowledge": True,
                    }
                )
            ),
        )
    original_actor = Identity(owner)
    with db.configure_agent_library(original_actor, "agent-common", True):
        pass
    original_library = db.agent_library(original_actor, "agent-common")
    with TestClient(create_app(settings)) as client:
        assert "agent-common" not in client.get(AGENTS).text
        assert "unknown-author" not in client.get(AGENTS).text
        mine = client.get(AGENTS, params={"user_id": owner}).json()
        visible = {d["name"]: d["owner_id"] for d in mine["definitions"]}
        assert visible == {"shared": None, "knowledge-agent": None, "agent-common": owner}
        assert "orphan" not in mine["agents"]
        assert "unknown-author" not in mine["agents"]
        assert (
            client.post(
                "/api/v1/agent/chat",
                json={"agent_name": "unknown-author", "message": "不应发给模型", "user_id": owner},
            ).status_code
            == 404
        )
        assert "agent-common" in mine["agents"]
        assert client.post(AGENTS, json=PERSONAL | {"name": "agent-common"}).status_code == 409
        assert (
            client.post(
                AGENTS, json=PERSONAL | {"name": "agent-common", "private_knowledge": True}
            ).status_code
            == 409
        )
        assert not db.bases(Identity("local-user"))
        # 启动读取归属不重写旧 TOML。
        assert load_agent_definitions(folder)["agent-common"].owner_id is None
        original = next(d for d in mine["definitions"] if d["name"] == "agent-common")
        updated = client.put(
            AGENTS + "/agent-common", params={"user_id": owner}, json=_edit(original)
        )
        assert updated.is_success and updated.json()["owner_id"] == owner
        assert load_agent_definitions(folder)["agent-common"].owner_id == owner
    with TestClient(create_app(settings)) as client:
        assert "agent-common" not in client.get(AGENTS).text
        mine = client.get(AGENTS, params={"user_id": owner}).json()["definitions"]
        assert updated.json() in mine
        assert db.agent_library(original_actor, "agent-common") == original_library


def test_login_never_allows_other_owners_even_for_admin(workspace):
    settings, owner, _ = workspace
    admin_key, key = "example-admin-secret", "example-user-secret"
    settings = Settings.model_validate(
        settings.model_dump()
        | {
            "connector_access_keys": {"local-user": admin_key, owner: key},
        }
    )
    with TestClient(create_app(settings)) as client:
        client.headers["Authorization"] = f"Bearer {key}"
        assert client.get(AGENTS + "?user_id=local-user").status_code == 403
        assert client.post(AGENTS, json=PERSONAL).json()["owner_id"] == owner
        assert "personal" in client.get(AGENTS).json()["agents"]
        assert client.put(f"{SKILLS}/personal", json={"skill_names": []}).is_success
        client.headers["Authorization"] = f"Bearer {admin_key}"
        assert "personal" not in client.get(AGENTS).text
        assert client.get(AGENTS, params={"user_id": owner}).status_code == 403
        assert client.get(f"{SKILLS}/personal", params={"user_id": owner}).status_code == 403


def test_changing_builtin_tools_keeps_the_template_visible(workspace):
    settings, owner, folder = workspace
    publish_definition(folder, AgentDefinition(**(PERSONAL | {"name": "builtin"})))
    with TestClient(create_app(settings)) as client:
        catalog = client.get(AGENTS).json()["definitions"]
        original = next(d for d in catalog if d["name"] == "builtin")
        response = client.put(AGENTS + "/builtin", json=_edit(original) | {"tool_names": []})
        assert response.is_success
        updated = load_agent_definitions(folder)["builtin"]
        assert updated.managed and updated.shared and updated.owner_id is None
        assert "builtin" in client.get(AGENTS, params={"user_id": owner}).json()["agents"]
    # 旧版 override 只有 managed，缺少 shared 的情况也要按初始模板解析。
    override = folder / "overrides" / "builtin.toml"
    override.write_text(override.read_text().replace("shared = true", ""))
    with TestClient(create_app(settings)) as client:
        mine = client.get(AGENTS, params={"user_id": owner}).json()
        assert "builtin" in mine["agents"] and response.json() in mine["definitions"]


async def test_service_checks_owner_and_checkpoint_without_http():
    private = AgentDefinition(**PERSONAL, owner_id="alice")
    runtime = Mock()
    service = AgentService({"personal": runtime}, definitions={"personal": private})
    assert service._checkpoint("shared", "abc", "alice") != service._checkpoint(
        "shared", "abc", "bob"
    )
    with as_user("bob"):
        with pytest.raises(Problem):
            service.definition("personal", user_id="alice")
        with pytest.raises(AgentNotFoundError):
            service.update_definition(private.model_copy(update={"owner_id": "bob"}))
        with pytest.raises(AgentNotFoundError):
            service.reconfigure_agent_skills("personal", [])
        with pytest.raises(AgentNotFoundError):
            await service.chat("test", agent_name="personal")
        with pytest.raises(AgentNotFoundError):
            await anext(
                service.stream_chat(
                    message="test",
                    thread_id=None,
                    agent_name="personal",
                    request_id="test",
                    run_id="test",
                    user_id="bob",
                )
            )
        with pytest.raises(AgentNotFoundError):
            await service.approve(
                agent_name="personal", thread_id="test", interrupt_id="i", decision="approve"
            )
    assert not runtime.mock_calls
