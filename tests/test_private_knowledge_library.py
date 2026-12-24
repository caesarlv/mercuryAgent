"""专属资料从发布事务到资料管理的生命周期。所有配置和库均写入临时目录。"""

import asyncio
import shutil
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from mercury_agent.agent_definitions.loader import load_agent_definitions
from mercury_agent.application.local_data import LocalDataService
from mercury_agent.core.config import Settings
from mercury_agent.infra.runtime import build_application_services
from mercury_agent.knowledge.config import Identity, Problem
from mercury_agent.knowledge.database import Database, require_agent_access, require_analysis_access
from mercury_agent.knowledge.service import KnowledgeService
from mercury_agent.knowledge.vectors import KnowledgeVectors
from mercury_agent.main import create_app


def test_owned_library_is_distinct_even_with_colliding_display_name(tmp_path):
    db = Database(tmp_path / "library.db")
    db.initialize()
    owner, agent = Identity("local-user"), "tutor"
    shared = db.create_base(owner, "tutor 专属知识库")
    with db.configure_agent_library(owner, agent, True):
        pass
    kb = db.agent_library(owner, agent)
    assert kb != shared["id"]
    assert [
        (b["agent_enabled"], b["private_enabled"]) for b in db.bases(owner) if b["id"] == kb
    ] == [(False, True)]
    with db.scope(owner, kb) as conn:
        require_analysis_access(conn, kb)
        require_agent_access(conn, kb, agent)
        for denied in ("knowledge-agent", "another-tutor"):
            with pytest.raises(Problem, match="未授权"):
                require_agent_access(conn, kb, denied)
    with pytest.raises(Problem, match="无权访问"):
        db.agent_library(Identity("another-user"), agent)
    with pytest.raises(Problem, match="未授权"):
        db.set_agent_access(owner, kb, "knowledge-agent", True)
    with pytest.raises(Problem, match="停用"):
        db.delete_base(owner, kb, next(b["name"] for b in db.bases(owner) if b["id"] == kb))
    with pytest.raises(RuntimeError, match="写入失败"):
        with db.configure_agent_library(owner, agent, False):
            raise RuntimeError("配置写入失败")
    assert db.agent_library(owner, agent) == kb
    with pytest.raises(RuntimeError):
        with db.configure_agent_library(owner, "unpublished", True):
            raise RuntimeError("配置写入失败")
    assert len(db.bases(owner)) == 2
    with pytest.raises(Problem, match="无权访问"):
        with db.configure_agent_library(Identity("another-user"), agent, False):
            pass


def test_publish_edit_reload_and_reuse_uploads(tmp_path):
    definitions = tmp_path / "agents"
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
    kb = KnowledgeService(tmp_path / "kb.sqlite3", vectors, model=None)
    kb.db.initialize()
    services = build_application_services(settings, InMemorySaver(), knowledge=kb, records=records)
    agents, bases = "/api/v1/agents", "/api/v1/knowledge/bases"
    role = dict(
        name="private-tutor",
        version="1",
        model="offline",
        runtime_type="deepagents",
        system_prompt="按课程资料回答",
        tool_names=[],
        skill_names=[],
        private_knowledge=True,
    )

    def edit(current, **changes):
        fields = ("model", "system_prompt", "tool_names", "skill_names", "approval_required_tools")
        return {"original": current, **{field: current[field] for field in fields}, **changes}

    with TestClient(create_app(settings, services_override=services)) as client:
        invalid = client.post(agents, json=role | {"skill_names": ["missing"]})
        assert invalid.status_code == 422
        assert client.get(bases).json()["bases"] == []
        created = client.post(agents, json=role)
        assert created.status_code == 201, created.text
        current = created.json()
        assert (
            current["private_knowledge"]
            and load_agent_definitions(definitions)[role["name"]].private_knowledge
        )
        (base,) = client.get(bases).json()["bases"]
        assert base["owner_agent"] == role["name"] and base["private_enabled"]
        path = f"{bases}/{base['id']}"
        upload = client.post(path + "/documents", files={"file": ("资料.txt", "验收通过".encode())})
        assert upload.status_code == 202
        assert (
            client.post(
                agents,
                json=role
                | {
                    "name": "borrower",
                    "private_knowledge": False,
                    "knowledge_delegate": {"kb_id": base["id"], "description": "引用专属库"},
                },
            ).status_code
            == 403
        )
        url = f"{agents}/{role['name']}"
        old_client = edit(current, system_prompt="按新课表回答")
        old_client["original"] = {k: v for k, v in current.items() if k != "private_knowledge"}
        updated = client.put(url, json=old_client)
        assert updated.status_code == 200 and updated.json()["private_knowledge"]
        disabled = client.put(url, json=edit(updated.json(), private_knowledge=False))
        assert disabled.status_code == 200 and not disabled.json()["private_knowledge"]
        stale = client.put(url, json=edit(current, private_knowledge=True))
        assert stale.status_code == 409
        (idle,) = client.get(bases).json()["bases"]
        assert not idle["private_enabled"] and idle["id"] == base["id"]
        restored = client.put(url, json=edit(disabled.json(), private_knowledge=True))
        assert restored.status_code == 200
        (live,) = client.get(bases).json()["bases"]
        assert live["private_enabled"] and live["id"] == base["id"]
        assert live["generation"] == idle["generation"] + 1
        assert client.get(path + "/documents").json()["documents"][0]["filename"] == "资料.txt"
        assert load_agent_definitions(definitions)[role["name"]].private_knowledge
