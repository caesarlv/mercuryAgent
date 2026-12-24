"""真实 FastAPI、LangGraph、SQLite 与工具代理；只替换外部模型和 MCP 网络。"""

import asyncio
import sqlite3
from pathlib import Path
from typing import ClassVar

import pytest
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import StructuredTool
from pydantic import ValidationError

from mercury_agent.connectors.config import ConnectorSettings
from mercury_agent.connectors.context import as_user
from mercury_agent.connectors.credentials import CredentialError
from mercury_agent.connectors.pool import ConnectorError
from mercury_agent.connectors.service import ConnectorService
from mercury_agent.core.config import Settings
from mercury_agent.main import create_app

URL = "/api/v1/connectors"
ADMIN = "example-access-token-admin"
KEY = "example-access-token-other"
SECRET = "not-a-real-external-token"
HEADERS = {"Authorization": f"Bearer {ADMIN}"}


def settings(path, **kwargs):
    return Settings(
        _env_file=None,
        openai_api_key="offline",
        memory_enabled=False,
        sqlite_db_path=str(path / "main.sqlite3"),
        mcp_filesystem_root=str(path / "files"),
        **kwargs,
    )


def test_cold_start_and_preview(tmp_path, monkeypatch):
    def no_process(*args, **kwargs):
        pytest.fail("启动和预览不应连接 MCP")

    monkeypatch.setattr("mercury_agent.connectors.pool.ConnectionManager.list_tools", no_process)
    for key in (None, "offline"):
        app = create_app(settings(tmp_path, volcengine_search_api_key=key))
        with TestClient(app) as client:
            assert client.get("/health/ready").json() == {"status": "ready"}
            assert client.get("/docs").status_code == 200
            assert 'href="/connectors"' in client.get("/").text
            assert "apiKeyInput" not in client.get("/connectors").text
            assert URL in client.get("/openapi.json").json()["paths"]
            assert "connector-demo" in client.get("/api/v1/agents").json()["agents"]
            info = client.get(URL).json()
            assert sum(i["tool_count"] for i in info["items"] if i["transport"] != "cli") == (
                39 if key else 38
            )
            body = {"agent_name": "connector-demo", "query": "北京明天的天气预报"}
            hits = client.post(f"{URL}/preview", json=body).json()["items"]
            assert hits[0]["name"] == "weather_get_forecast"
            assert len(hits) <= 8
            assert client.get(URL).json()["pool"]["opened"] == 0
            assert (
                client.put(
                    f"{URL}/nope/grant",
                    json={
                        "user_id": "local-user",
                        "enabled": True,
                    },
                ).status_code
                == 404
            )
            assert client.post(f"{URL}/weather/oauth/start").status_code == 403


class FakePool:
    def __init__(self):
        self.calls, self.invalidated = [], []
        self.tools = ["find"]
        self.error = False
        self.synced = asyncio.Event()

    async def list_tools(self, server, user_id, revision, config):
        self.synced.set()
        if self.error:
            raise ConnectorError("timeout")
        return [
            StructuredTool(
                name=name,
                description="查询邮件 inbox",
                args_schema={"type": "object", "properties": {"query": {"type": "string"}}},
            )
            for name in self.tools
        ]

    async def invoke(self, server, user, revision, config, name, arguments):
        self.calls.append((server, user, revision, config, name, arguments))
        return ToolMessage("已查询", tool_call_id="inner", artifact={"matches": 2})

    async def invalidate(self, server, user_id=None):
        self.invalidated.append((server, user_id))

    def stats(self):
        return {"opened": len(self.calls)}

    async def close(self):
        pass


class OfflineModel(BaseChatModel):
    seen: ClassVar[list] = []
    call_tool: ClassVar[bool] = True

    @property
    def _llm_type(self):
        return "offline"

    def bind_tools(self, tools, **kwargs):
        self.seen.append([t.name if hasattr(t, "name") else t["name"] for t in tools])
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if not self.call_tool or isinstance(messages[-1], ToolMessage):
            answer = AIMessage("本轮完成")
        else:
            answer = AIMessage(
                "",
                tool_calls=[
                    {"name": "inbox_find", "args": {"query": "private-query"}, "id": "outer"}
                ],
            )
        return ChatResult(generations=[ChatGeneration(message=answer)])


def test_remote_agent_hot_reload_grant_and_revoke(tmp_path, monkeypatch):
    folder = tmp_path / "agents"
    folder.mkdir()
    default = Path(__file__).parents[1] / "agent_definitions" / "knowledge-agent.toml"
    (folder / default.name).write_bytes(default.read_bytes())
    (folder / "mail.toml").write_text(
        'name = "mail"\nversion = "1"\nruntime_type = "react"\nmodel = "offline"\n'
        'system_prompt = "查询邮件"\ntool_names = ["inbox_find"]\nskill_names = []\n'
        "managed = true\nshared = true\n",
        encoding="utf-8",
    )
    pool = FakePool()
    monkeypatch.setattr("mercury_agent.connectors.service.ConnectionManager", lambda **kw: pool)
    monkeypatch.setattr("mercury_agent.infra.runtime._create_chat_model", lambda *a: OfflineModel())
    options = settings(
        tmp_path,
        agent_definitions_dir=str(folder),
        connector_access_keys={"local-user": ADMIN},
        connector_vault_key=Fernet.generate_key().decode(),
        connector_remotes={"inbox": {"url": "https://example.com/mcp"}},
    )
    app = create_app(options)
    grant = {"user_id": "local-user", "enabled": True}
    with TestClient(app) as client:
        for route in ("/", "/connectors"):
            page = client.get(route).text
            assert "apiKeyInput" in page and ADMIN not in page
        assert client.get(URL).status_code == 401
        client.headers.update(HEADERS)
        assert client.post(URL + "/inbox/sync").status_code == 403
        assert client.put(URL + "/inbox/grant", json=grant).is_success
        assert client.post(URL + "/inbox/sync").status_code == 403
        assert client.put(URL + "/inbox/credential", json={"token": ADMIN}).status_code == 422
        assert client.put(URL + "/inbox/credential", json={"token": SECRET}).is_success
        assert client.post(URL + "/inbox/sync").is_success
        assert "mail" in client.get("/api/v1/agents").json()["agents"]
        body = {"agent_name": "mail", "message": "查邮件"}
        for path in ("chat", "chat/stream", "approval"):
            data = dict(body, user_id="other")
            if path == "approval":
                data = {
                    "user_id": "other",
                    "agent_name": "mail",
                    "thread_id": "x",
                    "interrupt_id": "xxx",
                    "decision": "approve",
                }
            assert client.post("/api/v1/agent/" + path, json=data).status_code == 403
        result = client.post("/api/v1/agent/chat", json=body, headers={"X-Request-ID": "run123"})
        assert result.json()["answer"] == "本轮完成"
        assert OfflineModel.seen[-1] == ["inbox_find"]
        assert pool.calls[-1][3]["headers"]["Authorization"] == f"Bearer {SECRET}"
        assert pool.calls[-1][4] == "find"
        status = client.get(URL)
        assert "private-query" not in status.text and SECRET not in status.text
        row = status.json()["calls"][0]
        assert row["request_id"] == "run123" and row["status"] == "completed"
        stream = client.post("/api/v1/agent/chat/stream", json=body)
        assert "turn_finished" in stream.text and len(pool.calls) == 2
        pool.tools = ["find", "create"]
        assert client.post(URL + "/inbox/sync").json()["tool_count"] == 2
        assert "inbox_create" in client.get("/api/v1/tools").text
        assert (
            "inbox_create"
            not in client.post(
                URL + "/preview", json={"agent_name": "mail", "query": "查询邮件"}
            ).text
        )
        pool.tools = ["create"]
        assert client.post(URL + "/inbox/sync").status_code == 502
        assert "inbox_find" in client.get("/api/v1/tools").text
        pool.error = True
        assert client.post(URL + "/inbox/sync").json()["error"]["code"] == "timeout"
        user = client.post(
            "/api/v1/users", json={"username": "other", "display_name": "另一个账号"}
        ).json()["id"]
    db = tmp_path / "main.connectors.sqlite3"
    assert SECRET.encode() not in db.read_bytes()
    assert b"private-query" not in db.read_bytes()
    options = settings(
        tmp_path,
        agent_definitions_dir=str(folder),
        connector_access_keys={"local-user": ADMIN, user: KEY},
        connector_vault_key=options.connector_vault_key,
        connector_remotes=options.connector_remotes,
    )
    with TestClient(create_app(options)) as client:
        client.headers.update(HEADERS)
        item = next(i for i in client.get(URL).json()["items"] if i["name"] == "inbox")
        assert item["last_error"] == "timeout" and item["tool_count"] == 2 and item["authorized"]
        assert client.put(URL + "/inbox/grant", json=dict(grant, user_id=user)).is_success
        assert client.put(URL + "/inbox/grant", json=dict(grant, enabled=False)).is_success
        assert ("inbox", "local-user") in pool.invalidated
        client.headers.update({"Authorization": f"Bearer {KEY}"})
        assert client.get(URL + "?user_id=local-user").status_code == 403
        assert client.put(URL + "/inbox/grant", json=grant).status_code == 403
        assert client.post(URL + "/inbox/sync").status_code == 403
        assert client.get("/api/v1/conversations").status_code == 403
        assert client.get(URL).json()["items"][0]["authorized"] is False
        assert client.post("/api/v1/agent/chat", json={**body, "user_id": user}).is_success
        assert len(pool.calls) == 2
        assert client.put(URL + "/inbox/credential", json={"token": "other-token"}).is_success
        assert client.post("/api/v1/agent/chat", json={**body, "user_id": user}).is_success
        assert len(pool.calls) == 3 and pool.calls[-1][1] == user
        assert pool.calls[-1][3]["headers"]["Authorization"] == "Bearer other-token"
        assert client.delete("/api/v1/users/" + user, headers=HEADERS).is_success
        assert client.get(URL).status_code == 404
    with sqlite3.connect(db) as conn:
        assert not conn.execute("SELECT * FROM connector_credentials").fetchall()


async def test_background_sync_artifact_and_errors(tmp_path: Path):
    pool = FakePool()
    settings = ConnectorSettings(
        connector_sync_servers=["weather"],
        connector_sync_seconds=1,
    )
    async with ConnectorService(
        settings, tmp_path / "test.db", {"weather": {"command": "fake"}}, pool=pool
    ) as service:
        assert not pool.synced.is_set()
        await asyncio.wait_for(pool.synced.wait(), 3)
        spec = service.registry.tools["weather_find"]
        proxy = service.proxy(spec)
        call = {"type": "tool_call", "id": "outer", "name": spec.name, "args": {"query": "example"}}
        with as_user("local-user"):
            bad = await proxy.ainvoke({**call, "args": {"query": 100}})
            assert bad.status == "error" and not pool.calls
            result = await proxy.ainvoke(call)
            assert result.artifact == {"matches": 2} and result.tool_call_id == "outer"
            await service.set_grant("weather", "local-user", False)
            assert (await proxy.ainvoke(call)).status == "error"
        with as_user("another"):
            assert (await proxy.ainvoke(call)).status == "error"
        assert len(pool.calls) == 1
        with pytest.raises(CredentialError):
            await service.sync("weather", "another")


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com",
        "https://name:password@example.com",
        "https://example.com/?token=x",
    ],
)
def test_no_dynamic_urls_or_weak_credentials(url):
    with pytest.raises(ValidationError):
        ConnectorSettings(
            connector_remotes={"inbox": {"url": url}},
            connector_access_keys={"local-user": ADMIN},
            connector_vault_key=Fernet.generate_key(),
        )
    with pytest.raises(ValidationError):
        ConnectorSettings(connector_access_keys={"alice": ADMIN, "bob": ADMIN})


def test_deepagents_end_to_end_selection(tmp_path, monkeypatch):
    monkeypatch.setattr(OfflineModel, "call_tool", False)
    monkeypatch.setattr("mercury_agent.infra.runtime._create_chat_model", lambda *a: OfflineModel())
    app = create_app(settings(tmp_path, connector_top_k=3))
    with TestClient(app) as client:
        body = {"agent_name": "connector-demo", "message": "北京明天的天气预报"}
        response = client.post("/api/v1/agent/chat", json=body)
        assert response.json()["answer"] == "本轮完成"
        visible = OfflineModel.seen[-1]
        assert "weather_get_forecast" in visible and len(visible) <= 3
        assert client.put(
            URL + "/weather/grant", json={"user_id": "local-user", "enabled": False}
        ).is_success
        before = len(OfflineModel.seen)
        response = client.post("/api/v1/agent/chat/stream", json=body)
        assert "turn_finished" in response.text
        assert all("weather_get_forecast" not in row for row in OfflineModel.seen[before:])
        assert client.get(URL).json()["pool"]["opened"] == 0
