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
            assert "loginUsername" not in client.get("/connectors").text
            assert URL in client.get("/openapi.json").json()["paths"]
            assert "connector-demo" in client.get("/api/v1/agents").json()["agents"]
            info = client.get(URL).json()
            assert sum(i["tool_count"] for i in info["items"]) == (38 if key else 37)
            assert {i["name"]: i["transport"] for i in info["items"]} == {
                "weather": "http",
                "local_filesystem": "stdio",
                **({"volcengine_search": "http"} if key else {}),
            }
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
        if (
            not self.call_tool
            or isinstance(messages[-1], ToolMessage)
            and messages[-1].name != "search_tools"
        ):
            answer = AIMessage("本轮完成")
        elif not isinstance(messages[-1], ToolMessage):
            answer = AIMessage(
                "",
                tool_calls=[
                    {"name": "search_tools", "args": {"query": "inbox_find"}, "id": "find"}
                ],
            )
        else:
            answer = AIMessage(
                "",
                tool_calls=[
                    {"name": "inbox_find", "args": {"query": "private-query"}, "id": "outer"}
                ],
            )
        return ChatResult(generations=[ChatGeneration(message=answer)])


def test_remote_agent_hot_reload_personal_credentials_and_revoke(tmp_path, monkeypatch):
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
            assert 'id="loginUsername"' in page and 'id="loginPassword"' in page
            assert "apiKeyInput" not in page and ADMIN not in page
        assert client.get(URL).status_code == 401
        client.headers.update(HEADERS)
        assert client.post(URL + "/inbox/sync").status_code == 403
        assert client.put(URL + "/inbox/grant", json=grant).status_code == 404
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
        assert OfflineModel.seen[-3] == ["search_tools"]
        assert set(OfflineModel.seen[-1]) == {"inbox_find", "search_tools"}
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
        assert client.delete(URL + "/inbox/credential").is_success
        assert ("inbox", "local-user") in pool.invalidated
        client.headers.update({"Authorization": f"Bearer {KEY}"})
        assert client.get(URL + "?user_id=local-user").status_code == 403
        assert client.put(URL + "/inbox/grant", json=grant).status_code == 404
        assert client.post(URL + "/inbox/sync").status_code == 403
        assert client.get("/api/v1/conversations").status_code == 403
        assert not next(i for i in client.get(URL).json()["items"] if i["name"] == "inbox")[
            "authorized"
        ]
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
        settings,
        tmp_path / "test.db",
        {
            "weather": {
                "url": "http://127.0.0.1:8765/weather",
                "transport": "streamable-http",
                "headers": {"Authorization": "Bearer testing"},
            }
        },
        pool=pool,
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
        with as_user("another"):
            assert (await proxy.ainvoke(call)).status == "success"
        assert (await proxy.ainvoke(call)).status == "error"
        assert [c[1] for c in pool.calls] == ["local-user", "another"]
        assert pool.calls[0][3] != pool.calls[1][3]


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
        assert visible == ["search_tools"]
        assert (
            client.put(
                URL + "/weather/grant", json={"user_id": "local-user", "enabled": False}
            ).status_code
            == 404
        )
        before = len(OfflineModel.seen)
        response = client.post("/api/v1/agent/chat/stream", json=body)
        assert "turn_finished" in response.text
        assert OfflineModel.seen[before:] == [["search_tools"]]
        assert client.get(URL).json()["pool"]["opened"] == 0


async def test_no_local_grant_even_after_restart_and_separate_workspaces(tmp_path):
    from mercury_agent.infra.mcp import mcp_server_config

    root = tmp_path / "original"
    from pydantic import SecretStr

    local = mcp_server_config(root, token=SecretStr("x" * 40))["mcpServers"]
    db = tmp_path / "conn.sqlite3"
    async with ConnectorService(ConnectorSettings(), db, local) as service:
        with service.registry.db() as conn:
            conn.execute(
                "INSERT INTO connector_grants(server,user_id,enabled,source_id) VALUES (?,?,?,?)",
                ("weather", "alice", 0, service.registry.ids["weather"]),
            )
    async with ConnectorService(ConnectorSettings(), db, local) as service:
        assert service.allowed("alice", "weather_get_forecast")
        assert service.allowed("alice", "local_filesystem_read_text_file")
        files, homes = [], []
        for user in ["alice", "../bob"]:
            _, fs = await service._connection("local_filesystem", user)
            _, weather = await service._connection("weather", user)
            files.append(Path(fs["args"][-1]))
            homes.append(weather["headers"]["X-Mercury-User"])
            assert weather["headers"]["X-Mercury-Workspace"] == "_default"
        assert len(set(files)) == len(set(homes)) == 2
        assert all(p.is_dir() and p.is_relative_to(tmp_path / "connector-users") for p in files)
        assert local["local_filesystem"]["args"][-1] == str(root)
        assert "X-Mercury-User" not in local["weather"]["headers"]


def test_connector_draft_and_published_tool_plan(tmp_path):
    folder = tmp_path / "defs"
    folder.mkdir()
    for name in ("knowledge-agent", "web-search-agent"):
        src = Path(__file__).parents[1] / "agent_definitions" / (name + ".toml")
        (folder / src.name).write_bytes(src.read_bytes())
    cfg = settings(
        tmp_path,
        agent_definitions_dir=str(folder),
        volcengine_search_api_key="offline",
        connector_top_k=2,
    )
    web = "volcengine_search_web_search"
    weather = "weather_get_forecast"
    names = [web, weather, "count_words"]
    with TestClient(create_app(cfg)) as client:

        def plan(**kwargs):
            response = client.post(URL + "/preview", json=kwargs)
            assert response.status_code == 200, response.text
            return response.json()

        research = plan(agent_name="web-search-agent", query="天气预报", tool_names=names)
        assert research["initial"] == ["search_web"]
        assert research["later"] == ["read_source"]
        assert not research["items"]
        assert client.get(URL).json()["limits"]["top_k"] == 2
        draft = plan(tool_names=[*names, "bogus"], query=weather)
        assert draft["initial"] == [web, "search_tools"]
        assert set(draft["after"]) == {weather, web, "search_tools"}
        assert draft["missing"] == ["bogus"]
        assert draft["after_chars"] > draft["initial_chars"]
        assert set(draft["deferred"]) == {weather, "count_words"}
        trial = plan(tool_names=names, private_knowledge=True)
        assert "query_agent_library" in trial["initial"]
        assert not (folder / "demo-agent.toml").exists()
        body = dict(
            name="demo-agent",
            tool_names=names,
            skill_names=[],
            version="1.0.0",
            model="offline",
            runtime_type="deepagents",
            memory_mode="off",
            private_knowledge=True,
            system_prompt="测试",
            approval_required_tools=[weather],
        )
        published = client.post("/api/v1/agents", json=body)
        assert published.status_code == 201, published.text
        initial = plan(agent_name="demo-agent")
        assert set(initial["initial"]) == {web, "query_agent_library", "search_tools"}
        trial = plan(agent_name="demo-agent", tool_names=["count_words"], query="count_words")
        assert set(trial["after"]) == {"query_agent_library", "count_words", "search_tools"}
        assert plan(agent_name="demo-agent") == initial
        assert trial["initial"] != initial["initial"]
        saved = published.json()
        edit = dict(
            original=saved,
            model=saved["model"],
            system_prompt=saved["system_prompt"],
            skill_names=[],
            tool_names=[web],
            approval_required_tools=[],
            knowledge_delegate=saved["knowledge_delegate"],
        )
        response = client.put("/api/v1/agents/demo-agent", json=edit)
        assert response.status_code == 200, response.text
        assert response.json()["private_knowledge"]
        assert response.json()["approval_required_tools"] == []
        assert not plan(agent_name="demo-agent")["deferred"]
        assert client.put("/api/v1/agents/demo-agent", json=edit).status_code == 409
        assert client.get(URL).json()["pool"]["opened"] == 0
        assert client.post(URL + "/preview", json={"query": "a" * 161}).status_code == 422


def test_workspace_mcp_register_restart_and_remove(tmp_path, monkeypatch):
    pool = FakePool()
    monkeypatch.setattr("mercury_agent.connectors.service.ConnectionManager", lambda **kw: pool)
    with TestClient(
        create_app(settings(tmp_path, connector_access_keys={"local-user": ADMIN})), headers=HEADERS
    ) as client:
        user = client.post(
            "/api/v1/users", json={"username": "other", "display_name": "测试成员"}
        ).json()["id"]
    opts = settings(
        tmp_path,
        connector_access_keys={"local-user": ADMIN, user: KEY},
        connector_vault_key=Fernet.generate_key().decode(),
    )
    path = URL + "/servers"
    data = dict(name="inbox", url="https://tools.example.com/mcp", token=SECRET)
    guest = {"Authorization": f"Bearer {KEY}"}
    with TestClient(create_app(opts)) as client:
        assert client.post(path, json=data).status_code == 401
        client.headers.update(HEADERS)
        assert client.post(path, headers=guest, json=data).status_code == 403
        for extra in [
            {"name": "weather"},
            {"command": "npx"},
            {"url": "http://127.0.0.1/"},
            {"url": "https://127.0.0.1/mcp"},
            {"url": data["url"] + "?token=" + SECRET},
            {"token": ADMIN},
            {"token": "bad token"},
        ]:
            r = client.post(path, json=data | extra)
            assert r.status_code in {409, 422} and SECRET not in r.text
        assert not pool.synced.is_set()
        pool.error = True
        assert client.post(path, json=data).status_code == 502
        assert not any(i["name"] == "inbox" for i in client.get(URL).json()["items"])
        pool.error = False
        r = client.post(path, json=data)
        assert r.status_code == 201 and r.json()["tools"] == ["inbox_find"]
        assert SECRET not in r.text and SECRET not in client.get(URL).text
        assert client.post(path, json=data).status_code == 409
        assert "inbox_find" in client.get("/api/v1/tools").text
        assert not next(
            i for i in client.get(URL, headers=guest).json()["items"] if i["name"] == "inbox"
        )["authorized"]
        assert client.delete(path + "/inbox", headers=guest).status_code == 403
    pool.synced.clear()
    with TestClient(create_app(opts), headers=HEADERS) as client:
        item = next(i for i in client.get(URL).json()["items"] if i["name"] == "inbox")
        assert item["managed"] and item["authorized"] and item["host"] == "tools.example.com"
        assert not pool.synced.is_set()
        assert client.post(URL + "/inbox/sync").is_success
        assert client.delete(path + "/inbox").is_success
        assert "inbox_find" not in client.get("/api/v1/tools").text
        assert client.delete(path + "/weather").status_code == 404
        assert client.post(path, json={"name": "inbox", "url": data["url"]}).is_success
        assert client.put(URL + "/inbox/credential", json={"token": SECRET}).status_code == 409
        assert next(
            i for i in client.get(URL, headers=guest).json()["items"] if i["name"] == "inbox"
        )["authorized"]
        preview = client.post(
            URL + "/preview", json={"tool_names": ["inbox_find"], "query": "inbox_find"}
        ).json()
        assert preview["initial"] == ["search_tools"] and "inbox_find" in preview["after"]
    with sqlite3.connect(tmp_path / "main.connectors.sqlite3") as db:
        assert not db.execute("SELECT * FROM connector_credentials").fetchall()


async def test_public_mcp_revalidates_address_and_keeps_tls_host(monkeypatch):
    import httpx2

    from mercury_agent.connectors.remote_http import public_transport

    host = "tools.example.com"
    url = f"https://{host}/mcp"
    addresses = ["8.8.8.8"]

    async def resolve(*a, **kw):
        return [(None, None, None, None, (ip, 443)) for ip in addresses]

    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", resolve)
    transport = public_transport(dict(url=url, headers={}))
    async with transport.httpx_client_factory(follow_redirects=True) as client:
        assert not client.follow_redirects
        pin = client.event_hooks["request"][0]
        request = httpx2.Request("POST", url)
        await pin(request)
        assert request.url.host == "8.8.8.8" and request.headers["host"] == host
        assert request.extensions["sni_hostname"] == host
        for bad in ["10.0.0.1", "127.0.0.1", "169.254.169.254", "::1", "::ffff:127.0.0.1"]:
            addresses[:] = ["8.8.8.8", bad]
            with pytest.raises(ConnectorError):
                await pin(httpx2.Request("POST", url))
        with pytest.raises(ConnectorError):
            await pin(httpx2.Request("POST", "https://other.example.com/mcp"))


@pytest.mark.parametrize("delivery", [None, "query", "x-api-key", "bearer"])
async def test_public_adapter_real_protocol(tmp_path, monkeypatch, delivery, caplog):
    """真实 initialize、tools/list 与 tools/call。只替换网络层。"""
    import httpx2
    from fastmcp import FastMCP

    from mercury_agent.connectors.config import WorkspaceEndpoint

    server = FastMCP("workspace")

    @server.tool()
    def echo(n: int) -> dict:
        return {"n": n}

    app = server.http_app(path="/mcp", json_response=True, stateless_http=True)
    requests = []
    caplog.set_level("INFO", logger="httpx2")

    async def public_ip(host):
        assert host == "docs.example.org"
        return "8.8.8.8"

    async def send(self, request):
        requests.append(request.url.host)
        assert request.url.host == "8.8.8.8"
        assert request.headers["host"] == request.extensions["sni_hostname"] == "docs.example.org"
        if delivery == "query":
            assert (
                request.url.params.get("key") == SECRET and "authorization" not in request.headers
            )
        elif delivery == "x-api-key":
            assert (
                request.headers.get("x-api-key") == SECRET
                and "authorization" not in request.headers
            )
        else:
            assert request.headers.get("authorization") == "Bearer " + SECRET
        return await httpx2.ASGITransport(app=app).handle_async_request(request)

    monkeypatch.setattr("mercury_agent.connectors.remote_http.public_ip", public_ip)
    monkeypatch.setattr(httpx2.AsyncHTTPTransport, "handle_async_request", send)
    settings = ConnectorSettings(
        connector_access_keys={"alice": ADMIN, "other": KEY},
        connector_vault_key=Fernet.generate_key(),
    )
    path = tmp_path / "local.sqlite3"
    async with app.router.lifespan_context(app):
        with as_user("alice"):
            async with ConnectorService(settings, path, {}) as svc:
                endpoint = WorkspaceEndpoint(
                    url="https://docs.example.org/mcp",
                    bearer=delivery is None,
                    application=delivery,
                )
                catalog = await svc.register_endpoint("docs", "alice", endpoint, SECRET)
                assert catalog.tools[0].name == "docs_echo"
                assert svc.allowed("alice", "docs_echo")
                assert svc.allowed("other", "docs_echo") == bool(delivery)
                result = await svc._invoke(catalog.tools[0], {"n": 17})
                assert result[1]["structured_content"] == {"n": 17}
                assert len(requests) >= 5
        if delivery:
            with as_user("other"):
                async with ConnectorService(settings, path, {}) as svc:
                    assert not svc.vault.bindings()
                    await svc.remove_user("alice")
                    result = await svc._invoke(svc.registry.tools["docs_echo"], {"n": 7})
                    assert result[1]["structured_content"] == {"n": 7}
                    assert SECRET not in caplog.text
        assert SECRET.encode() not in path.read_bytes()


def test_workspace_mcp_agent_binding_prevents_removal(tmp_path, monkeypatch):
    folder = tmp_path / "agents"
    folder.mkdir()
    default = Path(__file__).parents[1] / "agent_definitions" / "knowledge-agent.toml"
    (folder / default.name).write_bytes(default.read_bytes())
    pool = FakePool()
    monkeypatch.setattr("mercury_agent.connectors.service.ConnectionManager", lambda **kw: pool)
    monkeypatch.setattr("mercury_agent.infra.runtime._create_chat_model", lambda *a: OfflineModel())
    opts = settings(
        tmp_path, agent_definitions_dir=str(folder), connector_access_keys={"local-user": ADMIN}
    )
    with TestClient(create_app(opts), headers=HEADERS) as client:
        path = URL + "/servers"
        data = {"name": "inbox", "url": "https://tools.example.com/mcp"}
        assert client.post(path, json=data).is_success
        body = dict(
            name="mail-agent",
            tool_names=["inbox_find"],
            skill_names=[],
            version="1.0.0",
            model="offline",
            runtime_type="deepagents",
            memory_mode="off",
            system_prompt="查邮件",
        )
        result = client.post("/api/v1/agents", json=body)
        assert result.status_code == 201, result.text
        assert client.delete(path + "/inbox").status_code == 409
        assert "inbox_find" in client.get("/api/v1/tools").text


def test_amap_app_key_scope_rotation_and_cleanup(tmp_path, monkeypatch):
    pool = FakePool()
    monkeypatch.setattr("mercury_agent.connectors.service.ConnectionManager", lambda **kw: pool)
    with TestClient(
        create_app(settings(tmp_path, connector_access_keys={"local-user": ADMIN})), headers=HEADERS
    ) as client:
        user = client.post(
            "/api/v1/users", json={"username": "other", "display_name": "other"}
        ).json()["id"]
    opts = settings(
        tmp_path,
        connector_access_keys={"local-user": ADMIN, user: KEY},
        connector_vault_key=Fernet.generate_key(),
    )
    guest = {"Authorization": f"Bearer {KEY}"}
    url = "https://mcp.amap.com/mcp"
    path = URL + "/servers"
    body = dict(name="amap", url=url)
    update = path + "/amap/app-key"
    with TestClient(create_app(opts), headers=HEADERS) as client:
        for bad in [{}, {"token": SECRET}, {"app_key": SECRET, "delivery": "bearer"}]:
            r = client.post(path, json=body | bad)
            assert r.status_code == 422 and r.json()["error"]["code"] == "amap_key_required"
        assert not pool.synced.is_set()
        result = client.post(path, json=body | {"app_key": SECRET})
        assert result.status_code == 201 and SECRET not in result.text
        view = client.get(URL, headers=guest)
        assert SECRET not in view.text
        item = next(i for i in view.json()["items"] if i["name"] == "amap")
        assert (item["auth"], item["delivery"], item["authorized"]) == (
            "application",
            "query",
            True,
        )
        assert (
            client.put(URL + "/amap/credential", json={"token": SECRET}, headers=guest).status_code
            == 409
        )
        assert client.delete(URL + "/amap/credential", headers=guest).status_code == 409
        assert client.put(update, json={"app_key": "new"}, headers=guest).status_code == 403
        pool.error = True
        assert client.put(update, json={"app_key": "new"}).status_code == 502
        vault = client.app.state.connectors.vault
        assert vault.app_key("amap", "", url, "query")[0] == SECRET
        pool.error = False
        assert client.put(update, json={"app_key": "new-key"}).is_success
        assert vault.app_key("amap", "", url, "query")[0] == "new-key"
        assert client.delete(path + "/amap").is_success
    with sqlite3.connect(tmp_path / "main.connectors.sqlite3") as db:
        assert not db.execute("SELECT * FROM connector_app_keys").fetchall()


async def test_amap_http_200_error_is_not_a_success(tmp_path, monkeypatch, caplog):
    import httpx2

    from mercury_agent.connectors.config import WorkspaceEndpoint
    from mercury_agent.connectors.credentials import CredentialError

    async def ip(host):
        assert host == "mcp.amap.com"
        return "8.8.8.8"

    async def send(self, request):
        assert request.url.params["key"] == SECRET
        assert "authorization" not in request.headers
        return httpx2.Response(
            200, json={"status": "0", "info": "INVALID_USER_KEY", "infocode": "10001"}
        )

    caplog.set_level("INFO", logger="httpx2")
    monkeypatch.setattr("mercury_agent.connectors.remote_http.public_ip", ip)
    monkeypatch.setattr(httpx2.AsyncHTTPTransport, "handle_async_request", send)
    opts = ConnectorSettings(
        connector_access_keys={"alice": ADMIN}, connector_vault_key=Fernet.generate_key()
    )
    ep = WorkspaceEndpoint(url="https://mcp.amap.com/mcp", bearer=False, application="query")
    async with ConnectorService(opts, tmp_path / "test.sqlite3", {}) as svc:
        with pytest.raises(CredentialError) as error:
            await svc.register_endpoint("amap", "alice", ep, SECRET)
        assert error.value.code == "amap_key_invalid"
        assert not svc.registry.endpoints and SECRET not in caplog.text
