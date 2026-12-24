"""飞书和天气连接器的授权边界：真实 HTTP、SQLite 和工具代理，外部调用全部替换。"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import ToolMessage

from mercury_agent.connectors.config import ConnectorSettings
from mercury_agent.connectors.context import as_user
from mercury_agent.connectors.credentials import CredentialError
from mercury_agent.connectors.feishu_cli import FeishuCLI, FeishuStatus
from mercury_agent.connectors.feishu_tools import TOOLS, build_args
from mercury_agent.connectors.pool import ConnectionManager, ConnectorError
from mercury_agent.connectors.service import ConnectorService
from mercury_agent.core.config import Settings
from mercury_agent.main import create_app

URL = "/api/v1/connectors"
OWNER = "local-user"
ACCOUNT = "a" * 64
GRANT = {"user_id": OWNER, "enabled": True}
ACTIONS = [f"feishu_{name}" for name in TOOLS]
CLI_GRANT = {**GRANT, "actions": ACTIONS}
ENTRIES = {"feishu_cli_help", "feishu_cli_execute"}
SCOPES = frozenset(
    {"sheets:spreadsheet.meta:read", "sheets:spreadsheet:read", "drive:drive.metadata:readonly"}
)
VISIBLE = {
    "feishu_spreadsheet_info",
    "feishu_spreadsheet_read",
    "feishu_document_meta",
    "feishu_spreadsheet_search",
    "feishu_spreadsheet_formulas",
    "feishu_spreadsheet_charts",
    "feishu_spreadsheet_filters",
}
PRIVATE = {
    "weather_save_location": {"alias": "私密地址", "location_query": "北京"},
    "weather_list_saved_locations": {},
    "weather_get_saved_location": {"alias": "私密地址"},
    "weather_remove_saved_location": {"alias": "私密地址"},
}


@pytest.fixture
def cli(monkeypatch):
    fake = SimpleNamespace(
        user=FeishuStatus("ready", ACCOUNT, SCOPES),
        checks=0,
        app_checks=0,
        app_scopes=SCOPES | {"search:docs:read"},
        calls=[],
        running=asyncio.Event(),
        block=False,
        cancelled=asyncio.Event(),
    )

    async def status(self):
        fake.checks += 1
        return fake.user

    async def application_scopes(self, *, account):
        assert account == ACCOUNT
        fake.app_checks += 1
        return fake.app_scopes

    async def invoke(self, name, arguments, *, account):
        if account != fake.user.account:
            raise ConnectorError("account_changed")
        build_args(name, arguments)
        fake.calls.append((name, arguments, account))
        fake.running.set()
        if fake.block:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                fake.cancelled.set()
                raise
        return "模拟飞书内部资料"

    async def forbid(*args, **kwargs):
        pytest.fail("本组测试不能运行真实 CLI 或建立 MCP 连接")

    monkeypatch.setattr(FeishuCLI, "status", status)
    monkeypatch.setattr(FeishuCLI, "application_scopes", application_scopes)
    monkeypatch.setattr(FeishuCLI, "invoke", invoke)
    monkeypatch.setattr(FeishuCLI, "_run", forbid)
    monkeypatch.setattr(ConnectionManager, "list_tools", forbid)
    monkeypatch.setattr(ConnectionManager, "invoke", forbid)
    return fake


def service(tmp_path):
    return ConnectorService(
        ConnectorSettings(),
        tmp_path / "grants.sqlite3",
        {"weather": {"command": "unused"}, "mind_map": {"command": "unused"}},
    )


async def call(proxy, args):
    return await proxy.ainvoke(
        {"type": "tool_call", "id": "outer", "name": proxy.name, "args": args}
    )


def app(tmp_path, **options):
    return create_app(
        Settings(
            _env_file=None,
            openai_api_key="offline",
            memory_enabled=False,
            sqlite_db_path=str(tmp_path / "main.sqlite3"),
            mcp_filesystem_root=str(tmp_path / "files"),
            **options,
        )
    )


def item(client, name="feishu"):
    response = client.get(URL)
    assert response.is_success
    assert ACCOUNT not in response.text
    return next(i for i in response.json()["items"] if i["name"] == name)


async def test_cli_grant_restricts_scopes_user_and_audit(tmp_path, cli):
    async with service(tmp_path) as connectors:
        assert not cli.checks
        specs = connectors.registry.catalogs["feishu"].tools
        names = [spec.name for spec in specs]
        assert set(names) == ENTRIES
        assert set(connectors.legacy_feishu) == set(ACTIONS)
        assert not connectors.granted("feishu", OWNER)
        assert await connectors.preview(OWNER, names, "获取飞书云文档元数据") == []
        meta = connectors.proxy(connectors.legacy_feishu["feishu_document_meta"])
        search = connectors.proxy(connectors.legacy_feishu["feishu_document_search"])
        args = {"url": "https://example.feishu.cn/docx/PrivateExample"}
        with as_user(OWNER):
            assert (await call(meta, args)).status == "error"
            with pytest.raises(CredentialError):
                await connectors.set_grant("feishu", "other", True)
            await connectors.set_grant("feishu", OWNER, True, actions=ACTIONS)
            assert {name for name in ACTIONS if connectors.allowed(OWNER, name)} == VISIBLE
            assert {name for name in names if connectors.allowed(OWNER, name)} == ENTRIES
            hits = await connectors.preview(OWNER, names, "飞书电子表格指定区域和子表")
            assert {h["name"] for h in hits} == ENTRIES
            assert (await call(search, {"query": "内部"})).status == "error"
            assert (await call(meta, {**args, "command": "send"})).status == "error"
            assert not cli.calls
            result = await call(meta, args)
            assert result.status == "success" and result.tool_call_id == "outer"
            assert "模拟飞书内部资料" in result.content
            assert cli.calls == [("document_meta", args, ACCOUNT)]
            rows = connectors.registry.recent(OWNER)
            assert rows[0]["status"] == "completed"
            assert "PrivateExample" not in str(rows)
            assert ACCOUNT not in str(rows) and "模拟飞书内部资料" not in str(rows)
        with as_user("other"):
            assert await connectors.preview("other", names, "飞书文档") == []
            assert (await call(meta, args)).status == "error"
            with pytest.raises(CredentialError):
                await connectors.sync("feishu", "other")
        assert len(cli.calls) == 1


@pytest.mark.parametrize("state", ["missing", "unavailable", "login_required"])
async def test_unusable_cli_cannot_grant_or_sync(tmp_path, cli, state):
    cli.user = FeishuStatus(state)
    async with service(tmp_path) as connectors:
        with as_user(OWNER):
            with pytest.raises(CredentialError):
                await connectors.set_grant("feishu", OWNER, True, actions=ACTIONS)
            assert not connectors.authorized("feishu", OWNER)
            with pytest.raises(CredentialError):
                await connectors.sync("feishu", OWNER)
    assert not cli.calls


async def test_revoke_inflight_and_existing_tool_proxy(tmp_path, cli):
    cli.block = True
    async with service(tmp_path) as connectors:
        with as_user(OWNER):
            await connectors.set_grant("feishu", OWNER, True, actions=ACTIONS)
            proxy = connectors.proxy(connectors.registry.tools["feishu_cli_execute"])
            args = {"path": "sheets +workbook-info", "params": {"spreadsheet": "Token123"}}
            task = asyncio.create_task(call(proxy, args))
            await asyncio.wait_for(cli.running.wait(), 1)
            await asyncio.wait_for(connectors.set_grant("feishu", OWNER, False), 1)
            try:
                result = await asyncio.wait_for(task, 1)
            except asyncio.CancelledError:
                pass
            else:
                assert result.status == "error"
            assert cli.cancelled.is_set()
            cli.block = False
            assert (await call(proxy, args)).status == "error"
            assert len(cli.calls) == 1
            assert not connectors.authorized("feishu", OWNER)


def test_http_cli_grant_persists_and_requires_explicit_rebinding(tmp_path, cli):
    grant = f"{URL}/feishu/grant"
    sync = f"{URL}/feishu/sync"
    preview = {"agent_name": "feishu-assistant", "query": "查询飞书电子表格"}
    with TestClient(app(tmp_path)) as client:
        assert cli.checks == 0
        initial = item(client)
        assert initial["owner"] and initial["transport"] == initial["auth"] == "cli"
        assert not initial["granted"] and not initial["authorized"]
        assert client.post(f"{URL}/preview", json=preview).json()["items"] == []
        assert client.put(grant, json=CLI_GRANT).is_success
        assert client.post(sync).is_success
        ready = item(client)
        assert ready["granted"] and ready["authorized"]
        assert ready["cli_status"] == "ready"
        assert set(ready["available_actions"]) == VISIBLE
        assert set(ready["available_tools"]) == ENTRIES
        assert ready["action_count"] == len(TOOLS)
        assert ready["tool_count"] == 2
        hits = client.post(f"{URL}/preview", json=preview).json()["items"]
        assert {hit["name"] for hit in hits} == ENTRIES
        cli.user = FeishuStatus("ready", ACCOUNT, frozenset({"sheets:spreadsheet.meta:read"}))
        assert client.post(sync).is_success
        assert item(client)["available_tools"] == []
        cli.user = FeishuStatus("ready", ACCOUNT, SCOPES)
    with TestClient(app(tmp_path)) as client:
        restored = item(client)
        assert restored["authorized"] and set(restored["available_actions"]) == VISIBLE
        cli.user = FeishuStatus("ready", "b" * 64, SCOPES)
        changed = client.post(sync)
        assert changed.json()["error"]["code"] == "account_changed"
        assert "b" * 64 not in changed.text
        denied = item(client)
        assert denied["cli_status"] == "account_changed"
        assert not denied["authorized"] and not denied["available_tools"]
        assert client.put(grant, json=CLI_GRANT).json()["error"]["code"] == "account_changed"
        assert client.post(f"{URL}/preview", json=preview).json()["items"] == []
    with TestClient(app(tmp_path)) as client:
        assert not item(client)["authorized"]
        assert client.put(grant, json={**GRANT, "enabled": False}).is_success
        assert client.put(grant, json=CLI_GRANT).is_success
        assert item(client)["authorized"]
        assert client.put(grant, json={**GRANT, "enabled": False}).is_success
    with TestClient(app(tmp_path)) as client:
        assert not item(client)["granted"]
    assert not cli.calls


def test_http_cli_local_account_never_shared_even_with_another_admin(tmp_path, cli):
    owner_key = "dummy-owner-key-000000001"
    second_key = "dummy-other-key-000000002"
    owner = {"Authorization": f"Bearer {owner_key}"}
    second = {"Authorization": f"Bearer {second_key}"}
    grant = f"{URL}/feishu/grant"
    with TestClient(app(tmp_path, connector_access_keys={OWNER: owner_key})) as client:
        assert client.get(URL).status_code == 401
        client.headers.update(owner)
        other = client.post(
            "/api/v1/users", json={"username": "other", "display_name": "测试管理员"}
        ).json()["id"]
        assert client.put(grant, json={**GRANT, "user_id": other}).status_code == 403
        assert client.put(grant, json=CLI_GRANT).is_success
    with TestClient(
        app(
            tmp_path,
            connector_access_keys={OWNER: owner_key, other: second_key},
            connector_admins=(OWNER, other),
        )
    ) as client:
        client.headers.update(second)
        assert client.put(grant, json=CLI_GRANT).status_code == 403
        assert client.put(grant, json={**GRANT, "user_id": other}).status_code == 403
        assert client.post(f"{URL}/feishu/sync").status_code == 403
        preview = {"agent_name": "feishu-assistant", "query": "查询飞书文档", "user_id": OWNER}
        assert client.post(f"{URL}/preview", json=preview).status_code == 403
        assert all(
            i["name"] != "feishu" or not i["authorized"] for i in client.get(URL).json()["items"]
        )
        client.headers.update(owner)
        assert item(client)["authorized"]


async def test_weather_read_only_rejects_all_private_actions_and_survives_restart(tmp_path, cli):
    async with service(tmp_path) as connectors:
        with as_user(OWNER):
            for server in ("mind_map", "feishu"):
                with pytest.raises(CredentialError):
                    await connectors.set_grant(server, OWNER, True, read_only=True)
            assert all(connectors.allowed(OWNER, name) for name in PRIVATE)
            await connectors.set_grant("weather", OWNER, True, read_only=True)
            assert not any(connectors.allowed(OWNER, name) for name in PRIVATE)
            assert await connectors.preview(OWNER, list(PRIVATE), "保存地点") == []
    async with service(tmp_path) as connectors:
        with as_user(OWNER):
            assert not any(connectors.allowed(OWNER, name) for name in PRIVATE)
            for name, args in PRIVATE.items():
                proxy = connectors.proxy(connectors.registry.tools[name])
                assert (await call(proxy, args)).status == "error"
            forecast = connectors.proxy(connectors.registry.tools["weather_get_forecast"])
            invoke = AsyncMock(return_value=ToolMessage("晴", tool_call_id="inner"))
            connectors.pool.invoke = invoke
            assert (await call(forecast, {"location_name": "home"})).status == "error"
            assert (await call(forecast, {})).status == "error"
            invoke.assert_not_awaited()
            assert (await call(forecast, {"city_name": "Beijing"})).content == "晴"
            invoke.assert_awaited_once()
            await connectors.set_grant("weather", OWNER, True, read_only=False)
            assert all(connectors.allowed(OWNER, name) for name in PRIVATE)


def test_http_only_weather_accepts_read_only_grant(tmp_path, cli):
    body = {**GRANT, "read_only": True}
    with TestClient(app(tmp_path)) as client:
        for server in ("mind_map", "feishu"):
            rejected = client.put(f"{URL}/{server}/grant", json=body)
            assert rejected.status_code == 422
            assert rejected.json()["error"]["code"] == "invalid_scope"
        assert client.put(f"{URL}/weather/grant", json=body).is_success
        weather = item(client, "weather")
        assert weather["read_only"]
        allowed = client.app.state.connectors.allowed
        assert {name for name in weather["tools"] if not allowed(OWNER, name)} == set(PRIVATE)


def test_workspace_actor_cannot_manage_others_or_reuse_private_agent(tmp_path, cli):
    with TestClient(app(tmp_path)) as client:
        other = client.post(
            "/api/v1/users", json={"username": "reader", "display_name": "只读用户"}
        ).json()["id"]
        opts = {"actor_id": other}
        assert client.put(f"{URL}/feishu/grant", json=CLI_GRANT).is_success
        view = client.get(URL, params=opts).json()
        assert view["actor"] == other and not view["admin"]
        assert not any(i["name"] == "feishu" for i in view["items"])
        assert client.get(URL, params={**opts, "user_id": OWNER}).status_code == 403
        assert (
            client.put(
                f"{URL}/weather/grant", params=opts, json={**GRANT, "user_id": other}
            ).status_code
            == 403
        )
        preview = {"user_id": OWNER, "agent_name": "feishu-assistant", "query": "飞书"}
        assert client.post(f"{URL}/preview", params=opts, json=preview).status_code == 403
        assert (
            client.post(
                f"{URL}/preview", params=opts, json={**preview, "user_id": other}
            ).status_code
            == 404
        )
        assert "feishu_" not in client.get("/api/v1/tools", params={"user_id": other}).text
        grant = {**GRANT, "user_id": other, "read_only": True}
        assert client.put(f"{URL}/weather/grant", json=grant).is_success
        tools = client.get("/api/v1/tools", params={"user_id": other}).json()
        names = {t["name"] for t in tools}
        assert "weather_get_forecast" in names and not names.intersection(PRIVATE)
        assert not cli.calls


def test_feishu_activity_hides_private_links_and_content():
    from mercury_agent.application.activity import Activity

    activity = Activity()
    for event, data in (
        ("on_tool_start", {"input": {"spreadsheet": "private-link"}}),
        ("on_tool_end", {"output": "private-text"}),
    ):
        kind, message = activity.event(
            {"event": event, "run_id": "demo", "name": "feishu_spreadsheet_read", "data": data}
        )
        assert kind in {"tool_started", "tool_finished"} and "private-" not in str(message)


def test_feishu_diagnostic_distinguishes_app_and_user_permissions(tmp_path, cli):
    import tomllib
    from pathlib import Path

    from mercury_agent.connectors.feishu_tools import SCOPES as required

    path = Path(__file__).parents[1] / "agent_definitions/feishu-assistant.toml"
    definition = tomllib.loads(path.read_text(encoding="utf-8"))
    with TestClient(app(tmp_path)) as client:
        assert not item(client)["selected_actions"] and not item(client)["available_actions"]
        assert client.put(f"{URL}/feishu/grant", json=CLI_GRANT).is_success
        assert not item(client)["app_scopes_checked"] and not cli.app_checks
        assert client.post(f"{URL}/feishu/sync").is_success
        data = item(client)
        assert data["app_scopes_checked"] and cli.app_checks == 1
        details = {t["name"]: t for t in data["tool_details"]}
        assert len(details) == len(data["tool_details"]) == len(TOOLS) == 23
        assert list(details) == data["actions"]
        assert set(definition["tool_names"]) == set(data["tools"]) == ENTRIES
        assert definition["skill_names"] == ["feishu-cli"]
        assert set(details) == {f"feishu_{n}" for n in required} == {f"feishu_{n}" for n in TOOLS}
        assert set(data["available_actions"]) == VISIBLE
        assert details["feishu_document_search"]["missing_app_scopes"] == []
        assert details["feishu_document_search"]["missing_scopes"] == ["search:docs:read"]
        assert details["feishu_chat_search"]["missing_app_scopes"] == ["im:chat:read"]
        # 模拟用户授权尚未过期、应用已收回权限的情况。
        cli.app_scopes = frozenset()
        assert client.post(f"{URL}/feishu/sync").is_success
        assert item(client)["available_tools"] == []
        cli.app_scopes = None
        assert client.post(f"{URL}/feishu/sync").is_success
        assert not item(client)["app_scopes_checked"]
        assert client.put(f"{URL}/feishu/grant", json={**GRANT, "enabled": False}).is_success
        assert not item(client)["selected_actions"] and not item(client)["available_actions"]


@pytest.mark.parametrize(
    ("query", "needed"),
    [
        ("总结项目群最近的聊天记录", {"chat_search", "message_history"}),
        ("找下需求评审群的最新消息", {"chat_search", "message_history"}),
        ("帮我看看明天的会议有哪些人参加", {"calendar_agenda", "calendar_attendees"}),
        ("查看这个表的公式", {"spreadsheet_info", "spreadsheet_formulas"}),
        ("https://example.feishu.cn/wiki/TestDoc", {"wiki_node", "document_read"}),
    ],
)
async def test_preview_keeps_prerequisite_queries(tmp_path, cli, query, needed):
    from mercury_agent.connectors.feishu_tools import SCOPES as required

    cli.user = FeishuStatus("ready", ACCOUNT, frozenset().union(*required.values()))
    async with service(tmp_path) as connectors:
        await connectors.set_grant("feishu", OWNER, True, actions=ACTIONS)
        names = [f"feishu_{n}" for n in TOOLS]
        hits = await connectors.preview(OWNER, names, query)
        assert len(hits) <= connectors.settings.connector_top_k
        assert {f"feishu_{n}" for n in needed} <= {hit["name"] for hit in hits}


async def test_gateway_limits_discovery_and_execution_even_with_shared_scope(
    tmp_path, cli, monkeypatch
):
    """同用 sheets:spreadsheet:read 的操作也要单独授权，不能靠猜命令跳过。"""
    calls = []

    async def command_help(self, path):
        calls.append(path)
        if not path:
            return "  sheets Sheet tools\n  im Chat tools\n  auth Login"
        if path == "sheets":
            return "  +cells-get read\n  +cells-write update\n  +chart-list charts"
        return (
            "Risk: read\nUsage:\n  lark-cli sheets +cells-get [flags]\n --range range\n --as user"
        )

    monkeypatch.setattr(FeishuCLI, "command_help", command_help)
    async with service(tmp_path) as connectors:
        help_tool = connectors.proxy(connectors.registry.tools["feishu_cli_help"])
        execute = connectors.proxy(connectors.registry.tools["feishu_cli_execute"])
        old = connectors.proxy(connectors.legacy_feishu["feishu_spreadsheet_formulas"])
        path = "sheets +cells-get"
        params = {"spreadsheet": "Token123", "sheet_id": "sheetA", "range": "B3"}
        with as_user(OWNER):
            await connectors.set_grant("feishu", OWNER, True, actions=["feishu_spreadsheet_read"])
            root = await call(help_tool, {"path": ""})
            assert (
                "sheets" in root.content and "im" not in root.content and "auth" not in root.content
            )
            domain = await call(help_tool, {"path": "sheets"})
            assert (
                path in domain.content
                and "write" not in domain.content
                and "chart" not in domain.content
            )
            details = await call(help_tool, {"path": path})
            assert (
                "value" in details.content
                and "formula" not in details.content
                and "--as" not in details.content
            )
            for bad in [
                "im",
                "auth",
                "sheets +chart-list",
                "sheets +cells-write",
                "--help",
                "sheets; echo 1",
            ]:
                assert (await call(help_tool, {"path": bad})).status == "error"
                assert (await call(execute, {"path": bad, "params": {}})).status == "error"
            assert calls == ["", "sheets", path]
            assert (await call(old, params)).status == "error"
            for arg in [
                params,
                {**params, "mode": "formula"},
                {**params, "mode": "value", "extra": []},
                {**params, "mode": "value", "command": "send"},
            ]:
                assert (await call(execute, {"path": path, "params": arg})).status == "error"
            assert not cli.calls
            success = await call(execute, {"path": path, "params": {**params, "mode": "value"}})
            assert success.status == "success"
            assert cli.calls == [("spreadsheet_read", params, ACCOUNT)]
            rows = connectors.registry.recent(OWNER)
            assert rows[0]["tool"] == "feishu_spreadsheet_read"
            assert "Token123" not in str(rows)
            await connectors.set_grant("feishu", OWNER, True, actions=["feishu_document_meta"])
            assert (
                await call(execute, {"path": path, "params": {**params, "mode": "value"}})
            ).status == "error"
            assert len(cli.calls) == 1


async def test_old_grant_migrated_once_without_future_scope_expansion(tmp_path, cli):
    async with service(tmp_path) as connectors:
        connectors.registry.grant("feishu", OWNER, True, account=ACCOUNT)
    async with service(tmp_path) as connectors:
        await connectors.feishu.refresh(OWNER)
        assert connectors.feishu.selected == {name.removeprefix("feishu_") for name in VISIBLE}
    cli.user = FeishuStatus("ready", ACCOUNT, SCOPES | {"im:chat:read"})
    async with service(tmp_path) as connectors:
        await connectors.feishu.refresh(OWNER)
        assert not connectors.allowed(OWNER, "feishu_chat_search")
        assert connectors.allowed(OWNER, "feishu_document_meta")
