"""跑真实 LangGraph 中断、checkpoint 恢复与连接器，替换远程模型和 CLI。"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from mercury_agent.connectors.feishu_cli import FeishuCLI, FeishuStatus
from mercury_agent.connectors.feishu_login import FeishuLogin
from mercury_agent.core.config import Settings
from mercury_agent.main import create_app

API = "/api/v1/agent"
FS = "/api/v1/connectors/feishu"
AGENT = "feishu-assistant"
OWNER = "local-user"
ACTION = "feishu_chat_search"
SHEETS = "feishu_spreadsheet_read"
SCOPE = "im:chat:read"
READ = "sheets:spreadsheet:read"
ACCOUNT = "a" * 64
HELP = "feishu_cli_help"
EXECUTE = "feishu_cli_execute"


@pytest.fixture
def demo(tmp_path, monkeypatch):
    env = SimpleNamespace(
        scopes={READ},
        account=ACCOUNT,
        requests=[],
        calls=[],
        help=[],
        tool=HELP,
        state="pending",
        visible=[],
        domain=False,
        params=None,
    )

    class ScriptedModel(BaseChatModel):
        @property
        def _llm_type(self):
            return "offline"

        def bind_tools(self, tools, **kwargs):
            env.visible.append({t.name if hasattr(t, "name") else t["name"] for t in tools})
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            last = messages[-1]
            if isinstance(last, ToolMessage) and last.tool_call_id != "domain":
                response = AIMessage("已停止" if last.status == "error" else "已继续")
            else:
                args = {"path": "im +chat-search"}
                if env.tool == EXECUTE:
                    args["params"] = {"query": "不应出现在授权卡里的原文"}
                if env.params is not None:
                    args = env.params
                if env.domain and not isinstance(last, ToolMessage):
                    call = {"name": HELP, "id": "domain", "args": {"path": "im"}}
                else:
                    if env.domain:
                        assert "可申请" in last.text and "im +chat-search" in last.text
                    call = {"name": env.tool, "args": args, "id": "lookup"}
                response = AIMessage("", tool_calls=[call])
            return ChatResult(generations=[ChatGeneration(message=response)])

    async def status(self):
        return FeishuStatus("ready", env.account, frozenset(env.scopes))

    async def app(self, *, account):
        return frozenset({READ, SCOPE})

    async def help_text(self, path):
        env.help.append(path)
        return "Risk: read\nUsage:\n  lark-cli im +chat-search [flags]\n  --query string keyword"

    async def invoke(self, name, args, *, account):
        env.calls.append(name)
        return "查询完成"

    async def start(self, scopes):
        env.requests.append(scopes)
        return {"verification_url": "https://accounts.feishu.cn/demo", "expires_in": 60}

    async def check(self):
        return env.state

    async def forbid(*args, **kwargs):
        pytest.fail("不能启动真实 CLI")

    monkeypatch.setattr(FeishuCLI, "status", status)
    monkeypatch.setattr(FeishuCLI, "application_scopes", app)
    monkeypatch.setattr(FeishuCLI, "command_help", help_text)
    monkeypatch.setattr(FeishuCLI, "invoke", invoke)
    monkeypatch.setattr(FeishuCLI, "_start", forbid)
    monkeypatch.setattr(FeishuLogin, "start", start)
    monkeypatch.setattr(FeishuLogin, "check", check)
    for module in ("mercury_agent.infra.runtime", "mercury_agent.main"):
        monkeypatch.setattr(module + "._create_chat_model", lambda *a: ScriptedModel())
    directory = tmp_path / "agents"
    directory.mkdir()
    default = Path(__file__).parents[1] / "agent_definitions/knowledge-agent.toml"
    (directory / default.name).write_text(default.read_text())
    base = (Path(__file__).parents[1] / "agent_definitions/feishu-assistant.toml").read_text()
    (directory / "feishu-assistant.toml").write_text(base)
    (directory / "old.toml").write_text(
        base.replace('name = "feishu-assistant"', 'name = "old"').replace(
            '["feishu_cli_help", "feishu_cli_execute"]', '["feishu_chat_search"]'
        )
        + '\napproval_required_tools = ["feishu_chat_search"]\n'
    )
    settings = Settings(
        agent_definitions_dir=str(directory),
        _env_file=None,
        openai_api_key="offline",
        memory_enabled=False,
        connector_use_ark=False,
        connector_sync_servers=(),
        sqlite_db_path=str(tmp_path / "main.sqlite3"),
        mcp_filesystem_root=str(tmp_path / "files"),
    )
    with TestClient(create_app(settings)) as client:
        env.client = client
        yield env


def ask(env, *, stream=False):
    client = env.client
    result = client.post(
        API + ("/chat/stream" if stream else "/chat"),
        json={"agent_name": AGENT, "message": "帮我在飞书搜群"},
    )
    assert result.is_success, result.text
    if stream:
        events = [
            json.loads(line[5:]) for line in result.text.splitlines() if line.startswith("data:")
        ]
        assert events[-1]["type"] == "turn_waiting_approval"
        approval = next(e for e in events if e["type"] == "approval_required")["data"]["approvals"][
            0
        ]
        thread = events[0]["thread_id"]
    else:
        assert result.json()["status"] == "waiting_approval", result.text
        approval = result.json()["approval"]
        thread = result.json()["thread_id"]
    params = {"thread_id": thread, "agent_name": AGENT}
    assert client.get(API + "/pending-approval", params=params).json()["approval"] == approval
    request = approval["request"]
    assert request["type"] == "feishu_authorization" and request["name"] == ACTION
    assert request["scopes"] == [SCOPE]
    assert "原文" not in str(request) and "verification_url" not in str(request)
    assert not env.calls and not env.help and not env.requests
    assert {HELP, EXECUTE} <= env.visible[0]
    return {**params, "interrupt_id": approval["interrupt_id"], "decision": "approve"}


def item(client):
    items = client.get("/api/v1/connectors").json()["items"]
    return next(i for i in items if i["name"] == "feishu")


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("tool", [HELP, EXECUTE])
def test_pending_grant_is_verified_before_resume(demo, stream, tool):
    client = demo.client
    demo.tool = tool
    demo.domain = tool == HELP
    selected = [SHEETS, "feishu_calendar_search"]
    assert client.put(
        FS + "/grant", json={"user_id": OWNER, "enabled": True, "actions": selected}
    ).is_success
    body = ask(demo, stream=stream)
    for action in (None, "feishu_chat_list", ACTION):
        response = client.post(API + "/approval", json={**body, "feishu_action": action})
        assert response.status_code == 409
    assert not demo.calls and not demo.help
    assert client.post(
        FS + "/authorize", json={"actions": [ACTION], "incremental": True}
    ).is_success
    assert demo.requests == [{READ, SCOPE}]
    assert client.post(FS + "/authorize/check").json()["state"] == "pending"
    demo.scopes.add(SCOPE)
    demo.state = "completed"
    assert client.post(FS + "/authorize/check").json()["state"] == "completed"
    assert ACTION not in item(client)["selected_actions"]
    body["feishu_action"] = ACTION
    response = client.post(API + "/approval", json=body)
    assert response.is_success, response.text
    assert response.json()["answer"] == "已继续", response.text
    assert set(item(client)["selected_actions"]) == {*selected, ACTION}
    assert set(item(client)["available_actions"]) == {SHEETS, ACTION}
    assert client.post(API + "/approval", json=body).status_code == 404
    assert demo.calls == (["chat_search"] if tool == EXECUTE else [])
    assert demo.help == (["im +chat-search"] if tool == HELP else [])


def test_unbound_can_decline_without_starting_login_or_saving_actions(demo):
    body = ask(demo)
    response = demo.client.post(API + "/approval", json={**body, "decision": "reject"})
    assert response.json()["answer"] == "已停止"
    assert not demo.calls and not demo.requests and not demo.help
    assert not item(demo.client)["granted"]


def test_original_tool_review_then_feishu_review_are_both_honored(demo):
    demo.tool = ACTION
    demo.params = {"query": "产品组"}
    demo.scopes.add(SCOPE)
    client = demo.client
    result = client.post(API + "/chat", json={"agent_name": "old", "message": "飞书搜群"}).json()
    assert result["status"] == "waiting_approval"
    assert result["approval"]["request"]["type"] == "tool_approval"
    body = {
        "agent_name": "old",
        "thread_id": result["thread_id"],
        "decision": "approve",
        "interrupt_id": result["approval"]["interrupt_id"],
    }
    result = client.post(API + "/approval", json=body).json()
    assert result["status"] == "waiting_approval", result
    request = result["approval"]["request"]
    assert request["type"] == "feishu_authorization" and request["name"] == ACTION
    assert not demo.calls
    body.update(interrupt_id=result["approval"]["interrupt_id"], feishu_action=ACTION)
    response = client.post(API + "/approval", json=body)
    assert response.json()["answer"] == "已继续", response.text
    assert demo.calls == ["chat_search"]
    assert item(client)["selected_actions"] == [ACTION]


def test_denied_or_changed_account_does_not_gain_new_permissions(demo):
    client = demo.client
    assert client.put(
        FS + "/grant", json={"user_id": OWNER, "enabled": True, "actions": [SHEETS]}
    ).is_success
    body = ask(demo)
    demo.account = "c" * 64
    demo.scopes.add(SCOPE)
    response = client.post(API + "/approval", json={**body, "feishu_action": ACTION})
    assert response.json()["error"]["code"] == "account_changed"
    assert item(client)["selected_actions"] == [SHEETS]
    assert not demo.calls and not demo.help


def test_multi_mode_help_never_asks_for_document_body_by_default(demo):
    demo.params = {"path": "docs +fetch"}
    result = demo.client.post(API + "/chat", json={"agent_name": AGENT, "message": "查询文档大纲"})
    assert result.json()["status"] == "completed"
    assert not demo.requests and not demo.calls and not demo.help
    assert not item(demo.client)["granted"]
