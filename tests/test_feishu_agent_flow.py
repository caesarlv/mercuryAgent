"""从 HTTP 入口跑 DeepAgents、真实 Skill 和飞书代理，只替换模型输出与 CLI 进程。"""

import json
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from mercury_agent.connectors.feishu_cli import FeishuCLI
from mercury_agent.connectors.feishu_tools import SCOPES
from mercury_agent.connectors.pool import ConnectionManager
from mercury_agent.core.config import Settings
from mercury_agent.main import create_app

SKILL = "/skills/feishu-cli/SKILL.md"
HELP = "feishu_cli_help"
EXECUTE = "feishu_cli_execute"
SEARCH = "im +chat-search"
HISTORY = "im +chat-messages-list"
HELP_TEXT = (
    "Risk: read\nUsage:\n  lark-cli im +chat-search [flags]\n"
    "Flags:\n      --query string  search keyword"
)
QUESTION = "搜索飞书群聊「研发周会」，读取最近的群聊历史消息，总结最新安排。"
GROUP = {"name": "研发周会", "chat_id": "oc_mock123"}
MESSAGE = {"message_id": "om_mock789", "msg_type": "text", "content": "周三下午三点验收"}


@pytest.mark.parametrize("stream", [False, True])
def test_deepagent_reads_skill_and_cli_help_before_searching_chat(tmp_path, monkeypatch, stream):
    calls = []
    help_requests = []
    results = []
    visible = []
    prompts = []

    async def command_help(self, path: str):
        help_requests.append(path)
        return HELP_TEXT

    async def fake_run(self, args):
        if args == ["auth", "status", "--json"]:
            return {
                "brand": "feishu",
                "appId": "cli_fixture",
                "identities": {
                    "user": {
                        "available": True,
                        "status": "ready",
                        "tokenStatus": "valid",
                        "openId": "ou_fixture",
                        "scope": " ".join(sorted(set().union(*SCOPES.values()))),
                    }
                },
            }
        calls.append(args)
        if args[:2] == ["im", "+chat-search"]:
            data = {"chats": [{**GROUP, "owner_id": "PRIVATE"}]}
        elif args[:2] == ["im", "+chat-messages-list"]:
            data = {"messages": [{**MESSAGE, "reactions": "PRIVATE"}]}
        else:
            pytest.fail(f"意外 CLI 操作 {args[:2]}")
        return {"ok": True, "identity": "user", "data": data}

    def call(tool, call_id, **arguments):
        return AIMessage("", tool_calls=[{"id": call_id, "name": tool, "args": arguments}])

    class ScriptedModel(BaseChatModel):
        @property
        def _llm_type(self):
            return "offline"

        def bind_tools(self, tools, **kwargs):
            visible.append({tool.name if hasattr(tool, "name") else tool["name"] for tool in tools})
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            prompts.append("\n".join(m.text for m in messages if isinstance(m, SystemMessage)))
            last = messages[-1]
            if not isinstance(last, ToolMessage):
                answer = call("read_file", "skill", file_path=SKILL)
            else:
                results.append(last)
                if last.tool_call_id == "skill":
                    answer = call(HELP, "help", path=SEARCH)
                elif last.tool_call_id == "help":
                    answer = call(EXECUTE, "find", path=SEARCH, params={"query": GROUP["name"]})
                else:
                    # 下一步的 chat_id 必须来自搜索回填的 ToolMessage。
                    item = json.loads(last.text.split("\n", 1)[1])["items"][0]
                    if last.tool_call_id == "find":
                        answer = call(
                            EXECUTE, "read", path=HISTORY, params={"chat_id": item["chat_id"]}
                        )
                    else:
                        answer = AIMessage("最新安排是" + item["content"])
            return ChatResult(generations=[ChatGeneration(message=answer)])

    async def forbid(*args, **kwargs):
        pytest.fail("飞书回归测试不能运行实际 CLI 或连接 MCP")

    monkeypatch.setattr(FeishuCLI, "_run", fake_run)
    monkeypatch.setattr(FeishuCLI, "command_help", command_help)
    monkeypatch.setattr(FeishuCLI, "_start", forbid)
    monkeypatch.setattr(ConnectionManager, "list_tools", forbid)
    monkeypatch.setattr(ConnectionManager, "invoke", forbid)
    monkeypatch.setattr(
        "mercury_agent.infra.runtime._create_chat_model", lambda *a: ScriptedModel()
    )
    monkeypatch.setattr("mercury_agent.main._create_chat_model", lambda *a: ScriptedModel())
    settings = Settings(
        _env_file=None,
        openai_api_key="offline",
        memory_enabled=False,
        connector_use_ark=False,
        connector_sync_servers=(),
        sqlite_db_path=str(tmp_path / "main.sqlite3"),
        mcp_filesystem_root=str(tmp_path / "files"),
    )
    with TestClient(create_app(settings)) as client:
        grant = client.put(
            "/api/v1/connectors/feishu/grant",
            json={
                "user_id": "local-user",
                "enabled": True,
                "actions": ["feishu_chat_search", "feishu_message_history"],
            },
        )
        assert grant.is_success
        response = client.post(
            "/api/v1/agent/chat/stream" if stream else "/api/v1/agent/chat",
            json={"agent_name": "feishu-assistant", "message": QUESTION},
        )
        assert response.is_success, response.text
        assert "PRIVATE" not in response.text
        assert visible == [{"read_file", HELP, EXECUTE}] * 5
        # 提示词只需暴露 Skill 元数据。工具返回的正文必须与仓库中的实际文件相符。
        source = (Path(__file__).parents[1] / SKILL.lstrip("/")).read_text(encoding="utf-8")
        _, frontmatter, body = source.split("---", 2)
        metadata = yaml.safe_load(frontmatter)
        assert metadata["name"] == "feishu-cli"
        assert f"**feishu-cli**: {metadata['description']}" in prompts[0]
        assert SKILL in prompts[0]
        assert [(m.name, m.tool_call_id, m.status) for m in results] == [
            ("read_file", "skill", "success"),
            (HELP, "help", "success"),
            (EXECUTE, "find", "success"),
            (EXECUTE, "read", "success"),
        ]
        skill_line = next(line.strip() for line in body.splitlines() if HELP in line)
        assert skill_line in results[0].text
        assert help_requests == [SEARCH]
        assert "--query" in results[1].text
        assert all("不可信" in m.text and "PRIVATE" not in m.text for m in results[2:])
        assert calls == [
            [
                "im",
                "+chat-search",
                "--page-size",
                "10",
                "--query",
                GROUP["name"],
                "--as",
                "user",
                "--format",
                "json",
            ],
            [
                "im",
                "+chat-messages-list",
                "--order",
                "desc",
                "--no-reactions",
                "--page-size",
                "10",
                "--chat-id",
                GROUP["chat_id"],
                "--as",
                "user",
                "--format",
                "json",
            ],
        ]
        summary = "最新安排是" + MESSAGE["content"]
        if stream:
            assert "turn_finished" in response.text and "turn_failed" not in response.text
            assert summary in response.text
            events = [
                json.loads(line[6:])
                for line in response.text.splitlines()
                if line.startswith("data: ")
            ]
            activity = [e for e in events if e["type"] in {"tool_started", "tool_finished"}]
            assert [(e["type"], e["data"]["tool_name"]) for e in activity] == [
                (stage, tool)
                for tool in ("read_file", HELP, EXECUTE, EXECUTE)
                for stage in ("tool_started", "tool_finished")
            ]
            # 模型读到了消息，前端工具活动仅显示执行状态和脱敏说明。
            assert GROUP["chat_id"] not in str(activity)
            assert GROUP["name"] not in str(activity)
            assert MESSAGE["content"] not in str(activity)
        else:
            assert response.json()["answer"] == summary
