"""在模型供应商的 HTTP 边界核对工具。SSE、DeepAgents、授权和 checkpoint 均走真实链路。"""

import json
from functools import partial

import httpx
from fastapi.testclient import TestClient
from langchain_core.messages import ToolMessage
from langchain_openai import ChatOpenAI

from mercury_agent.connectors.pool import ConnectionManager
from mercury_agent.core.config import Settings
from mercury_agent.main import create_app

AGENT = "agent-common"
QUESTION = "明天下雨吗"
FORECAST = "weather_get_forecast"
CONNECTORS = "/api/v1/connectors"


def _functions(payload):
    return {t["function"]["name"]: t["function"] for t in payload["tools"]}


def _completion(payload):
    """模拟模型先追问城市，再按本次请求中可见的工具决定是否发起调用。"""
    last = payload["messages"][-1]
    if last["role"] == "tool":
        delta = {"content": "北京明天有雨。"}
    elif FORECAST not in _functions(payload):
        delta = {"content": "未提供天气工具。"}
    elif last["content"] in {QUESTION, "明天天气如何", "背景啊"}:
        delta = {"content": "请问你要查询哪座城市的天气？"}
    else:
        delta = {
            "tool_calls": [
                {
                    "index": 0,
                    "id": "forecast-1",
                    "type": "function",
                    "function": {"name": FORECAST, "arguments": json.dumps({"city_name": "北京"})},
                }
            ]
        }

    def chunk(delta, reason=None):
        data = {
            "id": "chatcmpl-offline",
            "model": payload["model"],
            "object": "chat.completion.chunk",
            "created": 1,
            "choices": [{"index": 0, "delta": delta, "finish_reason": reason}],
        }
        return f"data: {json.dumps(data)}\n\n"

    stream = chunk({"role": "assistant", **delta})
    stream += chunk({}, "tool_calls" if "tool_calls" in delta else "stop")
    return httpx.Response(
        200,
        headers={"Content-Type": "text/event-stream"},
        text=stream + "data: [DONE]\n\n",
    )


def _stream(client, user_id, message, thread_id=None):
    response = client.post(
        "/api/v1/agent/chat/stream",
        json={"user_id": user_id, "agent_name": AGENT, "message": message, "thread_id": thread_id},
    )
    assert response.status_code == 200, response.text
    events = [json.loads(s[6:]) for s in response.iter_lines() if s.startswith("data: ")]
    assert events[-1]["type"] == "turn_finished", events
    return events


def test_weather_for_non_default_user_and_city_followup(tmp_path, monkeypatch):
    sent, calls = [], []

    async def model(request):
        payload = json.loads(request.content)
        sent.append(payload)
        return _completion(payload)

    async def invoke(self, server, user_id, revision, config, tool_name, arguments):
        calls.append((server, user_id, tool_name, arguments))
        return ToolMessage("明天有雨", tool_call_id="mcp")

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(model))
    monkeypatch.setattr(
        "mercury_agent.infra.runtime.ChatOpenAI", partial(ChatOpenAI, http_async_client=http_client)
    )
    monkeypatch.setattr(ConnectionManager, "invoke", invoke)

    # 只在临时目录发布和建库，确保页面编辑过的本地 Agent 不影响复现。
    definitions = tmp_path / "definitions"
    definitions.mkdir()
    (definitions / "knowledge-agent.toml").write_text(
        'name = "knowledge-agent"\nversion = "1"\nruntime_type = "agentic_rag"\n'
        'model = "offline"\nsystem_prompt = "查资料"\ntool_names = []\nskill_names = []\n',
        encoding="utf-8",
    )
    settings = Settings(
        _env_file=None,
        openai_api_key="offline",
        openai_base_url="https://model.invalid/v1",
        memory_enabled=False,
        connector_top_k=8,
        connector_use_ark=False,
        connector_sync_servers=(),
        connector_access_keys={},
        connector_remotes={},
        volcengine_search_api_key=None,
        agent_definitions_dir=str(definitions),
        sqlite_db_path=str(tmp_path / "main.sqlite3"),
        mcp_filesystem_root=str(tmp_path / "files"),
    )
    app = create_app(settings)
    with TestClient(app) as client:
        user = client.post(
            "/api/v1/users", json={"username": "alice", "display_name": "测试用户"}
        ).json()["id"]
        tools = app.state.connectors.registry.tools
        published = client.post(
            "/api/v1/agents",
            params={"user_id": user},
            json={
                "name": AGENT,
                "version": "1.0.0",
                "runtime_type": "deepagents",
                "model": "deepseek-v4-pro",
                "system_prompt": "你是我的生活助理",
                "private_knowledge": True,
                "tool_names": ["count_words", *tools],
                "skill_names": [],
                "approval_required_tools": [
                    "weather_save_location",
                    "weather_remove_saved_location",
                ],
            },
        )
        assert published.status_code == 201, published.text

        def preview(actor):
            response = client.post(
                f"{CONNECTORS}/preview",
                json={"agent_name": AGENT, "query": QUESTION, "user_id": actor},
            )
            return [item["name"] for item in response.json()["items"]]

        def grant(enabled):
            response = client.put(
                f"{CONNECTORS}/weather/grant", json={"user_id": user, "enabled": enabled}
            )
            assert response.is_success, response.text

        # 管理员持有天气权限也无法预览其他账号创建的 Agent。
        grant(False)
        hidden = client.post(
            f"{CONNECTORS}/preview",
            json={"agent_name": AGENT, "query": QUESTION, "user_id": "local-user"},
        )
        assert hidden.status_code == 404
        assert AGENT not in client.get("/api/v1/agents").json()["agents"]
        assert FORECAST not in preview(user)
        _stream(client, user, QUESTION)
        assert not any(n.startswith("weather_") for n in _functions(sent[-1]))
        assert not calls

        grant(True)
        assert FORECAST in preview(user)
        first = _stream(client, user, QUESTION)
        functions = _functions(sent[-1])
        assert {"count_words", "query_agent_library", FORECAST} <= functions.keys()
        assert "weather_remove_saved_location" not in functions
        assert "task" not in functions and "read_file" not in functions
        assert "city_name" in functions[FORECAST]["parameters"]["properties"]
        assert functions[FORECAST]["description"]
        assert not calls

        # 第二轮只有城市名。即使当前输入没有“天气”，应继续向模型提供预报工具。
        before = len(sent)
        second = _stream(client, user, "北京", first[-1]["thread_id"])
        history = [m["content"] for m in sent[before]["messages"] if m["role"] == "user"]
        assert history == [QUESTION, "北京"]
        assert FORECAST in _functions(sent[before])
        assert calls == [("weather", user, "get_forecast", {"city_name": "Beijing"})]
        assert [
            (e["type"], e["data"]["tool_name"]) for e in second if e["type"].startswith("tool_")
        ] == [("tool_started", FORECAST), ("tool_finished", FORECAST)]
        assert second[-1]["data"]["answer"] == "北京明天有雨。"

        # 用户在输入城市时打错字并再次纠正。每轮都要重新按当前账号筛选。
        limited = client.put(
            f"{CONNECTORS}/weather/grant",
            json={"user_id": user, "enabled": True, "read_only": True},
        )
        assert limited.is_success
        corrected = _stream(client, user, "明天天气如何")[-1]["thread_id"]
        _stream(client, user, "背景啊", corrected)
        before = len(sent)
        final = _stream(client, user, "北京啊", corrected)
        assert FORECAST in _functions(sent[before])
        assert "weather_get_saved_location" not in _functions(sent[before])
        assert "weather_get_forecast" in str(sent[before]["messages"][0]["content"])
        assert final[-1]["data"]["answer"] == "北京明天有雨。"
        assert len(calls) == 2 and calls[-1] == (
            "weather",
            user,
            "get_forecast",
            {"city_name": "Beijing"},
        )

        # 已有 checkpoint 也不能让后续追问复用被撤销的权限。
        grant(False)
        _stream(client, user, "那上海呢？", first[-1]["thread_id"])
        assert FORECAST not in _functions(sent[-1]) and len(calls) == 2
