"""在模型供应商的 HTTP 边界核对工具。SSE、DeepAgents、工具选择和 checkpoint 均走真实链路。"""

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
SEARCH = "volcengine_search_web_search"
COMPARE = "glm5.4 在编码方面相较于glm5.3 有啥提升吗"


def _functions(payload):
    return {t["function"]["name"]: t["function"] for t in payload["tools"]}


def _completion(payload):
    """模拟模型先追问城市，再按本次请求中可见的工具决定是否发起调用。"""
    last = payload["messages"][-1]
    if last["role"] == "tool" and last.get("tool_call_id") == "search-1":
        delta = {"content": "已查询公开资料。"}
    elif last["content"] == COMPARE and SEARCH in _functions(payload):
        delta = {
            "tool_calls": [
                {
                    "index": 0,
                    "id": "search-1",
                    "type": "function",
                    "function": {
                        "name": SEARCH,
                        "arguments": json.dumps({"Query": "GLM 5.4 vs 5.3"}),
                    },
                }
            ]
        }
    elif last["role"] == "tool" and last.get("tool_call_id") == "forecast-1":
        delta = {"content": "北京明天有雨。"}
    elif last["content"] in {QUESTION, "明天天气如何", "背景啊"}:
        delta = {"content": "请问你要查询哪座城市的天气？"}
    elif last["role"] == "user":
        assert FORECAST not in _functions(payload)
        delta = {
            "tool_calls": [
                {
                    "index": 0,
                    "id": "discover",
                    "type": "function",
                    "function": {
                        "name": "search_tools",
                        "arguments": json.dumps({"query": "天气预报"}),
                    },
                }
            ]
        }
    elif FORECAST not in _functions(payload):
        delta = {"content": "未提供天气工具。"}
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
        return ToolMessage(
            "模拟公开资料" if server == "volcengine_search" else "明天有雨", tool_call_id="mcp"
        )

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
        volcengine_search_api_key="offline-only",
        mcp_http_token="x" * 40,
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

        # 账号无需额外开通搜索，管理员仍不能预览其他账号的 Agent。
        check = client.post(
            f"{CONNECTORS}/preview", json={"agent_name": AGENT, "query": COMPARE, "user_id": user}
        )
        assert SEARCH in [h["name"] for h in check.json()["items"]]
        answer = _stream(client, user, COMPARE)
        assert SEARCH in _functions(sent[0])
        assert answer[-1]["data"]["answer"] == "已查询公开资料。"
        assert calls == [("volcengine_search", user, "web_search", {"Query": "GLM 5.4 vs 5.3"})]
        recent = client.get(CONNECTORS, params={"actor_id": user}).json()["calls"]
        assert recent[0]["tool"] == SEARCH and recent[0]["status"] == "completed"
        calls.clear()
        hidden = client.post(
            f"{CONNECTORS}/preview",
            json={"agent_name": AGENT, "query": QUESTION, "user_id": "local-user"},
        )
        assert hidden.status_code == 404
        assert AGENT not in client.get("/api/v1/agents").json()["agents"]
        assert FORECAST in preview(user)
        first = _stream(client, user, QUESTION)
        functions = _functions(sent[-1])
        assert functions.keys() == {"query_agent_library", SEARCH, "search_tools"}
        assert "weather_remove_saved_location" not in functions
        assert "task" not in functions and "read_file" not in functions
        assert not calls

        # 第二轮只有城市名。模型根据历史提问发现天气工具，下一步才拿到参数。
        before = len(sent)
        second = _stream(client, user, "北京", first[-1]["thread_id"])
        history = [m["content"] for m in sent[before]["messages"] if m["role"] == "user"]
        assert history == [QUESTION, "北京"]
        assert _functions(sent[before]).keys() == functions.keys()
        after_search = _functions(sent[before + 1])
        assert "city_name" in after_search[FORECAST]["parameters"]["properties"]
        assert after_search[FORECAST]["description"]
        assert calls == [("weather", user, "get_forecast", {"city_name": "Beijing"})]
        assert [
            (e["type"], e["data"]["tool_name"]) for e in second if e["type"].startswith("tool_")
        ] == [
            ("tool_started", "search_tools"),
            ("tool_finished", "search_tools"),
            ("tool_started", FORECAST),
            ("tool_finished", FORECAST),
        ]
        assert second[-1]["data"]["answer"] == "北京明天有雨。"

        # 用户在输入城市时打错字并再次纠正。每轮都要重新按当前账号筛选。
        corrected = _stream(client, user, "明天天气如何")[-1]["thread_id"]
        _stream(client, user, "背景啊", corrected)
        before = len(sent)
        final = _stream(client, user, "北京啊", corrected)
        assert _functions(sent[before]).keys() == functions.keys()
        after_search = _functions(sent[before + 1])
        assert "city_name" in after_search[FORECAST]["parameters"]["properties"]
        assert after_search[FORECAST]["description"]
        assert "weather_get_saved_location" not in _functions(sent[before])
        assert "weather_get_forecast" in str(sent[before + 1]["messages"][0]["content"])
        assert final[-1]["data"]["answer"] == "北京明天有雨。"
        assert len(calls) == 2 and calls[-1] == (
            "weather",
            user,
            "get_forecast",
            {"city_name": "Beijing"},
        )
