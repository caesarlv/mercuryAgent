"""工具筛选的离线测试，包括真实 LangGraph 暂停、审批与撤权。"""

import asyncio
import json
from importlib.resources import files

import pytest
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware, ModelRequest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from mercury_agent.connectors.context import as_user
from mercury_agent.connectors.selection import (
    ToolSelectorMiddleware,
    describe_tool,
    preview_tools,
    rank_tools,
)

TOOLS = {
    "weather_forecast": "查询天气预报",
    "qq_search": "搜索邮件",
    "qq_send": "发送邮件",
    "calendar_list": "View my calendar",
}


def test_bilingual_catalog_disambiguates_tools_on_the_same_server():
    available = {}
    for path in files("mercury_agent.connectors").joinpath("builtins").iterdir():
        if not path.name.endswith(".json"):
            continue
        for upstream, schema in json.loads(path.read_text("utf-8")).items():
            name = f"{path.name.removesuffix('.json')}_{upstream}"
            available[name] = describe_tool(name, schema["description"])
    for query, expected in {
        "明天带伞吗": "weather_get_forecast",
        "查一下空气质量": "weather_get_air_quality",
        "联网搜索新闻": "volcengine_search_web_search",
        "新建文件夹": "local_filesystem_create_directory",
    }.items():
        assert rank_tools(query, available, 1)[0]["name"] == expected
    assert describe_tool("custom", "我的描述") == "我的描述"
    assert not any("saved_location" in hit["name"] for hit in rank_tools("北京天气", available))


def test_hybrid_scores_and_no_match():
    first = rank_tools("明天的天气预报", TOOLS, top_k=1)
    assert len(first) == 1
    assert first[0]["name"] == "weather_forecast"
    assert first[0]["bm25"] > 0 and first[0]["cosine"] > 0
    assert first[0]["score"] > 0
    assert first[0]["vector_rank"] == first[0]["keyword_rank"] == 1
    assert rank_tools("weather_forecast", TOOLS)[0]["name"] == "weather_forecast"
    assert rank_tools("今天吃什么", TOOLS) == []
    assert rank_tools("", TOOLS) == []
    assert rank_tools("明天带伞吗", TOOLS)[0]["bm25"] == 0
    assert rank_tools("明天的日程", TOOLS)[0]["name"] == "calendar_list"
    assert rank_tools("send emails", TOOLS)[0]["name"] == "qq_send"


def test_injected_embeddings_and_stable_ranking():
    # 一样的向量共享名次，目录顺序不改变输出。
    embed = {"开会": [1, 0], "book a room": [1, 0], "arrange meeting": [1, 0], "发信": [0, 1]}
    tools = {"z": "book a room", "a": "arrange meeting", "b": "发信"}
    hits = rank_tools("开会", tools, embed=embed.get)
    assert [r["name"] for r in hits] == ["a", "z"]
    assert hits[0]["score"] == hits[1]["score"]
    assert hits[0]["keyword_rank"] is None
    assert rank_tools("开会", dict(reversed(tools.items())), embed=embed.get) == hits


def test_fallback_on_remote_failure_does_not_mix_scores_or_log_content(caplog):
    def unreliable(text):
        if text == "发送邮件":
            raise TimeoutError("不应打印远程错误")
        return [1.0, 0.0]

    query = "明天带伞吗"
    assert rank_tools(query, TOOLS, embed=unreliable) == rank_tools(query, TOOLS)
    assert query not in caplog.text and "不应打印远程错误" not in caplog.text


async def _visible(request):
    return request.tools


async def test_authorization_before_ranking_and_concurrent_calls():
    seen = []

    def allowed(user, name):
        seen.append((user, name))
        return user == "alice" or name != "qq_send"

    guard = ToolSelectorMiddleware(TOOLS, top_k=1, allowed=allowed)
    framework = [{"name": "count_words"}, {"type": "web_search"}, {"name": "search_tools"}]
    send = {"type": "function", "function": {"name": "qq_send"}}
    search = {"name": "qq_search"}
    request = ModelRequest(
        model=None,
        tools=[*framework, send, search, {"name": "weather_forecast"}],
        messages=[
            HumanMessage("我要查询天气预报"),
            HumanMessage(content=[{"type": "text", "text": "发送邮件"}]),
            ToolMessage(content="查询天气预报", tool_call_id="untrusted"),
            ToolMessage(
                "已发现",
                name="search_tools",
                tool_call_id="find",
                artifact={"selected": ["qq_send", "qq_search"]},
            ),
        ],
    )

    async def visible_for(user):
        with as_user(user):
            return await guard.awrap_model_call(request, _visible)

    alice, bob = await asyncio.gather(visible_for("alice"), visible_for("bob"))
    assert alice == [{"name": "search_tools"}, send]
    assert bob == [{"name": "search_tools"}, search]
    assert len(request.tools) == 6
    assert len(seen) == len(set(seen)) == 6
    assert not any(name == "calendar_list" for _, name in seen)


async def test_single_non_direct_tool_still_needs_discovery():
    guard = ToolSelectorMiddleware(TOOLS, top_k=1, allowed=lambda user, name: name == "qq_search")
    request = ModelRequest(
        model=None,
        tools=[{"name": name} for name in [*TOOLS, "search_tools"]],
        messages=[HumanMessage("那昨天呢")],
    )
    assert await guard.awrap_model_call(request, _visible) == [{"name": "search_tools"}]
    assert preview_tools("那昨天呢", {"qq_search": TOOLS["qq_search"]}, 1) == []
    assert preview_tools("那昨天呢", TOOLS, 1) == []


async def test_follow_up_resets_discoveries_even_when_the_topic_matches():
    guard = ToolSelectorMiddleware(TOOLS, top_k=1, allowed=lambda *_: True)
    request = ModelRequest(
        model=None,
        tools=[{"name": name} for name in [*TOOLS, "search_tools"]],
        messages=[
            HumanMessage("北京的天气预报"),
            AIMessage("发送邮件"),
            ToolMessage(
                "日程",
                tool_call_id="test",
                name="search_tools",
                artifact={"selected": ["weather_forecast"]},
            ),
            HumanMessage("那上海呢？"),
        ],
    )
    assert await guard.awrap_model_call(request, _visible) == [{"name": "search_tools"}]
    request = request.override(messages=[*request.messages, HumanMessage("换成我的日程呢")])
    assert await guard.awrap_model_call(request, _visible) == [{"name": "search_tools"}]


class ScriptModel(BaseChatModel):
    @property
    def _llm_type(self):
        return "offline"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if isinstance(messages[-1], HumanMessage):
            answer = AIMessage(
                "",
                tool_calls=[
                    {"name": "search_tools", "args": {"query": "qq_send"}, "id": "discover"}
                ],
            )
        elif messages[-1].name != "search_tools":
            answer = AIMessage("已处理")
        else:
            answer = AIMessage(
                content="", tool_calls=[{"name": "qq_send", "args": {}, "id": "send-1"}]
            )
        return ChatResult(generations=[ChatGeneration(message=answer)])


@pytest.mark.parametrize("revoke", [False, True])
async def test_approval_checks_fresh_authority(revoke):
    executed = []
    grants = {"alice"}

    @tool
    async def qq_send() -> str:
        """模拟发件，不产生任何外部副作用。"""
        executed.append("sent")
        return "ok"

    agent = create_agent(
        ScriptModel(),
        tools=[qq_send],
        checkpointer=InMemorySaver(),
        middleware=[
            ToolSelectorMiddleware(TOOLS, allowed=lambda user, name: user in grants),
            HumanInTheLoopMiddleware(interrupt_on={"qq_send": True}, interrupt_mode="per_call"),
        ],
    )
    config = {"configurable": {"thread_id": "approval"}}
    with as_user("alice"):
        paused = await agent.ainvoke({"messages": [HumanMessage("发邮件")]}, config)
        assert not executed
        pending = paused["__interrupt__"][0]
        if revoke:
            grants.clear()
        resumed = await agent.ainvoke(Command(resume={pending.id: {"type": "approve"}}), config)
    result = next(
        m for m in resumed["messages"] if isinstance(m, ToolMessage) and m.name == "qq_send"
    )
    assert result.status == ("error" if revoke else "success")
    assert executed == ([] if revoke else ["sent"])


@pytest.mark.parametrize("question", ["算了", "不查了", "帮我读文档", "解释下代码"])
async def test_weather_correction_stops_at_topic_change(question):
    tools = {"weather_get_forecast": "查询天气预报", "qq_search": "查收邮件"}
    guard = ToolSelectorMiddleware(tools, top_k=1, allowed=lambda *_: True)
    request = ModelRequest(
        model=None,
        tools=[{"name": name} for name in tools],
        messages=[HumanMessage("明天天气如何"), HumanMessage(question), HumanMessage("北京啊")],
    )
    assert await guard.awrap_model_call(request, _visible) == []


def test_weather_names_only_normalize_entire_city_names():
    from mercury_agent.connectors.weather import weather_arguments

    for name in ("北京", "北京市", "中国北京市", "北京，中国"):
        args = {"city_name": name, "days": 2}
        assert weather_arguments("get_forecast", args) == {
            "city_name": "Beijing",
            "days": 2,
        }
        assert args["city_name"] == name
    assert weather_arguments("search_location", {"query": "上海市"}) == {"query": "Shanghai"}
    for name in ("北京市海淀区", "南京东路", "London", "香港岛"):
        assert weather_arguments("get_forecast", {"city_name": name})["city_name"] == name


@pytest.mark.parametrize("limit", [1, 2, 8])
async def test_bound_search_survives_unrelated_wording_without_expanding_agent(limit):
    search = "volcengine_search_web_search"
    question = "glm5.4 在编码方面相较于glm5.3 有啥提升吗"
    catalog = {**{f"docs_{i}": "资料查询" for i in range(10)}, search: "联网搜索"}
    guard = ToolSelectorMiddleware(catalog, top_k=limit, allowed=lambda *_: True)
    for bound in [True, False]:
        available = {n: text for n, text in catalog.items() if bound or n != search}
        request = ModelRequest(
            model=None, tools=[{"name": n} for n in available], messages=[HumanMessage(question)]
        )
        visible = await guard.awrap_model_call(request, _visible)
        assert visible == ([{"name": search}] if bound else [])
        assert [h["name"] for h in preview_tools(question, available, limit)] == [
            t["name"] for t in visible
        ]
    crowded = preview_tools("资料查询", catalog, limit)
    assert len(crowded) == min(3, limit) + 1
    assert [hit["name"] for hit in crowded if hit.get("direct")] == [search]
