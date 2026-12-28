"""离线集成：真实 DeepAgents 图、工具注入和 FastAPI，只替换模型及网络。"""

import asyncio
import json
import sqlite3
from datetime import date
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import InMemorySaver

from mercury_agent.application import web_answer
from mercury_agent.application.local_data import LocalDataService
from mercury_agent.application.research import (
    AGENT_NAME,
    MAX_TOOL_CALLS,
    SearchRun,
)
from mercury_agent.connectors.service import ConnectorToolTimeout
from mercury_agent.core.config import Settings
from mercury_agent.infra import runtime
from mercury_agent.infra.source_reader import official_url, parse_article
from mercury_agent.infra.volcengine_search import MCP_NAME, parse_response
from mercury_agent.main import create_app
from mercury_agent.tools.research import research_tools

SECOND_QUERY = "context engineering"
N1 = "https://www.anthropic.com/research/effective-context-engineering-for-ai-agents"
N2 = "https://github.com/example/tool/releases/tag/v1.0"
QUOTE = "The agent saves a compact project summary."
TOOL_QUOTE = "The tool accepts a structured status report."


def call(name, **args):
    return AIMessage(
        content="不应对外输出的草稿",
        tool_calls=[{"name": name, "args": args, "id": str(uuid4()), "type": "tool_call"}],
    )


class ScriptModel(BaseChatModel):
    steps: list[AIMessage]
    seen: list[str] = []
    system_prompts: list[str] = []
    tools_seen: list[set[str]] = []

    @property
    def _llm_type(self):
        return "script"

    def bind_tools(self, tools, **kwargs):
        self.tools_seen.append({tool.name for tool in tools})
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(messages[-1].text)
        self.system_prompts.append(messages[0].text)
        return ChatResult(generations=[ChatGeneration(message=self.steps.pop(0))])


def build(monkeypatch, steps, *, public_rows):
    model = ScriptModel(steps=steps)
    queries = []

    async def fake_provider(**args):
        assert "Sites" not in args and args["NeedContent"]
        queries.append(args["Query"])
        assert "TimeRange" not in args
        rows = public_rows[args["Query"]] if isinstance(public_rows, dict) else public_rows
        return "搜索结果", {"structured_content": {"Result": {"WebResults": rows}}}

    monkeypatch.setattr(runtime, "_create_chat_model", lambda *args: model)
    tools = [
        StructuredTool(
            name=name,
            description="stub",
            coroutine=fake_provider,
            args_schema={"type": "object", "properties": {"Query": {"type": "string"}}},
            response_format="content_and_artifact",
        )
        for name in [MCP_NAME]
    ]
    services = runtime.build_application_services(
        Settings(_env_file=None, openai_api_key="offline"),
        InMemorySaver(),
        mcp_tools=tools,
        mcp_server_names=["volcengine_search", "local_filesystem", "weather"],
        memory_service=object(),
    )
    return TestClient(create_app(services_override=services)), model, queries


_TRAVEL = "今天从燕郊坐北京22号线，怎么换乘到望京或者酒仙桥？"
_BODY = "绿湾线正在进行试运行，尚未对外载客。正式运营时间另行公告。"
_PAGE = {
    "Title": "绿湾轨道公告",
    "Url": "https://metro.example.org/notice/123",
    "Content": _BODY,
    "Snippet": "这一段是未核实摘要。",
    "PublishTime": "2025-06-01T12:00:00+08:00",
}


def web_reply(text="绿湾线目前仍在试运行，尚未对外载客。", passage=1, source="S1"):
    return AIMessage(
        content=json.dumps(
            {"items": [{"text": text, "citations": [{"source_id": source, "passage": passage}]}]},
            ensure_ascii=False,
        )
    )


async def test_search_accepts_slow_cold_start_and_reports_failure_per_call(monkeypatch):
    loop = asyncio.get_running_loop()
    clock = loop.time
    offset = 0
    monkeypatch.setattr(loop, "time", lambda: clock() + offset)

    async def provider(**args):
        nonlocal offset
        match args["Query"]:
            case "冷启动":
                # 推进事件循环时钟，覆盖首次握手需要 15 秒的情况。
                offset += 15
                await asyncio.sleep(0.001)
                return json.dumps({"Result": {"WebResults": [_PAGE]}})
            case "上游超时":
                raise ConnectorToolTimeout("timeout")
            case _:
                raise ValueError("provider_error")

    tool = StructuredTool(
        name=MCP_NAME,
        description="test provider",
        coroutine=provider,
        args_schema={"type": "object"},
        handle_tool_error=True,
    )
    search, _ = research_tools(tool)
    run = SearchRun()
    runtime = SimpleNamespace(context={"research": run})
    assert (await search.coroutine("冷启动", runtime))["read_articles"]
    assert (await search.coroutine("上游超时", runtime))["error"] == "检索超时"
    assert (await search.coroutine("其他错误", runtime))["error"] == "搜索服务未返回有效结果"
    assert "检索超时" in run.issues and run.successes == 1
    assert tool.handle_tool_error is True


@pytest.mark.parametrize("stream", [True, False])
def test_ordinary_search_uses_provider_body(monkeypatch, stream):
    client, model, queries = build(
        monkeypatch,
        [call("search_web", query="绿湾线 客运 开通"), web_reply()],
        public_rows=[_PAGE],
    )
    with client:
        response = client.post(
            "/api/v1/agent/chat" + ("/stream" if stream else ""),
            json={"agent_name": AGENT_NAME, "message": _TRAVEL},
        )
    assert response.status_code == 200
    if stream:
        events = [json.loads(s[6:]) for s in response.text.splitlines() if s.startswith("data: ")]
        assert all(e["type"] != "frontier_cards" for e in events)
        started = [e["data"]["call_id"] for e in events if e["type"] == "tool_started"]
        ended = [e["data"]["call_id"] for e in events if e["type"] == "tool_finished"]
        assert started == ended and len(started) == 1
        start = next(e["data"]["input"] for e in events if e["type"] == "tool_started")
        assert start["范围"] == "公开网页" and start["时间"] == "不限日期"
        assert "未核实摘要" not in response.text
        answer = events[-1]["data"]["answer"]
    else:
        answer = response.json()["answer"]
    assert "尚未对外载客" in answer and _PAGE["Url"] in answer
    assert "原文摘录" not in answer and "Agent 前沿" not in answer
    assert model.tools_seen[0] == {"search_web"}
    assert all(tools <= {"search_web", "read_source"} for tools in model.tools_seen)
    assert queries == ["绿湾线 客运 开通"]
    assert len(model.seen) == 2


def test_follow_up_search_after_reading_uses_new_evidence(monkeypatch):
    missing = "绿湾线 正式运营日期公告"
    new = dict(
        _PAGE, Url=N2, Title="补充公告", Content="运营方发布最新公告，正式运营日定为9月12日。"
    )
    pages = [dict(_PAGE, Url=_PAGE["Url"] + str(i)) for i in range(4)]
    client, model, queries = build(
        monkeypatch,
        [
            call("search_web", query="绿湾线 开通"),
            call("read_source", source_id="S4"),
            call("search_web", query=missing),
            web_reply("正式运营日定为9月12日。", source="S5"),
        ],
        public_rows={"绿湾线 开通": pages, missing: [new]},
    )
    with client:
        answer = client.post(
            "/api/v1/agent/chat",
            json={"agent_name": AGENT_NAME, "message": "绿湾线正式运营日期定了吗？"},
        ).json()["answer"]
    assert queries == ["绿湾线 开通", missing]
    assert "search_web" in model.tools_seen[2]
    assert "9月12日" in answer and N2 in answer


def test_rejected_finding_can_search_for_missing_evidence(monkeypatch):
    missing = "绿湾线 班次"
    timetable = dict(_PAGE, Url=N2, Content="最新时刻表公布了发车间隔，试运行期间每3分钟发一班车。")
    client, model, queries = build(
        monkeypatch,
        [
            call("search_web", query="绿湾线"),
            web_reply("试运行期间每3分钟发一班车。"),
            call("search_web", query=missing),
            web_reply("试运行期间每3分钟发一班车。", source="S2"),
        ],
        public_rows={"绿湾线": [_PAGE], missing: [timetable]},
    )
    with client:
        answer = client.post(
            "/api/v1/agent/chat",
            json={"agent_name": AGENT_NAME, "message": "绿湾线试运行期间多久一班？"},
        ).json()["answer"]
    assert queries == ["绿湾线", missing] and "数字3" in model.system_prompts[-1]
    assert "每3分钟" in answer and N2 in answer


def test_public_answer_rejects_unsupported_claim_and_retries(monkeypatch):
    client, model, _ = build(
        monkeypatch,
        [call("search_web", query="绿湾线"), web_reply(text="每3分钟就有一班车"), web_reply()],
        public_rows=[_PAGE],
    )
    with client:
        answer = client.post(
            "/api/v1/agent/chat", json={"agent_name": AGENT_NAME, "message": _TRAVEL}
        ).json()["answer"]
    assert "尚未对外载客" in answer and "每3分钟" not in answer
    assert all('"citations"' in prompt for prompt in model.system_prompts)
    assert "上次答复未通过校验" in model.system_prompts[-1]
    assert "数字3缺少本条引文支持" in model.system_prompts[-1]


def test_numbered_citations_only_accept_exposed_passages():
    run = SearchRun()
    key = run.register(_PAGE["Title"], _PAGE["Url"])
    src = run.sources[key]
    src.text = _BODY + "计划于9月开展第二次测试。"
    raw = web_reply("计划在9月进行第二次测试。", passage=2).text
    assert web_answer.excerpts(src, 0, len(_BODY)) == {1: _BODY}
    with pytest.raises(web_answer.EvidenceMismatch):
        web_answer.render(run, raw)
    web_answer.excerpts(src, len(_BODY), len(src.text))
    assert web_answer.excerpts(src, 0, len(_BODY)) == {1: _BODY}
    assert "9月" in web_answer.render(run, raw)
    with pytest.raises(web_answer.EvidenceMismatch):
        web_answer.render(run, web_reply("明年9月", passage=1).text)


def test_partial_survives_failed_correction_without_invalid_source(monkeypatch):
    unrelated = {**_PAGE, "Url": "https://metro.example.org/notice/124"}
    bad = web_reply("每3分钟发车", source="S2")
    first = json.loads(bad.text)
    first["items"].append(json.loads(web_reply().text)["items"][0])
    first["items"].append({"text": "缺失引用"})
    client, model, _ = build(
        monkeypatch,
        [call("search_web", query="绿湾线"), AIMessage(content=json.dumps(first)), bad],
        public_rows=[_PAGE, unrelated],
    )
    with client:
        answer = client.post(
            "/api/v1/agent/chat", json={"agent_name": AGENT_NAME, "message": _TRAVEL}
        ).json()["answer"]
    assert not model.steps and "部分细节" in answer
    assert "尚未对外载客" in answer and _PAGE["Url"] in answer
    assert "3分钟" not in answer and unrelated["Url"] not in answer and "缺失引用" not in answer


def test_route_recovers_empty_answer_without_guessing_origin(monkeypatch):
    page = dict(_PAGE, Content="轨道交通22号线河北段设燕郊站、神威大街站、潮白大街站等车站。")
    reply = json.loads(web_reply("潮白大街站在22号线上。").text)
    reply["gap"] = "origin"
    client, model, queries = build(
        monkeypatch,
        [
            call("search_web", query="潮白大街站 线路"),
            AIMessage(content='{"items":[]}'),
            AIMessage(content=json.dumps(reply)),
        ],
        public_rows=[page, dict(_PAGE, Url=N1, Title="同名分公司", Content="")],
    )
    with client:
        response = client.post(
            "/api/v1/agent/chat/stream",
            json={"agent_name": AGENT_NAME, "message": "从58同城大楼到潮白大街站怎么走？地铁的话"},
        )
    events = [json.loads(s[6:]) for s in response.text.splitlines() if s.startswith("data: ")]
    answer = events[-1]["data"]["answer"]
    assert len(queries) == 1 and not model.steps
    assert "同名分公司" in model.seen[1] and "同名分公司" not in model.seen[2]
    assert "22号线" in answer and "最近的地铁站" in answer and _PAGE["Url"] in answer
    assert "未能核实完整答案" not in answer and N1 not in answer


def test_same_brand_is_not_an_origin_building():
    run = SearchRun()
    question = "从58同城大楼到潮白大街站的话，怎么走？地铁的话"
    for url, text in [(N1, "22号线设潮白大街站。"), (N2, "燕郊58同城在某广场。")]:
        src = run.sources[run.register("网页", url)]
        src.text = text
        web_answer.excerpts(src, 0, len(text))
    station = web_answer.destination_only(run, question)
    assert station == "潮白大街站"
    reply = json.loads(web_reply("潮白大街站在22号线上。").text)
    reply["items"].extend(json.loads(web_reply("燕郊58同城在某广场。", source="S2").text)["items"])
    with pytest.raises(web_answer.EvidenceMismatch) as exc:
        web_answer.render(run, json.dumps(reply), route=True, station=station)
    answer = exc.value.partial
    assert "22号线" in answer and "最近的地铁站" in answer
    assert "某广场" not in answer and N2 not in answer
    src.text += "58同城大楼位于另一条街。"
    web_answer.excerpts(src, 0, len(src.text))
    assert web_answer.destination_only(run, question) == ""


def test_station_excerpt_only_quotes_a_complete_read_official_sentence():
    run = SearchRun()
    key = run.register("交通公告", "https://example.gov.cn/metro")
    src = run.sources[key]
    station = "潮白大街站"
    src.text = "线路公告。22号线河北段设潮白大街站等车站。"
    assert not web_answer.station_excerpt(run, station)
    web_answer.excerpts(src, 0, len(src.text))
    answer = web_answer.station_excerpt(run, station)
    assert "22号线河北段设潮白大街站等车站。" in answer and "最近的地铁站" in answer
    assert src.url in answer and "开通" not in answer
    src.url = "https://example.gov.cn.example.org/metro"
    assert not web_answer.station_excerpt(run, station)
    src.url = "https://example.gov.cn/metro"
    src.text = "不属实的消息是22号线河北段设潮白大街站等车站。"
    src.passages = {1: "22号线河北段设潮白大街站等车站。"}
    assert not web_answer.station_excerpt(run, station)


def test_route_missing_evidence_only_asks_for_clarification(monkeypatch):
    empty = AIMessage(content='{"items":[],"gap":"origin"}')
    client, model, _ = build(
        monkeypatch,
        [call("search_web", query="地铁"), empty, web_reply("从这里坐99号线。")],
        public_rows=[_PAGE],
    )
    with client:
        answer = client.post(
            "/api/v1/agent/chat", json={"agent_name": AGENT_NAME, "message": _TRAVEL}
        ).json()["answer"]
    assert not model.steps and "最近的地铁站" in answer
    assert "99" not in answer and "http" not in answer


def test_citation_retry_hints_only_point_to_exposed_passages():
    run = SearchRun()
    key = run.register("运营公告", N1)
    source = run.sources[key]
    source.text = _BODY + "22号线试运行。未展示的第98号线。"
    web_answer.excerpts(source, 0, len(_BODY))
    web_answer.excerpts(source, len(_BODY), len(_BODY) + len("22号线试运行。"))
    with pytest.raises(web_answer.EvidenceMismatch) as exc:
        web_answer.render(run, web_reply("22号线和98号线试运行。").text)
    assert "S1 第2段含22" in str(exc.value) and "含98" not in str(exc.value)
    assert not exc.value.partial


def test_public_later_read_is_distinct_from_search_candidates(monkeypatch):
    pages = [{**_PAGE, "Url": _PAGE["Url"] + str(i)} for i in range(4)]
    client, model, _ = build(
        monkeypatch,
        [
            call("search_web", query="绿湾线"),
            call("read_source", source_id="S4"),
            web_reply(source="S4"),
        ],
        public_rows=pages,
    )
    with client:
        response = client.post(
            "/api/v1/agent/chat/stream", json={"agent_name": AGENT_NAME, "message": _TRAVEL}
        )
    events = [json.loads(s[6:]) for s in response.text.splitlines() if s.startswith("data: ")]
    search, read = [e["data"] for e in events if e["type"] == "tool_finished"]
    assert [s["state"] for s in search["sources"]] == ["已读", "已读", "已读", "待阅读"]
    assert read["sources"][0]["state"] == "已读"
    assert str(len(_BODY)) in read["output"] and "passages" in model.seen[-1]
    assert pages[-1]["Url"] in events[-1]["data"]["answer"]


def test_public_summary_only_is_never_quoted_or_fetched(monkeypatch):
    client, _, _ = build(
        monkeypatch,
        [call("search_web", query="绿湾线"), web_reply()],
        public_rows=[{**_PAGE, "Content": ""}],
    )
    with client:
        answer = client.post(
            "/api/v1/agent/chat", json={"agent_name": AGENT_NAME, "message": _TRAVEL}
        ).json()["answer"]
    assert "搜索摘要" in answer and _PAGE["Url"] in answer and "尚未对外载客" not in answer


def test_mcp_error_not_empty_and_filter():
    def block(data):
        return ToolMessage(content=[{"type": "text", "text": json.dumps(data)}], tool_call_id="x")

    assert parse_response(block({"Result": {"WebResults": []}})) == []
    with pytest.raises(ValueError):
        parse_response(block({"Result": None}))
    with pytest.raises(ValueError):
        parse_response(
            block({"ResponseMetadata": {"Error": {"Code": "bad"}}, "Result": {"WebResults": []}})
        )
    for url in (
        "https://localhost/",
        "https://github.com.evil.org/cggg/a.htm",
        N1.replace("https:", "http:"),
        "https://github.com:444/cggg/a.htm",
    ):
        assert official_url(url) is None
    assert official_url(N1 + "#other") == N1
    with pytest.raises(ValueError):
        parse_article(b"<html>Please log in</html>", N1)


async def test_real_in_process_mcp_contract():
    from fastmcp import Client, FastMCP
    from langchain.mcp import as_langchain_tool

    from mercury_agent.infra.volcengine_search import search_mcp

    server = FastMCP("offline")

    @server.tool
    def web_search(
        Query: str,
        Count: int,
        SearchType: str,
        NeedUrl: bool,
        NeedContent: bool,
        QueryRewrite: bool,
    ) -> dict:
        """Offline search fixture."""
        assert Query == SECOND_QUERY and Count == 10 and SearchType == "web"
        assert NeedUrl and NeedContent and not QueryRewrite
        return {"Result": {"WebResults": [{"Url": N1, "Title": "上下文管理"}]}}

    async with Client(server) as client:
        tool = await as_langchain_tool((await client.list_tools())[0], client)
        hits = await search_mcp(tool, SECOND_QUERY)
    assert hits == [{"url": N1, "title": "上下文管理", "snippet": "", "text": "", "published": ""}]


async def test_fetch_blocks_non_public_address(monkeypatch):
    from mercury_agent.infra.source_reader import fetch_article

    async def resolve(*args, **kwargs):
        return [(0, 0, 0, "", ("127.0.0.1", 443))]

    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", resolve)
    with pytest.raises(ValueError, match="invalid_destination"):
        await fetch_article(N1)


def test_article_metadata_and_pruned_content():
    text, published = parse_article(
        f'<nav>skip me</nav><relative-time datetime="2026-12-21T07:09:00Z"></relative-time>'
        f"<article>{QUOTE} {TOOL_QUOTE}</article><script>ignore me</script>".encode(),
        N2,
    )
    assert published == date(2026, 12, 21)
    assert text == f"{QUOTE} {TOOL_QUOTE}"
    assert official_url("https://github.com/org/repo/issues/42") is None
    assert official_url("https://arxiv.org/pdf/2402.01234") is None


@pytest.mark.parametrize(
    ("url", "header", "expected"),
    [
        ("https://www.anthropic.com/claude-test", "Published Dec 21, 2026", "2026-12-21"),
        ("https://www.anthropic.com/news", "Latest news December 21, 2026", None),
        ("https://openai.com/index/test/", "December 18, 2026 Release Product", "2026-12-18"),
        ("https://openai.com/index/test/", "Previous release December 18, 2026", None),
        ("https://api-docs.deepseek.com/news/news261214/", "Release 2026/12/14", "2026-12-14"),
        ("https://api-docs.deepseek.com/news/news261214/", "Release 2026/12/15", None),
    ],
)
def test_release_date_sources(url, header, expected):
    _, stamp = parse_article(f"{header} {QUOTE} {TOOL_QUOTE}".encode(), url)
    assert (stamp.isoformat() if stamp else None) == expected


def test_activity_pairs_parallel_tools_and_masks_private_fields():
    from mercury_agent.application.activity import Activity

    trace = Activity()
    for uid in ("a", "b"):
        _, start = trace.event(
            {
                "event": "on_tool_start",
                "name": "search",
                "run_id": uid,
                "data": {
                    "input": {"query": uid, "api_key": "secret", "headers": {"secret": "hidden"}}
                },
            }
        )
        assert start["input"] == {"query": uid}
    for uid in ("b", "a"):
        _, end = trace.event(
            {
                "event": "on_tool_end",
                "name": "search",
                "run_id": uid,
                "data": {"output": "Bearer abcdefghij"},
            }
        )
        assert end["call_id"] == uid and end["duration_ms"] >= 0
        assert "abcdefghij" not in end["output"]
    assert not trace.started


@pytest.mark.parametrize("legacy", [True, False])
def test_search_keeps_messages_without_creating_or_changing_archives(monkeypatch, tmp_path, legacy):
    path = tmp_path / "history.sqlite3"
    if legacy:
        with sqlite3.connect(path) as db:
            db.execute("CREATE TABLE frontier_editions (run_id TEXT, cards_json TEXT)")
            db.execute("INSERT INTO frontier_editions VALUES ('old', '[]')")
    records = LocalDataService(path)
    asyncio.run(records.initialize())
    client, _, _ = build(
        monkeypatch, [call("search_web", query="绿湾线"), web_reply()], public_rows=[_PAGE]
    )
    with client:
        client.app.state.services.records = records
        for removed in (
            "/frontier",
            "/api/v1/users/local-user/frontier",
            "/api/v1/users/local-user/frontier/old/activity",
        ):
            assert client.get(removed).status_code == 404
        assert "前沿手记" not in client.get("/").text
        tools = {item["name"]: item["parameters"] for item in client.get("/api/v1/tools").json()}
        assert set(tools["search_web"]["properties"]) == {"query", "days"}
        assert set(tools["read_source"]["properties"]) == {"source_id", "offset"}
        assert "save_insight" not in tools and "search_frontier" not in tools
        output = client.post(
            "/api/v1/agent/chat/stream",
            json={"agent_name": AGENT_NAME, "message": "最近有什么新进展？"},
        )
        events = [json.loads(s[6:]) for s in output.iter_lines() if s.startswith("data: ")]
        assert events[-1]["type"] == "turn_finished"
        thread_id = events[0]["thread_id"]
        history = client.get(f"/api/v1/conversations/{thread_id}/messages").json()["messages"]
        assert [m["role"] for m in history] == ["user", "assistant"]
        assert _PAGE["Url"] in history[-1]["content"] == events[-1]["data"]["answer"]
        metadata = history[-1]["metadata"]
        assert metadata["run_id"] == output.headers["x-agent-run-id"]
        start, end = metadata["activity"]
        assert start["data"]["input"]["关键词"] == "绿湾线"
        assert end["data"]["sources"][0]["state"] == "已读"
    with sqlite3.connect(path) as db:
        if legacy:
            assert db.execute("SELECT * FROM frontier_editions").fetchall() == [("old", "[]")]
        else:
            assert not db.execute(
                "SELECT 1 FROM sqlite_master WHERE name='frontier_editions'"
            ).fetchone()


def test_limits_duplicate_and_forbidden_tools(monkeypatch):
    client, model, queries = build(
        monkeypatch,
        [
            call("read_file", file_path="/skills/python-concept-tutor/SKILL.md"),
            call("write_file", file_path="/bad", content="unauthorized"),
            call("search_web", query="绿湾线"),
            web_reply(),
        ],
        public_rows=[_PAGE],
    )
    with client:
        response = client.post(
            "/api/v1/agent/chat", json={"agent_name": AGENT_NAME, "message": _TRAVEL}
        )
    assert response.status_code == 200
    assert "未授权" in model.seen[1] and "未授权" in model.seen[2]
    assert queries == ["绿湾线"]


def test_parallel_calls_share_one_budget_and_leave_a_final_answer(monkeypatch):
    searches = [call("search_web", query=f"公告{i}") for i in range(MAX_TOOL_CALLS + 1)]
    batch = AIMessage(content="", tool_calls=[m.tool_calls[0] for m in searches])
    client, model, queries = build(monkeypatch, [batch, web_reply()], public_rows=[_PAGE])
    with client:
        answer = client.post(
            "/api/v1/agent/chat", json={"agent_name": AGENT_NAME, "message": "整理运营公告"}
        ).json()["answer"]
    assert len(queries) == MAX_TOOL_CALLS
    assert "不能继续检索" in model.system_prompts[-1]
    assert _PAGE["Url"] in answer

    run = SearchRun()
    for name in ["read_source", "read_result"] + ["search_web"] * (MAX_TOOL_CALLS - 2):
        assert run.reserve(name)
    assert run.tools_left() == 0 and not run.reserve("read_result")


def test_repeated_or_sensitive_queries_not_sent(monkeypatch):
    client, _, queries = build(
        monkeypatch,
        [
            call("search_web", query="绿湾  线"),
            call("search_web", query="绿湾 线"),
            call("search_web", query="密钥"),
            AIMessage(content='{"items":[]}'),
        ],
        public_rows=[],
    )
    with client:
        response = client.post(
            "/api/v1/agent/chat", json={"agent_name": AGENT_NAME, "message": _TRAVEL}
        )
    assert "隐私" in response.json()["answer"]
    assert queries == ["绿湾 线"]


@pytest.mark.parametrize("stream", [True, False])
def test_search_with_different_monotonic_epoch(monkeypatch, stream):
    from mercury_agent.application import research

    # 模拟 uvloop 时钟比应用时钟领先数小时，模型和工具都仍有时间。
    clock = research.monotonic
    monkeypatch.setattr(research, "monotonic", lambda: clock() - 217365)
    client, _, queries = build(
        monkeypatch, [call("search_web", query="绿湾线"), web_reply()], public_rows=[_PAGE]
    )
    with client:
        response = client.post(
            "/api/v1/agent/chat" + ("/stream" if stream else ""),
            json={"agent_name": AGENT_NAME, "message": _TRAVEL},
        )
        assert queries == ["绿湾线"]
        assert "尚未对外载客" in response.text


async def test_budget_does_not_reset_between_tools():
    from time import monotonic

    from mercury_agent.infra.middleware.research_guard import ResearchGuard

    run = SearchRun(deadline=monotonic() + 0.02)
    request = SimpleNamespace(
        runtime=SimpleNamespace(context={"research": run}),
        tool_call={"name": "search_web", "id": "one"},
    )
    calls = []

    async def slow(req):
        calls.append(req)
        await asyncio.sleep(1)

    for _ in range(2):
        reply = await ResearchGuard().awrap_tool_call(request, slow)
        assert reply.status == "error"
    assert len(calls) == 1 and not run.remaining()
    assert "超时" in web_answer.incomplete(run)


def test_weather_without_location_asks_once_then_searches(monkeypatch):
    page = dict(_PAGE, Title="杭州天气预报", Content="杭州明天多云，最高气温十一度，最低气温三度。")
    unrelated = dict(_PAGE, Title="税务局", Url="https://example.gov.cn/tax")
    client, model, queries = build(
        monkeypatch,
        [call("search_web", query="杭州 天气预报"), web_reply("杭州明天多云。")],
        public_rows=[unrelated, page],
    )
    with client:
        question = client.post(
            "/api/v1/agent/chat", json={"agent_name": AGENT_NAME, "message": "明天天气如何？"}
        ).json()
        assert "城市" in question["answer"] and not model.seen and not queries
        response = client.post(
            "/api/v1/agent/chat/stream",
            json={"agent_name": AGENT_NAME, "message": "杭州", "thread_id": question["thread_id"]},
        )
        assert queries == ["杭州 天气预报"]
        assert "杭州明天多云" in response.text and "税务局" not in response.text


def test_weather_clarification_uses_only_recent_weather_context():
    from mercury_agent.connectors.weather import weather_clarification

    assert weather_clarification(["杭州美食", "明天天气怎么样"])
    assert not weather_clarification(["杭州天气", "明天天气怎么样"])
    assert not weather_clarification(["明天天气如何", "杭州", "后天会下雨吗"])
    assert not weather_clarification(["明天海淀区天气如何"])


def test_forecast_fallback_only_for_matching_current_table():
    from mercury_agent.connectors.weather import forecast_target

    run = SearchRun(today=date(2026, 12, 31))
    key = run.register("杭州天气预报", "https://www.weather.com.cn/weather/123.shtml")
    source = run.sources[key]
    source.text = "31日（今天） 多云 5/1℃ 1日（明天） 阴 3 /-2℃ 2日（后天） 晴 6/1℃"
    source.published = run.today
    target = forecast_target(["明天天气如何", "杭州"])
    assert target == forecast_target(["杭州明天天气如何"]) == ("杭州", "明天")
    assert not web_answer.forecast_from_table(run, target)
    web_answer.excerpts(source, 0, len(source.text))
    answer = web_answer.forecast_from_table(run, target)
    assert "1月1日" in answer and "阴" in answer and "-2～3℃" in answer and source.url in answer
    assert not web_answer.forecast_from_table(run, ("北京", "明天"))
    source.published = date(2026, 12, 30)
    assert not web_answer.forecast_from_table(run, target)
    assert not forecast_target(["杭州上海明天天气"])
