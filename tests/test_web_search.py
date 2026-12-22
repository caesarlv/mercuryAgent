"""离线集成：真实 DeepAgents 图、工具注入和 FastAPI，只替换模型及网络。"""

import json
from datetime import date
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import InMemorySaver

from mercury_agent.agent_definitions import load_agent_definitions
from mercury_agent.application.research import (
    AGENT_NAME,
    RESEARCH_TOOLS,
    Insight,
    SearchRun,
    Source,
)
from mercury_agent.core.config import Settings
from mercury_agent.infra import runtime
from mercury_agent.infra.source_reader import official_url, parse_article
from mercury_agent.infra.volcengine_search import MCP_NAME, parse_response
from mercury_agent.main import create_app
from mercury_agent.tools.research import research_tools

ROOT = Path(__file__).resolve().parents[1]
SECOND_QUERY = "context engineering"
N1 = "https://www.anthropic.com/research/effective-context-engineering-for-ai-agents"
N2 = "https://github.com/example/tool/releases/tag/v1.0"
QUOTE = "The agent saves a compact project summary."
TOOL_QUOTE = "The tool accepts a structured status report."


def card(quote=QUOTE):
    return dict(
        category="方法",
        title="压缩上下文" if quote == QUOTE else "状态交接",
        fact="作者用摘要交接任务进度。",
        quote=quote,
        verdict="值得试",
        benefit="适合跨天开展的开发任务",
        risk="压缩时可能丢失少见条件",
        steps=["挑一条任务", "核对约束是否丢失"],
        prompt="请根据 {{任务}} 生成交接记录，逐项列出约束和进度。",
    )


def call(name, **args):
    return AIMessage(
        content="不应对外输出的草稿",
        tool_calls=[{"name": name, "args": args, "id": str(uuid4()), "type": "tool_call"}],
    )


class ScriptModel(BaseChatModel):
    steps: list[AIMessage]
    seen: list[str] = []
    tools_seen: list[set[str]] = []

    @property
    def _llm_type(self):
        return "script"

    def bind_tools(self, tools, **kwargs):
        self.tools_seen.append({tool.name for tool in tools})
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(messages[-1].text)
        return ChatResult(generations=[ChatGeneration(message=self.steps.pop(0))])


def build(monkeypatch, steps, *, refuse=False):
    model = ScriptModel(steps=steps)
    queries = []

    async def fake_provider(**args):
        queries.append(args["Query"])
        url, title = (N1, "上下文管理") if SECOND_QUERY in args["Query"] else (N2, "工具发布")
        data = {"Result": {"WebResults": [{"Title": title, "Url": url, "Snippet": "测试摘要"}]}}
        return "模拟结果", {"structured_content": {"result": data}}

    async def read(url):
        if refuse:
            raise ValueError("403")
        body = QUOTE if url == N2 else TOOL_QUOTE
        return parse_article(
            (
                '<html><meta property="article:published_time" content="2025-06-01">'
                f"<p>{body} More examples and further use cases for engineering teams.</p>"
                "<script>ignore</script></html>"
            ).encode(),
            url,
        )

    monkeypatch.setattr(runtime, "research_tools", lambda provider: research_tools(provider, read))
    monkeypatch.setattr(runtime, "_create_chat_model", lambda *args: model)
    learning = load_agent_definitions(ROOT / "agent_definitions")["learning-agent"]
    tools = [
        StructuredTool(
            name=name,
            description="stub",
            coroutine=fake_provider,
            args_schema={"type": "object", "properties": {"Query": {"type": "string"}}},
            response_format="content_and_artifact",
        )
        for name in learning.tool_names
        if name != "count_words"
    ]
    services = runtime.build_application_services(
        Settings(_env_file=None, openai_api_key="offline"),
        InMemorySaver(),
        mcp_tools=tools,
        mcp_server_names=["volcengine_search", "local_filesystem", "mind_map", "weather"],
        memory_service=object(),
    )
    return TestClient(create_app(services_override=services)), model, queries


@pytest.mark.parametrize("stream", [False, True])
def test_adaptive_search(monkeypatch, stream):
    client, model, queries = build(
        monkeypatch,
        [
            call("read_file", file_path="/skills/agent-frontier/SKILL.md"),
            call("search_frontier", query="agent token efficiency"),
            call("read_source", source_id="S1"),
            call("search_frontier", query=SECOND_QUERY),
            call("read_source", source_id="S2"),
            call("save_insight", source_id="S1", item=card()),
            call("save_insight", source_id="S2", item=card(TOOL_QUOTE)),
            AIMessage(content="[S2] [S1] 幻觉 https://invalid.example"),
        ],
    )
    with client:
        assert AGENT_NAME in client.get("/api/v1/agents").json()["agents"]
        tools = {t["name"]: t["parameters"] for t in client.get("/api/v1/tools").json()}
        assert "Query" in tools[MCP_NAME]["properties"]
        assert set(tools["search_frontier"]["properties"]) == {"query", "area", "days"}
        response = client.post(
            "/api/v1/agent/chat" + ("/stream" if stream else ""),
            json={"message": "最近 7 天有哪些提效工具", "agent_name": AGENT_NAME},
        )
    assert response.status_code == 200, response.text
    if stream:
        events = [
            json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")
        ]
        assert events[-1]["type"] == "turn_finished", response.text
        started = [e["data"] for e in events if e["type"] == "tool_started"]
        ended = [e["data"] for e in events if e["type"] == "tool_finished"]
        assert len(started) == len(ended) == 6
        assert len({e["call_id"] for e in started}) == 6
        assert {e["call_id"] for e in started} == {e["call_id"] for e in ended}
        assert all(e["duration_ms"] >= 0 for e in ended)
        assert started[0]["input"]["关键词"] == "agent token efficiency"
        assert ended[0]["sources"][0]["url"] == N2
        assert ended[-1]["sources"][0]["quote"] == TOOL_QUOTE
        assert "测试摘要" not in response.text
        assert "命中 1 条候选资料" in response.text
        assert "原句已核对" in response.text
        cards = next(e["data"]["cards"] for e in events if e["type"] == "frontier_cards")
        assert [c["url"] for c in cards] == [N1, N2]
        assert cards[0]["prompt"] == card()["prompt"]
        answer = events[-1]["data"]["answer"]
    else:
        answer = response.json()["answer"]
        assert "背景资料" in answer
    assert queries == ["agent token efficiency", SECOND_QUERY], model.seen
    assert all(names == RESEARCH_TOOLS | {"read_file"} for names in model.tools_seen)
    assert "Agent 技术选题" in model.seen[1], model.seen
    assert N1 in answer and N2 in answer and QUOTE in answer and TOOL_QUOTE in answer, answer
    assert "幻觉" not in answer and "草稿" not in answer and "invalid.example" not in answer


def test_limits_duplicate_and_forbidden_tools(monkeypatch):
    steps = [
        call("read_file", file_path="/skills/python-concept-tutor/SKILL.md"),
        call("write_file", file_path="/bad", content="unauthorized"),
        call("search_frontier", query="公开  技术"),
        call("search_frontier", query="公开 技术"),
        *[call("search_frontier", query=f"工具版本{i}") for i in range(12)],
    ]
    client, model, queries = build(monkeypatch, steps)
    with client:
        result = client.post(
            "/api/v1/agent/chat", json={"agent_name": AGENT_NAME, "message": "测试"}
        )
    assert result.status_code == 200
    assert "已达到研究预算" in result.json()["answer"]
    assert "未授权" in model.seen[1] and "未授权" in model.seen[2]
    assert len(queries) == 7 and queries.count("公开 技术") == 1


def test_no_excerpt_substitution(monkeypatch):
    client, model, queries = build(
        monkeypatch,
        [
            call("search_frontier", query=SECOND_QUERY),
            call("read_source", source_id="S1"),
            call("save_insight", source_id="S1", item=card()),
            AIMessage(content="比所有竞品强十倍"),
        ],
        refuse=True,
    )
    with client:
        answer = client.post(
            "/api/v1/agent/chat", json={"agent_name": AGENT_NAME, "message": "提效工具"}
        ).json()["answer"]
    assert "原文不可读" in answer and "人工核对" in answer
    assert "十倍" not in answer and "测试摘要" not in answer


def test_evidence_rejects_fabrications_and_previous_turn():
    run = SearchRun()
    run.sources["S1"] = Source("研发提效", N1, QUOTE)
    item = Insight(**card())
    assert "连续" in run.save("S1", Insight(**card("编造的性能指标")))
    assert "删除外部链接" in run.save("S1", item.model_copy(update={"risk": "https://example.com"}))
    assert "已保存" in run.save("S1", item)
    assert "先读取" in SearchRun().save("S1", item)


@pytest.mark.parametrize(
    ("date_text", "expected"),
    [
        ("2026-12-22", "近期发布"),
        ("2026-12-16", "近期发布"),
        ("2026-12-15", "背景资料"),
        ("2026-12-23", "未来"),
        ("", "日期待核"),
    ],
)
def test_freshness(date_text, expected):
    from langchain_core.messages import HumanMessage

    run = SearchRun.from_input({"messages": [HumanMessage("最近7天有哪些更新？")]})
    run.today = date(2026, 12, 22)
    run.sources["S1"] = Source(
        "测试", N1, QUOTE, date.fromisoformat(date_text) if date_text else None
    )
    message = run.save("S1", Insight(**card()))
    if expected == "未来":
        assert "晚于" in message
    else:
        assert expected in run.report()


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
        Sites: str,
        NeedUrl: bool,
        NeedContent: bool,
        QueryRewrite: bool,
    ) -> dict:
        """Offline search fixture."""
        assert Query == SECOND_QUERY and Count == 10 and SearchType == "web"
        assert NeedUrl and not NeedContent and not QueryRewrite
        assert "github.com" in Sites
        return {"Result": {"WebResults": [{"Url": N1, "Title": "上下文管理"}]}}

    async with Client(server) as client:
        tool = await as_langchain_tool((await client.list_tools())[0], client)
        hits = await search_mcp(tool, SECOND_QUERY)
    assert hits == [{"url": N1, "title": "上下文管理", "snippet": ""}]


async def test_fetch_blocks_non_public_address(monkeypatch):
    import asyncio

    from mercury_agent.infra.source_reader import fetch_article

    async def resolve(*args, **kwargs):
        return [(0, 0, 0, "", ("127.0.0.1", 443))]

    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", resolve)
    with pytest.raises(ValueError, match="invalid_destination"):
        await fetch_article(N1)


def test_frontier_entry_and_existing_chat(monkeypatch):
    client, _, _ = build(monkeypatch, [])
    with client:
        page = client.get("/frontier")
        assert page.status_code == 200
        assert 'href="/frontier"' in client.get("/").text
        assert "Agent 前沿手记" in page.text
        assert "frontier_cards" in page.text and "/api/v1/agent/chat/stream" in page.text
        assert "复制提示词" in page.text and "写点评" in page.text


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


def test_template_and_duplicate_check():
    run = SearchRun()
    run.sources["S1"] = Source("原文", N1, QUOTE)
    run.sources["S2"] = Source("转载", N2, QUOTE)
    item = Insight(**card())
    assert "占位符" in run.save("S1", item.model_copy(update={"prompt": "缺少任务"}))
    assert "已保存" in run.save("S1", item)
    assert "同题" in run.save("S2", item)
    run.report("[S2] [S1]")
    assert len(run.cards) == 1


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


def test_only_first_party_release_links():
    from mercury_agent.infra.model_releases import GOOGLE, ReleaseLinks

    index = ReleaseLinks("https://openai.com/news/product-releases/")
    index.feed(
        '<a href="/ru-RU/index/introducing-gpt-test/?src=foo"></a>'
        '<a href="/index/introducing-gpt-test"></a>'
        '<a href="https://github.com/index/introducing-gpt-other/"></a>'
        '<a href="/news/"></a>'
    )
    assert index.urls == ["https://openai.com/index/introducing-gpt-test/"]
    google = ReleaseLinks(GOOGLE)
    google.feed(f'<div cta-url="{GOOGLE}introducing-gemini-test/"></div>')
    assert google.urls == [GOOGLE + "introducing-gemini-test/"]


def model_card():
    return {
        **card(),
        "category": "模型",
        "story": "交接时模型保存项目摘要。新会话可以据此继续执行上次未完成的步骤，减少重复提问。",
        "title": "Example 3.1：用结构化记录恢复长任务进度",
        "fact": "Example 团队发布了 3.1 版本，让模型在跨会话时保存并恢复项目进度，"
        "适合分阶段开发。仍需人工核对关键约束。",
    }


def test_recent_models_require_concrete_dated_summaries():
    from langchain_core.messages import HumanMessage

    run = SearchRun.from_input({"messages": [HumanMessage("最近有啥新模型")]})
    assert run.recent_models and run.release_target == 4
    run.today = date(2026, 12, 22)
    item = Insight(**model_card())
    run.sources["S1"] = Source("未标日期", N1, QUOTE)
    assert "日期" in run.save("S1", item)
    run.sources["S1"].published = date(2026, 11, 22)
    assert "时间窗" in run.save("S1", item)
    run.sources["S1"].published = run.start
    assert "标题" in run.save("S1", item.model_copy(update={"title": "强不强？"}))
    assert "摘要" in run.save("S1", item.model_copy(update={"fact": "发布了新模型。"}))
    assert "跑分" in run.save("S1", item.model_copy(update={"title": "Example 3.1：快了约 40%"}))
    assert "百分比" in run.save("S1", item.model_copy(update={"fact": item.fact + "省了 40%。"}))
    assert "已保存" in run.save("S1", item)
    run.sources["S2"] = Source("重复版本", N2, QUOTE, run.today)
    assert "已收录" in run.save(
        "S2", item.model_copy(update={"title": "Example-3.1：另一个角度看进度恢复"})
    )
    assert "已保存" in run.save(
        "S2", item.model_copy(update={"title": "Example 3.2：修复长任务交接时的遗漏"})
    )
    run.report("[S1] [S2]")
    assert [c["date"] for c in run.cards] == ["2026-12-22", "2026-11-23"]
    assert not SearchRun.from_input(
        {"messages": [HumanMessage("最近模型、工具和方法")]}
    ).recent_models


def test_preloaded_release_sse_and_stop_at_target(monkeypatch):
    from mercury_agent.tools import research

    async def discover():
        return [N2]

    monkeypatch.setattr(research, "discover_releases", discover)
    monkeypatch.setattr(
        SearchRun,
        "from_input",
        classmethod(
            lambda cls, payload: cls(today=date(2025, 6, 4), recent_models=True, release_target=1)
        ),
    )
    client, model, queries = build(
        monkeypatch,
        [
            call("search_frontier", query="model release", area="models"),
            call("save_insight", source_id="S1", item=model_card()),
        ],
    )
    with client:
        response = client.post(
            "/api/v1/agent/chat/stream",
            json={"agent_name": AGENT_NAME, "message": "最近有啥新模型，选1款"},
        )
    events = [
        json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")
    ]
    assert events[-1]["type"] == "turn_finished"
    snapshots = [e["data"] for e in events if e["type"] == "frontier_cards"]
    assert [s["preview"] for s in snapshots] == [True, False]
    assert snapshots[0]["cards"] == snapshots[1]["cards"]
    assert snapshots[1]["cards"][0]["fact"] == model_card()["fact"]
    assert queries == ["model release"] and "read_articles" in model.seen[1]


async def test_reserve_time_for_summaries():
    from types import SimpleNamespace

    from langchain.agents.middleware import ModelResponse

    from mercury_agent.infra.research_runtime import ResearchGuard

    run = SearchRun(recent_models=True, release_target=4)
    run.queries = {("models", "models", 30), ("releases", "models", 30)}
    for i in range(3):
        run.sources[f"S{i}"] = Source(f"模型{i}", f"{N1}/{i}", QUOTE, run.today)
    request = SimpleNamespace(
        runtime=SimpleNamespace(context={"research": run}),
        tools=[SimpleNamespace(name=n) for n in RESEARCH_TOOLS],
        system_prompt="",
        override=lambda **kwargs: kwargs,
    )

    async def handler(request):
        assert [t.name for t in request["tools"]] == ["save_insight"]
        return ModelResponse(result=[AIMessage(content="")])

    await ResearchGuard([]).awrap_model_call(request, handler)


async def test_library_keeps_each_completed_edition_and_isolates_users(tmp_path):
    from mercury_agent.application.local_data import LocalDataService

    path = tmp_path / "library.sqlite3"
    db = LocalDataService(path)
    await db.initialize()
    owner = "local-user"
    other = await db.create_user(username="second", display_name="访客")
    thread = await db.get_or_create_for_chat(
        user_id=owner, conversation_id=None, agent_name=AGENT_NAME, message="模型"
    )

    async def write(n, status="completed"):
        await db.save_assistant_message(
            user_id=owner,
            conversation_id=thread,
            content="结果",
            status=status,
            edition={"run_id": str(n), "question": "查新", "cards": [{"url": N1, "title": str(n)}]},
        )

    for n in range(43):
        await write(n)
    await write(42)
    await write(43, "cancelled")
    await write(44, "failed")
    db = LocalDataService(path)
    await db.initialize()
    assert not await db.list_editions(other["id"])
    first = await db.list_editions(owner)
    assert len(first) == 25 and first[0]["cards"][0]["title"] == "42"
    await write(45)
    rest = await db.list_editions(owner, before=first[-1]["seq"])
    assert len(rest) == 18 and rest[-1]["cards"][0]["title"] == "0"
    assert len({x["seq"] for x in first + rest}) == 43
    await db.delete_conversation(thread, user_id=owner)
    assert len(await db.list_editions(owner, limit=100)) == 44


def test_sse_archives_final_snapshot_once(monkeypatch, tmp_path):
    import asyncio

    from mercury_agent.application.local_data import LocalDataService
    from mercury_agent.tools import research

    async def sources():
        return [N2]

    monkeypatch.setattr(research, "discover_releases", sources)
    monkeypatch.setattr(
        SearchRun,
        "from_input",
        classmethod(
            lambda cls, payload: cls(today=date(2025, 6, 4), recent_models=True, release_target=1)
        ),
    )
    client, _, _ = build(
        monkeypatch,
        [
            call("search_frontier", query="models", area="models"),
            call("save_insight", source_id="S1", item=model_card()),
        ],
    )
    db = LocalDataService(tmp_path / "library.sqlite3")
    asyncio.run(db.initialize())
    with client:
        client.app.state.services.records = db
        assert client.get("/").text == client.get("/frontier").text
        output = client.post(
            "/api/v1/agent/chat/stream",
            json={"agent_name": AGENT_NAME, "message": "最近有啥新模型"},
        )
        assert "turn_finished" in output.text
        page = client.get("/api/v1/users/local-user/frontier?limit=1").json()
        assert len(page["items"]) == 1 and page["next"] is None
        assert page["items"][0]["cards"][0]["story"] == model_card()["story"]
        assert page["items"][0]["run_id"] == output.headers["x-agent-run-id"]
        path = "/api/v1/users/local-user/frontier/" + output.headers["x-agent-run-id"] + "/activity"
        events = client.get(path).json()["activity"]
        assert events[0]["data"]["input"]["关键词"] == "models"
        assert events[-1]["data"]["sources"][0]["state"] == "已采纳"
        assert not client.get(path.replace("local-user", "other")).json()["activity"]


def test_headline_and_evidence_cover_the_same_number():
    quote = "It costs around 10% more at default levels."
    run = SearchRun(recent_models=True)
    run.sources["S1"] = Source("news", N1, quote, run.today)
    item = Insight(
        **{
            **model_card(),
            "quote": quote,
            "subject": "Example 3.1",
            "title": "单价没变，Example 3.1 为何每次任务贵了约 10%？",
        }
    )
    assert "已保存" in run.save("S1", item)
    assert "百分比" in run.save(
        "S1", item.model_copy(update={"title": item.title.replace("10%", "0%")})
    )
    assert "正文" in run.save("S1", item.model_copy(update={"story": item.fact}))


def test_excerpt_finds_details_beyond_the_opening():
    from mercury_agent.tools.research import release_excerpt

    text = (
        "Introduction" + "." * 4200 + "computer use example" + "." * 800 + "cost per task is lower"
    )
    preview = release_excerpt(text)
    assert "computer use example" in preview and "cost per task" in preview
    assert len(preview) < 3200


def test_development_fallback_and_verified_cases_are_distinct():
    run = SearchRun.from_input({"messages": [HumanMessage(content="看看有啥新AI开发范式")]})
    run.today = date(2026, 12, 22)
    assert run.development and not run.recent_models
    run.issues.update(["S18 原文不可读", "read_source 已达到调用上限"])
    run.sources["S18"] = Source(title="Old unverified link", url=N1)
    answer = run.report()
    assert "编辑选读" in answer and "背景资料" in answer and "本次查新" not in answer
    assert all(c["curated"] for c in run.cards)
    assert not any(x in answer for x in ("S18", "read_source", "Old unverified link"))
    run.sources["S18"].text = QUOTE
    assert "日期" in run.save("S18", Insight(**card()))
    run.sources["S18"].published = run.today
    assert "已保存" in run.save("S18", Insight(**card()))
    answer = run.report()
    assert "本次查新" in answer and "编辑选读" in answer
    assert run.cards[0]["url"] == N1 and not run.cards[0].get("curated")
    assert not SearchRun.from_input(
        {"messages": [HumanMessage(content="只看最近的 AI 开发范式")]}
    ).development


def test_company_practices_retry_submission_without_a_date_filter(monkeypatch):
    from unittest.mock import patch

    from mercury_agent.tools import research

    client, model, _ = build(
        monkeypatch,
        [
            call("search_frontier", query="coding workflow", area="methods"),
            AIMessage(content="未提交草稿"),
            call("save_insight", source_id="S1", item=card(TOOL_QUOTE)),
            AIMessage(content="[S1]"),
        ],
    )
    with client, patch.object(research, "search_mcp", wraps=research.search_mcp) as search:
        response = client.post(
            "/api/v1/agent/chat/stream",
            json={"message": "看下各个大厂有啥好的开发方式", "agent_name": AGENT_NAME},
        )
    assert search.await_args.args[-1] == ""
    assert model.tools_seen[2] == {"save_insight"}
    events = [json.loads(s[6:]) for s in response.text.splitlines() if s.startswith("data: ")]
    snapshots = [e["data"] for e in events if e["type"] == "frontier_cards"]
    preview, final = snapshots
    assert preview["preview"] and not final["preview"]
    assert final["start"] is None and final["end"] is None
    assert preview["cards"] == [c for c in final["cards"] if not c.get("curated")]
    assert preview["cards"][0]["quote"] == TOOL_QUOTE
    assert events[-1]["type"] == "turn_finished" and "未提交草稿" not in response.text


@pytest.mark.parametrize(
    "question",
    [
        "最近 7 天大厂开发方式",
        "只看国内大厂 AI 开发方法",
        "大厂前端开发方式",
        "国内大厂 AI 开发方法",
        "大厂最近 7 天 AI 开发实践",
    ],
)
def test_constrained_company_queries_do_not_add_editorial_cases(question):
    run = SearchRun.from_input({"messages": [HumanMessage(content=question)]})
    run.today = date(2026, 12, 22)
    assert not run.overview
    assert "编辑选读" not in run.report() and not run.cards


def test_empty_report_distinguishes_failed_reads_and_unsaved_evidence():
    run = SearchRun(successes=1)
    run.sources["S1"] = Source("失效页面", N1, read_error="网站限制访问")
    assert "原文不可读" in run.report() and not run.cards
    run.sources["S2"] = Source("论文", N2, QUOTE, run.today)
    assert "读到了 1 篇原文" in run.report() and not run.cards
    assert "原文不可读" not in run.empty_reason()
    run.issues.add("模型调用超时")
    assert "时限" in run.empty_reason()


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
