"""离线执行完整 Agent 图，核对工具发现、分页及真正写入的 checkpoint。"""

import os
import re
import time
from types import SimpleNamespace

import pytest
from langchain.agents.middleware import ModelRequest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError

from mercury_agent.agent_definitions import AgentDefinition
from mercury_agent.application.run_policy import RunPolicies
from mercury_agent.application.services import AgentRuntimeService
from mercury_agent.connectors.budget import ToolResultBudget, budget_messages
from mercury_agent.connectors.config import ConnectorSettings
from mercury_agent.connectors.context import as_user
from mercury_agent.connectors.results import RESULT_KEY, ResultStore
from mercury_agent.connectors.selection import ToolSelectorMiddleware
from mercury_agent.connectors.service import ConnectorService
from mercury_agent.core.errors import AgentStepLimitError
from mercury_agent.infra.runtime_factories import DeepAgentsRuntimeFactory, ReActRuntimeFactory

FILE = "local_filesystem_read_text_file"
WEATHER = "weather_get_forecast"


class Model(BaseChatModel):
    seen: list = []
    turns: list = []

    @property
    def _llm_type(self):
        return "offline"

    def bind_tools(self, tools, **kwargs):
        self.seen.append({t.name for t in tools})
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.turns.append(messages)
        last = messages[-1]
        step = len(self.turns)
        if step == 1:
            name, args = "search_tools", {"query": FILE}
        elif step == 2:
            name, args = FILE, {"path": "sample"}
        elif step == 3:
            ref = re.search(r"result_id=(\w+) offset=0 next_offset=(\d+)", last.text)
            assert ref, last
            name, args = "read_result", {"result_id": ref[1], "offset": int(ref[2]), "limit": 6000}
        else:
            return ChatResult(generations=[ChatGeneration(message=AIMessage("完成"))])
        msg = AIMessage("", tool_calls=[{"id": f"t{step}", "name": name, "args": args}])
        return ChatResult(generations=[ChatGeneration(message=msg)])


@pytest.mark.parametrize("factory", [ReActRuntimeFactory, DeepAgentsRuntimeFactory])
async def test_discover_call_page_and_reset(tmp_path, factory):
    model = Model()
    saver = InMemorySaver()
    settings = ConnectorSettings(connector_top_k=1)
    local = {"weather": {"command": "fake"}, "local_filesystem": {"command": "fake", "args": ["."]}}
    calls = []

    class Pool:
        async def close(self):
            pass

        async def invoke(self, server, user, revision, config, tool, arguments):
            calls.append((server, user, tool, arguments))
            return ToolMessage(
                "天" * 900 + "分页成功" + "内" * 100000 + "正文尾部",
                artifact={"detail": "secret-tail" * 10000},
                tool_call_id="upstream",
            )

    async with ConnectorService(settings, tmp_path / "app.db", local, pool=Pool()) as service:
        names = [FILE, WEATHER, "local_filesystem_list_directory", "weather_get_alerts"]
        definition = AgentDefinition(
            name="assistant",
            version="1",
            model="fake",
            runtime_type="react",
            managed=True,
            system_prompt="test",
            tool_names=names,
            skill_names=[],
        )
        runtime = factory(service).create(
            definition=definition,
            model=model,
            tools=[service.proxy(service.registry.tools[n]) for n in names],
            skill_sources=[],
            approval_required_tools=[],
            checkpointer=saver,
            skills_root=tmp_path,
        )
        cfg = {"configurable": {"thread_id": "chat-1"}}
        with as_user("alice"):
            await runtime.ainvoke(
                {"messages": [HumanMessage("北京明天天气预报")]},
                config=cfg,
                context={"user_id": "alice"},
            )
            assert model.seen[0] == {"search_tools"}
            assert model.seen[1] == {"search_tools", FILE}
            assert "read_result" in model.seen[2]
            assert "分页成功" in model.turns[3][-1].text
            assert (
                len(model.turns[3][-1].text.split("\n", 1)[1]) == settings.tool_inline_chars - 160
            )
            assert calls == [("local_filesystem", "alice", "read_text_file", {"path": "sample"})]
            for record in saver.list(cfg):
                assert "secret-tail" not in repr(record)
                assert "正文尾部" not in repr(record)
            state = (await runtime.aget_state(cfg)).values["messages"]
            assert len([m for m in state if isinstance(m, ToolMessage)]) == 3
            assert len(list((tmp_path / "tool-results").glob("*.result"))) == 1
            await runtime.ainvoke(
                {"messages": [HumanMessage("天气预报")]}, config=cfg, context={"user_id": "alice"}
            )
            assert model.seen[-1] == {"search_tools"}


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("threshold", [3, 9])
async def test_managed_agent_finishes_at_its_tool_threshold(tmp_path, stream, threshold):
    from langchain_core.tools import tool

    @tool
    def lookup(page: int) -> str:
        """Read one test page."""
        return f"page {page}"

    class PagingModel(Model):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            used = sum(isinstance(m, ToolMessage) for m in messages)
            if "本轮工具调用已达上限" in messages[0].text:
                assert not used and isinstance(messages[-1], HumanMessage)
                assert all(f"page {i}" in messages[-1].text for i in range(threshold))
                assert f"page {threshold}" not in messages[-1].text
                msg = AIMessage("已根据资料汇总")
            else:
                msg = AIMessage(
                    "", tool_calls=[{"id": f"p{used}", "name": "lookup", "args": {"page": used}}]
                )
            return ChatResult(generations=[ChatGeneration(message=msg)])

    policies = RunPolicies(tmp_path / "limits.json", 12000, 5840)
    runtime = DeepAgentsRuntimeFactory(policies=policies).create(
        definition=AgentDefinition(
            name="general",
            version="1",
            model="fake",
            runtime_type="deepagents",
            managed=True,
            system_prompt="test",
            tool_names=["lookup"],
            skill_names=[],
        ),
        model=PagingModel(),
        tools=[lookup],
        skill_sources=[],
        approval_required_tools=[],
        checkpointer=InMemorySaver(),
        skills_root=tmp_path,
    )
    if threshold != 9:
        policies.save("general", 0, {"tool_calls": threshold})
    service = AgentRuntimeService(runtime)
    if stream:
        events = [event async for event in service.stream_events("读取多页资料", "chat")]
        assert any(d.get("delta") == "已根据资料汇总" for _, d in events)
    else:
        assert (await service.chat("读取多页资料", "chat")).answer == "已根据资料汇总"


async def test_graph_limit_is_reported_separately_from_model_failure():
    class Exhausted:
        async def aget_state(self, config):
            return None

        async def astream_events(self, *args, **kwargs):
            yield {"event": "on_chain_start"}
            raise GraphRecursionError("out of steps")

    with pytest.raises(AgentStepLimitError):
        async for _ in AgentRuntimeService(Exhausted()).stream_events("测试", "thread"):
            pass


def test_page_boundaries_expiry_quota_and_scope(tmp_path):
    store = ResultStore(tmp_path, 60, 12000)
    scope = ("alice", "thread", "assistant", FILE)
    text = "🎵你a" * 1000
    msg = ToolMessage(text, tool_call_id="1", artifact={"data": "tail"})
    compact = store.compact(msg, scope, 512)
    ref = compact.artifact[RESULT_KEY]
    assert len(compact.text) <= 512
    offset = 0
    chunks = []
    while True:
        head, piece = store.page(scope, ref, offset, 101).split("\n", 1)
        chunks.append(piece)
        cursor = head.split("next_offset=")[1]
        if cursor == "结束":
            break
        offset = int(cursor)
    assert "".join(chunks) == text
    with pytest.raises(ValueError):
        store.page(scope, ref, len(text.encode()), 100)
    for pos in range(len(scope)):
        other = list(scope)
        other[pos] = "other"
        with pytest.raises(FileNotFoundError):
            store.page(other, ref, 0, 100)
    with pytest.raises(FileNotFoundError):
        ResultStore(tmp_path / "second", 60, 12000).page(scope, ref, 0, 100)
    for bad in ["../etc", "a" * 128]:
        with pytest.raises(ValueError):
            store.page(scope, bad, 0, 100)
    with pytest.raises(ValueError):
        store.compact(msg, scope, 512)
    (path,) = store.root.iterdir()
    os.utime(path, (time.time() - 61,) * 2)
    with pytest.raises(ValueError):
        store.page(scope, ref, 0, 100)
    store.cleanup()
    assert not path.exists()


def test_artifact_alone_is_offloaded(tmp_path):
    store = ResultStore(tmp_path, 60, 100000)
    scope = ("alice", "thread", "agent", "example")
    message = ToolMessage("ok", artifact={"detail": "A" * 10000}, tool_call_id="1")
    compact = store.compact(message, scope, 512)
    assert set(compact.artifact) == {RESULT_KEY}
    assert len(compact.text) < 512
    assert "A" * 10000 not in repr(compact)
    assert b"A" * 10000 in next(store.root.iterdir()).read_bytes()
    assert store.page(scope, compact.artifact[RESULT_KEY], 0, 900).endswith("\nok")


def test_aggregate_budget_and_call_pairing():
    messages = [HumanMessage("任务")]
    for i in range(6):
        messages.extend(
            [
                AIMessage("", tool_calls=[dict(name=FILE, args={}, id=str(i))]),
                ToolMessage("x" * 1000, artifact={"ok": True}, tool_call_id=str(i)),
            ]
        )
    visible = budget_messages(messages, 2100)
    results = [m for m in visible if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in results] == list(map(str, range(6)))
    assert sum(len(m.text) for m in results) <= 2100
    assert results[-1].text == "x" * 1000
    assert all(m.artifact is None for m in results)
    assert messages[2].artifact and len(messages[2].text) == 1000


async def test_only_discovery_can_expand_tools_and_cannot_bypass_auth():
    guard = ToolSelectorMiddleware(
        {FILE: "读取文件", WEATHER: "天气预报", "extra": "other"},
        allowed=lambda user, name: user == "alice" or name != FILE,
        sizes={FILE: 50, WEATHER: 50, "extra": 999},
        schema_budget=75,
    )

    async def shown(request):
        return [t["name"] for t in request.tools]

    async def visible(user, source):
        with as_user(user):
            request = ModelRequest(
                model=None,
                tools=[{"name": n} for n in [FILE, WEATHER, "extra", "search_tools"]],
                messages=[
                    HumanMessage("天气预报"),
                    ToolMessage(
                        "text",
                        name=source,
                        tool_call_id="test",
                        artifact={"selected": ["extra", FILE]},
                    ),
                ],
            )
            return await guard.awrap_model_call(request, shown)

    assert await visible("alice", "search_tools") == [FILE, "search_tools"]
    assert await visible("bob", "search_tools") == ["search_tools"]
    assert await visible("alice", WEATHER) == ["search_tools"]


def test_history_budget_preserves_complete_turns_and_system_instructions():
    old = [
        HumanMessage("旧" * 2000),
        AIMessage("", tool_calls=[dict(name=FILE, args={}, id="old")]),
        ToolMessage("旧结果", tool_call_id="old"),
    ]
    system = SystemMessage("规则")
    recent = [HumanMessage("上一问"), AIMessage("上一答")]
    current = [
        HumanMessage("新" * 3000),
        AIMessage("", tool_calls=[dict(name=FILE, args={}, id="a")]),
        ToolMessage("新结果", tool_call_id="a"),
    ]
    messages = [system, *old, *recent, *current]
    assert budget_messages(messages, 2000, history_limit=50) == [system, *recent, *current]
    assert len(messages) == 9


async def test_parallel_discovery_respects_per_turn_limit():
    selector = ToolSelectorMiddleware({FILE: "读取", WEATHER: "天气"}, allowed=lambda *_: True)
    calls = [dict(name="search_tools", args={"query": FILE}, id=str(i)) for i in range(4)]
    runtime = SimpleNamespace(
        state={"messages": [HumanMessage("查看天气"), AIMessage("", tool_calls=calls)]},
        tool_call_id="3",
        tools=[{"name": FILE}, {"name": WEATHER}],
    )
    search = selector.tools[0].coroutine
    assert "已用完" in (await search(FILE, runtime)).content
    runtime.tool_call_id = "2"
    assert FILE in (await search(FILE, runtime)).artifact["selected"]


async def test_reader_rechecks_access_and_limits_page_size(tmp_path):
    store = ResultStore(tmp_path, 60, 50000)
    scope = ("alice", "thread", "agent", FILE)
    result = store.compact(ToolMessage("z" * 12000, name=FILE, tool_call_id="1"), scope, 1024)
    ref = result.artifact[RESULT_KEY]
    runtime = SimpleNamespace(
        state={"messages": [HumanMessage("查询"), result]},
        config={"configurable": {"thread_id": "thread"}},
    )
    granted = {FILE}

    async def active(user):
        return user == "alice"

    guard = ToolResultBudget(
        store, "agent", lambda user, name: name in granted, ConnectorSettings(), active
    )
    read = guard.tools[0].coroutine
    with as_user("alice"):
        assert (
            len((await read(ref, runtime, limit=10**9)).split("\n", 1)[1])
            == guard.inline_limit - 160
        )
        granted.clear()
        assert "不可用" in await read(ref, runtime)
        granted.add(FILE)
        runtime.state["messages"].pop()
        assert "不可用" in await read(ref, runtime)


@pytest.mark.parametrize("kb", ["knowledge_search", "query_agent_library", "ask_knowledge_agent"])
async def test_initial_tools_are_fixed_and_guessed_calls_are_rejected(kb):
    web = "volcengine_search_web_search"
    direct = [web, kb, "graph_search"]
    hidden = [FILE, WEATHER, "memory_add", "memory_search", "count_words", "read_file"]
    catalog = {name: name for name in direct + hidden}
    selector = ToolSelectorMiddleware(catalog, allowed=lambda user, name: name != "memory_add")
    tools = [{"name": name} for name in [*catalog, "search_tools", "read_result"]]
    history = [HumanMessage("天气预报，读取文件，数一下字数")]
    request = ModelRequest(model=None, tools=tools, messages=history)

    async def visible(request):
        return [t["name"] for t in request.tools]

    assert await selector.awrap_model_call(request, visible) == [*direct, "search_tools"]
    runtime = SimpleNamespace(tools=tools, state={"messages": history}, tool_call_id="find")
    call = SimpleNamespace(
        runtime=runtime, state=runtime.state, tool_call={"id": "guess", "name": FILE}
    )

    async def execute(request):
        return "executed"

    assert (await selector.awrap_tool_call(call, execute)).status == "error"
    search = selector.tools[0].coroutine
    assert "memory_add" not in (await search("memory_add", runtime)).artifact["selected"]
    history.append(await search(FILE, runtime))
    assert await selector.awrap_tool_call(call, execute) == "executed"
    history.append(HumanMessage("再来一次"))
    assert (await selector.awrap_tool_call(call, execute)).status == "error"


async def test_old_result_needs_discovery_before_paging_again():
    selector = ToolSelectorMiddleware({FILE: "读取文件"}, allowed=lambda *_: True)
    tools = [{"name": name} for name in (FILE, "search_tools", "read_result")]
    history = [
        HumanMessage("读文件"),
        ToolMessage("预览", name=FILE, tool_call_id="1", artifact={RESULT_KEY: "a" * 32}),
        HumanMessage("续读"),
    ]
    runtime = SimpleNamespace(tools=tools, state={"messages": history}, tool_call_id="find")

    async def visible(request):
        return [t["name"] for t in request.tools]

    async def current():
        request = ModelRequest(model=None, tools=tools, messages=history)
        return await selector.awrap_model_call(request, visible)

    assert await current() == ["search_tools"]
    history.append(await selector.tools[0].coroutine("read_result", runtime))
    assert "read_result" in await current()
