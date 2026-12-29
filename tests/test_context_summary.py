"""渐进式上下文压缩：历史切分、滚动摘要复用与增量、失败降级、中间件注入。"""

import asyncio
import json
from types import SimpleNamespace

from langchain.agents.middleware import ModelRequest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from mercury_agent.connectors.budget import ToolResultBudget, budget_messages
from mercury_agent.connectors.config import ConnectorSettings
from mercury_agent.connectors.context import as_user
from mercury_agent.connectors.context_summary import (
    NOTE_TITLE,
    ContextCompactor,
    SummaryStore,
    render_history,
    split_history,
    with_summary,
)
from mercury_agent.connectors.results import ResultStore

FILE = "local_filesystem_read_text_file"
AGENT = "agent-x"
USER = "alice"


def _turn(question, answer, call_id):
    return [
        HumanMessage(question),
        AIMessage("", tool_calls=[dict(name=FILE, args={}, id=call_id)]),
        ToolMessage("结果", name=FILE, tool_call_id=call_id),
        AIMessage(answer),
    ]


class FakeSummaryModel:
    """记录每次压缩调用的提示，按需返回固定摘要或抛错。"""

    def __init__(self, reply="用户确认了报销规则；待办：补充发票。", fail=False):
        self.reply = reply
        self.fail = fail
        self.prompts: list[str] = []

    async def ainvoke(self, messages):
        self.prompts.append(messages[-1].content)
        if self.fail:
            raise RuntimeError("gateway timeout")
        return AIMessage(self.reply)


def test_split_history_keeps_complete_turns_and_system_messages():
    system = SystemMessage("规则")
    old = _turn("旧" * 2000, "旧答复", "old-1")
    recent = _turn("上一问", "上一答", "r-1")
    current = _turn("新" * 3000, "新答复", "c-1")
    messages = [system, *old, *recent, *current]

    dropped, kept = split_history(messages, 200)
    # 系统指令始终保留；溢出的旧轮次进 dropped，其余轮次与当前轮次保留。
    assert [m for m in dropped if not isinstance(m, SystemMessage)] == old
    assert kept == [system, *recent, *current]
    # 与原有预算裁剪结果等价。
    assert budget_messages(messages, 2000, history_limit=200) == [system, *recent, *current]
    # 没有溢出时不裁任何内容。
    assert split_history(messages, 10**8) == ([], messages)


def test_render_history_skips_system_and_bounds_size():
    messages = [
        SystemMessage("内部规则"),
        HumanMessage("帮我查报销"),
        AIMessage("", tool_calls=[dict(name=FILE, args={"path": "/a"}, id="1")]),
        ToolMessage("很长的结果" * 400, name=FILE, tool_call_id="1"),
        AIMessage("查到了"),
    ]
    rendered = render_history(messages, limit=800)
    assert "内部规则" not in rendered
    assert "用户：帮我查报销" in rendered
    assert "调用工具：local_filesystem_read_text_file" in rendered
    assert "工具 local_filesystem_read_text_file 返回：" in rendered
    assert len(rendered) <= 800


def test_rolling_summary_is_cached_and_incremental(tmp_path):
    model = FakeSummaryModel()
    compactor = ContextCompactor(tmp_path, model, summary_chars=200)
    scope = (USER, "thread-1", AGENT)
    old = _turn("第一轮问题", "第一轮回答", "a")
    dropped = list(old)

    first = asyncio.run(compactor.compact(dropped, scope))
    assert first == model.reply
    assert len(model.prompts) == 1

    # 覆盖范围不变：复用缓存摘要，不再调用模型。
    assert asyncio.run(compactor.compact(dropped, scope)) == first
    assert len(model.prompts) == 1

    # 新增旧轮次：增量送模型的内容只包含新增部分和已有摘要。
    dropped.extend(_turn("第二轮问题", "第二轮回答", "b"))
    second = asyncio.run(compactor.compact(dropped, scope))
    assert second == model.reply
    assert len(model.prompts) == 2
    assert "已有摘要：\n" + first in model.prompts[1]
    assert "第一轮问题" not in model.prompts[1]
    assert "第二轮问题" in model.prompts[1]

    # 新实例从磁盘恢复，不依赖进程内缓存。
    fresh = ContextCompactor(tmp_path, model, summary_chars=200)
    assert asyncio.run(fresh.compact(dropped, scope)) == second
    assert len(model.prompts) == 2
    assert SummaryStore(tmp_path).load(scope)["count"] == len(dropped)


def test_compactor_failure_falls_back_to_trimming(tmp_path):
    model = FakeSummaryModel(fail=True)
    compactor = ContextCompactor(tmp_path, model, summary_chars=200, timeout=0.5)
    scope = (USER, "thread-2", AGENT)
    dropped = _turn("问题", "回答", "a")

    assert asyncio.run(compactor.compact(dropped, scope)) is None
    assert asyncio.run(compactor.compact([], scope)) is None
    assert asyncio.run(compactor.compact(dropped, None)) is None
    # 失败时不落盘无效摘要。
    assert SummaryStore(tmp_path).load(scope) is None


def test_with_summary_does_not_mutate_input():
    original = SystemMessage("基础提示")
    result = with_summary(original, "摘要内容")
    assert original.content == "基础提示"
    assert result.content.startswith("基础提示")
    assert NOTE_TITLE in result.content and "摘要内容" in result.content
    assert with_summary(original, "") is original
    assert NOTE_TITLE in with_summary(None, "只有摘要").content


def test_budget_middleware_injects_summary_and_records_context_usage(tmp_path):
    store_result = ResultStore(tmp_path, 60, 50000)
    model = FakeSummaryModel()
    compactor = ContextCompactor(tmp_path, model, summary_chars=200)
    settings = ConnectorSettings(history_context_chars=2048)
    guard = ToolResultBudget(
        store_result,
        AGENT,
        lambda user, name: True,
        settings,
        active=lambda user: asyncio.sleep(0, True),
        compactor=compactor,
    )

    old = _turn("旧" * 3000, "旧答复", "old-1")
    current = _turn("新" * 1200, "新答复", "new-1")
    messages = [*old, *current]
    runtime = SimpleNamespace(
        config={"configurable": {"thread_id": "thread-3"}},
        context={"token_usage": {}},
    )
    request = ModelRequest(
        model=None,
        tools=[],
        messages=messages,
        system_message=SystemMessage("你是助手"),
        runtime=runtime,
    )
    seen = {}

    async def shown(request):
        seen["messages"] = request.messages
        seen["system"] = request.system_message
        return "ok"

    async def run():
        with as_user(USER):
            return await guard.awrap_model_call(request, shown)

    assert asyncio.run(run()) == "ok"
    assert len(model.prompts) == 1
    # 旧轮次被裁，但摘要进入系统提示，原始消息列表未被修改。
    assert seen["messages"] == current
    assert NOTE_TITLE in seen["system"].content
    assert "你是助手" in seen["system"].content
    assert len(messages) == len(old) + len(current)
    usage = runtime.context["token_usage"]
    assert usage["context_budget_chars"] == settings.tool_context_chars
    assert usage["context_dropped_messages"] == len(old)
    assert usage["context_summary_chars"] == len(model.reply)
    assert usage["context_chars"] > 0


def test_without_compactor_history_is_still_dropped(tmp_path):
    """未配置摘要模型时保持原有行为：仅裁剪模型视图，不注入任何摘要。"""
    guard = ToolResultBudget(
        ResultStore(tmp_path, 60, 50000),
        AGENT,
        lambda user, name: True,
        ConnectorSettings(history_context_chars=2048),
        active=lambda user: asyncio.sleep(0, True),
    )
    old = _turn("旧" * 3000, "旧答复", "old-1")
    current = _turn("新" * 1200, "新答复", "new-1")
    runtime = SimpleNamespace(
        config={"configurable": {"thread_id": "thread-4"}},
        context={"token_usage": {}},
    )
    request = ModelRequest(
        model=None,
        tools=[],
        messages=[*old, *current],
        system_message=SystemMessage("你是助手"),
        runtime=runtime,
    )
    seen = {}

    async def shown(request):
        seen["system"] = request.system_message
        return request.messages

    async def run():
        with as_user(USER):
            return await guard.awrap_model_call(request, shown)

    assert asyncio.run(run()) == current
    assert seen["system"].content == "你是助手"
    assert json.loads(json.dumps(runtime.context["token_usage"]))["context_summary_chars"] == 0
