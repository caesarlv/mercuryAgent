"""渐进式上下文压缩：历史切分、滚动摘要复用与增量、失败降级、中间件注入。"""

import asyncio
import json

from langchain.agents.middleware import ModelRequest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.constants import TAG_NOSTREAM
from langgraph.runtime import Runtime

from mercury_agent.connectors.budget import ToolResultBudget, budget_messages
from mercury_agent.connectors.config import ConnectorSettings
from mercury_agent.connectors.context import as_user
from mercury_agent.connectors.context_summary import (
    NOTE_TITLE,
    ContextCompactor,
    render_history,
    split_history,
    valid_summary,
    with_summary,
)
from mercury_agent.connectors.context_tokens import estimate_tokens, input_budget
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
        self.requests = []
        self.configs = []

    async def ainvoke(self, messages, *, config):
        self.prompts.append(messages[-1].content)
        self.requests.append(messages)
        self.configs.append(config)
        if self.fail:
            raise RuntimeError("网关错误含私密原文")
        return AIMessage(
            self.reply, usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
        )


def _structured(city="北京"):
    return {
        "summary": f"整理{city}差旅报销",
        "task_state": {
            "goal": "整理差旅报销",
            "constraints": ["不发邮件"],
            "decisions": [f"城市为{city}"],
            "facts": ["日期待核实"],
            "progress": ["已核对凭据"],
            "artifacts": ["报销清单.xlsx"],
            "pending": ["补充发票"],
            "next_steps": ["核对日期"],
        },
    }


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


async def test_only_allowed_text_reaches_summary_model():
    model = FakeSummaryModel()
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,私密图片"}}
    messages = [
        SystemMessage("私密规则"),
        HumanMessage([image, {"type": "text", "text": "核对发票"}]),
        AIMessage(
            [{"type": "reasoning", "reasoning": "私密推理"}],
            tool_calls=[dict(name=FILE, args={"path": "私密参数"}, id="a")],
        ),
        ToolMessage(
            [image, {"type": "text", "text": "存在"}],
            name=FILE,
            tool_call_id="a",
            artifact={"data": "私密附件"},
        ),
    ]
    compactor = ContextCompactor(model)
    assert await compactor.compact([messages[0], HumanMessage([image])], None) is None
    state = await compactor.compact(messages, None)
    assert valid_summary(messages, state)
    assert len(model.prompts) == 1 and "私密" not in model.prompts[0]
    assert all(s in model.prompts[0] for s in ("核对发票", FILE, "存在"))


async def test_rolling_summary_is_cached_and_incremental():
    model, usage = FakeSummaryModel(), {}
    compactor = ContextCompactor(model, summary_chars=200)
    dropped = _turn("第一轮问题", "第一轮回答", "a")
    first = await compactor.compact(dropped, None, usage=usage)
    assert first["summary"] == model.reply
    assert not any(first["task_state"].values())
    assert model.configs[0]["metadata"]["lc_source"] == "summarization"
    assert TAG_NOSTREAM in model.configs[0]["tags"]
    assert await compactor.compact(dropped, first, usage=usage) == first
    assert len(model.prompts) == 1

    dropped.extend(_turn("第二轮问题", "第二轮回答", "b"))
    assert valid_summary(dropped, first)
    second = await compactor.compact(dropped, first, usage=usage)
    assert second["count"] == len(dropped) and second["offset"] == 0
    assert "已有摘要：\n" + first["summary"] in model.prompts[1]
    assert "第一轮问题" not in model.prompts[1] and "第二轮问题" in model.prompts[1]

    # 仅靠序列化的图状态恢复，无需保留原对象或数据目录。
    fresh = ContextCompactor(model, summary_chars=200)
    assert await fresh.compact(dropped, json.loads(json.dumps(second))) == second
    assert len(model.prompts) == 2
    assert usage == {
        "context_summary_calls": 2,
        "context_summary_failures": 0,
        "context_summary_input_tokens": 20,
        "context_summary_output_tokens": 10,
    }


async def test_revision_replaces_previous_task_state_without_mutating_it():
    model = FakeSummaryModel(json.dumps(_structured()))
    compactor = ContextCompactor(model)
    messages = [HumanMessage("北京报销")]
    state = await compactor.compact(messages, None)
    model.reply = json.dumps(_structured("杭州"))
    messages.append(HumanMessage("更正为杭州报销"))
    new = await compactor.compact(messages, state)
    assert state["task_state"] == _structured()["task_state"]
    assert new["task_state"] == _structured("杭州")["task_state"]
    assert "北京" not in repr(new)
    assert "城市为北京" in model.prompts[-1] and "更正为杭州" in model.prompts[-1]


async def test_edited_prefix_or_different_branch_invalidates_summary():
    model = FakeSummaryModel("旧摘要")
    compactor = ContextCompactor(model)
    messages = [HumanMessage("上海", id="same-id")]
    state = await compactor.compact(messages, None)
    for invalid in ({"count": 2}, {"offset": -1}, {"offset": 3}, {"task_state": {}}):
        assert not valid_summary(messages, {**state, **invalid})
    for changed in (
        [HumanMessage("深圳", id="same-id")],
        [HumanMessage("上海", id="different-id"), AIMessage("已记录")],
    ):
        assert not valid_summary(changed, state)
        model.reply = "新摘要"
        result = await compactor.compact(changed, state)
        assert result["summary"] == "新摘要" and "旧摘要" not in model.prompts[-1]
        model.fail = True
        assert await compactor.compact(changed, state) is None
        model.fail = False


async def test_long_messages_continue_from_exact_offset_across_invocations():
    model = FakeSummaryModel()
    compactor = ContextCompactor(model, input_chars=10)
    messages = [HumanMessage("开头" + "中" * 46 + "结尾"), AIMessage("核实")]
    state = await compactor.compact(messages, None)
    assert state["count"] == 0 and state["offset"] == 30 and valid_summary(messages, state)
    assert len(model.prompts) == 3
    assert not valid_summary([HumanMessage("另" * 50)], state)
    state = await compactor.compact(messages, state)
    assert state["count"] == 2 and state["offset"] == 0
    parts = [prompt.split("新增对话：\n")[1] for prompt in model.prompts]
    assert all(0 < len(p) <= 10 for p in parts)
    assert "".join(parts) == "用户：" + messages[0].text + "\n助手：核实"


async def test_summary_model_budget_includes_instructions_and_prior_state():
    model = FakeSummaryModel()
    model.profile = {"max_input_tokens": 700}
    messages = [HumanMessage("预算" * 3000)]
    compactor = ContextCompactor(model)
    state = await compactor.compact(messages, None)
    assert 0 < state["offset"] < len(messages[0].text)
    assert all(estimate_tokens(r) <= input_budget(model) for r in model.requests)
    model.profile = {"max_input_tokens": 10}
    usage = {}
    assert await compactor.compact(messages, state, usage=usage) == state
    assert usage["context_summary_calls"] == 0 and usage["context_summary_failures"] == 1


async def test_timeout_keeps_only_successful_batches_and_retry_resumes():
    class SlowModel(FakeSummaryModel):
        async def ainvoke(self, messages, *, config):
            if self.requests:
                await asyncio.Event().wait()
            return await super().ainvoke(messages, config=config)

    messages = [HumanMessage("问题一"), HumanMessage("问题二")]
    usage = {}
    state = await ContextCompactor(SlowModel(), timeout=0.05, input_chars=7).compact(
        messages, None, usage=usage
    )
    assert state["count"] == 1 and state["offset"] == 0
    assert usage["context_summary_calls"] == 2 and usage["context_summary_failures"] == 1
    model = FakeSummaryModel()
    result = await ContextCompactor(model).compact(messages, state)
    assert result["count"] == 2 and "问题一" not in model.prompts[0]


async def test_compactor_failure_falls_back_to_trimming(caplog):
    caplog.set_level("INFO", logger="mercury_agent.connectors.context_summary")
    model = FakeSummaryModel(fail=True)
    compactor = ContextCompactor(model, summary_chars=200, timeout=0.5)
    dropped = _turn("私密问题", "回答", "a")
    assert await compactor.compact(dropped, None) is None
    assert await compactor.compact([], None) is None
    assert await ContextCompactor(None).compact(dropped, None) is None
    model.fail = False
    model.reply = "私密摘要" * 100
    state = await compactor.compact(dropped, None)
    assert len(state["summary"]) == 200
    assert "私密" not in caplog.text


async def test_fenced_json_must_still_validate_before_advancing_the_cursor():
    model = FakeSummaryModel("```json\n" + json.dumps(_structured()) + "\n```")
    compactor = ContextCompactor(model)
    messages = [HumanMessage("去北京")]
    state = await compactor.compact(messages, None)
    assert state["task_state"] == _structured()["task_state"]
    model.reply = "```json\n正文\n```"
    assert await compactor.compact([*messages, AIMessage("已确认")], state) == state


async def test_invalid_structured_output_never_advances_cursor():
    model, usage = FakeSummaryModel(), {}
    compactor = ContextCompactor(model, summary_chars=200)
    messages = [HumanMessage("问题一")]
    state = await compactor.compact(messages, None)
    messages.append(HumanMessage("问题二"))
    bad = ["", "{", "[]", '{"summary":"缺少工作记忆"}']
    for patch in (
        {"goal": "长" * 301},
        {"extra": []},
        {"facts": ["重复"] * 9},
        {"facts": "无"},
        {"facts": ["长" * 201]},
        {"facts": ["过长" * 90]},
    ):
        item = _structured()
        item["task_state"].update(patch)
        bad.append(json.dumps(item))
    for model.reply in bad:
        assert await compactor.compact(messages, state, usage=usage) == state
    assert usage["context_summary_failures"] == len(bad)
    assert usage["context_summary_output_tokens"] == 5 * len(bad)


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
    compactor = ContextCompactor(model, summary_chars=200)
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
    runtime = Runtime(context={"token_usage": {}})
    request = ModelRequest(
        model=None,
        tools=[],
        messages=messages,
        state={"messages": messages},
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
    runtime = Runtime(context={"token_usage": {}})
    request = ModelRequest(
        model=None,
        tools=[],
        messages=[*old, *current],
        state={"messages": [*old, *current]},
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
