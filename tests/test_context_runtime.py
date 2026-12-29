"""离线上下文评测。检查真实编译图交给模型的消息、事件和 checkpoint。"""

import json
from contextlib import asynccontextmanager

import pytest
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    ToolMessage,
)
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.outputs import ChatGenerationChunk
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from script_model import ScriptModel

from mercury_agent.agent_definitions import AgentDefinition
from mercury_agent.application.services import AgentRuntimeService
from mercury_agent.connectors.config import ConnectorSettings
from mercury_agent.connectors.context import as_user
from mercury_agent.connectors.context_tokens import estimate_tokens
from mercury_agent.connectors.service import ConnectorService
from mercury_agent.infra.runtime_factories import DeepAgentsRuntimeFactory, ReActRuntimeFactory

pytestmark = pytest.mark.parametrize("engine", ["deepagents", "react"])


class RecordingModel(ScriptModel):
    """同时支持分片和仅返回最终消息的模型，用于验证两种事件都不会泄露内部摘要。"""

    prompts: list[list[BaseMessage]] = []

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.prompts.append(list(messages))
        return super()._generate(messages, stop, run_manager, **kwargs)

    async def _astream(self, messages, **kwargs):
        reply = self._generate(messages, **kwargs).generations[0].message
        for part in (reply.text[:2], reply.text[2:]):
            yield ChatGenerationChunk(message=AIMessageChunk(part))

    @property
    def latest(self):
        return "\n".join(m.text for m in self.prompts[-1])


def _answers(count):
    return RecordingModel(steps=[AIMessage("主模型答复") for _ in range(count)])


def _summary(budget):
    state = {
        "goal": "整理青岚清单",
        "constraints": ["不发邮件", f"预算{budget}元"],
        "decisions": ["仅生成草稿"],
        "facts": ["编号Q17"],
        "progress": ["报价已收齐"],
        "artifacts": ["报价单.xlsx"],
        "pending": ["待确认交期"],
        "next_steps": ["核对库存"],
    }
    return AIMessage(
        json.dumps(
            {"summary": f"报价已收齐，预算{budget}元。", "task_state": state},
            ensure_ascii=False,
        )
    )


@asynccontextmanager
async def _graph(root, engine, model, summary, *, saver=None, tools=(), approvals=(), **settings):
    config = ConnectorSettings(**{"history_context_chars": 2048, **settings})
    factory = DeepAgentsRuntimeFactory if engine == "deepagents" else ReActRuntimeFactory
    async with ConnectorService(config, root / "app.db", {}, summary_model=summary) as service:
        runtime = factory(service).create(
            definition=AgentDefinition(
                name="assistant",
                version="1",
                runtime_type=engine,
                model="fake",
                managed=True,
                system_prompt="测试助手",
                tool_names=[t.name for t in tools],
                approval_required_tools=list(approvals),
                skill_names=[],
            ),
            model=model,
            tools=tools,
            skill_sources=[],
            approval_required_tools=approvals,
            checkpointer=saver or InMemorySaver(),
            skills_root=root,
        )
        with as_user("alice"):
            yield AgentRuntimeService(runtime), runtime


async def _state(runtime, thread="first"):
    snapshot = await runtime.aget_state({"configurable": {"thread_id": thread}})
    return snapshot.values


async def test_large_initial_history_uses_only_one_summarizer(tmp_path, engine):
    # 英文原文按框架默认估算也超过 Deep Agents 的原生摘要触发线。
    limit = 2048
    history = []
    for i in range(4):
        history.extend([HumanMessage(f"Record {i}: " + "part " * 360), AIMessage("OK")])
    messages = [*history, HumanMessage("核对前面四批数据")]
    assert count_tokens_approximately(messages) > 0.85 * limit
    model = RecordingModel(profile={"max_input_tokens": limit}, steps=[AIMessage("已核对")])
    summary = RecordingModel(steps=[AIMessage("前批数据已登记")])
    async with _graph(tmp_path, engine, model, summary, history_context_chars=32000) as (
        _,
        runtime,
    ):
        usage = {}
        result = await runtime.ainvoke(
            {"messages": messages},
            config={"configurable": {"thread_id": "first"}},
            context={"token_usage": usage},
        )
        assert len(model.prompts) == usage["model_calls"] == 1
        assert len(summary.prompts) == usage["context_summary_calls"] == 1
        assert "Record 0" in summary.latest and "Record 0" not in model.latest
        assert "前批数据已登记" in model.latest and "核对前面四批数据" in model.latest
        assert estimate_tokens(model.prompts[-1]) <= usage["context_budget_tokens"] < limit
        assert result["messages"][-1].text == "已核对"
        state = await _state(runtime)
        assert not state.get("_summarization_event")
        assert state["context_summary"]["count"] == usage["context_dropped_messages"]
        assert [m.text for m in state["messages"][:-1]] == [m.text for m in messages]


async def test_approval_resume_reuses_summary_and_writes_once(tmp_path, engine):
    writes = []

    @tool
    def save_draft(title: str) -> str:
        """离线保存草稿。"""
        writes.append(title)
        return "草稿编号 D17"

    find = {"name": "search_tools", "args": {"query": "save_draft"}, "id": "find"}
    save = {"name": "save_draft", "args": {"title": "青岚清单"}, "id": "save"}
    model = RecordingModel(
        steps=[
            AIMessage("了解"),
            AIMessage("", tool_calls=[find]),
            AIMessage("", tool_calls=[save]),
            AIMessage("已保存草稿 D17"),
        ]
    )
    summary = RecordingModel(steps=[_summary(500)])
    async with _graph(
        tmp_path, engine, model, summary, tools=[save_draft], approvals=["save_draft"]
    ) as (agent, runtime):
        await agent.chat("青岚清单，预算500元，不发邮件。" + "原始记录" * 600, "first")
        pending = await agent.chat("保存草稿", "first")
        assert pending.approval and not writes
        assert pending.token_usage["context_summary_calls"] == 1
        before = await _state(runtime)
        assert before["context_summary"]["count"] == 2
        assert before["messages"][-1].tool_calls[0]["id"] == "save"

        result = await agent.resume_approval(
            thread_id="first",
            interrupt_id=pending.approval["interrupt_id"],
            decision={"type": "approve"},
        )
        assert result.status == "completed" and result.answer == "已保存草稿 D17"
        assert writes == ["青岚清单"]
        assert result.token_usage["context_summary_calls"] == 0 and len(summary.prompts) == 1
        assert "不发邮件" in model.latest and "原始记录" not in model.latest
        after = await _state(runtime)
        assert before["context_summary"] == after["context_summary"]
        for messages in (model.prompts[-1], after["messages"]):
            calls = [c["id"] for m in messages if isinstance(m, AIMessage) for c in m.tool_calls]
            replies = [m for m in messages if isinstance(m, ToolMessage)]
            assert calls == [m.tool_call_id for m in replies] == ["find", "save"]
            assert replies[-1].status == "success" and replies[-1].text == "草稿编号 D17"


@pytest.mark.parametrize(
    ("enabled", "stream_summary"), [(True, True), (True, False), (False, False)]
)
async def test_stream_isolation_and_summary_switch(tmp_path, engine, enabled, stream_summary):
    summary = RecordingModel(
        steps=[AIMessage("内部摘要甲"), AIMessage("内部摘要乙")],
        disable_streaming=not stream_summary,
    )
    model = _answers(5)
    async with _graph(tmp_path, engine, model, summary, context_summary_enabled=enabled) as (
        agent,
        runtime,
    ):
        for number, (thread, label) in enumerate([("first", "甲"), ("second", "乙")], 1):
            old = f"项目{label}" + "原始记录" * 600
            await agent.chat(old, thread)
            assert old in model.latest
            events = [event async for event in agent.stream_events("继续", thread)]
            answer = "".join(d["delta"] for t, d in events if t == "assistant_message")
            assert answer == "主模型答复"
            assert "原始记录" not in model.latest and "继续" in model.latest
            if enabled:
                assert len(summary.seen) == number
                assert f"项目{label}" in summary.seen[-1]
                assert f"内部摘要{label}" in model.latest
            else:
                assert "内部摘要" not in model.latest
            usage = next(d for t, d in events if t == "token_usage")
            assert usage["context_dropped_messages"] == 2
            assert usage["context_summary_calls"] == int(enabled)
            assert bool(usage["context_summary_chars"]) == enabled
            assert 0 < usage["context_estimated_tokens"] <= usage["context_budget_tokens"]
            state = await _state(runtime, thread)
            assert [m.text for m in state["messages"]] == [old, "主模型答复", "继续", "主模型答复"]

        # 切回第一个会话，旧前缀未变，第二轮仍在窗口内。
        turn = await agent.chat("核对", "first")
        assert "继续" in model.latest and "内部摘要乙" not in model.latest
        assert ("内部摘要甲" in model.latest) == enabled
        assert len(summary.seen) == (2 if enabled else 0)
        assert turn.token_usage["context_summary_calls"] == 0


async def test_delegated_answer_stays_in_tool_result_and_out_of_parent_stream(tmp_path, engine):
    # Deep Agents 通过内建 task 启动真实子图。ReAct 用同一模型模拟私有委派。
    deep = engine == "deepagents"
    name = "task" if deep else "delegate_private_agent"
    args = {"description": "检查库存"}
    if deep:
        args["subagent_type"] = "general-purpose"
    model = ScriptModel(
        steps=[
            AIMessage("", tool_calls=[{"name": name, "id": "delegate", "args": args}]),
            AIMessage("子任务返回的内部记录"),
            AIMessage("主模型答复"),
        ]
    )

    @tool
    async def delegate_private_agent(description: str) -> str:
        """委派给离线助手。"""
        return (await model.ainvoke(description)).text

    factory = DeepAgentsRuntimeFactory if deep else ReActRuntimeFactory
    runtime = factory().create(
        definition=AgentDefinition(
            name="parent",
            version="1",
            runtime_type=engine,
            model="fake",
            system_prompt="测试助手",
            tool_names=[] if deep else [name],
            skill_names=[],
        ),
        model=model,
        tools=[] if deep else [delegate_private_agent],
        skill_sources=[],
        approval_required_tools=[],
        checkpointer=InMemorySaver(),
        skills_root=tmp_path,
    )
    agent = AgentRuntimeService(runtime)
    events = [event async for event in agent.stream_events("查库存", "first")]
    assert "".join(d["delta"] for t, d in events if t == "assistant_message") == "主模型答复"
    assert [d["tool_name"] for t, d in events if t == "tool_started"] == [name]
    assert [d["status"] for t, d in events if t == "tool_finished"] == ["completed"]
    assert "子任务返回的内部记录" in model.seen[-1]


async def test_incremental_correction_survives_sqlite_restart(tmp_path, engine):
    path = str(tmp_path / "checkpoints.db")
    first = (
        "整理青岚清单，不发邮件，预算500元，仅生成草稿。编号Q17。"
        "报价已收齐，见报价单.xlsx，待确认交期，核对库存。" + "旧报价记录" * 500
    )
    correction = "更正预算为800元，其他要求不变。" + "新报价记录" * 500
    model = _answers(3)
    summary = RecordingModel(steps=[_summary(500), _summary(800)])
    async with (
        AsyncSqliteSaver.from_conn_string(path) as saver,
        _graph(tmp_path, engine, model, summary, saver=saver) as (agent, runtime),
    ):
        await agent.chat(first, "first")
        await agent.chat(correction, "first")
        assert "预算500元" in model.latest and correction in model.latest
        await agent.chat("按更正后的要求继续", "first")
        assert len(summary.seen) == 2
        assert "预算500元" in summary.latest and "更正预算为800元" in summary.latest
        assert "旧报价记录" not in summary.latest
        state = await _state(runtime)
        assert state["context_summary"]["count"] == 4
        assert "预算800元" in state["context_summary"]["summary"]
        assert "不发邮件" in state["task_state"]["constraints"]
        assert [m.text for m in state["messages"][::2]] == [first, correction, "按更正后的要求继续"]

    # 更换连接器数据目录和全部 Python 对象，唯一延续的是 SQLite checkpoint。
    root = tmp_path / "restart"
    root.mkdir()
    model = _answers(1)
    summary = RecordingModel(steps=[])
    async with (
        AsyncSqliteSaver.from_conn_string(path) as saver,
        _graph(root, engine, model, summary, saver=saver) as (agent, runtime),
    ):
        turn = await agent.chat("还有什么待办？", "first")
        assert not summary.seen and turn.token_usage["context_summary_calls"] == 0
        assert "预算500元" not in model.latest and "报价记录" not in model.latest
        for item in ("整理青岚清单", "不发邮件", "预算800元", "Q17", "报价单.xlsx", "待确认交期"):
            assert item in model.latest
        assert len((await _state(runtime))["messages"]) == 8


async def test_parallel_tool_pairs_survive_then_leave_as_one_turn(tmp_path, engine):
    @tool
    def knowledge_search(query: str) -> str:
        """离线查询报价单。"""
        return f"报价结果{query}"

    calls = [
        {"name": "knowledge_search", "args": {"query": name}, "id": name}
        for name in ("east", "west")
    ]
    model = _answers(5)
    model.steps.insert(1, AIMessage("", tool_calls=calls))
    summary = RecordingModel(steps=[_summary(500), _summary(500)])
    async with _graph(tmp_path, engine, model, summary, tools=[knowledge_search]) as (
        agent,
        runtime,
    ):
        await agent.chat("预算500元，不发邮件。" + "资料" * 1200, "first")
        result = await agent.chat("核实东西两地报价", "first")
        assert result.token_usage["context_summary_calls"] == 1
        await agent.chat("对比", "first")
        await agent.chat("整理" + "交付记录" * 600, "first")
        await agent.chat("复核", "first")
        for prompt in model.prompts[2:5]:
            ids = [call["id"] for m in prompt if isinstance(m, AIMessage) for call in m.tool_calls]
            results = {m.tool_call_id: m.text for m in prompt if isinstance(m, ToolMessage)}
            assert ids == ["east", "west"]
            assert results == {"east": "报价结果east", "west": "报价结果west"}
        assert not any(
            isinstance(m, ToolMessage) or getattr(m, "tool_calls", None) for m in model.prompts[-1]
        )
        assert "报价结果" not in model.latest
        assert len(summary.seen) == 2
        state = await _state(runtime)
        assert [m.tool_call_id for m in state["messages"] if isinstance(m, ToolMessage)] == [
            "east",
            "west",
        ]


async def test_rediscover_and_read_offloaded_result_after_its_turn_is_summarized(tmp_path, engine):
    @tool
    def knowledge_search() -> str:
        """离线查库存。"""
        return "库存单号Q17" + "明细" * 4500

    lookup = {"name": "knowledge_search", "id": "lookup", "args": {}}
    discover = {"name": "search_tools", "id": "find", "args": {"query": "read_result"}}
    read = {"name": "read_result", "id": "read", "args": {"result_id": "latest", "limit": 12}}
    model = RecordingModel(
        steps=[
            AIMessage("", tool_calls=[lookup]),
            AIMessage("已查到库存"),
            AIMessage("", tool_calls=[discover]),
            AIMessage("", tool_calls=[read]),
            AIMessage("单号是 Q17"),
        ]
    )
    summary = RecordingModel(steps=[AIMessage("已查到库存，原始明细已暂存。")])
    async with _graph(tmp_path, engine, model, summary, tools=[knowledge_search]) as (
        agent,
        runtime,
    ):
        await agent.chat("查库存" + "说明" * 1200, "first")
        assert "read_result" in model.tools_seen[-1]
        result = await agent.chat("核对上次的库存单号", "first")
        assert result.token_usage["context_summary_calls"] == 1
        assert "read_result" not in model.tools_seen[2]
        assert "read_result" in model.tools_seen[3]
        assert "Q17" not in "".join(m.text for m in model.prompts[2])
        assert "库存单号Q17" in model.latest
        state = await _state(runtime)
        assert state["context_summary"]["count"] == 4
        preview, _, page = [m for m in state["messages"] if isinstance(m, ToolMessage)]
        assert "明细" * 1000 not in preview.text and preview.artifact
        assert "result_id=" in page.text and "库存单号Q17" in page.text
        assert page.status == "success" and page.artifact is None


async def test_long_chat_token_pressure_and_incremental_coverage(tmp_path, engine):
    # 整段对话低于字符上限，只有 token 水位会触发摘要。
    batches = [f"批次{i:02d}" + "待核对明细" * 80 for i in range(24)]
    batches[0] = "只做草稿，不发邮件。" + batches[0]
    model = _answers(len(batches))
    summary = RecordingModel(steps=[AIMessage("只做草稿，不发邮件。") for _ in batches])
    async with _graph(
        tmp_path,
        engine,
        model,
        summary,
        history_context_chars=32000,
        context_window_tokens=4096,
        context_output_reserve_tokens=512,
    ) as (agent, runtime):
        estimates, compacted_at = [], []
        calls = 0
        for batch in batches:
            result = await agent.chat(batch, "first")
            usage = result.token_usage
            calls += usage["context_summary_calls"]
            if usage["context_summary_calls"]:
                compacted_at.append(len(model.prompts))
            assert batch in model.latest and "不发邮件" in model.latest
            # 本场景无工具，直接复算主模型实际收到的全部消息，包括框架追加的系统提示。
            estimates.append(estimate_tokens(model.prompts[-1]))
            assert estimates[-1] == usage["context_estimated_tokens"]
            assert 0 < estimates[-1] <= usage["context_budget_tokens"]
            assert usage["context_budget_tokens"] <= 4096 - 512
        assert 1 < len(compacted_at) < len(batches)
        assert calls == len(summary.seen)
        state = await _state(runtime)
        assert [m.text for m in state["messages"][::2]] == batches

        # 各批次要么仍在末次输入中，要么已被送去摘要一次，不能漏掉或重复计入。
        combined = "\n".join([*summary.seen, model.latest])
        for i in range(len(batches)):
            assert combined.count(f"批次{i:02d}") == 1
        print(
            f"{engine}  摘要轮次 {compacted_at}  预算 {usage['context_budget_tokens']}"
            f"  峰值 {max(estimates)}  末轮 {estimates[-1]}  原始消息 {len(state['messages'])}"
            f"  末轮移出 {usage['context_dropped_messages']}"
        )
