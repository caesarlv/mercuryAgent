"""在进入 Checkpoint 前替换大结果，每次模型调用单独计算工具上下文预算。"""

import asyncio
import json
from collections.abc import Callable

from langchain.agents.middleware import AgentMiddleware
from langchain.tools import ToolRuntime, tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from mercury_agent.application.research import AGENT_NAME
from mercury_agent.application.run_policy import PageBudget

from .context import current_user
from .results import RESULT_KEY, ResultStore
from .selection import DISCOVER

READ = "read_result"


def _references(messages, *, current_only=False):
    for message in reversed(messages):
        if current_only and isinstance(message, HumanMessage):
            break
        if isinstance(message, ToolMessage) and isinstance(message.artifact, dict):
            result_id = message.artifact.get(RESULT_KEY)
            if isinstance(result_id, str):
                yield result_id, message.name


def _scope(runtime, agent, source):
    user = current_user()
    thread = runtime.config.get("configurable", {}).get("thread_id")
    if not user or not thread or not source:
        return None
    return (user, thread, agent, source)


def _cost(message):
    if isinstance(message.content, str):
        return len(message.content)
    return len(json.dumps(message.content, ensure_ascii=False, default=str))


def _history(messages, limit):
    # 仅裁剪模型视图，始终保留系统指令和最新一轮。工具请求和响应随所属轮次进出。
    starts = [i for i, m in enumerate(messages) if isinstance(m, HumanMessage)]
    if len(starts) < 2:
        return list(messages)
    start = starts[-1]
    for index in reversed(starts[:-1]):
        for m in messages[index:start]:
            limit -= _cost(m)
            if calls := getattr(m, "tool_calls", None):
                limit -= len(json.dumps(calls, ensure_ascii=False, default=str))
            if limit < 0:
                return [m for m in messages[:start] if isinstance(m, SystemMessage)] + list(
                    messages[start:]
                )
        start = index
    return list(messages)


def budget_messages(messages, budget, history_limit=32000):
    """保留工具调用配对，优先最近的结果。按完整用户轮次丢弃放不下的旧历史。"""
    remaining = budget
    visible = list(messages) if history_limit is None else _history(messages, history_limit)
    for i in reversed(range(len(visible))):
        message = visible[i]
        if not isinstance(message, ToolMessage):
            continue
        if _cost(message) > remaining:
            if isinstance(message.artifact, dict) and message.artifact.get(RESULT_KEY):
                content = f"可用 read_result 读取 result_id={message.artifact[RESULT_KEY]}"
            else:
                content = "（较早的工具结果已省略）"
            message = message.model_copy(
                update={"content": content if len(content) <= remaining else ""}
            )
        remaining -= _cost(message)
        # artifact 只用于图内受信任的控制信息，绝不交给模型。
        visible[i] = message.model_copy(update={"artifact": None})
    return visible


class ToolResultBudget(AgentMiddleware):
    policy_component = PageBudget

    def __init__(self, store: ResultStore, agent: str, allowed: Callable, settings, active):
        self.store = store
        self.agent = agent
        self.active = active
        self.history_limit = settings.history_context_chars
        self.allowed = allowed
        self.context_limit = settings.tool_context_chars
        self.inline_limit = min(settings.tool_inline_chars, self.context_limit)
        self.tools = [self._reader()]

    def _refs(self, messages):
        return _references(messages, current_only=self.agent == AGENT_NAME)

    def _reader(self):
        @tool
        async def read_result(
            result_id: str, runtime: ToolRuntime[dict], offset: int = 0, limit: int = 1500
        ) -> str:
            """offset 传上页 next_offset，limit 为字符数。资料够用时直接作答。"""
            unavailable = "结果不可用、已过期或无权访问，请核对编号和偏移量。"
            source = next(
                (name for rid, name in self._refs(runtime.state["messages"]) if rid == result_id),
                None,
            )
            scope = _scope(runtime, self.agent, source)
            user = current_user()
            if not scope or not self.allowed(user, source) or not await self.active(user):
                return unavailable
            try:
                policy = (getattr(runtime, "context", None) or {}).get("run_policy")
                page_limit = policy.page_chars if policy else self.inline_limit - 160
                page = await asyncio.to_thread(
                    self.store.page,
                    scope,
                    result_id,
                    offset,
                    min(limit, self.context_limit - 160, page_limit),
                )
            except (ValueError, OSError):
                return unavailable
            return page if self.allowed(user, source) and await self.active(user) else unavailable

        return read_result

    async def awrap_model_call(self, request, handler):
        user = current_user()
        tools = request.tools
        history = _history(request.messages, self.history_limit)
        messages = budget_messages(history, self.context_limit, history_limit=None)
        if not any(self.allowed(user, name) for _, name in self._refs(history)):
            tools = [t for t in tools if getattr(t, "name", None) != READ]
        return await handler(request.override(tools=tools, messages=messages))

    async def awrap_tool_call(self, request, handler):
        message = await handler(request)
        # Command（含审批和图更新）必须由 LangGraph 按原语义处理。
        if not isinstance(message, ToolMessage):
            return message
        name = request.tool_call["name"]
        if name in {READ, DISCOVER}:
            return message
        scope = _scope(request.runtime, self.agent, name)
        try:
            return await asyncio.to_thread(self.store.compact, message, scope, self.inline_limit)
        except (ValueError, TypeError, OSError, RecursionError):
            # 已执行的操作不可自动重放。落盘失败时禁止将原始大对象回填到图状态。
            return ToolMessage(
                name=name,
                tool_call_id=message.tool_call_id,
                status="error",
                content="工具已执行，结果过大或无法暂存。请缩小查询范围，勿重复执行写操作。",
            )
