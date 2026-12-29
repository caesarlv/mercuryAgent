"""在进入 Checkpoint 前替换大结果，每次模型调用单独计算工具上下文预算。"""

import asyncio
from collections.abc import Callable
from logging import getLogger

from langchain.agents.middleware import AgentMiddleware
from langchain.tools import ToolRuntime, tool
from langchain_core.messages import ToolMessage

from mercury_agent.application.run_policy import PageBudget

from .context import current_user
from .context_summary import ContextCompactor, message_cost, split_history, with_summary
from .results import RESULT_KEY, ResultStore
from .selection import DISCOVER

READ = "read_result"
logger = getLogger(__name__)


def _references(messages):
    for message in reversed(messages):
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


def _summary_scope(request, agent: str):
    """滚动摘要只绑定用户与会话，不按工具来源区分，便于跨 Agent 复用。"""
    user = current_user()
    config = getattr(getattr(request, "runtime", None), "config", None)
    thread = None
    if isinstance(config, dict):
        thread = (config.get("configurable") or {}).get("thread_id")
    if not user or not thread:
        return None
    return (user, thread, agent)


def budget_messages(messages, budget, history_limit=32000):
    """保留工具调用配对，优先最近的结果。按完整用户轮次丢弃放不下的旧历史。"""
    remaining = budget
    if history_limit is None:
        visible = list(messages)
    else:
        _, visible = split_history(messages, history_limit)
    for i in reversed(range(len(visible))):
        message = visible[i]
        if not isinstance(message, ToolMessage):
            continue
        if message_cost(message) > remaining:
            if isinstance(message.artifact, dict) and message.artifact.get(RESULT_KEY):
                content = f"可用 read_result 读取 result_id={message.artifact[RESULT_KEY]}"
            else:
                content = "（较早的工具结果已省略）"
            message = message.model_copy(
                update={"content": content if len(content) <= remaining else ""}
            )
        remaining -= message_cost(message)
        # artifact 只用于图内受信任的控制信息，绝不交给模型。
        visible[i] = message.model_copy(update={"artifact": None})
    return visible


class ToolResultBudget(AgentMiddleware):
    policy_component = PageBudget

    def __init__(
        self,
        store: ResultStore,
        agent: str,
        allowed: Callable,
        settings,
        active,
        compactor: ContextCompactor | None = None,
    ):
        self.store = store
        self.agent = agent
        self.active = active
        self.history_limit = settings.history_context_chars
        self.allowed = allowed
        self.context_limit = settings.tool_context_chars
        self.inline_limit = min(settings.tool_inline_chars, self.context_limit)
        self.compactor = compactor
        self.tools = [self._reader()]

    def _refs(self, messages):
        return _references(messages)

    def _record(self, request, messages, dropped, summary) -> None:
        """把本次模型调用的上下文占用写进运行统计，便于界面与日志观察预算水位。"""
        context = getattr(getattr(request, "runtime", None), "context", None)
        usage = context.get("token_usage") if isinstance(context, dict) else None
        visible = sum(message_cost(message) for message in messages)
        if isinstance(usage, dict):
            usage["context_chars"] = visible
            usage["context_budget_chars"] = self.context_limit
            usage["context_dropped_messages"] = len(dropped)
            usage["context_summary_chars"] = len(summary or "")
        if dropped:
            logger.debug(
                "context.view agent=%s visible=%d chars=%d budget=%d dropped=%d summary=%d",
                self.agent,
                len(messages),
                visible,
                self.context_limit,
                len(dropped),
                len(summary or ""),
            )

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
        dropped, kept = split_history(request.messages, self.history_limit)
        messages = budget_messages(kept, self.context_limit, history_limit=None)
        summary = None
        if dropped and self.compactor is not None:
            # 旧轮次不直接丢弃：滚动压缩成摘要注入系统提示，原始消息仍留在 checkpoint。
            summary = await self.compactor.compact(dropped, _summary_scope(request, self.agent))
            if summary:
                request = request.override(
                    system_message=with_summary(request.system_message, summary)
                )
        if not any(self.allowed(user, name) for _, name in self._refs(kept)):
            tools = [t for t in tools if getattr(t, "name", None) != READ]
        self._record(request, messages, dropped, summary)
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
