"""在进入 Checkpoint 前替换大结果，每次模型调用单独计算工具上下文预算。"""

import asyncio
from collections.abc import Callable

from langchain.tools import ToolRuntime, tool
from langchain_core.messages import ToolMessage

from mercury_agent.application.run_policy import PageBudget

from .context import current_user
from .context_summary import ContextCompactor
from .context_window import ModelContext
from .context_window import budget_messages as budget_messages
from .results import RESULT_KEY, ResultStore
from .selection import DISCOVER

READ = "read_result"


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


class ToolResultBudget(ModelContext):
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
        super().__init__(settings, compactor)
        self.store = store
        self.agent = agent
        self.active = active
        self.allowed = allowed
        self.inline_limit = min(settings.tool_inline_chars, self.context_limit)
        self.tools = [self._reader()]

    def _refs(self, messages):
        return _references(messages)

    def _reader(self):
        @tool
        async def read_result(
            result_id: str, runtime: ToolRuntime[dict], offset: int = 0, limit: int = 1500
        ) -> str:
            """传编号或 latest 读取最近结果。offset 传上页 next_offset，limit 为字符数。"""
            unavailable = "结果不可用、已过期或无权访问，请核对编号和偏移量。"
            # 摘要可能已省略原编号。只定位最近一次引用，过期或撤权时不回退到更早的结果。
            ref, source = next(
                (
                    (rid, name)
                    for rid, name in self._refs(runtime.state["messages"])
                    if result_id == "latest" or rid == result_id
                ),
                (None, None),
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
                    ref,
                    offset,
                    min(limit, self.context_limit - 160, page_limit),
                )
            except (ValueError, OSError):
                return unavailable
            return page if self.allowed(user, source) and await self.active(user) else unavailable

        return read_result

    async def awrap_model_call(self, request, handler):
        user = current_user()
        # 工具选择器只在本轮有引用或显式发现时提供分页。即使预览已被摘要覆盖，
        # 仍从原始图状态复核引用；分页执行时再校验具体编号、用户和来源。
        if not any(self.allowed(user, name) for _, name in self._refs(request.messages)):
            request = request.override(
                tools=[t for t in request.tools if getattr(t, "name", None) != READ]
            )
        return await super().awrap_model_call(request, handler)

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
