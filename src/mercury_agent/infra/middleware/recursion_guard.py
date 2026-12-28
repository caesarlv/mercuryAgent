"""接近步数上限时摘掉工具，让模型直接输出最终回答，避免熔断报废整轮。"""

from typing import Any

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.messages import HumanMessage

# LangGraph 默认 recursion_limit=25：每次工具调用约消耗两步（模型发起 + 工具执行）。
# 工具调用满 9 次即视为接近上限，此时只留纯文本收尾，剩余步数足够模型生成最终回答。
SOFT_TOOL_CALL_LIMIT = 9


class RecursionGuardMiddleware(AgentMiddleware):
    """工具循环的软熔断：在硬熔断前最后一次模型调用直接收尾。"""

    def _strip_tools(self, request: ModelRequest) -> ModelRequest:
        if not request.tools:
            return request
        tool_calls = 0
        for message in reversed(request.messages):
            if isinstance(message, HumanMessage):
                break
            tool_calls += len(getattr(message, "tool_calls", None) or [])
        if tool_calls < SOFT_TOOL_CALL_LIMIT:
            return request
        # 没有工具可调，模型只能输出文本，图随即自然终止，本轮回复得以完整保存。
        return request.override(tools=[])

    def wrap_model_call(self, request: ModelRequest, handler: Any) -> ModelResponse:
        return handler(self._strip_tools(request))

    async def awrap_model_call(self, request: ModelRequest, handler: Any) -> ModelResponse:
        return await handler(self._strip_tools(request))
