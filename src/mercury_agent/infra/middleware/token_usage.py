"""统计模型调用次数及提供商报告的 token 用量。"""

from typing import Any

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.messages import AIMessage


class TokenUsageMiddleware(AgentMiddleware):
    """累计本次 Agent 调用中模型响应报告的 Token 用量。"""

    def wrap_model_call(self, request: ModelRequest, handler: Any) -> ModelResponse:
        """同步调用路径：模型返回后累加 usage_metadata。"""
        response = handler(request)
        self._record_usage(request, response)
        return response

    async def awrap_model_call(self, request: ModelRequest, handler: Any) -> ModelResponse:
        """在模型调用后读取 usage_metadata，累加到本次调用的 context。"""
        response = await handler(request)
        self._record_usage(request, response)
        return response

    @staticmethod
    def _record_usage(request: ModelRequest, response: Any) -> None:
        """将模型消息携带的标准 usage_metadata 加到本次调用统计器。"""
        runtime_context = request.runtime.context or {}
        usage_totals = runtime_context.get("token_usage")
        if not isinstance(usage_totals, dict):
            return

        usage_totals["model_calls"] = usage_totals.get("model_calls", 0) + 1
        model_response = getattr(response, "model_response", response)
        messages = getattr(model_response, "result", ())
        if isinstance(model_response, AIMessage):
            messages = (model_response,)
        for message in messages:
            if not isinstance(message, AIMessage):
                continue
            usage = message.usage_metadata
            if usage is None:
                continue
            usage_totals["reported_model_calls"] = usage_totals.get("reported_model_calls", 0) + 1
            for key in ("input_tokens", "output_tokens", "total_tokens"):
                usage_totals[key] = usage_totals.get(key, 0) + usage.get(key, 0)

            # 缓存读写是输入的细分项。缺失时不推测命中量，也不重复计入总量。
            details = usage.get("input_token_details") or {}
            for detail in ("cache_read", "cache_creation"):
                count = details.get(detail)
                if isinstance(count, int) and count >= 0:
                    key = f"{detail}_tokens"
                    usage_totals[key] = usage_totals.get(key, 0) + count
