"""按单次请求上下文切换带图片轮次使用的视觉模型。"""

from typing import Any

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse


class VisionModelMiddleware(AgentMiddleware):
    """仅在运行上下文提供视觉模型时覆盖当前模型调用。"""

    @staticmethod
    def _with_vision_model(request: ModelRequest) -> ModelRequest:
        context = request.runtime.context or {}
        model = context.get("vision_model")
        return request.override(model=model) if model is not None else request

    def wrap_model_call(self, request: ModelRequest, handler: Any) -> ModelResponse:
        return handler(self._with_vision_model(request))

    async def awrap_model_call(self, request: ModelRequest, handler: Any) -> ModelResponse:
        return await handler(self._with_vision_model(request))
