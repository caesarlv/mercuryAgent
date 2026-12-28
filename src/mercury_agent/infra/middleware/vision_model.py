"""只在真正调用视觉模型时给当前消息附图，保持图状态轻量。"""

from typing import Any

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.messages import HumanMessage


class VisionModelMiddleware(AgentMiddleware):
    """工具调用后再次请求模型，仍给同一条用户消息附图，不改原消息。"""

    @staticmethod
    def _with_vision_model(request: ModelRequest) -> ModelRequest:
        context = request.runtime.context or {}
        model = context.get("vision_model")
        current_id = context.get("vision_message_id")
        messages = list(request.messages)
        changed = False
        for index, message in enumerate(messages):
            if not isinstance(message, HumanMessage):
                continue
            if current_id and message.id == current_id:
                content = context["vision_content"]
            elif isinstance(message.content, list) and any(
                isinstance(block, dict) and block.get("type") in {"image", "image_url"}
                for block in message.content
            ):
                # 旧 checkpoint 可能保留内联图片。后续对话保留文字，避免重复传图。
                content = message.text
            else:
                continue
            messages[index] = message.model_copy(update={"content": content})
            changed = True
        if changed:
            request = request.override(messages=messages)
        return request.override(model=model) if model is not None else request

    def wrap_model_call(self, request: ModelRequest, handler: Any) -> ModelResponse:
        return handler(self._with_vision_model(request))

    async def awrap_model_call(self, request: ModelRequest, handler: Any) -> ModelResponse:
        return await handler(self._with_vision_model(request))
