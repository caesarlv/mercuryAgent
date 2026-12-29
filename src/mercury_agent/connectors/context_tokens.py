"""模型请求的输入预算与离线估算。模型网关可能没有提供 profile。"""

from langchain_core.messages import AIMessage
from langchain_core.messages.utils import count_tokens_approximately

DEFAULT_WINDOW = 32768


def input_budget(model, settings=None, model_settings=None) -> int:
    """显式窗口只能收紧已知上限。为输出和估算误差分别留出空间。"""
    profile = getattr(model, "profile", None) or {}
    limits = (profile.get("max_input_tokens"), getattr(settings, "context_window_tokens", None))
    window = min((n for n in limits if type(n) is int and n > 0), default=DEFAULT_WINDOW)
    reserve = getattr(settings, "context_output_reserve_tokens", None) or min(4096, window // 4)
    for key in ("max_tokens", "max_completion_tokens", "max_output_tokens"):
        value = (model_settings or {}).get(key, getattr(model, key, None))
        if type(value) is int:
            reserve = max(reserve, value)
    return max(0, int(window * 0.95) - reserve)


def estimate_tokens(messages, tools=None) -> int:
    """使用 LangChain 的角色、调用、图片和工具定义计数，修正中文按四字一词的低估。"""
    total = count_tokens_approximately(messages, tools=tools, tokens_per_image=1024)
    for message in messages:
        text = message.text
        if isinstance(message, AIMessage) and message.tool_calls:
            calls = repr(message.tool_calls)
            # OpenAI 的分块正文也可能在块外另带 tool_calls。
            if isinstance(message.content, list):
                total += (len(calls) + 3) // 4
            text += calls
        if not text.isascii():
            non_ascii = len(text) - len(text.encode("ascii", "ignore"))
            total += (non_ascii * 3 + 3) // 4
    return total
