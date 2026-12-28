"""拦截把工具调用语法写进正文的模型输出：重试一次，仍失败则剥离并给出可见提示。

DeepSeek V4 系在长上下文下偶发把 DSML 工具调用语法整段写进回复正文，
工具并未真正执行。防线分两层：模型调用层的 DsmlLeakGuard 负责重试并替换
进入 checkpoint 的消息；流式回复层（services 的 DeltaLeakFilter）负责把
泄漏分片拦在用户可见之前。标记使用全角竖线 U+FF5C，ASCII 竖线不匹配。
"""

import logging
import re
from bisect import bisect_right
from typing import Any

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, SystemMessage

logger = logging.getLogger(__name__)

# DeepSeek 的 DSML 与 Kimi/GLM 风格的调用标记，全部以全角竖线开头和结尾。
DSML_MARKER = "｜DSML｜"
TOOL_CALLS_MARKER = "｜tool▁calls▁begin｜"
_MARKERS = (DSML_MARKER, TOOL_CALLS_MARKER)
# 标记可能从这些字符开始；流式分片按它们回退未转发边界。
_HEAD_CHARS = "｜<＜"
_CARRY_LIMIT = 24

_INVOKE_RE = re.compile(r'invoke\s+name="([^"]+)"')
_CLOSE_RE = re.compile(r"<[/／]｜+DSML｜+\s*[a-z_]+>")

RETRY_NUDGE = (
    "上一条回复把内部工具调用指令错误地写成了正文文本，这是无效输出。"
    "请重新生成本轮回复：需要调用工具时必须使用真正的工具调用机制，"
    "严禁在回复正文里书写任何调用指令或标记；不需要工具时直接回答用户。"
)


def find_marker(text: str) -> int | None:
    """返回最早出现的调用标记位置；ASCII 竖线不算标记。"""
    positions = [text.index(marker) for marker in _MARKERS if marker in text]
    return min(positions) if positions else None


def _fenced(text: str, pos: int) -> bool:
    """标记前出现奇数个 ``` 围栏时视为代码演示，不做处理。"""
    return text[:pos].count("```") % 2 == 1


def leaked_tools(text: str) -> list[str]:
    """从泄漏文本里提取调用的工具名，供日志与可见提示使用。"""
    return _INVOKE_RE.findall(text)


def leak_notice(tools: list[str]) -> str:
    """剥离后追加的可见提示；可见失败优于静默失败。"""
    if not tools:
        return "(模型把工具调用写成了文本，未执行)"
    names = "、".join(dict.fromkeys(tools))
    return f"(未执行：{names}。模型把调用写成了文本)"


def _block_start(text: str, pos: int) -> int:
    """从标记核心向前吸收紧邻的 <、＜、｜ 前缀，定位语法块真正的起点。"""
    while pos > 0 and text[pos - 1] in "｜<＜":
        pos -= 1
    return pos


def is_leak_reply(text: str) -> bool:
    """命中判定：调用标记结束回复。代码块内、标记后还有正文的情形不动。"""
    pos = find_marker(text)
    if pos is None or _fenced(text, pos):
        return False
    ends = [match.end() for match in _CLOSE_RE.finditer(text) if match.start() >= pos]
    if not ends:
        return True  # 未闭合：截断的泄漏，语法块一直延伸到结尾。
    return not text[max(ends) :].strip()


def strip_leak(text: str) -> str:
    """保留标记前的正文，剥离从标记起到语法块结束的内容。"""
    pos = find_marker(text)
    if pos is None:
        return text
    start = _block_start(text, pos)
    ends = [match.end() for match in _CLOSE_RE.finditer(text) if match.start() >= pos]
    end = max(ends) if ends else len(text)
    return text[:start].rstrip() + text[end:].rstrip()


def _risky_tail(text: str) -> str:
    """保留末尾可能补全成标记或围栏的片段；窗口外视为普通正文。"""
    window = text[-_CARRY_LIMIT:]
    cuts = [window.find(char) for char in _HEAD_CHARS if char in window]
    if not cuts:
        return ""
    return window[min(cuts) :]


class DeltaLeakFilter:
    """流式分片过滤器：把泄漏输出拦在用户可见之前。

    每次模型输出结束后调用 flush 与 reset。leaked 为真时 leak_text
    保存了泄漏原文，可供日志与工具名提取。
    """

    def __init__(self) -> None:
        self._held = ""
        self._fence_ends: list[int] = []
        self._tick_run = 0
        self._stream_len = 0
        self._leaked = False
        self._leak_text = ""

    @property
    def leaked(self) -> bool:
        return self._leaked

    @property
    def leak_text(self) -> str:
        return self._leak_text

    def observe(self, delta: str) -> str:
        """返回本次应转发给用户的文本；泄漏部分的返回值为空串。"""
        self._count_fences(delta)
        if self._leaked:
            self._leak_text += delta
            return ""
        text = self._held + delta
        pos = find_marker(text)
        if pos is not None:
            pos_abs = self._stream_len - len(self._held) + pos
            if bisect_right(self._fence_ends, pos_abs) % 2 == 0:
                start = _block_start(text, pos)
                self._leaked = True
                self._leak_text = text[start:]
                self._held = ""
                return text[:start].rstrip()
        self._held = _risky_tail(text)
        return text[: len(text) - len(self._held)]

    def flush(self) -> str:
        """模型输出结束时返回尚未转发的普通文本；已判定泄漏时一律丢弃。"""
        if self._leaked:
            self._held = ""
            return ""
        tail, self._held = self._held, ""
        return tail

    def reset(self) -> None:
        """进入下一次模型输出前清空观察状态。"""
        self._held = ""
        self._fence_ends = []
        self._tick_run = 0
        self._stream_len = 0
        self._leaked = False
        self._leak_text = ""

    def _count_fences(self, delta: str) -> None:
        """按分片顺序记录每个 ``` 围栏的结束位置，用于判断标记是否处于围栏内。"""
        run = self._tick_run
        base = self._stream_len
        for index, char in enumerate(delta):
            if char == "`":
                run += 1
                if run == 3:
                    self._fence_ends.append(base + index + 1)
                    run = 0
            else:
                run = 0
        self._tick_run = min(run, 2)
        self._stream_len += len(delta)


class DsmlLeakGuard(AgentMiddleware):
    """模型调用层防线：命中泄漏先重试一次，仍失败则剥离并给出可见提示。"""

    def wrap_model_call(self, request: ModelRequest, handler: Any) -> Any:
        response = handler(request)
        message = self._leak_message(response)
        if message is None:
            return response
        logger.warning("检测到模型把工具调用语法写进正文，开始重试。原始输出：\n%s", message.text)
        retry = handler(self._nudge(request))
        message = self._leak_message(retry)
        if message is None:
            return retry
        return self._strip(retry, message)

    async def awrap_model_call(self, request: ModelRequest, handler: Any) -> Any:
        response = await handler(request)
        message = self._leak_message(response)
        if message is None:
            return response
        logger.warning("检测到模型把工具调用语法写进正文，开始重试。原始输出：\n%s", message.text)
        retry = await handler(self._nudge(request))
        message = self._leak_message(retry)
        if message is None:
            return retry
        return self._strip(retry, message)

    @staticmethod
    def _leak_message(response: Any) -> AIMessage | None:
        message = getattr(response, "model_response", response)
        if isinstance(message, AIMessage):
            return message if is_leak_reply(message.text) else None
        result = getattr(message, "result", None) or []
        last = result[-1] if result else None
        if isinstance(last, AIMessage) and is_leak_reply(last.text):
            return last
        return None

    @staticmethod
    def _nudge(request: ModelRequest) -> ModelRequest:
        """重试时附加纠偏提示，提高逃出泄漏语法的成功率。"""
        existing = request.system_message
        base = existing.text + "\n\n" if existing and existing.text else ""
        return request.override(system_message=SystemMessage(content=base + RETRY_NUDGE))

    @staticmethod
    def _strip(response: Any, message: AIMessage) -> Any:
        """重试仍泄漏：剥离语法块，保留前缀正文并追加可见提示。"""
        tools = leaked_tools(message.text)
        logger.warning(
            "重试仍把工具调用语法写进正文，已剥离（工具：%s）。原始输出：\n%s",
            "、".join(dict.fromkeys(tools)) or "未知",
            message.text,
        )
        cleaned = strip_leak(message.text) + "\n\n" + leak_notice(tools)
        replaced = message.model_copy(update={"content": cleaned})
        if isinstance(response, AIMessage):
            return replaced
        result = list(response.result)
        result[next(i for i, item in enumerate(result) if item is message)] = replaced
        return ModelResponse(
            result=result, structured_response=getattr(response, "structured_response", None)
        )
