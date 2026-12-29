"""每次推理都从线程状态构建一次模型视图，只有成功生成的摘要和工作记忆随图提交。"""

import json
from bisect import bisect_right
from typing import Annotated, NotRequired

from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    ExtendedModelResponse,
    ModelResponse,
)
from langchain.agents.middleware.types import PrivateStateAttr
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.types import Command

from mercury_agent.core.errors import ContextWindowError

from .context_summary import (
    ContextCompactor,
    message_cost,
    split_history,
    valid_summary,
    with_summary,
)
from .context_tokens import estimate_tokens, input_budget
from .results import RESULT_KEY


class ContextState(AgentState):
    # 仅 checkpointer 持有。客户端输入和子任务都不能写入或继承父级摘要。
    context_summary: NotRequired[Annotated[dict | None, PrivateStateAttr]]
    task_state: NotRequired[Annotated[dict | None, PrivateStateAttr]]


def _placeholder(message):
    if isinstance(message.artifact, dict) and (ref := message.artifact.get(RESULT_KEY)):
        return f"可用 read_result 读取 result_id={ref}"
    return "（较早的工具结果已省略）"


def budget_messages(messages, budget, history_limit=32000, *, mask_before=0):
    """在模型副本中优先保留新结果，不删除调用配对。历史正文可用引用或占位符替代。"""
    visible = list(messages) if history_limit is None else split_history(messages, history_limit)[1]
    for i in reversed(range(len(visible))):
        message = visible[i]
        if not isinstance(message, ToolMessage):
            continue
        size = message_cost(message)
        content = message.content
        if size > budget or (i < mask_before and size > 256 and message.status == "success"):
            hint = _placeholder(message)
            content = hint if len(hint) <= budget else ""
            size = len(content)
        budget -= size
        visible[i] = message.model_copy(update={"artifact": None, "content": content})
    return visible


def _completed_phase(history, current):
    """新一轮开始时，识别已交付的委派或密集工具阶段。工具循环和审批中途不切换。"""
    if len(current) != 1 or not history:
        return False
    if not isinstance(history[-1], AIMessage) or history[-1].tool_calls:
        return False
    successes = 0
    for message in reversed(history):
        if isinstance(message, HumanMessage):
            break
        if isinstance(message, ToolMessage) and message.status == "success":
            if message.name in {
                "ask_knowledge_agent",
                "query_agent_library",
                "delegate_private_agent",
                "task",
            }:
                return True
            if message.name != "search_tools":
                successes += 1
    return successes >= 3


def _note(event):
    if not event:
        return ""
    task = {k: v for k, v in event["task_state"].items() if v}
    if not task:
        return event["summary"]
    return event["summary"] + "\n任务记录（仅供参考）\n" + json.dumps(task, ensure_ascii=False)


def _read_summary(state, history):
    saved = state.get("context_summary")
    if isinstance(saved, dict):
        event = {**saved, "task_state": state.get("task_state")}
        if valid_summary(history, event):
            return event
    return None


def _covered_turn(starts, event):
    """将摘要进度向前对齐到用户轮次。批次边界可能落在一组并行调用中间。"""
    if not event or not starts:
        return 0
    position = bisect_right(starts, event["count"])
    return starts[position - 1] if position else 0


def _cutoff(starts, visible, start, floor, chars, tokens):
    """返回预算内最早的完整轮次在原始对话中的下标。"""
    upper = len(visible) + start
    for i in reversed(starts[:-1]):
        if i < floor:
            break
        turn = visible[i - start : upper - start]
        for message in turn:
            chars -= message_cost(message)
            if isinstance(message, AIMessage) and message.tool_calls:
                chars -= len(json.dumps(message.tool_calls, ensure_ascii=False, default=str))
        tokens -= estimate_tokens(turn)
        if chars < 0 or tokens < 0:
            break
        upper = i
    return upper


class ModelContext(AgentMiddleware):
    """Deep Agents 和 ReAct 共用的历史选择和摘要策略。实例不保存会话数据。"""

    state_schema = ContextState

    def __init__(self, settings, compactor: ContextCompactor | None = None):
        self.settings = settings
        self.compactor = compactor if settings.context_summary_enabled else None
        self.context_limit = settings.tool_context_chars
        # 工厂注册排在本层之后的纯请求变换（收尾指令、Skills 目录）。
        self.preview = ()

    def _size(self, request):
        for transform in self.preview:
            request = transform(request)
        system = [request.system_message] if request.system_message is not None else []
        return estimate_tokens([*system, *request.messages], request.tools)

    def _fit_current(self, request, originals, limit):
        """当前轮超限时按时间缩短工具正文。问题、系统约束和调用配对必须完整。"""
        size = self._size(request)
        if size <= limit:
            return request, size
        messages = list(request.messages)
        for i, message in enumerate(messages):
            if not isinstance(message, ToolMessage) or not message.text:
                continue
            hint = _placeholder(originals[i])
            if len(hint) >= len(message.text):
                continue
            messages[i] = message.model_copy(update={"content": hint})
            smaller = request.override(messages=messages)
            size = self._size(smaller)
            if size <= limit:
                # 尽量保留最后一条仍能放下的证据，避免为了适配小窗口清空整页。
                text = message.text
                lo, hi = 0, len(text)
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    messages[i] = message.model_copy(update={"content": text[:mid] + "…\n" + hint})
                    if self._size(smaller) <= limit:
                        lo = mid
                    else:
                        hi = mid - 1
                content = text[:lo] + "…\n" + hint if lo else hint
                messages[i] = message.model_copy(update={"content": content})
                return smaller, self._size(smaller)
        raise ContextWindowError()

    def _inject(self, base, event, limit):
        """新摘要长度未知，生成后重新测量。先退回正文，再裁短正文，保留约束提示。"""
        if not event:
            return base, ""
        for note in dict.fromkeys((_note(event), event["summary"])):
            view = base.override(system_message=with_summary(base.system_message, note))
            if self._size(view) <= limit:
                return view, note
        # 极小窗口不拆任务 JSON。用保守的每字一 token 估算可放下的摘要前缀。
        minimum = base.override(system_message=with_summary(base.system_message, "…"))
        room = limit - self._size(minimum)
        if room > 0:
            note = event["summary"][:room] + "…"
            view = base.override(system_message=with_summary(base.system_message, note))
            if self._size(view) <= limit:
                return view, note
        return base, ""

    async def awrap_model_call(self, request, handler):
        context = getattr(request.runtime, "context", None) or {}
        usage = context.get("token_usage", {})
        usage.setdefault("context_summary_calls", 0)
        settings = self.settings
        limit = input_budget(request.model, settings, request.model_settings)
        system = [m for m in request.messages if isinstance(m, SystemMessage)]
        dialogue = [m for m in request.messages if not isinstance(m, SystemMessage)]
        starts = [i for i, m in enumerate(dialogue) if isinstance(m, HumanMessage)]
        last = starts[-1] if starts else 0
        history, current = dialogue[:last], dialogue[last:]
        previous = _read_summary(request.state, history) if self.compactor else None
        start = _covered_turn(starts, previous)
        pending = history[start:]

        # 先为当前轮、系统、已授权工具和尾部中间件留出空间，再分配历史预算。
        originals = [*system, *current]
        current_view = budget_messages(originals, self.context_limit, history_limit=None)
        base, fixed = self._fit_current(request.override(messages=current_view), originals, limit)
        tool_space = self.context_limit - sum(
            message_cost(m) for m in base.messages if isinstance(m, ToolMessage)
        )
        visible = budget_messages(pending, tool_space, history_limit=None)
        note_cost = estimate_tokens([with_summary(None, _note(previous))]) if previous else 0
        history_cost = estimate_tokens(visible)
        pressure = (
            fixed + history_cost + note_cost >= limit * 0.5
            or sum(message_cost(m) for m in visible) > settings.history_context_chars
        )
        if pressure:
            visible = budget_messages(
                pending, tool_space, history_limit=None, mask_before=len(pending)
            )
            history_cost = estimate_tokens(visible)

        phase = settings.context_phase_enabled and pressure and _completed_phase(pending, current)
        event = previous
        chars = settings.history_context_chars
        if self.compactor and pending and not usage.get("context_summary_failures"):
            trigger = fixed + history_cost + note_cost >= limit * settings.context_summary_trigger
            target = int(limit * settings.context_summary_target) if trigger else limit
            end = (
                last
                if phase
                else _cutoff(starts, visible, start, start, chars, target - fixed - note_cost)
            )
            if end > start:
                event = await self.compactor.compact(history[:end], previous, usage=usage)

        # 新摘要可能比上次长。先给目标水位内尚未覆盖的近期原话留位，避免挤掉更正。
        floor = _covered_turn(starts, event)
        reserve = 0
        if event and floor < last:
            room = int(limit * settings.context_summary_target) - fixed
            recent = _cutoff(starts, visible, start, floor, chars, room)
            reserve = estimate_tokens(visible[recent - start :])
        enriched, note = self._inject(base, event, limit - reserve)
        # 摘要超时、格式错误或只完成部分批次时，用剩余空间尽量放回未覆盖的原文。
        available = limit - (self._size(enriched) if note else fixed)
        upper = _cutoff(starts, visible, start, floor, chars, available)
        messages = [*system, *visible[upper - start :], *base.messages[len(system) :]]
        view = enriched.override(messages=messages)
        size = self._size(view)
        if size > limit:
            raise ContextWindowError()
        usage.update(
            context_estimated_tokens=size,
            context_budget_tokens=limit,
            context_chars=sum(len(m.text) for m in messages) + len(view.system_prompt or ""),
            context_budget_chars=self.context_limit,
            context_masked_tool_results=sum(
                isinstance(original, ToolMessage) and original.content != shown.content
                for original, shown in zip(dialogue[upper:], messages[len(system) :], strict=True)
            ),
            context_dropped_messages=upper,
            context_summary_chars=len(note),
            context_summary_covered_messages=event["count"] if event else 0,
            context_phase_compactions=usage.get("context_phase_compactions", 0)
            + int(phase and event != previous),
        )
        response = await handler(view)
        invalid = self.compactor and previous is None and request.state.get("context_summary")
        if isinstance(response, ModelResponse) and (event != previous or invalid):
            summary = dict(event) if event else {}
            task = summary.pop("task_state", None)
            return ExtendedModelResponse(
                model_response=response,
                command=Command(update={"context_summary": summary or None, "task_state": task}),
            )
        return response
