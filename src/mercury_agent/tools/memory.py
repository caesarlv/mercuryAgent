"""主 Agent 的原生记忆工具。框架注入 ToolRuntime，模型看不到身份与数据库参数。"""

import json
import logging
from typing import Literal

from langchain.agents.middleware import AgentMiddleware
from langchain.tools import ToolRuntime, tool
from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.errors import GraphInterrupt
from langgraph.types import interrupt

from mercury_agent.application import memory_decisions
from mercury_agent.application.memory_actions import MemoryActionError, MemoryTurn

logger = logging.getLogger(__name__)
MUTATIONS = {"memory_add", "memory_update", "memory_delete"}
MEMORY_TOOLS = MUTATIONS | {"memory_search"}


def _reply(runtime, ok, **data):
    return ToolMessage(
        tool_call_id=runtime.tool_call_id,
        name=next(
            (
                c["name"]
                for c in runtime.state["messages"][-1].tool_calls
                if c["id"] == runtime.tool_call_id
            ),
            None,
        ),
        status="success" if ok else "error",
        content=json.dumps({"ok": ok, **data}, ensure_ascii=False),
    )


def _turn(runtime) -> MemoryTurn:
    turn = (runtime.context or {}).get("memory_turn")
    if not isinstance(turn, MemoryTurn):
        raise MemoryActionError("本轮未启用记忆操作。")
    return turn


@tool
async def memory_search(runtime: ToolRuntime[dict], query: str = "") -> ToolMessage:
    """按主题或关键词查询个人记忆，空查询返回最近十条。查询结果仅用于回答当前问题。"""
    try:
        messages = runtime.state["messages"]
        # 单轮最多搜索两次：找不到就基于已有信息作答，防止换关键词重搜耗尽步数。
        searched = 0
        for msg in reversed(messages):
            if isinstance(msg, HumanMessage):
                break
            if isinstance(msg, ToolMessage) and msg.name == "memory_search":
                searched += 1
        if searched >= 2:
            return _reply(
                runtime,
                False,
                error="本轮已搜索过，请基于已有结果直接作答，勿再调用。",
            )
        results = await _turn(runtime).search(query)
        data = {"results": results}
        if not results:
            data["hint"] = (
                "未查到不代表用户从未说过。请用已有对话回答。若仍无法回答回忆类问题，"
                "只用一句话说明不确定，到此结束，不追加提议、邀请或追问。"
            )
        return _reply(runtime, True, **data)
    except MemoryActionError as exc:
        return _reply(runtime, False, error=str(exc))
    except Exception as exc:
        logger.warning("memory_search_failed", extra={"error_type": type(exc).__name__})
        return _reply(runtime, False, error="查询暂时失败，请勿当作没有记忆。")


async def _change(runtime, action, source_quotes=(), **args):
    turn = None
    try:
        turn = _turn(runtime)
        # 一轮只提交一个可核对的变更，避免并行工具分别暂停或在用户拒绝后重试。
        messages = runtime.state["messages"]
        for msg in reversed(messages):
            if isinstance(msg, HumanMessage):
                break
            if isinstance(msg, ToolMessage) and msg.name not in MEMORY_TOOLS and action == "add":
                # 同轮访问过外部资料时，必须由用户核对最终内容。
                args["evidence"] = ""
            if isinstance(msg, ToolMessage) and msg.name in MUTATIONS:
                return _reply(runtime, False, error="本轮已有记忆操作，请按上次结果答复，勿重试。")
        if len(messages[-1].tool_calls) != 1:
            raise MemoryActionError("一次只提交一项变更。请将同一主题的信息合为一条。")

        call_id = runtime.tool_call_id
        review = turn.review
        if review and review.get("tool_call_id") == call_id:
            # LangGraph 从节点开头重放。先消费原中断，再校验版本，过期时绝不改写新值。
            decision = interrupt(review)
            if decision.get("type") != "approve":
                await turn.store.run(memory_decisions.resolve, turn, write=True)
                turn.record(action, "rejected")
                return _reply(runtime, False, error="用户已取消，没有修改记忆。请停止重试。")
        else:
            review = None
        change = await turn.store.run(turn.prepare, action, **args)
        preview = change.preview(turn.user, call_id)
        if review and review != preview:
            raise MemoryActionError("确认内容或范围已变，未保存。请重新核对。")
        if not review and change.needs_review and not change.unchanged:
            turn.event = None
            await turn.store.run(memory_decisions.hold, turn, preview, source_quotes, write=True)
            interrupt(preview)
            # 只有从服务端找到对应待审批请求并重放的分支可以提交。
            raise MemoryActionError("缺少对应的确认记录，未保存。")
        changed = await turn.store.run(turn.commit, action, args, change, write=True)
        turn.record(action, "saved" if changed else "unchanged")
        return _reply(runtime, True, action=action, changed=changed, scope=change.entry.scope)
    except GraphInterrupt:
        raise
    except MemoryActionError as exc:
        error = str(exc)
    except Exception as exc:
        logger.warning("memory_change_failed", extra={"error_type": type(exc).__name__})
        error = "记忆操作失败，未确认保存。"
    if turn:
        turn.record(action, "failed")
    return _reply(runtime, False, error=error)


@tool
async def memory_add(
    runtime: ToolRuntime[dict],
    content: str,
    evidence: str = "",
    scope: Literal["default", "user", "agent", "project"] = "default",
    field: Literal["note", "instructions", "weather_city"] = "note",
    source_quotes: list[str] | None = None,
) -> ToolMessage:
    """仅在用户本轮明确要求长期保存时新增记忆。普通问答、补充事实或检索未命中时不主动提议保存。
    content 写完整事实，不含请求语。
    evidence 原样摘录本轮保存指示。
    引用前文时用 source_quotes 逐项摘录对应用户原话，不要包含无关事实。
    必要的确认由系统处理，不要先口头征询。范围默认跟随会话。个人指令或默认天气城市仅限 user。
    不覆盖已有条目，不重复调用。
    同一轮同主题合为一条，不能同时提交多次修改。
    """
    return await _change(
        runtime,
        "add",
        content=content,
        evidence=evidence,
        scope=scope,
        field=field,
        source_quotes=source_quotes or (),
    )


@tool
async def memory_update(
    runtime: ToolRuntime[dict],
    memory_id: str,
    content: str,
    mode: Literal["append", "replace"] = "append",
    source_quotes: list[str] | None = None,
) -> ToolMessage:
    """按 memory_search 返回的版本修改一条记忆。append 只给补充内容，replace 给完整新内容。
    引用前文时用 source_quotes 摘录用户的相关原话。由用户核对后生效。"""
    return await _change(
        runtime,
        "update",
        memory_id=memory_id,
        content=content,
        append=mode == "append",
        source_quotes=source_quotes or (),
    )


@tool
async def memory_delete(runtime: ToolRuntime[dict], memory_id: str) -> ToolMessage:
    """删除 memory_search 返回的指定版本。仅在用户明确要求遗忘时调用，需要用户确认。"""
    return await _change(runtime, "delete", memory_id=memory_id)


class MemoryTools(AgentMiddleware):
    """由运行时根据权限装配，避免将记忆入口作为通用工具传入子 Agent。"""

    def __init__(self, mode):
        # 模型只允许查与插入；update/delete 函数保留给管理页调用，但不注册给 Agent。
        self.tools = []
        if mode in ("read", "read_write"):
            self.tools.append(memory_search)
        if mode in ("write", "read_write"):
            self.tools.append(memory_add)
