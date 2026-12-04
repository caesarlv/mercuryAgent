"""LangChain 单轮调用与多种 Agent Runtime 对话的应用服务。"""

import asyncio
import logging
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from mercury_agent.agent_definitions import DEFAULT_AGENT_NAME
from mercury_agent.agent_definitions.models import AgentDefinition
from mercury_agent.application.events import AgentEvent
from mercury_agent.application.local_data import LocalDataService
from mercury_agent.application.memory import MemoryService
from mercury_agent.core.errors import (
    AgentNotFoundError,
    ApprovalNotFoundError,
    ConfigurationError,
    UpstreamModelError,
)
from mercury_agent.runtime.contracts import AgentRuntime
from mercury_agent.skill_definitions.registry import SkillRegistry
from mercury_agent.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)
_STREAM_END = object()

if TYPE_CHECKING:
    from mercury_agent.application.skills import SkillManagementService


@dataclass(frozen=True, slots=True)
class AgentResult:
    """运行中的 Agent graph 返回的内容，不包含 API 会话标识。"""

    answer: str | None
    approval: dict[str, Any] | None = None
    token_usage: dict[str, int] | None = None


@dataclass(frozen=True, slots=True)
class AgentTurn:
    """应用层返回给客户端的一轮结果；thread_id 是客户端持有的对话 ID。"""

    thread_id: str
    answer: str | None
    status: str = "completed"
    approval: dict[str, Any] | None = None
    token_usage: dict[str, int] | None = None


@dataclass(frozen=True, slots=True)
class AgentApprovalResult:
    """一次审批后的状态；可能继续等待下一项审批，也可能已完成。"""

    thread_id: str
    status: str
    answer: str | None = None
    approval: dict[str, Any] | None = None
    user_message: str | None = None
    token_usage: dict[str, int] | None = None


@dataclass(slots=True)
class ApplicationServices:
    """进程级应用服务，由 FastAPI 依赖注入给接口路由。"""

    langchain: "LangChainService"
    agent: "AgentService"
    tool_registry: ToolRegistry | None = None
    memory: MemoryService | None = None
    records: LocalDataService | None = None
    skills: "SkillManagementService | None" = None
    skill_registry: SkillRegistry | None = None


class LangChainService:
    """封装 LangChain Runnable 的单轮调用用例。"""

    def __init__(self, chain: Any) -> None:
        self._chain = chain

    async def invoke(self, message: str) -> str:
        try:
            return str(await self._chain.ainvoke({"message": message}))
        except Exception as exc:
            logger.exception("langchain_invocation_failed")
            raise UpstreamModelError from exc


class AgentRuntimeService:
    """封装统一 AgentRuntime 的一轮对话用例和框架事件映射。"""

    def __init__(self, runtime: AgentRuntime) -> None:
        self._runtime = runtime

    async def chat(
        self,
        message: str,
        thread_id: str,
        *,
        memory_context: str = "",
    ) -> AgentResult:
        """执行一轮图调用，并返回最终回答。"""
        config = {"configurable": {"thread_id": thread_id}}
        token_usage = _empty_token_usage()
        existing_approvals = await self.pending_approvals(config)
        if existing_approvals:
            return AgentResult(answer=None, approval=existing_approvals[0])
        try:
            result = await self._runtime.ainvoke(
                {"messages": [HumanMessage(content=message)]},
                config=config,
                context={"memory_context": memory_context, "token_usage": token_usage},
            )
        except Exception as exc:
            logger.exception(
                "agent_runtime_invocation_failed",
                extra={"thread_id": thread_id},
            )
            raise UpstreamModelError from exc

        messages = result.get("messages", [])
        approvals = await self.pending_approvals(config)
        if approvals:
            return AgentResult(
                answer=None,
                approval=approvals[0],
                token_usage=token_usage.copy(),
            )
        answer = next(
            (
                self._message_text(item.content)
                for item in reversed(messages)
                if isinstance(item, AIMessage)
            ),
            None,
        )
        if answer is None:
            logger.error(
                "agent_runtime_returned_no_assistant_message",
                extra={"thread_id": thread_id},
            )
            raise UpstreamModelError
        return AgentResult(answer=answer, token_usage=token_usage.copy())

    async def stream_events(
        self,
        message: str,
        thread_id: str,
        memory_context: str = "",
    ) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        """把 LangGraph 生命周期事件整理成应用层稳定的事件名和数据。"""
        config = {"configurable": {"thread_id": thread_id}}
        token_usage = _empty_token_usage()
        try:
            existing_approvals = await self.pending_approvals(config)
            if existing_approvals:
                yield "approval_required", {"approvals": existing_approvals}
                return
            async for event in self._runtime.astream_events(
                {"messages": [HumanMessage(content=message)]},
                config=config,
                version="v2",
                context={"memory_context": memory_context, "token_usage": token_usage},
            ):
                event_name = event.get("event")
                event_data = event.get("data", {})
                if event_name == "on_chat_model_stream":
                    chunk = event_data.get("chunk")
                    delta = self._message_text(getattr(chunk, "content", ""))
                    if delta:
                        yield "assistant_message", {"delta": delta}
                elif event_name == "on_tool_start":
                    yield (
                        "tool_started",
                        {
                            "tool_name": event.get("name", "unknown"),
                            "input": event_data.get("input"),
                        },
                    )
                elif event_name == "on_tool_end":
                    yield (
                        "tool_finished",
                        {
                            "tool_name": event.get("name", "unknown"),
                            "status": "completed",
                            "output": _display_tool_output(event_data.get("output")),
                        },
                    )
                elif event_name == "on_tool_error":
                    yield (
                        "tool_finished",
                        {
                            "tool_name": event.get("name", "unknown"),
                            "status": "failed",
                            "error": str(event_data.get("error", "工具执行失败")),
                        },
                    )
            approvals = await self.pending_approvals(config)
            if approvals:
                yield "approval_required", {"approvals": approvals}
            yield "token_usage", token_usage.copy()
        except asyncio.CancelledError:
            raise
        except UpstreamModelError:
            raise
        except Exception as exc:
            logger.exception(
                "agent_runtime_stream_failed",
                extra={"thread_id": thread_id},
            )
            raise UpstreamModelError from exc

    async def pending_approvals(self, config: Mapping[str, Any]) -> list[dict[str, Any]]:
        """从 checkpoint 快照读取 LangGraph 暂停时留下的审批请求。"""
        snapshot = await self._runtime.aget_state(config)
        approvals: list[dict[str, Any]] = []
        # LangGraph 的 StateSnapshot.interrupts 是当前仍待回答的中断集合。
        for interruption in getattr(snapshot, "interrupts", ()):
            value = getattr(interruption, "value", {})
            approvals.append(
                {
                    "interrupt_id": str(getattr(interruption, "id", "")),
                    "request": (
                        dict(value) if isinstance(value, Mapping) else {"detail": str(value)}
                    ),
                }
            )
        return approvals

    async def resume_approval(
        self,
        *,
        thread_id: str,
        interrupt_id: str,
        decision: Mapping[str, Any],
    ) -> AgentApprovalResult:
        """把审批决定交给 LangGraph，并从原 checkpoint 继续执行。"""
        config = {"configurable": {"thread_id": thread_id}}
        token_usage = _empty_token_usage()
        try:
            result = await self._runtime.ainvoke(
                Command(resume={interrupt_id: dict(decision)}),
                config=config,
                # HITL 恢复会再次调用模型；动态图提示中间件需要可读取的上下文。
                # 原始检索记忆不会写入 checkpoint，此处以空记忆安全恢复。
                context={"memory_context": "", "token_usage": token_usage},
            )
            approvals = await self.pending_approvals(config)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("agent_approval_resume_failed", extra={"thread_id": thread_id})
            raise UpstreamModelError from exc

        messages = result.get("messages", [])
        user_message = next(
            (
                self._message_text(item.content)
                for item in reversed(messages)
                if isinstance(item, HumanMessage)
            ),
            None,
        )
        if approvals:
            return AgentApprovalResult(
                thread_id=thread_id,
                status="waiting_approval",
                approval=approvals[0],
                user_message=user_message,
                token_usage=token_usage.copy(),
            )

        answer = next(
            (
                self._message_text(item.content)
                for item in reversed(messages)
                if isinstance(item, AIMessage) and not item.tool_calls
            ),
            None,
        )
        if answer is None:
            raise UpstreamModelError
        return AgentApprovalResult(
            thread_id=thread_id,
            status="completed",
            answer=answer,
            user_message=user_message,
            token_usage=token_usage.copy(),
        )

    @staticmethod
    def _message_text(content: object) -> str:
        if isinstance(content, str):
            return content
        if content is None:
            return ""
        if isinstance(content, list):
            return "".join(
                block.get("text", "")
                for block in content
                if isinstance(block, dict) and isinstance(block.get("text"), str)
            )
        return ""


class AgentService:
    """按 Agent 名称分派请求，并隔离不同 Agent 的 checkpoint 线程。"""

    def __init__(
        self,
        agents: Mapping[str, AgentRuntimeService],
        memory: MemoryService | None = None,
        definitions: Mapping[str, AgentDefinition] | None = None,
        runtime_builder: Any = None,
    ) -> None:
        self._agents = dict(agents)
        self._memory = memory
        self._definitions = {
            name: definition
            for name, definition in (definitions or {}).items()
            if name in self._agents
        }
        self._active_runs: dict[str, asyncio.Task[None]] = {}
        self._approval_locks: dict[str, asyncio.Lock] = {}
        self._runtime_builder = runtime_builder

    def require_agent(self, agent_name: str) -> None:
        """在开始 HTTP 流响应前校验 Agent，保留标准的 404 JSON 错误。"""
        if agent_name not in self._agents:
            raise AgentNotFoundError

    def list_agents(self) -> tuple[str, ...]:
        """返回当前进程已完成装配的 Agent 名称。"""
        return tuple(sorted(self._agents))

    def describe_agents(self) -> tuple[AgentDefinition, ...]:
        """返回已装配 Agent 的只读声明，供本地配置查看页面使用。"""
        return tuple(self._definitions[name] for name in sorted(self._definitions))

    def agent_skill_names(self, agent_name: str) -> tuple[str, ...]:
        self.require_agent(agent_name)
        return tuple(self._definitions[agent_name].skill_names)

    def reconfigure_agent_skills(self, agent_name: str, skill_names: list[str]) -> None:
        """构造新 Runtime 后原子替换；正在执行的请求仍持有旧 Runtime 引用。"""
        self.require_agent(agent_name)
        if self._runtime_builder is None:
            raise ConfigurationError("agent_runtime_reconfiguration_unavailable")
        current = self._definitions[agent_name]
        updated = current.model_copy(update={"skill_names": skill_names})
        runtime = self._runtime_builder(updated)
        self._agents[agent_name] = AgentRuntimeService(runtime)
        self._definitions[agent_name] = updated

    async def chat(
        self,
        message: str,
        thread_id: str | None = None,
        agent_name: str = DEFAULT_AGENT_NAME,
        user_id: str | None = None,
    ) -> AgentTurn:
        """按名称分派请求；HTTP 层不直接查找或调用具体 Agent graph。"""
        agent = self._agents.get(agent_name)
        if agent is None:
            raise AgentNotFoundError

        # 客户端持有稳定的对话 ID；checkpoint ID 加上 Agent 名称，避免不同
        # Agent 误读同一 thread_id 下的图状态。
        conversation_id = thread_id or str(uuid4())
        checkpoint_thread_id = f"{agent_name}:{conversation_id}"
        memory_context = ""
        if self._memory is not None:
            _, memory_context = await self._memory.retrieve_for_turn(message, user_id=user_id)
        result = await agent.chat(
            message=message,
            thread_id=checkpoint_thread_id,
            memory_context=memory_context,
        )
        if result.approval is not None:
            return AgentTurn(
                thread_id=conversation_id,
                answer=None,
                status="waiting_approval",
                approval=result.approval,
                token_usage=result.token_usage,
            )
        await self._remember_turn(
            message=message,
            answer=result.answer,
            agent_name=agent_name,
            thread_id=conversation_id,
            user_id=user_id,
        )
        return AgentTurn(
            thread_id=conversation_id,
            answer=result.answer,
            token_usage=result.token_usage,
        )

    async def approve(
        self,
        *,
        thread_id: str,
        agent_name: str,
        interrupt_id: str,
        decision: str,
        reason: str | None = None,
        user_id: str | None = None,
    ) -> AgentApprovalResult:
        """批准或拒绝当前会话中待执行的受控工具调用。"""
        agent = self._agents.get(agent_name)
        if agent is None:
            raise AgentNotFoundError
        checkpoint_thread_id = f"{agent_name}:{thread_id}"
        lock = self._approval_locks.setdefault(checkpoint_thread_id, asyncio.Lock())
        async with lock:
            current = await agent.pending_approvals(
                {"configurable": {"thread_id": checkpoint_thread_id}}
            )
            approval = next(
                (item for item in current if item["interrupt_id"] == interrupt_id),
                None,
            )
            if approval is None:
                raise ApprovalNotFoundError
            response: dict[str, Any] = {"type": decision}
            if decision == "reject" and reason:
                response["message"] = reason
            result = await agent.resume_approval(
                thread_id=checkpoint_thread_id,
                interrupt_id=interrupt_id,
                decision=response,
            )
        if (
            result.status == "completed"
            and result.answer
            and result.user_message
            and self._memory is not None
        ):
            await self._remember_turn_with(
                self._memory,
                message=result.user_message,
                answer=result.answer,
                agent_name=agent_name,
                thread_id=thread_id,
                user_id=user_id,
            )
        return AgentApprovalResult(
            thread_id=thread_id,
            status=result.status,
            answer=result.answer,
            approval=result.approval,
            user_message=result.user_message,
            token_usage=result.token_usage,
        )

    async def get_pending_approval(self, *, thread_id: str, agent_name: str) -> AgentApprovalResult:
        """按客户端会话 ID 查询 checkpoint 中仍待处理的第一项审批。"""
        agent = self._agents.get(agent_name)
        if agent is None:
            raise AgentNotFoundError
        checkpoint_thread_id = f"{agent_name}:{thread_id}"
        approvals = await agent.pending_approvals(
            {"configurable": {"thread_id": checkpoint_thread_id}}
        )
        if not approvals:
            raise ApprovalNotFoundError
        return AgentApprovalResult(
            thread_id=thread_id,
            status="waiting_approval",
            approval=approvals[0],
        )

    async def stream_chat(
        self,
        *,
        message: str,
        thread_id: str | None,
        agent_name: str,
        request_id: str,
        run_id: str,
        user_id: str = "local-user",
    ) -> AsyncIterator[AgentEvent]:
        """用队列隔离执行任务与 SSE 消费者，并支持独立取消运行任务。"""
        self.require_agent(agent_name)
        if run_id in self._active_runs:
            raise ValueError(f"运行 ID 已在执行: {run_id}")

        conversation_id = thread_id or str(uuid4())
        checkpoint_thread_id = f"{agent_name}:{conversation_id}"
        queue: asyncio.Queue[AgentEvent | object] = asyncio.Queue()
        producer = asyncio.create_task(
            self._produce_events(
                queue=queue,
                agent=self._agents[agent_name],
                message=message,
                checkpoint_thread_id=checkpoint_thread_id,
                request_id=request_id,
                run_id=run_id,
                agent_name=agent_name,
                thread_id=conversation_id,
                memory_service=self._memory,
                user_id=user_id,
            ),
            name=f"agent-run-{run_id}",
        )
        self._active_runs[run_id] = producer
        try:
            while True:
                item = await queue.get()
                if item is _STREAM_END:
                    break
                yield item  # type: ignore[misc]
        finally:
            if not producer.done():
                producer.cancel()
            try:
                await producer
            except asyncio.CancelledError:
                pass
            self._active_runs.pop(run_id, None)

    async def stop(self, run_id: str) -> bool:
        """请求取消本进程内指定的流式 Agent 运行。"""
        task = self._active_runs.get(run_id)
        if task is None or task.done():
            return False
        task.cancel()
        return True

    async def _produce_events(
        self,
        *,
        queue: asyncio.Queue[AgentEvent | object],
        agent: AgentRuntimeService,
        message: str,
        checkpoint_thread_id: str,
        request_id: str,
        run_id: str,
        agent_name: str,
        thread_id: str,
        memory_service: MemoryService | None,
        user_id: str,
    ) -> None:
        def publish(event_type: str, data: dict[str, Any]) -> None:
            event = AgentEvent(
                type=event_type,  # type: ignore[arg-type]
                request_id=request_id,
                run_id=run_id,
                agent_name=agent_name,
                thread_id=thread_id,
                data=data,
            )
            queue.put_nowait(event)
            if event_type != "assistant_message":
                logger.info(
                    "agent_turn_event",
                    extra={
                        "event_type": event_type,
                        "request_id": request_id,
                        "run_id": run_id,
                        "agent_name": agent_name,
                        "thread_id": thread_id,
                    },
                )

        answer_parts: list[str] = []
        approval_required = False
        try:
            publish("turn_started", {})
            memory_context = ""
            if memory_service is not None:
                memories, memory_context = await memory_service.retrieve_for_turn(
                    message, user_id=user_id
                )
                publish("memory_retrieved", {"count": len(memories)})
            async for event_type, data in agent.stream_events(
                message=message,
                thread_id=checkpoint_thread_id,
                memory_context=memory_context,
            ):
                if event_type == "assistant_message":
                    answer_parts.append(str(data.get("delta", "")))
                elif event_type == "approval_required":
                    approval_required = True
                publish(event_type, data)

            if approval_required:
                publish("turn_waiting_approval", {"status": "waiting_approval"})
                return

            answer = "".join(answer_parts)
            if not answer:
                raise UpstreamModelError
            if memory_service is not None:
                saved = await self._remember_turn_with(
                    memory_service,
                    message=message,
                    answer=answer,
                    agent_name=agent_name,
                    thread_id=thread_id,
                    user_id=user_id,
                )
                if saved is None:
                    publish("memory_save_failed", {})
                else:
                    publish("memory_saved", {"count": len(saved)})
            publish("turn_finished", {"status": "completed", "answer": answer})
        except asyncio.CancelledError:
            publish("turn_cancelled", {"status": "cancelled"})
        except UpstreamModelError as exc:
            publish("turn_failed", {"code": exc.code, "message": exc.message})
        except Exception:
            logger.exception(
                "agent_turn_stream_failed",
                extra={"request_id": request_id, "run_id": run_id, "thread_id": thread_id},
            )
            publish(
                "turn_failed",
                {"code": "internal_error", "message": "Agent 执行失败。"},
            )
        finally:
            queue.put_nowait(_STREAM_END)

    async def _remember_turn(
        self,
        *,
        message: str,
        answer: str,
        agent_name: str,
        thread_id: str,
        user_id: str | None = None,
    ) -> None:
        if self._memory is None:
            return
        await self._remember_turn_with(
            self._memory,
            message=message,
            answer=answer,
            agent_name=agent_name,
            thread_id=thread_id,
            user_id=user_id,
        )

    @staticmethod
    async def _remember_turn_with(
        memory: MemoryService,
        *,
        message: str,
        answer: str,
        agent_name: str,
        thread_id: str,
        user_id: str | None = None,
    ) -> list[dict[str, Any]] | None:
        try:
            return await memory.remember_turn(
                user_message=message,
                assistant_message=answer,
                agent_name=agent_name,
                thread_id=thread_id,
                user_id=user_id,
            )
        except Exception:
            logger.exception(
                "memory_persistence_failed",
                extra={"agent_name": agent_name, "thread_id": thread_id},
            )
            return None


def _display_tool_output(output: object, *, limit: int = 2000) -> str:
    """将工具结果压缩成便于观察的文本，避免事件携带过大对象。"""
    text = str(output)
    if len(text) > limit:
        return f"{text[:limit]}…（已截断）"
    return text


def _empty_token_usage() -> dict[str, int]:
    """为一次 Agent 调用创建独立统计器，避免并发请求共享计数。"""
    return {
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "model_calls": 0,
        "reported_model_calls": 0,
    }
