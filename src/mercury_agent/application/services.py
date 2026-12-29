"""LangChain 单轮调用与多种 Agent Runtime 对话的应用服务。"""

import asyncio
import base64
import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from functools import partial
from threading import RLock
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from langchain_core.exceptions import ContextOverflowError
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.errors import GraphRecursionError
from langgraph.types import Command

from mercury_agent.agent_definitions import DEFAULT_AGENT_NAME
from mercury_agent.agent_definitions.loader import AgentDefinitionLoadError
from mercury_agent.agent_definitions.models import KNOWLEDGE_AGENT, AgentDefinition
from mercury_agent.application import memory_decisions
from mercury_agent.application.activity import Activity
from mercury_agent.application.events import AgentEvent
from mercury_agent.application.local_data import LocalDataService, checkpoint_key
from mercury_agent.application.memory import MemoryService
from mercury_agent.application.memory_actions import MemoryTurn
from mercury_agent.application.run_policy import RunPolicies
from mercury_agent.connectors.context import as_user, current_user, is_admin
from mercury_agent.core.errors import (
    AgentEditConflict,
    AgentNotFoundError,
    AgentStepLimitError,
    ApplicationError,
    ApprovalNotFoundError,
    ConfigurationError,
    ContextWindowError,
    UploadAccessDeniedError,
    UploadValidationError,
    UpstreamModelError,
    VisionModelNotConfiguredError,
)
from mercury_agent.infra import uploads
from mercury_agent.infra.middleware.dsml_guard import DeltaLeakFilter, leak_notice, leaked_tools
from mercury_agent.knowledge.agent import KnowledgeAgent
from mercury_agent.knowledge.config import Identity, Problem
from mercury_agent.knowledge.scope import QueryScope
from mercury_agent.runtime.contracts import AgentRuntime
from mercury_agent.skill_definitions.registry import SkillRegistry
from mercury_agent.tools.delegation import KNOWLEDGE_TOOLS, agent_library_tool, check_delegation
from mercury_agent.tools.memory import MUTATIONS
from mercury_agent.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)
_STREAM_END = object()
_MAX_TURN_IMAGE_BYTES = 20 * 1024 * 1024

if TYPE_CHECKING:
    from mercury_agent.application.skills import SkillManagementService
    from mercury_agent.knowledge.service import KnowledgeService


@dataclass(frozen=True, slots=True)
class AgentResult:
    """运行中的 Agent graph 返回的内容，不包含 API 会话标识。"""

    answer: str | None
    approval: dict[str, Any] | None = None
    token_usage: dict[str, int] | None = None
    tools: tuple = ()


@dataclass(frozen=True, slots=True)
class AgentTurn:
    """应用层返回给客户端的一轮结果；thread_id 是客户端持有的对话 ID。"""

    thread_id: str
    answer: str | None
    status: str = "completed"
    knowledge: dict | None = None
    approval: dict[str, Any] | None = None
    token_usage: dict[str, int] | None = None
    memory_event: dict | None = None


@dataclass(frozen=True, slots=True)
class AgentApprovalResult:
    """一次审批后的状态；可能继续等待下一项审批，也可能已完成。"""

    thread_id: str
    status: str
    answer: str | None = None
    approval: dict[str, Any] | None = None
    memory_event: dict | None = None
    user_message: str | None = None
    token_usage: dict[str, int] | None = None
    tools: tuple = ()


def _trace(messages):
    """只保留最后一条用户消息之后的工具名和状态。"""
    result = []
    for item in reversed(messages):
        if isinstance(item, HumanMessage):
            break
        if isinstance(item, ToolMessage) and item.name:
            result.append((item.name, item.status == "success"))
    return tuple(reversed(result))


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
    knowledge: "KnowledgeService | None" = None
    images: uploads.ImageStore = field(default_factory=uploads.ImageStore)
    run_policies: RunPolicies | None = None


@dataclass(frozen=True, slots=True)
class PreparedAttachments:
    """仅在请求内传递。业务消息只取 metadata，图状态只保留 file_id。"""

    user_id: str
    metadata: list[dict[str, Any]]
    images: list[dict[str, Any]] = field(repr=False)
    model: Any = field(repr=False)

    def blocks(self, message: str) -> list[dict[str, Any]]:
        return [{"type": "text", "text": message}, *self.images]

    def runtime_options(self, message: str) -> dict[str, Any]:
        return {
            "content": self.blocks(message),
            "vision_model": self.model,
            "file_ids": [item["file_id"] for item in self.metadata],
        }


def _turn_message(
    message: str,
    context: dict[str, Any],
    content: list[dict[str, Any]] | None,
    vision_model: Any,
    file_ids: list[str] | None,
) -> HumanMessage:
    """正文和引用进入图。图片只传入 Runtime context，避免每次 checkpoint 都复制。"""
    if content is None:
        return HumanMessage(content=message)
    human = HumanMessage(
        id=str(uuid4()), content=message, additional_kwargs={"mercury_image_ids": file_ids or []}
    )
    context.update(vision_model=vision_model, vision_content=content, vision_message_id=human.id)
    return human


def delegation_evidence(context: dict) -> str:
    reports = context.get("delegations", [])
    return "\n\n**知识库核对记录**\n\n" + "\n\n".join(reports) if reports else ""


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


def _memory_receipt(context: dict | None) -> str | None:
    turn = (context or {}).get("memory_turn")
    return turn.receipt_on_error() if turn else None


def memory_outcome(saved: list | None) -> dict | None:
    """排队、无修改和写入成功分别告知客户端。"""
    if saved is None:
        return {"type": "memory_save_failed", "data": {}}
    if not saved and memory_decisions.current.get() is not None:
        return None  # 回复落库时才登记，不能先发一条“未写入”的误导回执。
    if saved and "job_id" in saved[0]:
        return {"type": "memory_queued", "data": saved[0]}
    return {"type": "memory_saved" if saved else "memory_unchanged", "data": {"count": len(saved)}}


def _agent_run_config(thread_id: str) -> dict:
    # 图步数包括模型、工具及中间件节点；九次工具调用后还要运行一次模型来收尾。
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": 128}


def _runtime_error(exc: Exception) -> ApplicationError:
    # 模型端的分词结果可能高于本地估算。只接受明确的窗口错误，避免误报其他 400。
    if (
        isinstance(exc, (ContextWindowError, ContextOverflowError))
        or getattr(exc, "code", None) == "context_length_exceeded"
    ):
        return ContextWindowError()
    if isinstance(exc, GraphRecursionError):
        return AgentStepLimitError()
    return UpstreamModelError()


class AgentRuntimeService:
    """封装统一 AgentRuntime 的一轮对话用例和框架事件映射。"""

    def __init__(self, runtime: AgentRuntime) -> None:
        self._runtime = runtime
        self.tool_selector = getattr(runtime, "tool_selector", None)

    async def chat(
        self,
        message: str,
        thread_id: str,
        *,
        memory_context: str = "",
        delegation: dict | None = None,
        content: list[dict[str, Any]] | None = None,
        vision_model: Any = None,
        file_ids: list[str] | None = None,
    ) -> AgentResult:
        """执行一轮图调用，并返回最终回答。"""
        config = _agent_run_config(thread_id)
        token_usage = _empty_token_usage()
        existing_approvals = await self.pending_approvals(config)
        if existing_approvals:
            if origin := memory_decisions.current.get():
                origin.resumed_existing = True
            return AgentResult(answer=None, approval=existing_approvals[0])
        context = {
            **(delegation or {}),
            "memory_context": memory_context,
            "token_usage": token_usage,
        }
        human = _turn_message(message, context, content, vision_model, file_ids)
        try:
            result = await self._runtime.ainvoke(
                {"messages": [human]},
                config=config,
                context=context,
            )
        except Exception as exc:
            if receipt := _memory_receipt(delegation):
                logger.warning(
                    "reply_failed_after_memory", extra={"error_type": type(exc).__name__}
                )
                return AgentResult(answer=receipt, token_usage=token_usage.copy())
            logger.error(
                "agent_runtime_invocation_failed",
                extra={"thread_id": thread_id, "error_type": type(exc).__name__},
                exc_info=content is None,
            )
            raise _runtime_error(exc) from exc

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
        if not answer and (receipt := _memory_receipt(delegation)):
            answer = receipt
        if answer is None:
            logger.error(
                "agent_runtime_returned_no_assistant_message",
                extra={"thread_id": thread_id},
            )
            raise UpstreamModelError
        return AgentResult(answer=answer, token_usage=token_usage.copy(), tools=_trace(messages))

    async def stream_events(
        self,
        message: str,
        thread_id: str,
        memory_context: str = "",
        delegation: dict | None = None,
        content: list[dict[str, Any]] | None = None,
        vision_model: Any = None,
        file_ids: list[str] | None = None,
    ) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        """把 LangGraph 生命周期事件整理成应用层稳定的事件名和数据。"""
        config = _agent_run_config(thread_id)
        token_usage = _empty_token_usage()
        context = {
            **(delegation or {}),
            "memory_context": memory_context,
            "token_usage": token_usage,
        }
        human = _turn_message(message, context, content, vision_model, file_ids)
        try:
            existing_approvals = await self.pending_approvals(config)
            if existing_approvals:
                if origin := memory_decisions.current.get():
                    origin.resumed_existing = True
                yield "approval_required", {"approvals": existing_approvals}
                return
            activity = Activity()
            child_runs: set[str] = set()
            streamed_models: set[str] = set()
            leak_filter = DeltaLeakFilter()
            notice_sent = False
            async for event in self._runtime.astream_events(
                {"messages": [human]},
                config=config,
                version="v2",
                context=context,
            ):
                # astream_events(v2) 仍可能收到 nostream 摘要的最终消息。
                if (event.get("metadata") or {}).get("lc_source") == "summarization":
                    continue
                if child_runs.intersection(event.get("parent_ids", [])):
                    continue
                if (
                    event.get("name") in KNOWLEDGE_TOOLS
                    or event.get("name") in {"delegate_private_agent", "task"}
                ) and event.get("event") == "on_tool_start":
                    child_runs.add(event["run_id"])
                event_name = event.get("event")
                event_data = event.get("data", {})
                if event_name == "on_chat_model_stream":
                    chunk = event_data.get("chunk")
                    delta = self._message_text(getattr(chunk, "content", ""))
                    if delta:
                        streamed_models.add(event.get("run_id", ""))
                        visible = leak_filter.observe(delta)
                        if visible:
                            yield "assistant_message", {"delta": visible}
                elif event_name == "on_chat_model_end":
                    if event.get("run_id") not in streamed_models:
                        # 部分模型只给最终消息。工具调用及子图消息不作为父级回答展示。
                        output = event_data.get("output")
                        if isinstance(output, AIMessage) and not output.tool_calls and output.text:
                            visible = leak_filter.observe(output.text)
                            if visible:
                                yield "assistant_message", {"delta": visible}
                    tail = leak_filter.flush()
                    if tail:
                        yield "assistant_message", {"delta": tail}
                    if leak_filter.leaked and not notice_sent:
                        notice_sent = True
                        tools = leaked_tools(leak_filter.leak_text)
                        logger.warning(
                            "模型把工具调用语法写进正文，已拦下泄漏输出（thread_id=%s，工具：%s）",
                            thread_id,
                            "、".join(dict.fromkeys(tools)) or "未知",
                        )
                        yield "assistant_message", {"delta": "\n\n" + leak_notice(tools)}
                    leak_filter.reset()
                elif event_name in {"on_tool_start", "on_tool_end", "on_tool_error"}:
                    yield activity.event(event)
            approvals = await self.pending_approvals(config)
            if approvals:
                yield "approval_required", {"approvals": approvals}
            yield "token_usage", token_usage.copy()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if receipt := _memory_receipt(delegation):
                logger.warning(
                    "reply_failed_after_memory", extra={"error_type": type(exc).__name__}
                )
                yield "assistant_message", {"delta": "\n\n" + receipt}
                return
            if isinstance(exc, UpstreamModelError):
                raise
            logger.error(
                "agent_runtime_stream_failed",
                extra={"thread_id": thread_id, "error_type": type(exc).__name__},
                exc_info=content is None,
            )
            raise _runtime_error(exc) from exc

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

    async def _last_user_input(self, thread_id: str) -> HumanMessage | None:
        snapshot = await self._runtime.aget_state({"configurable": {"thread_id": thread_id}})
        messages = (getattr(snapshot, "values", None) or {}).get("messages", [])
        return next((m for m in reversed(messages) if isinstance(m, HumanMessage)), None)

    async def last_user_message(self, thread_id: str) -> str:
        human = await self._last_user_input(thread_id)
        return self._message_text(human.content) if human else ""

    async def resume_approval(
        self,
        *,
        thread_id: str,
        interrupt_id: str,
        decision: Mapping[str, Any],
        memory_context: str = "",
        delegation: dict | None = None,
        attachment_loader: Callable[..., Awaitable[PreparedAttachments]] | None = None,
    ) -> AgentApprovalResult:
        """把审批决定交给 LangGraph，并从原 checkpoint 继续执行。"""
        config = _agent_run_config(thread_id)
        token_usage = _empty_token_usage()
        context = {
            **(delegation or {}),
            "memory_context": memory_context,
            "token_usage": token_usage,
        }
        # 审批可能跨进程重启，恢复前用当前账号重新校验附件，不信任前端传来的路径。
        if attachment_loader:
            human = await self._last_user_input(thread_id)
            if human and (ids := human.additional_kwargs.get("mercury_image_ids")):
                prepared = await attachment_loader(attachments=ids)
                context.update(
                    vision_model=prepared.model,
                    vision_message_id=human.id,
                    vision_content=prepared.blocks(human.text),
                )
        try:
            result = await self._runtime.ainvoke(
                Command(resume={interrupt_id: dict(decision)}),
                config=config,
                # HITL 恢复会再次调用模型；动态图提示中间件需要可读取的上下文。
                # 原始检索记忆不会写入 checkpoint，恢复前按当前权限重新检索。
                context=context,
            )
            approvals = await self.pending_approvals(config)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if receipt := _memory_receipt(delegation):
                logger.warning(
                    "reply_failed_after_memory", extra={"error_type": type(exc).__name__}
                )
                return AgentApprovalResult(
                    thread_id=thread_id,
                    status="completed",
                    answer=receipt,
                    token_usage=token_usage.copy(),
                )
            logger.error(
                "agent_approval_resume_failed",
                extra={"thread_id": thread_id, "error_type": type(exc).__name__},
                exc_info="vision_content" not in context,
            )
            raise _runtime_error(exc) from exc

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
        if not answer and (receipt := _memory_receipt(delegation)):
            answer = receipt
        if answer is None:
            raise UpstreamModelError
        if delegation and "delegations" in delegation:
            # 恢复后的图结果还包含中断前的工具消息。只收集本轮子 Agent 的成功结果。
            reports = []
            for item in reversed(messages):
                if isinstance(item, HumanMessage):
                    break
                if (
                    isinstance(item, ToolMessage)
                    and item.name in KNOWLEDGE_TOOLS
                    and item.status == "success"
                ):
                    reports.append(self._message_text(item.content))
            reports.reverse()
            reports.extend(r for r in delegation["delegations"] if r not in reports)
            answer += delegation_evidence({"delegations": reports})
        return AgentApprovalResult(
            thread_id=thread_id,
            status="completed",
            answer=answer,
            user_message=user_message,
            token_usage=token_usage.copy(),
            tools=_trace(messages),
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


def _attachment_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    return {key: metadata[key] for key in ("file_id", "filename", "content_type", "size")}


async def _attachments_metadata(
    store: uploads.ImageStore, user_id: str, file_ids: list[str]
) -> list[dict[str, Any]]:
    # 先核对整批图片的归属，再下载原图。最后一张越权时，前面的图也不会被下载。
    return [_attachment_metadata(await store.metadata(user_id, file_id)) for file_id in file_ids]


async def _multimodal_content(
    store: uploads.ImageStore, user_id: str, file_ids: list[str]
) -> list[dict[str, Any]]:
    blocks = []
    for file_id in file_ids:
        data, metadata = await store.get(user_id, file_id)
        content_type = str(metadata["content_type"])
        blocks.append(
            {
                "type": "image",
                "base64": base64.b64encode(data).decode("ascii"),
                "mime_type": content_type,
            }
        )
        logger.info(
            "agent_attachment_loaded",
            extra={
                "user_id": user_id,
                "file_id": file_id,
                "content_type": content_type,
                "size": len(data),
            },
        )
        del data  # 下一张下载时无需保留上一张的原始字节。
    return blocks


class AgentUnavailable(AgentNotFoundError):
    """不存在、已下线和属于别人的 Agent 对外使用同一条提示。"""

    message = "该 Agent 在当前账号不可用，请切换用户或选择其他 Agent。"


class AgentService:
    """按 Agent 名称分派请求，并隔离不同 Agent 的 checkpoint 线程。"""

    def __init__(
        self,
        agents: Mapping[str, AgentRuntimeService | KnowledgeAgent],
        memory: MemoryService | None = None,
        definitions: Mapping[str, AgentDefinition] | None = None,
        runtime_builder: Any = None,
        definition_writer: Any = None,
        admin_users: tuple[str, ...] = ("local-user",),
        vision_model_factory: Any = None,
        image_store: uploads.ImageStore | None = None,
        knowledge_child: KnowledgeAgent | None = None,
    ) -> None:
        self._agents = dict(agents)
        # 知识库独立提供问答及委托能力，无需作为共享模板出现在公开列表。
        self._knowledge_child = knowledge_child or self._agents.get(KNOWLEDGE_AGENT)
        self._memory = memory
        self._definitions = dict(definitions or {})
        self._definition_lock = RLock()
        self._active_runs: dict[str, asyncio.Task[None]] = {}
        self._run_users: dict[str, str] = {}
        self._approval_locks: dict[str, asyncio.Lock] = {}
        self._runtime_builder = runtime_builder
        self._definition_writer = definition_writer
        self._admin_users = frozenset(admin_users)
        self._vision_model_factory = vision_model_factory
        self._vision_model = None
        self._image_store = image_store or uploads.ImageStore()
        # 兼容没有 owner_id 的旧定义。来源是建库时记录的所有者，不按首位访问者推断。
        child = self._knowledge_child
        owners = (
            child.service.db.agent_library_owners() if isinstance(child, KnowledgeAgent) else {}
        )
        self._unavailable: set[str] = set()
        for name, definition in self._definitions.items():
            library_owner = owners.get(name)
            if library_owner and definition.owner_id not in (None, library_owner):
                self._unavailable.add(name)
            elif library_owner and (definition.managed or definition.private_knowledge):
                self._definitions[name] = definition.model_copy(update={"owner_id": library_owner})
            elif not definition.owner_id and (
                definition.private_knowledge or (definition.managed and not definition.shared)
            ):
                # 旧版管理页保存的声明没有可信归属时，禁止向其他人公开提示词和工具。
                self._unavailable.add(name)

    @staticmethod
    def _actor(user_id: str | None) -> str:
        actor = current_user()
        if actor and user_id is not None and actor != user_id:
            raise Problem(403, "identity_mismatch", "用户 ID 与登录身份不一致。")
        return actor or user_id or "local-user"

    def draft_library_tool(self):
        """复用真实工具的说明和参数，不创建知识库或加载文档。"""
        if isinstance(self._knowledge_child, KnowledgeAgent):
            return agent_library_tool("preview", self._knowledge_child)
        return None

    def can_manage_shared(self, user_id: str | None = None) -> bool:
        return is_admin(self._actor(user_id), self._admin_users)

    def _visible(self, name: str, actor: str) -> bool:
        definition = self._definitions.get(name)
        return name not in self._unavailable and (
            definition is None or definition.owner_id in (None, actor)
        )

    def require_new_name(self, name: str) -> None:
        """所有人共用一个 TOML 文件名空间，重名检查不能只看当前用户的列表。"""
        if name in self._agents or name in self._definitions:
            raise AgentEditConflict

    def publish(self, definition: AgentDefinition, *, user_id: str | None = None) -> None:
        actor = self._actor(user_id)
        if definition.owner_id not in (None, actor):
            raise AgentUnavailable
        definition = definition.model_copy(update={"owner_id": actor, "shared": False})
        with self._definition_lock:
            # 建库前会预检一次。这里在锁内再次检查，避免两次并发创建覆盖对方。
            self.require_new_name(definition.name)
            if self._definition_writer is None:
                raise ConfigurationError("agent_edit_unavailable")
            runtime = AgentRuntimeService(self._runtime_builder(definition))
            self._definition_writer(definition)
            self._agents[definition.name] = runtime
            self._definitions[definition.name] = definition

    def definition(self, name: str, *, user_id: str | None = None) -> AgentDefinition:
        if name not in self._definitions or not self._visible(name, self._actor(user_id)):
            raise AgentUnavailable
        return self._definitions[name]

    def editable_definition(self, name: str, *, user_id: str | None = None) -> AgentDefinition:
        current = self.definition(name, user_id=user_id)
        if current.owner_id is None and not self.can_manage_shared(user_id):
            raise Problem(403, "admin_required", "只有管理员可以修改共享 Agent。")
        return current

    def update_definition(self, definition: AgentDefinition, *, user_id: str | None = None) -> None:
        with self._definition_lock:
            self._save_definition(definition, user_id=user_id)

    def _save_definition(self, definition: AgentDefinition, *, user_id: str | None = None) -> None:
        current = self.editable_definition(definition.name, user_id=user_id)
        if current.owner_id != definition.owner_id:
            raise AgentUnavailable
        if current.owner_id is None and definition.private_knowledge:
            # 为历史共享声明首次配置专属库时，Agent 与库必须归属同一账号。
            definition = definition.model_copy(
                update={"owner_id": self._actor(user_id), "shared": False}
            )
        elif current.owner_id is None:
            definition = definition.model_copy(update={"shared": True})
        if current.edit_revision != definition.edit_revision:
            raise AgentEditConflict
        if self._definition_writer is None:
            raise ConfigurationError("agent_edit_unavailable")

        def capabilities(d: AgentDefinition) -> tuple:
            return (
                d.memory_mode,
                d.private_knowledge,
                tuple(d.knowledge_base_ids),
                d.retrieval_mode,
                d.knowledge_delegate.kb_id if d.knowledge_delegate else None,
                tuple(child.model_dump_json() for child in d.private_agents),
                frozenset(d.tool_names),
                frozenset(d.approval_required_tools),
                frozenset(d.skill_names),
            )

        revision = current.edit_revision + 1
        updated = definition.model_copy(
            update={
                "edit_revision": revision,
                "context_revision": revision
                if capabilities(definition) != capabilities(current)
                else current.context_revision,
            }
        )
        agent = self._agents.get(updated.name)
        if updated.name != KNOWLEDGE_AGENT:
            runtime = self._runtime_builder(updated)
            agent = AgentRuntimeService(runtime) if runtime is not None else None
        self._definition_writer(updated)
        if isinstance(agent, KnowledgeAgent):
            agent.service.instructions = updated.system_prompt
        if agent is not None:
            self._agents[updated.name] = agent
        self._definitions[updated.name] = updated

    def _checkpoint(self, name: str, thread: str, user_id: str | None = None) -> str:
        definition = self._definitions.get(name)
        # 所有账号只读自己的命名空间，不回退到可能已失去业务归属的历史裸键。
        return checkpoint_key(
            self._actor(user_id), name, thread, definition.context_revision if definition else 0
        )

    def _delegation_context(self, definition: AgentDefinition | None, user_id: str) -> dict:
        if not definition or not (
            getattr(definition, "knowledge_base_ids", ())
            or definition.knowledge_delegate
            or definition.private_knowledge
        ):
            return {}
        child = self._knowledge_child
        if not isinstance(child, KnowledgeAgent):
            raise Problem(503, "child_unavailable", "知识库问答未就绪")
        # 只把服务端核过的绑定传给图谱工具，防止模型指定任意库或跨库连边。
        # ID 只能取自已发布声明。每轮验证用户访问权和知识库的模型访问开关。
        graph_scopes = []
        for kb in getattr(definition, "knowledge_base_ids", ()):
            check_delegation(child, kb, user_id)
            graph_scopes.append((kb, KNOWLEDGE_AGENT))
        if definition.knowledge_delegate and definition.knowledge_delegate.kb_id not in getattr(
            definition, "knowledge_base_ids", ()
        ):
            check_delegation(child, definition.knowledge_delegate.kb_id, user_id)
            graph_scopes.append((definition.knowledge_delegate.kb_id, KNOWLEDGE_AGENT))
        if definition.private_knowledge:
            actor = Identity(user_id, agent_name=definition.name)
            kb = child.service.db.agent_library(actor, definition.name)
            graph_scopes.append((kb, definition.name))
        # 直连检索只认已发布的共享库绑定，作用域是图谱作用域的子集。
        direct = set(getattr(definition, "knowledge_base_ids", ()))
        knowledge_scopes = [scope for scope in graph_scopes if scope[0] in direct]
        return {
            "user_id": user_id,
            "delegations": [],
            "graph_scopes": graph_scopes,
            "knowledge_scopes": knowledge_scopes,
            "retrieval_mode": definition.retrieval_mode,
        }

    def check_bound_knowledge(self, agent_name: str, user_id: str, *, cross_site: bool) -> None:
        """在创建会话和发送 HTTP 流响应前检查绑定的资料。"""
        self.require_agent(agent_name, user_id=user_id)
        definition = self._definitions.get(agent_name)
        if definition and (
            getattr(definition, "knowledge_base_ids", ())
            or definition.private_knowledge
            or definition.knowledge_delegate
        ):
            if cross_site:
                raise Problem(403, "forbidden", "请从本机工作台访问知识库。")
            self._delegation_context(definition, user_id)

    def memory_mode(self, agent_name: str) -> str:
        """知识库委派与个人记忆独立。专用检索引擎不接触个人记忆。"""
        if self._memory is None or agent_name == KNOWLEDGE_AGENT:
            return "off"
        return getattr(self._definitions.get(agent_name), "memory_mode", "read_write")

    def can_write_memory(self, user: str, agent: str, *, review: bool = False) -> bool:
        """后台任务没有 HTTP 登录态，按任务所属人复核发布状态和写入权限。"""
        allowed_modes = ("read_write",) if review else ("write", "read_write")
        return (
            agent in self._agents
            and self._visible(agent, user)
            and self.memory_mode(agent) in allowed_modes
        )

    def require_agent(
        self, agent_name: str, *, user_id: str | None = None
    ) -> AgentRuntimeService | KnowledgeAgent:
        """在开始 HTTP 流响应前校验 Agent，保留标准的 404 JSON 错误。"""
        actor = self._actor(user_id)
        agent = self._agents.get(agent_name)
        if agent is None and agent_name == KNOWLEDGE_AGENT:
            agent = self._knowledge_child
        if agent is None or not self._visible(agent_name, actor):
            raise AgentUnavailable
        return agent

    async def prepare_attachments(
        self, *, user_id: str, attachments: list[str]
    ) -> PreparedAttachments:
        """写消息、发送 SSE 响应头之前完成鉴权和读图。同一张图每轮只下载一次。"""
        user_id = self._actor(user_id)
        file_ids = list(dict.fromkeys(attachments))
        metadata = await _attachments_metadata(self._image_store, user_id, file_ids)
        # Base64 约增加三分之一体积。整轮上限在下载前检查，避免同时加载多张大图。
        if sum(item["size"] for item in metadata) > _MAX_TURN_IMAGE_BYTES:
            raise UploadValidationError("attachments_too_large", "单轮图片总大小不能超过 20 MiB。")
        model = self._vision_model_for(user_id)
        images = await _multimodal_content(self._image_store, user_id, file_ids)
        return PreparedAttachments(user_id, metadata, images, model)

    async def _vision_options(
        self,
        message: str,
        user_id: str,
        attachments: list[str] | PreparedAttachments | None,
    ) -> dict[str, Any]:
        if not attachments:
            return {}
        if isinstance(attachments, list):
            attachments = await self.prepare_attachments(user_id=user_id, attachments=attachments)
        if attachments.user_id != user_id:
            raise UploadAccessDeniedError
        return attachments.runtime_options(message)

    def _vision_model_for(self, user_id: str) -> Any:
        if self._vision_model is None:
            if self._vision_model_factory is None:
                raise VisionModelNotConfiguredError
            self._vision_model = self._vision_model_factory()
        # DeepAgents 遇到明确不支持图片的模型，会把图片替换成文字提示。
        # 在发起对话前说明配置问题，避免用户误以为模型已经看过原图。
        profile = getattr(self._vision_model, "profile", None)
        if isinstance(profile, Mapping) and profile.get("image_inputs") is False:
            raise UploadValidationError(
                "vision_model_unsupported", "当前视觉模型不支持图片，请检查 OPENAI_VISION_MODEL。"
            )
        model_name = getattr(self._vision_model, "model_name", None)
        logger.info(
            "vision_model_selected",
            extra={"user_id": user_id, "model_name": model_name},
        )
        return self._vision_model

    def list_agents(self, user_id: str | None = None) -> tuple[str, ...]:
        """返回当前进程已完成装配的 Agent 名称。"""
        actor = self._actor(user_id)
        return tuple(name for name in sorted(self._agents) if self._visible(name, actor))

    def describe_agents(self, user_id: str | None = None) -> tuple[AgentDefinition, ...]:
        """配置页面也能列出因运行依赖不可用而未装配的声明。"""
        actor = self._actor(user_id)
        return tuple(
            self._definitions[name]
            for name in sorted(self._definitions)
            if self._visible(name, actor)
        )

    def agent_skill_names(self, agent_name: str) -> tuple[str, ...]:
        return tuple(self.definition(agent_name).skill_names)

    def reconfigure_agent_skills(
        self,
        agent_name: str,
        skill_names: list[str],
        *,
        expected_revision: int | None = None,
        user_id: str | None = None,
    ) -> AgentDefinition:
        """快捷绑定与完整编辑共用同一份配置与乐观锁。"""
        with self._definition_lock:
            current = self.editable_definition(agent_name, user_id=user_id)
            if expected_revision is not None and expected_revision != current.edit_revision:
                raise AgentEditConflict
            if agent_name == KNOWLEDGE_AGENT:
                raise AgentDefinitionLoadError("知识库问答仅使用授权资料，不允许绑定外部技能。")
            if current.skill_names != skill_names:
                self._save_definition(
                    current.model_copy(update={"skill_names": skill_names}), user_id=user_id
                )
            return self.definition(agent_name, user_id=user_id)

    def uses_tools(self, names: set[str]) -> bool:
        with self._definition_lock:
            return any(
                names.intersection(d.tool_names)
                or any(names.intersection(child.tool_names) for child in d.private_agents)
                for d in self._definitions.values()
            )

    def refresh_connector(self, server: str, build) -> None:
        """在锁内先构造全部受影响的图，再统一替换，失败时继续使用原运行时。"""
        with self._definition_lock:
            replacements = {}
            for definition in self._definitions.values():
                if not any(n.startswith(f"{server}_") for n in definition.tool_names):
                    continue
                runtime = build(definition)
                if runtime is not None:
                    replacements[definition.name] = AgentRuntimeService(runtime)
            self._agents.update(replacements)

    def other_skill_consumers(self, skill_name: str, agent_name: str) -> bool:
        """检查全部声明，防止上传技能时隐式变更另一个 Agent 的行为。"""
        with self._definition_lock:
            return any(
                d.name != agent_name
                and (
                    skill_name in d.skill_names
                    or any(skill_name in child.skill_names for child in d.private_agents)
                )
                for d in self._definitions.values()
            )

    def refresh_agent_skill(self, skill_name: str) -> None:
        """替换了 Skill 内容时重建使用它的运行时，无需改写 Agent 声明。"""
        with self._definition_lock:
            # 后台刷新所有绑定，不走某个登录用户的可见列表。
            for name in tuple(self._agents):
                definition = self._definitions[name]
                if skill_name in definition.skill_names or any(
                    skill_name in child.skill_names for child in definition.private_agents
                ):
                    self._agents[name] = AgentRuntimeService(self._runtime_builder(definition))

    def _memory_turn(self, context, user, name, thread, message, review=None):
        """只从服务端装配身份、会话和权限。审批恢复时也重新装配。"""
        if not getattr(self._memory, "store", None) or self.memory_mode(name) == "off":
            return None
        agent = self._agents[name]

        def mode():
            if self._agents.get(name) is agent and self._visible(name, user):
                return self.memory_mode(name)
            return "off"

        turn = MemoryTurn(
            self._memory.store,
            user,
            name,
            thread,
            message,
            mode,
            review,
            matches=self._memory.for_user(user).matches,
            graph_search=getattr(getattr(self._memory, "graph", None), "search", None),
        )
        context["memory_turn"] = turn
        return turn

    async def chat(
        self,
        message: str,
        thread_id: str | None = None,
        agent_name: str = DEFAULT_AGENT_NAME,
        user_id: str | None = None,
        kb_id: str | None = None,
        strategy: str = "agentic",
        scope: QueryScope | None = None,
        attachments: list[str] | PreparedAttachments | None = None,
    ) -> AgentTurn:
        """按名称分派请求；HTTP 层不直接查找或调用具体 Agent graph。"""
        user_id = self._actor(user_id)
        agent = self.require_agent(agent_name, user_id=user_id)

        if isinstance(agent, KnowledgeAgent):
            if attachments:
                raise Problem(422, "attachments_not_supported", "知识库问答暂不支持附件。")
            result = await agent.ask(
                user_id=user_id,
                kb=kb_id,
                message=message,
                thread_id=thread_id,
                strategy=strategy,
                scope=scope,
            )
            return AgentTurn(
                thread_id=result.pop("thread_id"), answer=result.pop("answer"), knowledge=result
            )
        # 客户端持有稳定的对话 ID；checkpoint ID 加上 Agent 名称，避免不同
        # Agent 误读同一 thread_id 下的图状态。
        vision_options = await self._vision_options(message, user_id, attachments)
        conversation_id = thread_id or str(uuid4())
        checkpoint_thread_id = self._checkpoint(agent_name, conversation_id, user_id)
        memory_context = ""
        delegation = self._delegation_context(self._definitions.get(agent_name), user_id)
        mode = self.memory_mode(agent_name)
        turn = self._memory_turn(delegation, user_id, agent_name, conversation_id, message)
        if self._memory and mode in ("read", "read_write"):
            memory_context = (
                await self._memory.for_user(user_id).recall(
                    message, agent_name=agent_name, thread_id=conversation_id
                )
            ).context
        with as_user(user_id):
            result = await agent.chat(
                message=message,
                thread_id=checkpoint_thread_id,
                memory_context=memory_context,
                **vision_options,
                **({"delegation": delegation} if delegation else {}),
            )
        if result.approval is not None:
            return AgentTurn(
                thread_id=conversation_id,
                answer=None,
                status="waiting_approval",
                approval=result.approval,
                memory_event=turn.event if turn else None,
                token_usage=result.token_usage,
            )
        outcome = turn.event if turn else None
        if not outcome and self._memory and mode in ("write", "read_write") and result.answer:
            saved = await self._remember_turn_with(
                self._memory,
                message=message,
                agent_name=agent_name,
                thread_id=conversation_id,
                user_id=user_id,
                tools=result.tools,
            )
            outcome = memory_outcome(saved)
        return AgentTurn(
            thread_id=conversation_id,
            memory_event=outcome,
            answer=(result.answer or "") + delegation_evidence(delegation),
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
        user_id = self._actor(user_id)
        agent = self.require_agent(agent_name, user_id=user_id)
        if isinstance(agent, KnowledgeAgent):
            raise ApprovalNotFoundError
        checkpoint_thread_id = self._checkpoint(agent_name, thread_id, user_id)
        lock = self._approval_locks.setdefault(checkpoint_thread_id, asyncio.Lock())
        async with lock:
            self.require_agent(agent_name, user_id=user_id)
            if checkpoint_thread_id != self._checkpoint(agent_name, thread_id, user_id):
                raise ApprovalNotFoundError
            delegation = self._delegation_context(self._definitions.get(agent_name), user_id)
            current = await agent.pending_approvals(
                {"configurable": {"thread_id": checkpoint_thread_id}}
            )
            approval = next(
                (item for item in current if item["interrupt_id"] == interrupt_id),
                None,
            )
            if approval is None:
                raise ApprovalNotFoundError
            request = approval["request"]
            response: dict[str, Any] = {"type": decision}
            if decision == "reject" and reason:
                response["message"] = reason
            mode = self.memory_mode(agent_name)
            memory_context = ""
            original = (
                await agent.last_user_message(checkpoint_thread_id)
                if self._memory and mode != "off"
                else ""
            )
            turn = self._memory_turn(
                delegation,
                user_id,
                agent_name,
                thread_id,
                original,
                request if request.get("type") == "memory_change" else None,
            )
            if original and self._memory and mode in ("read", "read_write"):
                memory_context = (
                    await self._memory.for_user(user_id).recall(
                        original, agent_name=agent_name, thread_id=thread_id
                    )
                ).context
            with as_user(user_id):
                result = await agent.resume_approval(
                    **({"memory_context": memory_context} if memory_context else {}),
                    thread_id=checkpoint_thread_id,
                    interrupt_id=interrupt_id,
                    decision=response,
                    delegation=delegation,
                    attachment_loader=partial(self.prepare_attachments, user_id=user_id),
                )
        if (
            result.status == "completed"
            and not (turn and turn.event)
            and not any(name in MUTATIONS for name, _ in result.tools)
            and result.answer
            and result.user_message
            and mode in ("write", "read_write")
            and self._memory is not None
        ):
            await self._remember_turn_with(
                self._memory,
                message=result.user_message,
                agent_name=agent_name,
                thread_id=thread_id,
                user_id=user_id,
                tools=result.tools if decision == "approve" else (),
            )
        return AgentApprovalResult(
            thread_id=thread_id,
            status=result.status,
            answer=result.answer,
            memory_event=turn.event if turn else None,
            approval=result.approval,
            user_message=result.user_message,
            token_usage=result.token_usage,
        )

    async def get_pending_approval(
        self, *, thread_id: str, agent_name: str, user_id: str = "local-user"
    ) -> AgentApprovalResult:
        """按客户端会话 ID 查询 checkpoint 中仍待处理的第一项审批。"""
        agent = self.require_agent(agent_name, user_id=user_id)
        if isinstance(agent, KnowledgeAgent):
            raise ApprovalNotFoundError
        self._delegation_context(self._definitions.get(agent_name), user_id)
        checkpoint_thread_id = self._checkpoint(agent_name, thread_id, user_id)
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
        kb_id: str | None = None,
        strategy: str = "agentic",
        scope: QueryScope | None = None,
        attachments: list[str] | PreparedAttachments | None = None,
    ) -> AsyncIterator[AgentEvent]:
        """用队列隔离执行任务与 SSE 消费者，并支持独立取消运行任务。"""
        agent = self.require_agent(agent_name, user_id=user_id)
        if run_id in self._active_runs:
            raise ValueError(f"运行 ID 已在执行: {run_id}")
        if attachments and isinstance(agent, KnowledgeAgent):
            raise Problem(422, "attachments_not_supported", "知识库问答暂不支持附件。")
        vision_options = await self._vision_options(message, user_id, attachments)

        conversation_id = thread_id or str(uuid4())
        checkpoint_thread_id = self._checkpoint(agent_name, conversation_id, user_id)
        queue: asyncio.Queue[AgentEvent | object] = asyncio.Queue()
        with as_user(user_id or "local-user"):
            producer = asyncio.create_task(
                self._produce_events(
                    queue=queue,
                    definition=self._definitions.get(agent_name),
                    agent=agent,
                    kb_id=kb_id,
                    strategy=strategy,
                    scope=scope,
                    new_thread=thread_id is None,
                    message=message,
                    checkpoint_thread_id=checkpoint_thread_id,
                    request_id=request_id,
                    run_id=run_id,
                    agent_name=agent_name,
                    thread_id=conversation_id,
                    memory_mode=self.memory_mode(agent_name),
                    user_id=user_id,
                    vision_options=vision_options,
                ),
                name=f"agent-run-{run_id}",
            )
        self._active_runs[run_id] = producer
        self._run_users[run_id] = user_id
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
            self._run_users.pop(run_id, None)

    async def stop(self, run_id: str, *, user_id: str | None = None) -> bool:
        """请求取消本进程内指定的流式 Agent 运行。"""
        if self._actor(user_id) != self._run_users.get(run_id):
            return False
        task = self._active_runs.get(run_id)
        if task is None or task.done():
            return False
        task.cancel()
        return True

    async def _produce_events(
        self,
        *,
        queue: asyncio.Queue[AgentEvent | object],
        definition: AgentDefinition | None,
        agent: AgentRuntimeService | KnowledgeAgent,
        kb_id: str | None,
        strategy: str,
        scope: QueryScope | None,
        new_thread: bool,
        message: str,
        checkpoint_thread_id: str,
        request_id: str,
        run_id: str,
        agent_name: str,
        thread_id: str,
        memory_mode: str,
        user_id: str,
        vision_options: dict[str, Any],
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
        tools = []
        approval_required = False
        try:
            publish("turn_started", {})
            if isinstance(agent, KnowledgeAgent):
                result = await agent.ask(
                    user_id=user_id,
                    kb=kb_id,
                    message=message,
                    strategy=strategy,
                    scope=scope,
                    thread_id=None if new_thread else thread_id,
                    new_thread_id=thread_id,
                    on_step=lambda step: publish("knowledge_step", step),
                )
                answer = result.pop("answer")
                result.pop("thread_id")
                # 只有发布校验通过后才能发出正文。中间推理和待审草稿不进入事件流。
                publish("assistant_message", {"delta": answer})
                publish(
                    "turn_finished", {"status": "completed", "answer": answer, "knowledge": result}
                )
                return
            delegation = self._delegation_context(definition, user_id)
            turn = self._memory_turn(delegation, user_id, agent_name, thread_id, message)
            memory_context = ""
            if self._memory and memory_mode in ("read", "read_write"):
                recall = await self._memory.for_user(user_id).recall(
                    message, agent_name=agent_name, thread_id=thread_id
                )
                memory_context = recall.context
                publish("memory_retrieved", recall.event())
            async for event_type, data in agent.stream_events(
                message=message,
                thread_id=checkpoint_thread_id,
                memory_context=memory_context,
                **vision_options,
                **({"delegation": delegation} if delegation else {}),
            ):
                if event_type == "assistant_message":
                    delta = str(data.get("delta", ""))
                    answer_parts.append(delta)
                elif event_type == "tool_finished":
                    tools.append((data.get("tool_name"), data.get("status") == "completed"))
                elif event_type == "approval_required":
                    approval_required = True
                publish(event_type, data)

            if turn and turn.event:
                publish(turn.event["type"], turn.event["data"])
            if approval_required:
                publish("turn_waiting_approval", {"status": "waiting_approval"})
                return

            if appendix := delegation_evidence(delegation):
                publish("assistant_message", {"delta": appendix})
                answer_parts.append(appendix)
            answer = "".join(answer_parts)
            if not answer and (receipt := _memory_receipt(delegation)):
                answer = receipt
                publish("assistant_message", {"delta": answer})
            if not answer:
                raise UpstreamModelError
            if (
                self._memory
                and memory_mode in ("write", "read_write")
                and not (turn and turn.event)
            ):
                saved = await self._remember_turn_with(
                    self._memory,
                    message=message,
                    agent_name=agent_name,
                    thread_id=thread_id,
                    user_id=user_id,
                    tools=tools,
                )
                event = memory_outcome(saved)
                if event:
                    publish(event["type"], event["data"])
            publish("turn_finished", {"status": "completed", "answer": answer})
        except asyncio.CancelledError:
            publish("turn_cancelled", {"status": "cancelled"})
        except (ApplicationError, Problem) as exc:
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

    @staticmethod
    async def _remember_turn_with(
        memory: MemoryService,
        *,
        message: str,
        agent_name: str,
        thread_id: str,
        user_id: str | None = None,
        tools=(),
    ) -> list[dict[str, Any]] | None:
        try:
            return await memory.remember_turn(
                tools=tools,
                user_message=message,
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


def _empty_token_usage() -> dict[str, int]:
    """为一次 Agent 调用创建独立统计器，避免并发请求共享计数。"""
    return {
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "model_calls": 0,
        "reported_model_calls": 0,
    }
