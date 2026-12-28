"""按 Agent 定义执行多轮对话的 HTTP 接口。"""

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import StreamingResponse

from mercury_agent.agent_definitions.models import KNOWLEDGE_AGENT
from mercury_agent.api.dependencies import (
    ApplicationServicesDep,
    default_agent_name,
    while_connected,
)
from mercury_agent.api.identity import require_actor
from mercury_agent.api.v1.schemas import (
    AgentApprovalRequest,
    AgentApprovalResponse,
    AgentChatRequest,
    AgentChatResponse,
    AgentStopRequest,
    AgentStopResponse,
    ErrorResponse,
)
from mercury_agent.application import memory_decisions
from mercury_agent.application.events import AgentEvent
from mercury_agent.application.services import PreparedAttachments
from mercury_agent.core.errors import ApplicationError
from mercury_agent.core.request_context import request_id_context
from mercury_agent.knowledge.config import Identity, Problem
from mercury_agent.knowledge.database import require_agent_access

router = APIRouter(prefix="/agent", tags=["agents"])
logger = logging.getLogger(__name__)


async def _start_turn(body, services, message_id, attachments=None):
    """发言时固定写入和跨轮权限。即使重启后开启自动整理，也不补录已关闭的输入。"""
    mode = services.agent.memory_mode(body.agent_name)
    worker = getattr(services.memory, "worker", None)
    return await services.records.get_or_create_for_chat(
        message_id=message_id,
        memory_write=mode in ("write", "read_write"),
        session_review=mode == "read_write"
        and (worker is None or getattr(worker, "per_turn", False) or bool(worker.idle_seconds)),
        auto_capture=worker is None or worker.auto_capture,
        user_id=body.user_id,
        conversation_id=body.thread_id,
        agent_name=body.agent_name,
        message=body.message,
        **({"attachments": attachments} if attachments else {}),
    )


def _turn_metadata(turn) -> dict:
    """审批正文由 checkpoint 管理。业务消息只需中断 ID 来关联下一次恢复。"""
    metadata = {}
    if turn.approval:
        metadata["approval"] = {"interrupt_id": turn.approval["interrupt_id"]}
    if turn.token_usage:
        metadata["token_usage"] = turn.token_usage
    if event := getattr(turn, "memory_event", None):
        metadata["activity"] = [event]
        if event["data"].get("source") == "explicit":
            metadata["memory_excluded"] = True
    return metadata


def _stream_result(event: AgentEvent, metadata: dict) -> tuple[str, str] | None:
    """独立记录审批和记忆决定，活动列表的展示上限不影响配对。"""
    data = event.data
    if event.type in {"tool_started", "tool_finished"} or event.type.startswith("memory_"):
        if len(metadata["activity"]) < 150:
            metadata["activity"].append({"type": event.type, "data": data})
        if event.type.startswith("memory_") and data.get("source") == "explicit":
            metadata["memory_excluded"] = True
    elif event.type == "token_usage":
        metadata["token_usage"] = data
    elif event.type == "approval_required" and (approvals := data.get("approvals")):
        metadata["approval"] = {"interrupt_id": approvals[0]["interrupt_id"]}
    elif event.type == "turn_finished":
        return "completed", str(data.get("answer", ""))
    elif event.type == "turn_waiting_approval":
        return "waiting_approval", ""
    elif event.type == "turn_failed":
        metadata["error_code"] = data.get("code")
        return "failed", str(data.get("message", "Agent 执行失败。"))
    elif event.type == "turn_cancelled":
        return "cancelled", "本轮已停止。"
    return None


async def _prepare_attachments(
    body: AgentChatRequest, services: ApplicationServicesDep
) -> PreparedAttachments | None:
    if not body.attachments:
        return None
    services.agent.require_agent(body.agent_name, user_id=body.user_id)
    prepared = await services.agent.prepare_attachments(
        user_id=body.user_id, attachments=body.attachments
    )
    logger.info(
        "agent_chat_attachments_validated",
        extra={
            "user_id": body.user_id,
            "file_ids": body.attachments,
            "attachment_count": len(body.attachments),
        },
    )
    return prepared


def _tenant_default(request: Request, body: AgentChatRequest) -> None:
    if "agent_name" not in body.model_fields_set and body.kb_id is None:
        body.agent_name = default_agent_name(request)


def _knowledge_options(
    request: Request, body: AgentChatRequest, services: ApplicationServicesDep
) -> dict:
    require_actor(body.user_id)
    if body.kb_id is not None and body.attachments:
        raise HTTPException(422, "知识库问答暂不支持附件。")
    if body.agent_name != KNOWLEDGE_AGENT:
        if body.kb_id is not None or body.scope is not None or body.strategy is not None:
            raise HTTPException(422, "请使用知识库问答 Agent 查询知识库。")
        if services.knowledge and services.records:
            services.agent.check_bound_knowledge(
                body.agent_name,
                body.user_id,
                cross_site=request.headers.get("sec-fetch-site") == "cross-site",
            )
        return {}
    if services.knowledge is None or services.records is None:
        raise HTTPException(503, "知识库问答服务尚未就绪。")
    services.agent.require_agent(body.agent_name, user_id=body.user_id)
    if request.headers.get("sec-fetch-site") == "cross-site":
        raise HTTPException(403, "请从本机工作台访问知识库。")
    if not body.kb_id:
        raise Problem(422, "knowledge_base_required", "请先选择要查询的知识库。")
    if not 1 <= len(body.message.strip()) <= 1500:
        raise HTTPException(422, "知识库问题长度应为 1 到 1500 字。")
    return {"kb_id": body.kb_id, "strategy": body.strategy or "agentic", "scope": body.scope}


@router.post(
    "/chat",
    response_model=AgentChatResponse,
    responses={
        404: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    summary="按 Agent 定义发起或继续对话",
)
async def chat(
    body: AgentChatRequest,
    services: ApplicationServicesDep,
    request: Request,
    response: Response,
) -> AgentChatResponse:
    """HTTP 层只转换请求和响应；会话 ID 的生成由应用服务负责。"""
    _tenant_default(request, body)
    logger.info(
        "agent_chat_request",
        extra={
            "user_id": body.user_id,
            "agent_name": body.agent_name,
            "kb_id": body.kb_id,
            "file_ids": body.attachments,
        },
    )
    options = _knowledge_options(request, body, services)
    prepared = await _prepare_attachments(body, services)
    if options:
        response.headers["Cache-Control"] = "no-store"
        turn = await while_connected(
            request,
            services.agent.chat(
                message=body.message,
                thread_id=body.thread_id,
                agent_name=body.agent_name,
                user_id=body.user_id,
                **options,
            ),
        )
        return AgentChatResponse(
            thread_id=turn.thread_id, answer=turn.answer, knowledge=turn.knowledge
        )
    if services.records is not None:
        services.agent.require_agent(body.agent_name, user_id=body.user_id)
    thread_id = body.thread_id
    message_id = str(uuid4()) if services.records is not None else None
    if services.records is not None:
        thread_id = await _start_turn(
            body, services, message_id, prepared.metadata if prepared else None
        )
    chat_options = {
        "message": body.message,
        "thread_id": thread_id,
        "agent_name": body.agent_name,
    }
    if services.records is not None:
        chat_options["user_id"] = body.user_id
    if body.attachments:
        chat_options["user_id"] = body.user_id
        chat_options["attachments"] = prepared
    with memory_decisions.origin(message_id):
        try:
            turn = await services.agent.chat(**chat_options)
        except ApplicationError as exc:
            if services.records is not None and thread_id is not None:
                await services.records.save_assistant_message(
                    user_id=body.user_id,
                    conversation_id=thread_id,
                    user_message_id=message_id,
                    content=exc.message,
                    status="failed",
                    metadata={"error_code": exc.code},
                )
            raise
        if services.records is not None:
            await services.records.save_assistant_message(
                user_id=body.user_id,
                conversation_id=turn.thread_id,
                user_message_id=message_id,
                content=turn.answer or "",
                status=turn.status,
                metadata=_turn_metadata(turn),
                can_write=services.agent.can_write_memory,
            )
    return AgentChatResponse(
        thread_id=turn.thread_id,
        answer=turn.answer,
        memory_event=getattr(turn, "memory_event", None),
        status=turn.status,  # type: ignore[arg-type]
        approval=turn.approval,
        token_usage=turn.token_usage,
    )


@router.post(
    "/approval",
    response_model=AgentApprovalResponse,
    responses={404: {"model": ErrorResponse}, 502: {"model": ErrorResponse}},
    summary="批准或拒绝待执行的工具调用，并从 checkpoint 继续 Agent",
)
async def resolve_approval(
    body: AgentApprovalRequest,
    services: ApplicationServicesDep,
) -> AgentApprovalResponse:
    """审批结果通过 LangGraph Command(resume=...) 送回原对话线程。"""
    require_actor(body.user_id)
    services.agent.require_agent(body.agent_name, user_id=body.user_id)
    message_id = None
    if services.records is not None:
        message_id = await services.records.approval_origin(
            body.thread_id,
            user_id=body.user_id,
            agent_name=body.agent_name,
            interrupt_id=body.interrupt_id,
        )
    with memory_decisions.origin(message_id):
        result = await services.agent.approve(
            thread_id=body.thread_id,
            agent_name=body.agent_name,
            interrupt_id=body.interrupt_id,
            decision=body.decision,
            reason=body.reason,
            user_id=body.user_id,
        )
        if services.records is not None:
            await services.records.save_assistant_message(
                user_id=body.user_id,
                conversation_id=result.thread_id,
                user_message_id=message_id,
                resume_interrupt_id=body.interrupt_id,
                content=result.answer or "",
                status=result.status,
                metadata=_turn_metadata(result),
                can_write=services.agent.can_write_memory,
            )
    return AgentApprovalResponse(
        thread_id=result.thread_id,
        status=result.status,  # type: ignore[arg-type]
        answer=result.answer,
        memory_event=result.memory_event,
        approval=result.approval,
        token_usage=result.token_usage,
    )


@router.get(
    "/pending-approval",
    response_model=AgentApprovalResponse,
    responses={404: {"model": ErrorResponse}},
    summary="按对话 ID 查询 checkpoint 中待处理的审批",
)
async def get_pending_approval(
    request: Request,
    services: ApplicationServicesDep,
    thread_id: str,
    agent_name: str | None = None,
    user_id: str = "local-user",
) -> AgentApprovalResponse:
    """供页面刷新后恢复待审批卡片；审批状态仍以 checkpoint 为准。"""
    require_actor(user_id)
    if agent_name is None:
        agent_name = default_agent_name(request)
    services.agent.require_agent(agent_name, user_id=user_id)
    if services.records is not None:
        await services.records.get_conversation(thread_id, user_id=user_id)
    result = await services.agent.get_pending_approval(
        user_id=user_id,
        thread_id=thread_id,
        agent_name=agent_name,
    )
    return AgentApprovalResponse(
        thread_id=result.thread_id,
        status="waiting_approval",
        approval=result.approval,
    )


@router.post(
    "/chat/stream",
    response_class=StreamingResponse,
    responses={
        404: {"model": ErrorResponse},
        200: {"description": "Server-Sent Events；每条 data 是 AgentEvent JSON。"},
    },
    summary="以 SSE 流式执行 Agent 对话",
)
async def chat_stream(
    body: AgentChatRequest,
    services: ApplicationServicesDep,
    request: Request,
) -> StreamingResponse:
    """以 SSE 发送执行事件；run_id 可用于调用 stop 接口。"""
    _tenant_default(request, body)
    logger.info(
        "agent_chat_stream_request",
        extra={
            "user_id": body.user_id,
            "agent_name": body.agent_name,
            "kb_id": body.kb_id,
            "file_ids": body.attachments,
        },
    )
    require_actor(body.user_id)
    services.agent.require_agent(body.agent_name, user_id=body.user_id)
    options = _knowledge_options(request, body, services)
    prepared = await _prepare_attachments(body, services)
    run_id = str(uuid4())
    request_id = request_id_context.get() or str(uuid4())
    thread_id = body.thread_id
    message_id = None
    if options:
        await services.records.get_user(body.user_id)

        def check_access():
            with services.knowledge.db.scope(Identity(body.user_id), body.kb_id) as conn:
                require_agent_access(conn, body.kb_id, body.agent_name)

        await asyncio.to_thread(check_access)
        if thread_id:
            await services.records.knowledge_history(
                thread_id, user_id=body.user_id, kb_id=body.kb_id
            )
    elif services.records is not None:
        message_id = str(uuid4())
        thread_id = await _start_turn(
            body, services, message_id, prepared.metadata if prepared else None
        )

    async def sse_stream() -> AsyncIterator[str]:
        with memory_decisions.origin(message_id):
            events = services.agent.stream_chat(
                message=body.message,
                thread_id=thread_id,
                agent_name=body.agent_name,
                request_id=request_id,
                run_id=run_id,
                user_id=body.user_id,
                **({"attachments": prepared} if prepared else {}),
                **options,
            )
            sequence = 0
            metadata = {"activity": [], "run_id": run_id}
            pending = []
            next_event = asyncio.create_task(anext(events))
            try:
                while True:
                    done, _ = await asyncio.wait({next_event}, timeout=15)
                    if not done:
                        yield ": keep-alive\n\n"
                        continue
                    try:
                        event = next_event.result()
                    except StopAsyncIteration:
                        break
                    result = _stream_result(event, metadata)
                    if services.records is not None and not options and result:
                        status, content = result
                        await services.records.save_assistant_message(
                            user_id=body.user_id,
                            conversation_id=event.thread_id,
                            user_message_id=message_id,
                            content=content,
                            status=status,
                            metadata=metadata,
                            can_write=services.agent.can_write_memory,
                        )
                    # 审批卡发出后用户可以立即确认。先提交待审批消息，再按原顺序发送尾部事件。
                    pending.append(event)
                    if not metadata.get("approval") or result:
                        for item in pending:
                            sequence += 1
                            yield _format_sse(item, sequence)
                        pending.clear()
                    next_event = asyncio.create_task(anext(events))
            finally:
                if not next_event.done():
                    next_event.cancel()
                    try:
                        await next_event
                    except asyncio.CancelledError:
                        pass
                await events.aclose()

    return StreamingResponse(
        sse_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-store, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "X-Agent-Run-ID": run_id,
        },
    )


@router.post(
    "/stop",
    response_model=AgentStopResponse,
    summary="请求停止本进程中的流式 Agent 运行",
)
async def stop(
    body: AgentStopRequest,
    services: ApplicationServicesDep,
) -> AgentStopResponse:
    """停止仅由当前 FastAPI 进程持有的运行任务。"""
    stopped = await services.agent.stop(body.run_id, user_id=body.user_id)
    return AgentStopResponse(run_id=body.run_id, cancellation_requested=stopped)


def _format_sse(event: AgentEvent, sequence: int) -> str:
    """按 SSE 协议编码事件名、顺序号和 JSON 数据。"""
    return (
        f"id: {event.run_id}:{sequence}\n"
        f"event: {event.type}\n"
        f"data: {json.dumps(event.model_dump(), ensure_ascii=False, default=str)}\n\n"
    )
