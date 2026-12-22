"""按 Agent 定义执行多轮对话的 HTTP 接口。"""

import asyncio
import json
from collections.abc import AsyncIterator
from uuid import uuid4

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from mercury_agent.agent_definitions import DEFAULT_AGENT_NAME
from mercury_agent.api.dependencies import ApplicationServicesDep
from mercury_agent.api.v1.schemas import (
    AgentApprovalRequest,
    AgentApprovalResponse,
    AgentChatRequest,
    AgentChatResponse,
    AgentStopRequest,
    AgentStopResponse,
    ErrorResponse,
)
from mercury_agent.application.events import AgentEvent
from mercury_agent.core.errors import ApplicationError
from mercury_agent.core.request_context import request_id_context

router = APIRouter(prefix="/agent", tags=["agents"])


@router.post(
    "/chat",
    response_model=AgentChatResponse,
    responses={
        404: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    summary="按 Agent 定义发起或继续一段 checkpoint 对话",
)
async def chat(
    body: AgentChatRequest,
    services: ApplicationServicesDep,
) -> AgentChatResponse:
    """HTTP 层只转换请求和响应；会话 ID 的生成由应用服务负责。"""
    if services.records is not None:
        services.agent.require_agent(body.agent_name)
    thread_id = body.thread_id
    if services.records is not None:
        thread_id = await services.records.get_or_create_for_chat(
            user_id=body.user_id,
            conversation_id=thread_id,
            agent_name=body.agent_name,
            message=body.message,
        )
    try:
        chat_options = {
            "message": body.message,
            "thread_id": thread_id,
            "agent_name": body.agent_name,
        }
        if services.records is not None:
            chat_options["user_id"] = body.user_id
        turn = await services.agent.chat(**chat_options)
    except ApplicationError as exc:
        if services.records is not None and thread_id is not None:
            await services.records.save_assistant_message(
                user_id=body.user_id,
                conversation_id=thread_id,
                content=exc.message,
                status="failed",
                metadata={"error_code": exc.code},
            )
        raise
    if services.records is not None:
        await services.records.save_assistant_message(
            user_id=body.user_id,
            conversation_id=turn.thread_id,
            content=turn.answer or "",
            status=turn.status,
            metadata={
                **({"approval": turn.approval} if turn.approval else {}),
                **({"token_usage": turn.token_usage} if turn.token_usage else {}),
            },
        )
    return AgentChatResponse(
        thread_id=turn.thread_id,
        answer=turn.answer,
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
    if services.records is not None:
        await services.records.get_conversation(body.thread_id, user_id=body.user_id)
    result = await services.agent.approve(
        thread_id=body.thread_id,
        agent_name=body.agent_name,
        interrupt_id=body.interrupt_id,
        decision=body.decision,
        reason=body.reason,
        user_id=body.user_id,
    )
    if services.records is not None and result.status == "completed" and result.answer:
        await services.records.save_assistant_message(
            user_id=body.user_id,
            conversation_id=result.thread_id,
            content=result.answer,
            metadata=({"token_usage": result.token_usage} if result.token_usage else {}),
        )
    return AgentApprovalResponse(
        thread_id=result.thread_id,
        status=result.status,  # type: ignore[arg-type]
        answer=result.answer,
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
    services: ApplicationServicesDep,
    thread_id: str,
    agent_name: str = DEFAULT_AGENT_NAME,
    user_id: str = "local-user",
) -> AgentApprovalResponse:
    """供页面刷新后恢复待审批卡片；审批状态仍以 checkpoint 为准。"""
    if services.records is not None:
        await services.records.get_conversation(thread_id, user_id=user_id)
    result = await services.agent.get_pending_approval(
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
) -> StreamingResponse:
    """以 SSE 发送执行事件；run_id 可用于调用 stop 接口。"""
    services.agent.require_agent(body.agent_name)
    run_id = str(uuid4())
    request_id = request_id_context.get() or str(uuid4())
    thread_id = body.thread_id
    if services.records is not None:
        thread_id = await services.records.get_or_create_for_chat(
            user_id=body.user_id,
            conversation_id=thread_id,
            agent_name=body.agent_name,
            message=body.message,
        )

    async def sse_stream() -> AsyncIterator[str]:
        events = services.agent.stream_chat(
            message=body.message,
            thread_id=thread_id,
            agent_name=body.agent_name,
            request_id=request_id,
            run_id=run_id,
            user_id=body.user_id,
        )
        sequence = 0
        last_token_usage = None
        edition = None
        activity = []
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
                if event.type in {
                    "tool_started",
                    "tool_finished",
                    "memory_retrieved",
                    "memory_saved",
                    "memory_save_failed",
                }:
                    if len(activity) < 150:
                        activity.append({"type": event.type, "data": event.data})
                if event.type == "token_usage":
                    last_token_usage = event.data
                if event.type == "frontier_cards" and not event.data.get("preview"):
                    edition = {
                        "run_id": run_id,
                        "question": body.message,
                        "cards": event.data["cards"],
                    }
                if services.records is not None:
                    metadata = {"activity": activity, "run_id": run_id}
                    if last_token_usage:
                        metadata["token_usage"] = last_token_usage
                    if event.type == "turn_finished":
                        await services.records.save_assistant_message(
                            user_id=body.user_id,
                            conversation_id=event.thread_id,
                            content=str(event.data.get("answer", "")),
                            edition=edition,
                            metadata=metadata,
                        )
                    elif event.type == "turn_waiting_approval":
                        await services.records.save_assistant_message(
                            user_id=body.user_id,
                            conversation_id=event.thread_id,
                            content="",
                            status="waiting_approval",
                            metadata=metadata,
                        )
                    elif event.type == "turn_failed":
                        await services.records.save_assistant_message(
                            user_id=body.user_id,
                            conversation_id=event.thread_id,
                            content=str(event.data.get("message", "Agent 执行失败。")),
                            status="failed",
                            metadata={**metadata, "error_code": event.data.get("code")},
                        )
                    elif event.type == "turn_cancelled":
                        await services.records.save_assistant_message(
                            user_id=body.user_id,
                            conversation_id=event.thread_id,
                            content="本轮已停止。",
                            status="cancelled",
                            metadata=metadata,
                        )
                sequence += 1
                yield _format_sse(event, sequence)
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
            "Cache-Control": "no-cache, no-transform",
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
    stopped = await services.agent.stop(body.run_id)
    return AgentStopResponse(run_id=body.run_id, cancellation_requested=stopped)


def _format_sse(event: AgentEvent, sequence: int) -> str:
    """按 SSE 协议编码事件名、顺序号和 JSON 数据。"""
    return (
        f"id: {event.run_id}:{sequence}\n"
        f"event: {event.type}\n"
        f"data: {json.dumps(event.model_dump(), ensure_ascii=False, default=str)}\n\n"
    )
