"""Agent 一轮执行对外发布的统一事件模型。"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

AgentEventType = Literal[
    "turn_started",
    "knowledge_step",
    "memory_retrieved",
    "memory_saved",
    "memory_save_failed",
    "memory_queued",
    "memory_unchanged",
    "assistant_message",
    "token_usage",
    "tool_started",
    "tool_finished",
    "turn_finished",
    "approval_required",
    "turn_waiting_approval",
    "turn_failed",
    "turn_cancelled",
]


class AgentEvent(BaseModel):
    """一次 Agent 执行中的标准事件；可序列化为 SSE 的 JSON data。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: AgentEventType
    request_id: str
    run_id: str
    agent_name: str
    thread_id: str
    data: dict[str, Any]
