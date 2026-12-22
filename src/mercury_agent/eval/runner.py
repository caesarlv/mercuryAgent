"""评估执行器：消费 SSE 事件流并聚合成单条 case 的执行结果。"""

import json
import logging
import time
from typing import Any
from uuid import uuid4

import httpx

from mercury_agent.eval.models import GoldenCase

logger = logging.getLogger(__name__)

EVAL_USER_ID = "eval-user"


class CaseExecution:
    """一条黄金集 case 的执行产物；字段与 eval_results 表一一对应。"""

    def __init__(self, case: GoldenCase) -> None:
        self.case_id = case.id
        self.question = case.question
        self.agent_name = case.agent_name
        self.answer = ""
        self.tool_calls: list[dict[str, Any]] = []
        self.token_usage: dict[str, int] = {}
        self.latency_ms = 0
        self.status = "ok"

    @property
    def judgeable(self) -> bool:
        """仅执行成功的 case 交给 judge；失败/超时/审批中断的没有可评内容。"""
        return self.status == "ok" and bool(self.answer)


class AgentStreamRunner:
    """串行执行黄金集 case，消费 /api/v1/agent/chat/stream 的 SSE 事件。"""

    def __init__(self, base_url: str, timeout_seconds: int) -> None:
        self._chat_stream_url = f"{base_url.rstrip('/')}/api/v1/agent/chat/stream"
        self._timeout = httpx.Timeout(connect=10, read=timeout_seconds, write=10, pool=10)

    async def run(self, case: GoldenCase) -> CaseExecution:
        """执行单条 case；thread_id 独立生成，避免残留会话状态。"""
        execution = CaseExecution(case)
        payload = {
            "message": case.question,
            "agent_name": case.agent_name,
            "user_id": EVAL_USER_ID,
            "thread_id": str(uuid4()),
        }
        started = time.monotonic()
        logger.info(
            "eval_case_started",
            extra={"case_id": case.id, "agent_name": case.agent_name},
        )
        answer_parts: list[str] = []
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                async with client.stream("POST", self._chat_stream_url, json=payload) as response:
                    if response.status_code != 200:
                        execution.status = "http_error"
                        logger.error(
                            "eval_case_http_error",
                            extra={"case_id": case.id, "status_code": response.status_code},
                        )
                        return execution
                    async for line in response.aiter_lines():
                        event = self._parse_event(line)
                        if event is None:
                            continue
                        self._consume_event(event, execution, answer_parts)
        except httpx.ReadTimeout:
            execution.status = "timeout"
            logger.warning("eval_case_timeout", extra={"case_id": case.id})
        except httpx.HTTPError as exc:
            execution.status = "http_error"
            logger.exception("eval_case_http_failed", extra={"case_id": case.id, "error": str(exc)})
        finally:
            execution.latency_ms = int((time.monotonic() - started) * 1000)

        if execution.status == "ok":
            # turn_finished 携带终稿 answer；事件缺失时回退用流式片段拼接。
            execution.answer = execution.answer or "".join(answer_parts)
            if not execution.answer:
                execution.status = "no_answer"
        logger.info(
            "eval_case_finished",
            extra={
                "case_id": case.id,
                "status": execution.status,
                "latency_ms": execution.latency_ms,
                "tool_count": len(execution.tool_calls),
                "total_tokens": execution.token_usage.get("total_tokens"),
            },
        )
        return execution

    @staticmethod
    def _parse_event(line: str) -> dict[str, Any] | None:
        """SSE 行解析：跳过 keep-alive 注释与空行，其余按 data: JSON 处理。"""
        stripped = line.strip()
        if not stripped or stripped.startswith(":"):
            return None
        if not stripped.startswith("data:"):
            return None
        try:
            return json.loads(stripped[len("data:") :].strip())
        except json.JSONDecodeError:
            logger.warning("eval_sse_payload_invalid", extra={"line": stripped[:200]})
            return None

    @staticmethod
    def _consume_event(
        event: dict[str, Any], execution: CaseExecution, answer_parts: list[str]
    ) -> None:
        event_type = event.get("type")
        data = event.get("data") or {}
        if event_type == "assistant_message":
            answer_parts.append(str(data.get("delta", "")))
        elif event_type == "tool_started":
            execution.tool_calls.append(
                {"tool": str(event.get("name", "unknown")), "status": "running"}
            )
        elif event_type == "tool_finished":
            AgentStreamRunner._mark_tool_finished(execution, data)
        elif event_type == "token_usage":
            execution.token_usage = dict(data)
        elif event_type == "turn_finished":
            execution.answer = str(data.get("answer", "")) or execution.answer
        elif event_type == "turn_failed":
            execution.status = "turn_failed"
        elif event_type in {"approval_required", "turn_waiting_approval"}:
            execution.status = "approval_blocked"
        elif event_type == "turn_cancelled":
            execution.status = "cancelled"

    @staticmethod
    def _mark_tool_finished(execution: CaseExecution, data: dict[str, Any]) -> None:
        tool_name = str(data.get("tool_name", "unknown"))
        status = "failed" if data.get("status") == "failed" else "completed"
        for entry in reversed(execution.tool_calls):
            if entry["tool"] == tool_name and entry["status"] == "running":
                entry["status"] = status
                return
        execution.tool_calls.append({"tool": tool_name, "status": status})
