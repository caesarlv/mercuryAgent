"""流式工具活动。对外只发送界面需要的字段，不转储模型消息与运行时上下文。"""

import json
import re
from time import monotonic
from typing import Any
from uuid import uuid4

from langgraph.errors import GraphInterrupt

_SECRET = re.compile(
    r"(?i)(?:sk-[\w-]{8,}|bearer\s+\S+|(?:api[_-]?key|password|secret|authorization|"
    r"cookie|token|密钥|密码)[\"']?\s*[:=]\s*[\"']?[^\s,;\"]+)"
)


def clean(value: Any, limit: int = 800) -> str:
    if isinstance(value, (dict, list)):
        parts = []
        remaining = limit + 256
        for part in json.JSONEncoder(ensure_ascii=False, default=str).iterencode(value):
            parts.append(part[:remaining])
            remaining -= len(part)
            if remaining <= 0:
                break
        value = "".join(parts)
    text = _SECRET.sub("[已隐藏]", str(value or "")[: limit + 256])
    return text[:limit] + ("…（已截断）" if len(text) > limit else "")


def display_input(value: Any) -> dict | str:
    if not isinstance(value, dict):
        return clean(value)
    return {
        str(k)[:60]: clean(v, 300)
        for k, v in list(value.items())[:16]
        if not re.search(
            r"(?i)secret|token|key|cookie|password|authoriz|headers|runtime|config|密钥|密码",
            str(k),
        )
    }


class Activity:
    def __init__(self):
        self.started: dict[str, float] = {}

    def event(self, event: dict) -> tuple[str, dict]:
        name = event.get("name", "unknown")
        data = event.get("data") or {}
        key = str(event.get("run_id") or uuid4())
        common = {"call_id": key, "tool_name": name}
        if data.get("sources"):
            common["sources"] = data["sources"]
        if event["event"] == "on_tool_start":
            self.started[key] = monotonic()
            args = (
                {}
                if name.startswith("memory_") or name == "read_result"
                else display_input(data.get("input"))
            )
            if "filesystem" in name or name in {"read_file", "write_file", "edit_file"}:
                args = (
                    {
                        k: v
                        for k, v in args.items()
                        if k in {"path", "file_path", "pattern", "offset", "limit"}
                    }
                    if isinstance(args, dict)
                    else ""
                )
            return "tool_started", {**common, "input": args}
        start = self.started.pop(key, None)
        if start is not None:
            common["duration_ms"] = round((monotonic() - start) * 1000)
        output = data.get("output")
        if name.startswith("memory_") and isinstance(data.get("error"), GraphInterrupt):
            return "tool_finished", {**common, "status": "waiting_approval", "output": "等待确认"}
        if event["event"] == "on_tool_error" or getattr(output, "status", "") == "error":
            error = data.get("error") if name in {"search_web", "read_source"} else None
            return "tool_finished", {
                **common,
                "status": "failed",
                "error": clean(error or "工具未返回有效结果，请检查参数、访问权限或服务连接。"),
            }
        result = getattr(output, "content", output)
        if name == "read_result":
            result = "已读取分页，正文不写入活动记录"
        if name.startswith("memory_"):
            result = "已完成 · 正文不写入活动记录"
        if "filesystem" in name or name in {"read_file", "write_file", "edit_file"}:
            result = "已完成 · 文件内容不写入活动记录"
        return "tool_finished", {**common, "status": "completed", "output": clean(result, 1400)}
