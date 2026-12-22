"""把外部 MCP 返回形态隔离在工具适配层。"""

import json
from typing import Any
from uuid import uuid4

from langchain_core.tools import BaseTool

from mercury_agent.infra.source_reader import HOSTS, SITES, official_url

MCP_NAME = "volcengine_search_web_search"


def parse_response(message: Any) -> list[dict[str, str]]:
    if getattr(message, "status", None) == "error":
        raise ValueError("tool_error")
    payload = (getattr(message, "artifact", None) or {}).get("structured_content")
    if payload is None:
        blocks = message.content
        raw = (
            blocks
            if isinstance(blocks, str)
            else "".join(block["text"] for block in blocks if block.get("type") == "text")
        )
        if len(raw) > 4_000_000:
            raise ValueError("response_too_large")
        payload = json.loads(raw)
    # FastMCP 对返回 Dict[str, Any] 的工具可能再包装一层 result。
    if (
        isinstance(payload, dict)
        and isinstance(payload.get("result"), dict)
        and "Result" not in payload
    ):
        payload = payload["result"]
    if not isinstance(payload, dict) or (payload.get("ResponseMetadata") or {}).get("Error"):
        raise ValueError("provider_error")
    rows = (payload.get("Result") or {}).get("WebResults")
    if not isinstance(rows, list):
        raise ValueError("missing_results")
    results = []
    for row in rows[:10]:
        url = official_url(row.get("Url") or "")
        if url and row.get("Title"):
            results.append(
                {
                    "url": url,
                    "title": row["Title"][:160],
                    "snippet": (row.get("Snippet") or "")[:300],
                }
            )
    if rows and not results:
        raise ValueError("no_trusted_links")
    return results


async def search_mcp(
    tool: BaseTool, query: str, area: str = "all", time_range: str = ""
) -> list[dict[str, str]]:
    message = await tool.ainvoke(
        {
            "type": "tool_call",
            "name": tool.name,
            "id": str(uuid4()),
            "args": {
                "Query": query,
                "Count": 10,
                "SearchType": "web",
                "Sites": "|".join(SITES.get(area, HOSTS)),
                **({"TimeRange": time_range} if time_range else {}),
                "NeedUrl": True,
                "NeedContent": False,
                "QueryRewrite": False,
            },
        }
    )
    return parse_response(message)
