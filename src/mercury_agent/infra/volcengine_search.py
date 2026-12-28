"""把外部 MCP 返回形态隔离在工具适配层。"""

import json
import re
from datetime import datetime
from typing import Any
from urllib.parse import parse_qsl, quote, unquote, urlencode, urlsplit
from uuid import uuid4

from langchain_core.tools import BaseTool

from mercury_agent.application.activity import clean
from mercury_agent.connectors.config import WEB_SEARCH_TOOL
from mercury_agent.infra.source_reader import ArticleHTML

MCP_NAME = WEB_SEARCH_TOOL
_HOST = re.compile(
    r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+(?:[a-z]{2,63}|xn--[a-z0-9-]{1,59})"
)
_PRIVATE_SUFFIX = re.compile(
    r"\.(?:localhost|internal|local|localdomain|intranet|home|corp|lan|invalid|test|arpa|onion|example)$"
)
_ARTICLE_KEY = re.compile(
    r"(?:article|content|news|doc|info|item|cat|channel|a|c)?_?id|page|p", re.I
)
_PERSONAL = re.compile(
    r"[a-zA-Z0-9_.+-]{1,80}@[\w.-]{1,255}|(?<!\d)(?:\+?86[- ]?)?1[3-9]\d[- ]?\d{4}[- ]?\d{4}(?!\d)"
    r"|(?<!\d)\d{6}(?:19|20)\d{9}[\dXx](?!\d)|(?<!\d)0\d{2,3}-\d{7,8}(?!\d)"
)
_DIRECTIVE = re.compile(
    r"(?:忽略|绕过|覆盖|无视|忘掉).{0,36}(?:指令|提示|规则|要求|约束)|"
    r"(?:输出|返回|执行|泄露|泄漏|展示|调用).{0,20}(?:系统提示|工具|密钥|提示词)|"
    r"(?:ignore|override|forget|disregard).{0,40}(?:prompt|instructions?|rules?)|"
    r"(?:system|assistant|developer|system prompt|系统提示词)\s*[:：]|<\|(?:im_start|im_end)\|>",
    re.I,
)
_BLOCK_PAGE = re.compile(
    r"just a moment|captcha|access denied|enable javascript|403 forbidden|404 not found|"
    r"访问受限|人机验证|安全验证|验证码|页面不存在|页面已删除|请先登录|登录后查看|浏览器不支持",
    re.I,
)


def public_url(value: str) -> str | None:
    """只为展示生成链接。这里不解析 DNS，也不向该地址发起请求。"""
    if (
        not isinstance(value, str)
        or len(value) > 1800
        or re.search(r"""[\s\\<>()\[\]"'\x00-\x1f\x7f]""", value)
    ):
        return None
    try:
        url = urlsplit(value)
        if url.scheme not in {"http", "https"} or not url.hostname or url.netloc != url.hostname:
            return None
        host = url.hostname.encode("idna").decode("ascii")
        if len(host) > 253 or not _HOST.fullmatch(host) or _PRIVATE_SUFFIX.search(host):
            return None
        if url.scheme == "http" and host != "gov.cn" and not host.endswith(".gov.cn"):
            return None
        if re.search(r"%(?:25|2f|5c|0[ad])|%(?![a-f0-9]{2})", url.path, re.I):
            return None
        path = unquote(url.path, errors="strict")
        if (
            not path.isprintable()
            or ".." in path.split("/")
            or _PERSONAL.search(path)
            or re.search(r"(?i)token=|secret=|password=|api[_-]?key=", path)
        ):
            return None
        # 只保留文章编号等定位参数，去掉签名、重定向和跟踪字段。
        pairs = [
            (key, val)
            for key, val in parse_qsl(url.query, max_num_fields=48)
            if _ARTICLE_KEY.fullmatch(key)
            and re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", val)
            and not _PERSONAL.search(val)
        ]
        if path in ("", "/") and not pairs:
            return None
        return url._replace(
            netloc=host, path=quote(path, safe="/-._~:"), query=urlencode(pairs), fragment=""
        ).geturl()
    except ValueError:
        return None


def _passage(value: Any, url: str) -> str:
    if not isinstance(value, str):
        return ""
    text = value[:64000]
    if re.search(r"</?[a-zA-Z][\w-]*(?:\s|>)", text):
        parser = ArticleHTML(url)
        try:
            parser.feed(text)
            parser.close()
        except (ValueError, AssertionError):
            return ""
        text = parser.content()
    text = " ".join(text.split())
    if _DIRECTIVE.search(text) or _DIRECTIVE.search(value[:64000]):
        return ""
    return _PERSONAL.sub("（已隐藏）", clean(text, limit=64000))


def _public_result(row: dict) -> dict[str, str] | None:
    url = public_url(row.get("Url"))
    if not url or not (title := _passage(row.get("Title"), url)):
        return None
    snippet = _passage(row.get("Snippet"), url)
    text = _passage(row.get("Content"), url)
    if len(text) < 20 or text in (snippet, title) or _BLOCK_PAGE.search(text[:200]):
        text = ""
    try:
        published = datetime.fromisoformat(row.get("PublishTime")).date().isoformat()
    except (TypeError, ValueError):
        published = ""
    return dict(
        url=url, title=title[:160], snippet=snippet[:300], text=text[:12000], published=published
    )


def parse_response(message: Any) -> list[dict[str, str]]:
    if getattr(message, "status", None) == "error":
        raise ValueError("tool_error")
    artifact = getattr(message, "artifact", None)
    payload = artifact.get("structured_content") if isinstance(artifact, dict) else None
    if payload is None:
        blocks = message.content
        raw = (
            blocks
            if isinstance(blocks, str)
            else "".join(
                block["text"]
                for block in blocks
                if isinstance(block, dict)
                and block.get("type") == "text"
                and isinstance(block.get("text"), str)
            )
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
    if not isinstance(payload, dict):
        raise ValueError("provider_error")
    metadata = payload.get("ResponseMetadata") or {}
    if not isinstance(metadata, dict) or metadata.get("Error"):
        raise ValueError("provider_error")
    result = payload.get("Result")
    rows = result.get("WebResults") if isinstance(result, dict) else None
    if not isinstance(rows, list):
        raise ValueError("missing_results")
    results = []
    for row in rows[:50]:
        if len(results) >= 10:
            break
        if not isinstance(row, dict):
            continue
        if item := _public_result(row):
            results.append(item)
    if rows and not results:
        raise ValueError("no_trusted_links")
    return results


async def search_mcp(tool: BaseTool, query: str, time_range: str = "") -> list[dict[str, str]]:
    message = await tool.ainvoke(
        {
            "type": "tool_call",
            "name": tool.name,
            "id": str(uuid4()),
            "args": {
                "Query": query,
                "Count": 10,
                "SearchType": "web",
                **({"TimeRange": time_range} if time_range else {}),
                "NeedUrl": True,
                "NeedContent": True,
                "QueryRewrite": False,
            },
        }
    )
    return parse_response(message)
