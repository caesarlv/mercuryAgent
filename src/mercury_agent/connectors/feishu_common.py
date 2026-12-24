"""飞书只读工具共用的输入格式、资源解析和输出过滤。"""

import re
from datetime import datetime

from .pool import ConnectorError

_ROWS, _COLS = 50, 20
_SHEET = "飞书电子表格 token 或 https://企业域.feishu.cn/sheets/… 链接"
_TIME = "带时区的 ISO 8601 时间，例如 2026-04-09T09:00:00+08:00"


def _tool(description: str, **fields: str) -> dict:
    return {
        "description": description,
        "parameters": {
            "type": "object",
            "properties": {
                name: {
                    "type": "string",
                    "description": hint,
                    "minLength": 1,
                    "maxLength": {"query": 30, "sheet_id": 64, "range": 24}.get(name, 512),
                }
                for name, hint in fields.items()
            },
            "required": list(fields),
            "additionalProperties": False,
        },
    }


# 只提取资源类型和 token，绝不把用户提供的主机、查询参数或锚点交给 CLI。
_TOKEN = r"[a-zA-Z0-9]{1,128}"
_HOST = r"(?:[A-Za-z0-9][A-Za-z0-9-]{0,62}\.)+feishu\.cn"
_LINK = re.compile(rf"https://{_HOST}/([a-z]+)/({_TOKEN})/?(?:[?#][^\s\\]*)?")
_TYPES = {
    "docx": "docx",
    "docs": "doc",
    "doc": "doc",
    "wiki": "wiki",
    "base": "bitable",
    "sheets": "sheet",
    "spreadsheets": "sheet",
    "file": "file",
    "slides": "slides",
    "mindnotes": "mindnote",
}


def _resource(value: str, expected: str | None = None) -> tuple[str, str]:
    if expected and re.fullmatch(_TOKEN, value):
        return expected, value
    match = _LINK.fullmatch(value)
    kind = match and _TYPES.get(match[1])
    if not kind or (expected and kind != expected):
        raise ConnectorError("invalid_arguments")
    return kind, match[2]


def _range(value: str) -> str:
    def column(letters: str) -> int:
        result = 0
        for letter in letters:
            result = result * 26 + ord(letter) - ord("A") + 1
        return result

    cell = r"([A-Za-z]{1,3})([1-9][0-9]{0,6})"
    match = re.fullmatch(rf"{cell}(?::{cell})?", value)
    if not match:
        raise ConnectorError("invalid_arguments")
    left, top, right, bottom = match.groups()
    if right is None:
        return f"{value.upper()}:{value.upper()}"
    rows = int(bottom) - int(top) + 1
    cols = column(right.upper()) - column(left.upper()) + 1
    if not (1 <= rows <= _ROWS and 1 <= cols <= _COLS):
        raise ConnectorError("invalid_arguments")
    return value.upper()


def _time(value: str) -> datetime:
    if not re.fullmatch(
        r"\d{4}-\d\d-\d\dT\d\d:\d\d(?::\d\d)?(?:Z|[+-](?:[01]\d|2[0-3]):[0-5]\d)", value
    ):
        raise ConnectorError("invalid_arguments")
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        raise ConnectorError("invalid_arguments") from None


def _scalar(value, limit: int = 160):
    """仅保留标量，避免上游嵌套对象夹带身份、附件或操作提示。"""
    if isinstance(value, str):
        text = re.sub(r"</?hb?>", "", value[: limit + 512])
        text = re.sub(
            r"(?i)(?:(?:[a-z][a-z0-9+.-]{0,15}:)?//|javascript:|data:|mailto:)[^\s<>()\[\]]+",
            lambda m: m[0] if re.fullmatch(rf"https://{_HOST}/[^\\]*", m[0]) else "[外链已省略]",
            text,
        )
        return text if len(text) <= limit else text[:limit] + "…"
    return value if isinstance(value, (bool, int, float)) else None


def _fields(item: dict, *names: str) -> dict:
    if not isinstance(item, dict):
        raise ConnectorError("invalid_response")
    result = {}
    for key in names:
        value = item.get(key)
        if key in {"url", "app_link"}:
            if not isinstance(value, str) or not re.fullmatch(rf"https://{_HOST}/[^\s\\]+", value):
                continue
        if isinstance(value, (str, int, float)):
            result[key] = _scalar(value, 512 if key in {"url", "app_link"} else 160)
    return result


def _event(item: dict) -> dict:
    result = _fields(
        item, "event_id", "summary", "title", "status", "self_rsvp_status", "app_link", "is_all_day"
    )
    for key in ("start_time", "end_time", "start", "end", "location"):
        value = item.get(key)
        if isinstance(value, dict):
            result[key] = (
                _fields(value, "name")
                if key == "location"
                else _fields(value, "date", "timestamp", "datetime", "date_time", "timezone")
            )
        elif isinstance(value, (int, str)):
            result[key] = _scalar(value)
    return result


def _cell(cell):
    if isinstance(cell, dict):
        cell = cell.get("value", cell.get("text", cell.get("display_value")))
        if isinstance(cell, dict):
            cell = cell.get("text", cell.get("value"))
    return _scalar(cell, 200)
