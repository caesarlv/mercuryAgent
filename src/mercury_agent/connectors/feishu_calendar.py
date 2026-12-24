"""只读访问登录用户的飞书主日历。未接受其他用户或日历 ID。"""

import re
from datetime import timedelta

from .feishu_common import _TIME, _event, _fields, _scalar, _time, _tool
from .pool import ConnectorError

_WINDOW = {"start": "开始时间，" + _TIME, "end": "结束时间，" + _TIME}
_EVENT_ID = "来自本人主日历日程列表或搜索结果的 event_id"
TOOLS = {
    "calendar_agenda": _tool(
        "查看本人飞书主日历的日程、时间和地点，最多 7 天。适合今天有什么会、明天安排。",
        **_WINDOW,
    ),
    "calendar_search": _tool(
        "按关键词搜索本人飞书主日历中的会议和日程，最多 31 天，返回前 20 个匹配项。",
        query="会议或日程的关键词，如项目周会",
        **_WINDOW,
    ),
    "calendar_get": _tool(
        "查看本人主日历的一条日程详情，包括会议室、时间、说明和本人的参会状态。",
        event_id=_EVENT_ID,
    ),
    "calendar_attendees": _tool(
        "查看本人主日历某场会议的参会者、会议室和接受或拒绝状态，最多 30 项。",
        event_id=_EVENT_ID,
    ),
    "calendar_free": _tool(
        "查询本人在指定时段内连续至少 30 分钟的空闲时间，不发起预约，最多查 7 天。",
        **_WINDOW,
    ),
}
SCOPES = {name: ("calendar:calendar.event:read",) for name in TOOLS}
SCOPES["calendar_free"] = ("calendar:calendar.free_busy:read",)


def build_args(name: str, arguments: dict) -> list[str]:
    """时段必须带时区。仅允许读取主日历，不允许通过参数挑选其他身份。"""
    if name in {"calendar_get", "calendar_attendees"}:
        eid = arguments["event_id"]
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,159}", eid):
            raise ConnectorError("invalid_arguments")
        args = ["+get"] if name == "calendar_get" else ["+list-attendees", "--page-size", "30"]
        args += ["--calendar-id", "primary", "--event-id", eid]
    else:
        start, end = arguments["start"], arguments["end"]
        days = 31 if name == "calendar_search" else 7
        if not timedelta(0) < _time(end) - _time(start) <= timedelta(days=days):
            raise ConnectorError("invalid_arguments")
        if name == "calendar_free":
            args = ["+freebusy", "--type", "free", "--min-duration", "30m"]
        elif name == "calendar_search":
            query = arguments["query"]
            if not re.fullmatch(r"[\w【（《][\w 【】（）()《》、，。·-]*", query) or "--" in query:
                raise ConnectorError("invalid_arguments")
            args = [
                "+search-event",
                "--calendar-id",
                "primary",
                "--query",
                query,
                "--page-size",
                "20",
            ]
        elif name == "calendar_agenda":
            args = ["+agenda", "--calendar-id", "primary"]
        else:
            raise ConnectorError("invalid_arguments")
        args += ["--start", start, "--end", end]
    return ["calendar", *args, "--as", "user", "--format", "json"]


def extract(name: str, data: dict) -> dict:
    if name == "calendar_get":
        result = _event(data)
        if not result.get("event_id"):
            raise ConnectorError("invalid_response")
        if isinstance(data.get("description"), str):
            result["description"] = _scalar(data["description"], 1500)
            result["truncated"] = len(data["description"]) > 1500
        return result
    if name == "calendar_free":
        users = data["users"]
        if not isinstance(users, list) or len(users) != 1 or not isinstance(users[0], dict):
            raise ConnectorError("invalid_response")
        entries = users[0]["free"]
    elif name == "calendar_attendees":
        entries = data["attendees"]
    else:
        entries = data.get("events", data.get("items"))
    if not isinstance(entries, list):
        raise ConnectorError("invalid_response")
    items = []
    limit = 20 if name == "calendar_search" else 30
    for entry in entries[:limit]:
        if name == "calendar_attendees":
            item = _fields(
                entry, "type", "display_name", "rsvp_status", "is_optional", "is_organizer"
            )
        elif name == "calendar_free":
            item = _fields(entry, "start_time", "end_time", "duration")
        else:
            item = _event(entry)
        if not item:
            raise ConnectorError("invalid_response")
        items.append(item)
    return {"items": items, "truncated": bool(data.get("has_more") or len(entries) > limit)}
