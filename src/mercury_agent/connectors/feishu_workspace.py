"""飞书群聊、消息和知识库的只读工具。命令和结果字段按 lark-cli v1.0.101 定义。"""

import re
from datetime import timedelta

from .feishu_common import _TIME, _fields, _resource, _scalar, _time, _tool
from .pool import ConnectorError

# CLI 会先检查命令声明的权限。--no-reactions 省去表情查询，但不取消这项预检查。
_MESSAGE_READ = (
    "im:message.group_msg:get_as_user",
    "im:message.p2p_msg:get_as_user",
    "im:message.reactions:read",
)
SCOPES: dict[str, tuple[str, ...]] = {
    "chat_list": ("im:chat:read",),
    "chat_search": ("im:chat:read",),
    "message_history": _MESSAGE_READ,
    "message_search": ("search:message", "im:message.reactions:read"),
    "message_get": _MESSAGE_READ,
    "wiki_node": ("wiki:node:read",),
}

_LIMIT = 10
_MESSAGE_ID = re.compile(r"om_[a-zA-Z0-9]{1,128}")
_CHAT = "以 oc_ 开头的会话 ID，由群聊列表、搜群或消息搜索返回"
_WINDOW = {
    "start": "可选，与 end 同时指定，最多 7 天。开始时间，" + _TIME,
    "end": "可选，与 start 同时指定。结束时间，" + _TIME,
}
TOOLS: dict[str, dict] = {
    "chat_list": _tool("按最近活跃时间列出本人已加入的飞书群聊，最多 10 个。"),
    "chat_search": _tool(
        "按群名搜索本人可见的飞书群聊，返回名称和 chat_id，最多 10 个。",
        query="1 至 30 字的群名关键词",
    ),
    "message_history": _tool(
        "按时间倒序查询指定飞书会话的最近 10 条消息。群名需先通过搜群转换为 chat_id。",
        chat_id=_CHAT,
        **_WINDOW,
    ),
    "message_search": _tool(
        "按关键词在飞书消息中搜索，最多 10 条。可指定某个会话，返回消息 ID 和正文摘要。",
        query="1 至 30 字的消息关键词",
        chat_id="可选，" + _CHAT,
        **_WINDOW,
    ),
    "message_get": _tool(
        "按 ID 读取一条飞书消息的详细文本，不下载附件，不返回话题回复。",
        message_id="由消息历史或搜索返回的单个 om_ 开头的消息 ID",
    ),
    "wiki_node": _tool(
        "解析飞书知识库节点。用返回的 obj_type 和 obj_token 选择文档或表格工具继续读取。",
        node="知识库节点 token 或 https://企业域.feishu.cn/wiki/… 链接",
    ),
}
TOOLS["message_history"]["parameters"]["required"] = ["chat_id"]
TOOLS["message_search"]["parameters"]["required"] = ["query"]


def build_args(name: str, arguments: dict) -> list[str]:
    """公共入口已校验 schema。此处再校验 ID、关键词和时间范围，固定命令及其选项。"""
    if name == "wiki_node":
        _, token = _resource(arguments["node"], "wiki")
        args = ["wiki", "spaces", "get_node", "--token", token]
    elif name == "message_get":
        message_id = arguments["message_id"]
        if not _MESSAGE_ID.fullmatch(message_id):
            raise ConnectorError("invalid_arguments")
        args = ["im", "+messages-mget", "--message-ids", message_id, "--no-reactions"]
    else:
        commands = {
            "chat_list": ["+chat-list", "--sort", "active_time"],
            "chat_search": ["+chat-search"],
            "message_history": ["+chat-messages-list", "--order", "desc", "--no-reactions"],
            "message_search": ["+messages-search", "--no-reactions"],
        }
        if name not in commands:
            raise ConnectorError("invalid_arguments")
        args = ["im", *commands[name], "--page-size", str(_LIMIT)]
        if name in {"chat_search", "message_search"}:
            query = arguments["query"]
            if not re.fullmatch(r"[\w【（《][\w 【】（）()《》、，。·-]*", query) or "--" in query:
                raise ConnectorError("invalid_arguments")
            args += ["--query", query]
        if name in {"message_history", "message_search"}:
            if "chat_id" in arguments:
                chat_id = arguments["chat_id"]
                if not re.fullmatch(r"oc_[a-zA-Z0-9]{1,128}", chat_id):
                    raise ConnectorError("invalid_arguments")
                args += ["--chat-id", chat_id]
            if "start" in arguments or "end" in arguments:
                start, end = arguments.get("start", ""), arguments.get("end", "")
                if not timedelta(0) < _time(end) - _time(start) <= timedelta(days=7):
                    raise ConnectorError("invalid_arguments")
                args += ["--start", start, "--end", end]
    return [*args, "--as", "user", "--format", "json"]


def _message(entry: dict, limit: int) -> dict:
    """只读消息正文。忽略附件、名片、卡片、已撤回内容和发送者的身份标识。"""
    item = _fields(
        entry,
        "message_id",
        "msg_type",
        "chat_id",
        "chat_name",
        "chat_type",
        "create_time",
        "update_time",
        "updated",
        "deleted",
    )
    if not item.get("message_id"):
        raise ConnectorError("invalid_response")
    sender = entry.get("sender")
    if isinstance(sender, dict) and isinstance(sender.get("name"), str):
        item["sender"] = _scalar(sender["name"])
    content = entry.get("content")
    if not entry.get("deleted") and item.get("msg_type") in {"text", "post"}:
        if isinstance(content, str):
            # 富文本的图片、文件和 @ 人等会被 CLI 展开成含资源标识的标签。
            text = re.sub(r"</?[A-Za-z][^<>]*>", "", content)
            text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "[图片已省略]", text)
            item["content"] = _scalar(text, limit)
            if len(text) > limit:
                item["truncated"] = True
    return item


def extract(name: str, data: dict) -> dict:
    """按命令挑选可交给模型的字段，禁止透传身份、原始响应或分页凭据。"""
    if name == "wiki_node":
        node = _fields(
            data.get("node"), "node_token", "title", "obj_type", "obj_token", "has_child", "url"
        )
        if not node.get("obj_type") or not node.get("obj_token"):
            raise ConnectorError("invalid_response")
        return node
    if name not in TOOLS:
        raise ConnectorError("invalid_response")
    # 搜索命中后，CLI 还要按 ID 批量读正文。第二步失败时只有 message_ids。
    if name == "message_search" and "messages" not in data and "message_ids" in data:
        ids = data["message_ids"]
        if not isinstance(ids, list) or not all(
            isinstance(mid, str) and _MESSAGE_ID.fullmatch(mid) for mid in ids[:_LIMIT]
        ):
            raise ConnectorError("invalid_response")
        return {
            "items": [{"message_id": mid} for mid in ids[:_LIMIT]],
            "truncated": bool(data.get("has_more") or len(ids) > _LIMIT),
            "note": "仅获取到消息 ID，正文读取失败。可检查消息详情读取权限后重试。",
        }
    chats = name in {"chat_list", "chat_search"}
    records = data.get("chats" if chats else "messages")
    if not isinstance(records, list):
        raise ConnectorError("invalid_response")
    limit = 1 if name == "message_get" else _LIMIT
    items = []
    for entry in records[:limit]:
        if chats:
            item = _fields(entry, "chat_id", "name", "description", "external", "chat_status")
            if not item.get("chat_id"):
                raise ConnectorError("invalid_response")
        else:
            item = _message(entry, 4000 if name == "message_get" else 500)
        items.append(item)
    return {"items": items, "truncated": bool(data.get("has_more") or len(records) > limit)}
