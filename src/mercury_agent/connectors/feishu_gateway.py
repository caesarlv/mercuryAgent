"""模型只看见两个飞书入口。路径来自审查过的命令表，参数始终由 Python 校验。"""

import json
import re

from .feishu_tools import TOOLS
from .pool import ConnectorError

# 同一个 CLI 子命令可以有几种安全的用法。用 mode 消除歧义，不向模型开放原始 flags。
ROUTES = {
    "im +chat-list": {"": "chat_list"},
    "im +chat-search": {"": "chat_search"},
    "im +chat-messages-list": {"": "message_history"},
    "im +messages-search": {"": "message_search"},
    "im +messages-mget": {"": "message_get"},
    "calendar +agenda": {"": "calendar_agenda"},
    "calendar +search-event": {"": "calendar_search"},
    "calendar +get": {"": "calendar_get"},
    "calendar +list-attendees": {"": "calendar_attendees"},
    "calendar +freebusy": {"": "calendar_free"},
    "drive metas batch_query": {"": "document_meta"},
    "drive +search": {"": "document_search"},
    "drive +list-comments": {"": "document_comments"},
    "docs +fetch": {
        "full": "document_read",
        "outline": "document_outline",
        "keyword": "document_find",
    },
    "wiki spaces get_node": {"": "wiki_node"},
    "sheets +workbook-info": {"": "spreadsheet_info"},
    "sheets +cells-get": {"value": "spreadsheet_read", "formula": "spreadsheet_formulas"},
    "sheets +cells-search": {"": "spreadsheet_search"},
    "sheets +chart-list": {"": "spreadsheet_charts"},
    "sheets spreadsheet.sheet.filters get": {"": "spreadsheet_filters"},
}
PATHS = {name: path for path, modes in ROUTES.items() for name in modes.values()}
DOMAINS = {path.split()[0] for path in ROUTES}
if set(PATHS) != set(TOOLS):
    raise ValueError("飞书命令表与动作清单不一致")

_PATH = {"type": "string", "maxLength": 64}
CLI_TOOLS = {
    "cli_help": {
        "description": (
            "飞书只读帮助。path 传空字符串列服务域，传域名列只读命令，"
            "传完整命令路径查参数，缺权限会暂停并向本人展示授权卡。不要加程序名或 --help。"
        ),
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "properties": {"path": _PATH},
            "required": ["path"],
        },
    },
    "cli_execute": {
        "description": (
            "执行已授权的飞书只读查询。先查 feishu_cli_help，再传完整 path 与 params 对象。"
            "同一命令有多种模式时把 mode 放在 params 内。禁止传命令行、登录信息或额外选项。"
        ),
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "path": {**_PATH, "minLength": 1},
                "params": {
                    "type": "object",
                    "maxProperties": 8,
                    "additionalProperties": {"type": "string", "maxLength": 512},
                },
            },
            "required": ["path", "params"],
        },
    },
}


def resolve_command(path: str, params: dict) -> tuple[str, dict]:
    """只查完整路径，不拆分执行模型提供的文本。模式也在服务端白名单中。"""
    variants = ROUTES.get(path)
    arguments = dict(params)
    mode = arguments.pop("mode", "")
    if not variants or mode not in variants or (not mode and "mode" in params):
        raise ConnectorError("invalid_command")
    return variants[mode], arguments


def help_paths(available: set[str], path: str) -> list[str]:
    """根目录和服务域只返回已授权命令。没有权限时不启动帮助子进程。"""
    paths = sorted({PATHS[name] for name in available})
    if not path:
        return sorted({p.split()[0] for p in paths})
    if path in DOMAINS:
        paths = [p for p in paths if p.startswith(path + " ")]
        if paths:
            return paths
    elif path in paths:
        return [path]
    raise ConnectorError(
        "not_authorized" if path in DOMAINS or path in ROUTES else "invalid_command"
    )


def describe_help(path: str, paths: list[str], available: set[str], raw: str) -> str:
    """只投影真实 --help 中存在的子命令，隐藏写操作和未开放的原生命令行选项。"""
    if path not in ROUTES:
        listed = {line.split()[0] for line in raw.splitlines() if line.strip()}
        entries = []
        for candidate in paths:
            key = candidate.split()[1 if path else 0]
            if key not in listed:
                continue
            if path:
                descriptions = [
                    TOOLS[action]["description"]
                    for action in ROUTES[candidate].values()
                    if action in available
                ]
                entries.append({"path": candidate, "用途": descriptions})
            else:
                entries.append({"path": candidate})
        if paths and not entries:
            raise ConnectorError("help_mismatch")
        result = {"可查询": entries, "下一步": "用返回的 path 继续查询 feishu_cli_help。"}
    else:
        # 不把 --help 的示例、可写选项或外部链接透传给模型。
        if not re.search(r"(?mi)^\s*Risk:\s*read\s*$", raw) or f"lark-cli {path} " not in raw:
            raise ConnectorError("help_mismatch")
        options = []
        for mode, name in ROUTES[path].items():
            if name not in available:
                continue
            contract = TOOLS[name]
            schema = contract["parameters"]
            fields = {key: value["description"] for key, value in schema["properties"].items()}
            example = {"mode": mode} if mode else {}
            required = [*example, *schema["required"]]
            options.append(
                {
                    "用途": contract["description"],
                    "固定参数": example,
                    "必填字段": required,
                    "参数说明": fields,
                }
            )
        valid_fields = {key.replace("_", "-") for item in options for key in item["参数说明"]}
        flags = sorted(
            {
                flag
                for flag in re.findall(r"(?m)^\s*(--[a-z0-9-]+)\s", raw)
                if flag[2:] in valid_fields
            }
        )
        result = {
            "path": path,
            "风险": "read",
            "params可选方案": options,
            "CLI 对应选项（只作参考，params 中不要写 --）": flags,
            "下一步": "把固定参数和对应字段放到 params，调用 feishu_cli_execute。",
        }
    return json.dumps(result, ensure_ascii=False, separators=(",", ":"))
