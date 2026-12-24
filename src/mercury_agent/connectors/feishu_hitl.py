"""在飞书工具执行前暂停，授权只允许由当前用户在工作台确认。"""

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.types import interrupt

from .context import current_user
from .feishu import OWNER, FeishuBinding
from .feishu_catalog import GROUPS
from .feishu_gateway import DOMAINS, ROUTES, resolve_command
from .feishu_tools import SCOPES, TOOLS, build_args
from .pool import ConnectorError

LABELS = {name: label for group in GROUPS.values() for name, (label, _) in group.items()}
ENTRIES = {"feishu_cli_help", "feishu_cli_execute"}
_DENIED = "用户拒绝了飞书授权，本轮不要再次申请。"


def _command(call: dict) -> str | None:
    """从受控路径还原精确动作。查整个域的帮助不会申请整组权限。"""
    args = call["args"]
    legacy = call["name"].removeprefix("feishu_")
    if legacy in SCOPES and isinstance(args, dict):
        try:
            build_args(legacy, args)
            return legacy
        except (ConnectorError, TypeError, ValueError):
            return None
    if not isinstance(args, dict) or not isinstance(path := args.get("path"), str):
        return None
    if call["name"] == "feishu_cli_help" and set(args) == {"path"}:
        variants = ROUTES.get(path, {})
        # 同一命令可能对应不同的读取范围，不能把查大纲误作申请读取正文。
        return next(iter(variants.values())) if len(variants) == 1 else None
    if call["name"] != "feishu_cli_execute":
        return None
    if set(args) != {"path", "params"} or not isinstance(args["params"], dict):
        return None
    try:
        name, fields = resolve_command(path, args["params"])
        build_args(name, fields)
        return name
    except (ConnectorError, TypeError, ValueError):
        return None


class FeishuConsent(AgentMiddleware):
    """只为 Agent 已声明的飞书入口提供交互，不给模型发起登录或保存授权的工具。"""

    def __init__(self, binding: FeishuBinding, entries: set[str]):
        self.binding = binding
        self.entries = entries

    async def awrap_tool_call(self, request, handler):
        call = request.tool_call
        if current_user() != OWNER or call["name"] not in self.entries:
            return await handler(request)

        def reply(text: str, status="error"):
            return ToolMessage(
                content=text, tool_call_id=call["id"], name=call["name"], status=status
            )

        await self.binding.refresh(OWNER)
        if self.binding.state == "account_changed":
            return reply("飞书账号发生变化。请在连接器页核对原绑定。")
        available = self.binding.available(OWNER)
        name = _command(call)
        args = call["args"]
        # 渐进发现只展示本地目录，不为未授权命令执行 CLI --help。
        if call["name"] == "feishu_cli_help" and isinstance(args, dict) and set(args) == {"path"}:
            path = args["path"]
            if isinstance(path, str) and (not path or path in DOMAINS):
                choices = (
                    sorted(DOMAINS)
                    if not path
                    else [
                        f"{key} ({LABELS[action]}，{'可用' if action in available else '可申请'})"
                        for key, modes in ROUTES.items()
                        if key.startswith(path + " ")
                        for action in modes.values()
                    ]
                )
                return reply(
                    "只读目录，按任务选择具体路径再查帮助。可申请项需用户确认。"
                    + "、".join(choices),
                    "success",
                )
            if isinstance(path, str) and len(variants := ROUTES.get(path, {})) > 1:
                choices = []
                for mode, action in variants.items():
                    fields = ", ".join(TOOLS[action]["parameters"]["required"])
                    status = "可用" if action in available else "可申请"
                    choices.append(f"{LABELS[action]}（{status}）mode={mode}，必填 {fields}")
                return reply(
                    "请按任务指定 params.mode，调用 feishu_cli_execute 时按需申请。"
                    + "、".join(choices),
                    "success",
                )
        if not name:
            return await handler(request)
        # 重新进入同一个节点时，即使扫码已经生效，也必须消费本次 interrupt 的答复。
        context = request.runtime.context or {}
        replay = context.get("feishu_review_id") == call["id"]
        if not replay and name in available:
            return await handler(request)
        for message in reversed(request.state["messages"]):
            if isinstance(message, HumanMessage):
                break
            if isinstance(message, ToolMessage) and message.content == _DENIED and not replay:
                return reply(_DENIED)
        current = self.binding.status
        missing = set(SCOPES[name]) - (current.scopes if current else set())
        if self.binding.app_scopes is not None:
            missing |= set(SCOPES[name]) - self.binding.app_scopes
        answer = interrupt(
            {
                "type": "feishu_authorization",
                "tool_call_id": call["id"],
                "name": "feishu_" + name,
                "label": LABELS[name],
                "description": TOOLS[name]["description"],
                "scopes": list(SCOPES[name]),
                "missing_scopes": sorted(missing),
                "selected": name in self.binding.selected,
            }
        )
        if answer.get("type") != "approve":
            return reply(_DENIED)
        if not replay or name not in self.binding.available(OWNER):
            return reply("飞书权限尚未生效，请用户重新核对授权。")
        return await handler(request)
