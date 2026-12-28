"""对页面发布的 Agent 执行显式工具和 Skill 授权。"""

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import ToolMessage


class ConfiguredTools(AgentMiddleware):
    def __init__(self, tools, skills):
        self.paths = {f"{path.rstrip('/')}/SKILL.md" for path in skills}
        self.allowed = {tool.name for tool in tools} | {"search_tools", "read_result"}
        if self.paths:
            self.allowed.add("read_file")

    async def awrap_model_call(self, request, handler):
        visible = [tool for tool in request.tools if tool.name in self.allowed]
        return await handler(request.override(tools=visible))

    async def awrap_tool_call(self, request, handler):
        call = request.tool_call
        if call["name"] not in self.allowed or (
            call["name"] == "read_file" and call["args"].get("file_path") not in self.paths
        ):
            return ToolMessage(
                content="工具或 Skill 文件未获授权", tool_call_id=call["id"], status="error"
            )
        return await handler(request)
