"""进程内 Tool Registry：登记工具实现、来源说明和输入参数 schema。"""

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Literal

from langchain_core.tools import BaseTool


class ToolRegistryError(RuntimeError):
    """工具注册冲突、MCP 来源无法识别或定义引用缺失时抛出。"""


@dataclass(frozen=True, slots=True)
class ToolMetadata:
    """可供开发者检查的工具目录信息，不包含工具执行对象。"""

    name: str
    source_type: Literal["python", "mcp", "cli"]
    source_name: str
    upstream_name: str | None
    description: str
    parameters: dict[str, Any]


@dataclass(frozen=True, slots=True)
class RegisteredTool:
    """Registry 中的一条记录：公开信息加实际执行工具。"""

    metadata: ToolMetadata
    implementation: BaseTool


class ToolRegistry:
    """用稳定名称查找工具；Agent 只能取得自己定义中明确列出的工具。"""

    def __init__(self) -> None:
        self._tools: dict[str, RegisteredTool] = {}

    def register_python(self, tool: BaseTool, *, source_name: str) -> None:
        """登记项目内的 Python 工具，并记录其模块来源。"""
        self._register(
            tool,
            source_type="python",
            source_name=source_name,
            upstream_name=None,
        )

    def register_mcp(
        self,
        tool: BaseTool,
        *,
        server_name: str,
        upstream_name: str,
    ) -> None:
        """登记 MCPAdapter 发现的工具，并保留服务器和原始工具名。"""
        expected_name = f"{server_name}_{upstream_name}"
        if tool.name != expected_name:
            raise ToolRegistryError(
                f"MCP 工具公开名不符合命名约定：收到 {tool.name!r}，"
                f"按来源应为 {expected_name!r}。"
            )
        self._register(
            tool,
            source_type="mcp",
            source_name=server_name,
            upstream_name=upstream_name,
        )

    def register_cli(self, tool: BaseTool, *, server_name: str, upstream_name: str) -> None:
        """登记固定的本地 CLI 动作，公开名称与工具目录保持一致。"""
        if tool.name != f"{server_name}_{upstream_name}":
            raise ToolRegistryError(f"CLI 工具名与来源不符：{tool.name!r}")
        self._register(
            tool, source_type="cli", source_name=server_name, upstream_name=upstream_name
        )

    def register_discovered_mcp(
        self,
        tool: BaseTool,
        *,
        server_names: Sequence[str],
    ) -> None:
        """从 MCPAdapter 的 server_tool 名称中还原服务器来源。"""
        matching_servers = sorted(
            (
                server_name
                for server_name in server_names
                if tool.name.startswith(f"{server_name}_")
            ),
            key=len,
            reverse=True,
        )
        if not matching_servers:
            configured = ", ".join(sorted(server_names)) or "（没有配置 MCP 服务）"
            raise ToolRegistryError(
                f"无法从 MCP 工具名 {tool.name!r} 识别服务器来源；配置的服务名：{configured}。"
            )

        server_name = matching_servers[0]
        upstream_name = tool.name.removeprefix(f"{server_name}_")
        if not upstream_name:
            raise ToolRegistryError(f"MCP 工具名缺少原始工具名：{tool.name!r}。")
        self.register_mcp(
            tool,
            server_name=server_name,
            upstream_name=upstream_name,
        )

    def resolve(self, names: Sequence[str], *, agent_name: str) -> list[BaseTool]:
        """按 Agent 定义中的精确名称解析工具；不支持通配符。"""
        resolved: list[BaseTool] = []
        selected_names: set[str] = set()
        for name in names:
            if name in selected_names:
                raise ToolRegistryError(
                    f"Agent {agent_name!r} 重复声明工具 {name!r}。"
                )
            registered = self._tools.get(name)
            if registered is None:
                available = ", ".join(sorted(self._tools)) or "（没有已注册工具）"
                raise ToolRegistryError(
                    f"Agent {agent_name!r} 引用了未注册的工具 {name!r}；"
                    f"已注册工具：{available}。"
                )
            resolved.append(registered.implementation)
            selected_names.add(name)
        return resolved

    def describe(self) -> tuple[ToolMetadata, ...]:
        """返回排序后的工具目录，可用于 API、日志或本地调试检查。"""
        return tuple(self._tools[name].metadata for name in sorted(self._tools))

    def _register(
        self,
        tool: BaseTool,
        *,
        source_type: Literal["python", "mcp", "cli"],
        source_name: str,
        upstream_name: str | None,
    ) -> None:
        existing = self._tools.get(tool.name)
        if existing is not None:
            raise ToolRegistryError(
                f"工具名 {tool.name!r} 重复注册："
                f"{existing.metadata.source_type}:{existing.metadata.source_name} 与 "
                f"{source_type}:{source_name}。"
            )

        input_schema = tool.tool_call_schema
        metadata = ToolMetadata(
            name=tool.name,
            source_type=source_type,
            source_name=source_name,
            upstream_name=upstream_name,
            description=tool.description or "",
            parameters=(
                deepcopy(input_schema)
                if isinstance(input_schema, dict)
                else input_schema.model_json_schema()
            ),
        )
        self._tools[tool.name] = RegisteredTool(
            metadata=metadata,
            implementation=tool,
        )
