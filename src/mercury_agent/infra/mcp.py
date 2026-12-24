"""本机 MCP 服务的可信启动配置。生成配置不会启动子进程。"""

import os
import shutil
from pathlib import Path
from typing import Any

from pydantic import SecretStr


def mcp_server_config(
    allowed_directory: Path,
    volcengine_search_api_key: SecretStr | None = None,
) -> dict[str, Any]:
    """构造可信配置中的本地 stdio MCP 服务。"""
    servers: dict[str, Any] = {
        "local_filesystem": {
            "command": "npx",
            "args": [
                "--yes",
                "@modelcontextprotocol/server-filesystem@2.3.0",
                str(allowed_directory),
            ],
        },
        "mind_map": {
            "command": "npx",
            "args": ["--yes", "@lucianaib/mind-map-mcp@3.0.0"],
        },
        "weather": {
            "command": "npx",
            "args": ["-y", "@dangahagan/weather-mcp@1.100.10"],
            "env": {
                "npm_config_prefer_offline": "true",
                "DO_NOT_TRACK": "1",
                "WEATHER_UNITS": "metric",
                "ENABLED_TOOLS": "all",
            },
        },
    }

    if volcengine_search_api_key and volcengine_search_api_key.get_secret_value():
        servers["volcengine_search"] = {
            "command": _resolve_uvx_command(),
            "args": [
                "--python",
                "3.12",
                "--from",
                "mcp-server-askecho-search-infinity>=0.2.0",
                "mcp-server-askecho-search-infinity",
            ],
            "env": {
                "ASK_ECHO_SEARCH_INFINITY_API_KEY": (volcengine_search_api_key.get_secret_value())
            },
        }

    return {"mcpServers": servers}


def _resolve_uvx_command() -> str:
    """优先从 PATH 找 uvx，并兼容本机 Python 用户脚本目录。"""
    command = shutil.which("uvx")
    if command:
        return command

    user_uvx = Path.home() / "Library/Python/3.9/bin/uvx"
    if user_uvx.is_file() and os.access(user_uvx, os.X_OK):
        return str(user_uvx)

    # 可选工具的运行环境只在显式同步或首次调用时检查，缺少 uvx 不影响其他 Agent。
    return "uvx"
