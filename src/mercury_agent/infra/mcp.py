"""构造 MCP 连接配置，启动时不连接外部服务。"""

from pathlib import Path
from typing import Any

from pydantic import SecretStr


def mcp_server_config(
    allowed_directory: Path,
    volcengine_search_api_key: SecretStr | None = None,
    *,
    base_url: str = "http://127.0.0.1:8765",
    token: SecretStr | None = None,
) -> dict[str, Any]:
    """仅文件系统使用 Stdio。上游搜索密钥不进入 MCP 请求。"""
    servers: dict[str, Any] = {
        "local_filesystem": {
            "command": "npx",
            "args": [
                "--yes",
                "@modelcontextprotocol/server-filesystem@2.3.0",
                str(allowed_directory),
            ],
        },
    }
    for name in ("weather", "volcengine_search"):
        if name == "volcengine_search" and not volcengine_search_api_key:
            continue
        servers[name] = {
            "url": f"{base_url.rstrip('/')}/{name}",
            "transport": "streamable-http",
            "headers": {"Authorization": f"Bearer {token.get_secret_value()}"} if token else {},
        }
    return {"mcpServers": servers}
