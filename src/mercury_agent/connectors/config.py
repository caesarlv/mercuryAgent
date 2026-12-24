"""连接地址、调用身份和调度策略都由部署方维护。"""

import re
from typing import Self
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

from .credentials import OAuthConfig

BUILTINS = frozenset({"weather", "mind_map", "local_filesystem", "volcengine_search"})


class RemoteConfig(BaseModel):
    """只支持静态配置的 HTTPS Streamable HTTP 服务。"""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)
    url: str
    oauth: OAuthConfig | None = None

    @model_validator(mode="after")
    def validate_endpoint(self) -> Self:
        parts = urlsplit(self.url)
        if (
            parts.scheme != "https"
            or not parts.hostname
            or parts.username is not None
            or parts.password is not None
            or parts.query
            or parts.fragment
            or re.search(r"[\\\s\x00-\x1f]", self.url)
        ):
            raise ValueError("远程 MCP 需要固定 HTTPS 地址，不能携带账号或查询参数")
        if self.oauth and self.oauth.resource and self.oauth.resource != self.url:
            raise ValueError("OAuth resource 必须与 MCP 地址匹配")
        return self


class ConnectorSettings(BaseModel):
    connector_remotes: dict[str, RemoteConfig] = Field(default_factory=dict)
    connector_access_keys: dict[str, SecretStr] = Field(default_factory=dict)
    connector_admins: tuple[str, ...] = ("local-user",)
    connector_vault_key: SecretStr | None = None
    connector_sync_servers: tuple[str, ...] = ()
    connector_sync_seconds: int = Field(default=0, ge=0)
    connector_idle_seconds: float = Field(default=300, ge=0)
    connector_max_connections: int = Field(default=16, ge=1)
    connector_connect_timeout: float = Field(default=30, gt=0)
    connector_call_timeout: float = Field(default=60, gt=0)
    connector_top_k: int = Field(default=8, ge=1, le=128)
    connector_use_ark: bool = False
    feishu_cli_path: str = "lark-cli"

    @model_validator(mode="after")
    def validate_connectors(self) -> Self:
        for name in self.connector_remotes:
            if not re.fullmatch(r"[a-z][a-z0-9_]{0,30}", name) or name in BUILTINS | {"feishu"}:
                raise ValueError("远程连接器名称不合法或与内置服务重名")
        if any(not user.strip() or len(user) > 128 for user in self.connector_access_keys):
            raise ValueError("请填写用户表中的用户 ID")
        keys = [value.get_secret_value() for value in self.connector_access_keys.values()]
        if len(set(keys)) != len(keys) or any(
            not re.fullmatch(r"[!-~]{16,256}", value) for value in keys
        ):
            raise ValueError("每个用户需要独立且不少于 16 位的可见 ASCII 密钥")
        if self.connector_vault_key and self.connector_vault_key.get_secret_value() in keys:
            raise ValueError("登录密钥与凭据加密密钥必须独立生成")
        if self.connector_remotes and (not keys or not self.connector_vault_key):
            raise ValueError("请先配置 CONNECTOR_ACCESS_KEYS 和 CONNECTOR_VAULT_KEY")
        if set(self.connector_sync_servers) - BUILTINS:
            raise ValueError("定时同步只支持内置服务，远程目录请由管理员手动同步")
        return self
