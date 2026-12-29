"""部署配置和工作区管理员登记的远程 MCP 地址。"""

import re
from typing import Literal, Self
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

from .credentials import OAuthConfig

WEB_SEARCH_TOOL = "volcengine_search_web_search"
BUILTINS = frozenset({"weather", "local_filesystem", "volcengine_search"})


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


class WorkspaceEndpoint(RemoteConfig):
    """仅用于页面登记的公开 HTTPS 服务。授权模式一经登记不可切换。"""

    bearer: bool
    application: Literal["query", "bearer", "x-api-key"] | None = None
    oauth: None = None

    @property
    def amap(self) -> bool:
        return urlsplit(self.url).hostname == "mcp.amap.com"

    @model_validator(mode="after")
    def validate_public_url(self) -> Self:
        parts = urlsplit(self.url)
        host = parts.hostname or ""
        if self.application and self.bearer:
            raise ValueError("应用 Key 和个人令牌不能同时使用")
        if (
            not self.url.startswith("https://")
            or len(self.url) > 1024
            or parts.port not in (None, 443)
            or not re.fullmatch(r"(?:[a-z0-9][a-z0-9-]{0,62}\.)+[a-z]{2,63}", host)
            or host.endswith((".local", ".localhost", ".internal"))
            or parts.netloc.lower() not in (host, host + ":443")
            or "?" in self.url
            or "#" in self.url
        ):
            raise ValueError("请使用公网 HTTPS 域名和标准端口")
        return self


class ConnectorSettings(BaseModel):
    mcp_http_base_url: str = "http://127.0.0.1:8765"
    mcp_http_token: SecretStr | None = Field(default=None, repr=False)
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
    # 以字符计量模型可见的 JSON，避免启动时下载 tokenizer。
    tool_schema_chars: int = Field(default=16000, ge=1024, le=200000)
    tool_inline_chars: int = Field(default=6000, ge=512, le=64000)
    history_context_chars: int = Field(default=32000, ge=2048, le=512000)
    tool_context_chars: int = Field(default=18000, ge=2048, le=256000)
    # 在各部分字符上限之外，再按实际路由到的模型统一限制输入。
    context_window_tokens: int | None = Field(default=None, ge=512)
    context_output_reserve_tokens: int | None = Field(default=None, ge=1)
    context_summary_trigger: float = Field(default=0.85, gt=0, le=1)
    context_summary_target: float = Field(default=0.55, gt=0, lt=1)
    context_phase_enabled: bool = True
    context_summary_enabled: bool = True
    context_summary_model: str | None = None
    context_summary_chars: int = Field(default=1600, ge=200, le=8000)
    context_summary_timeout_seconds: float = Field(default=20, gt=0, le=120)
    tool_result_ttl_seconds: int = Field(default=3600, ge=60, le=86400)
    tool_result_quota_mb: int = Field(default=128, ge=1, le=4096)

    @model_validator(mode="after")
    def validate_connectors(self) -> Self:
        if self.context_summary_target >= self.context_summary_trigger:
            raise ValueError("压缩后的目标占用率须低于触发占用率")
        if (
            self.context_window_tokens
            and self.context_output_reserve_tokens
            and self.context_output_reserve_tokens >= int(self.context_window_tokens * 0.95)
        ):
            raise ValueError("预留输出和安全余量后必须有可用输入空间")
        base = self.mcp_http_base_url
        if not re.fullmatch(r"http://127\.0\.0\.1:[1-9][0-9]{0,4}", base):
            RemoteConfig(url=base)
        if urlsplit(base).port == 0:
            raise ValueError("MCP 端口无效")
        if self.mcp_http_token and not re.fullmatch(
            r"[!-~]{32,256}", self.mcp_http_token.get_secret_value()
        ):
            raise ValueError("MCP_HTTP_TOKEN 须为独立的服务令牌，至少 32 位")
        for name in self.connector_remotes:
            if not re.fullmatch(r"[a-z][a-z0-9_]{0,30}", name) or name in BUILTINS:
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
        if self.connector_remotes and (
            (
                not keys
                and not getattr(self, "tenants", None)
                and not getattr(self, "authentication_enabled", False)
            )
            or not self.connector_vault_key
        ):
            raise ValueError("请先配置 CONNECTOR_ACCESS_KEYS 和 CONNECTOR_VAULT_KEY")
        if set(self.connector_sync_servers) - BUILTINS:
            raise ValueError("定时同步只支持内置服务，远程目录请由管理员手动同步")
        return self
