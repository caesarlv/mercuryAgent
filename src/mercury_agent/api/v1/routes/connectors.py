"""工作区 MCP 接入、目录同步、个人凭据和检索预览。"""

import asyncio
import secrets
from typing import Annotated

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict, Field

from mercury_agent.agent_definitions.models import KNOWLEDGE_AGENT
from mercury_agent.api.dependencies import ApplicationServicesDep
from mercury_agent.api.identity import selected_actor
from mercury_agent.api.v1.routes.connector_auth import router as auth_router
from mercury_agent.connectors.config import WorkspaceEndpoint
from mercury_agent.connectors.context import authentication_enabled, current_user, is_admin
from mercury_agent.connectors.credentials import CredentialError
from mercury_agent.connectors.selection import (
    DISCOVERY_LIMIT,
    ToolSelectorMiddleware,
    describe_tool,
    schema_chars,
)
from mercury_agent.connectors.service import ConnectorService
from mercury_agent.core.errors import ServiceUnavailableError

router = APIRouter(prefix="/connectors", tags=["连接器"])
router.include_router(auth_router)


def _connectors(request: Request) -> ConnectorService:
    service = getattr(request.app.state, "connectors", None)
    if service is None:
        raise ServiceUnavailableError
    return service


Connectors = Annotated[ConnectorService, Depends(_connectors)]


class Preview(BaseModel):
    model_config = ConfigDict(extra="forbid")
    agent_name: str | None = Field(default=None, min_length=1, max_length=63)
    query: str = Field(default="", max_length=160)
    tool_names: list[str] | None = Field(default=None, max_length=512)
    private_knowledge: bool = Field(default=False, strict=True)
    user_id: str | None = None


def _admin(service: ConnectorService):
    if not is_admin(current_user(), service.settings.connector_admins):
        raise CredentialError(403, "admin_required", "仅管理员可以执行此操作。")


async def _target(service: ConnectorService, services, user_id: str | None) -> str:
    user = user_id or current_user()
    if not user:
        raise CredentialError(401, "unauthorized", "请先登录。")
    if user != current_user():
        _admin(service)
    if services.records:
        await services.records.get_user(user)
    return user


@router.get("", summary="列出连接器、个人绑定、池状态与最近 50 次调用")
async def overview(
    service: Connectors,
    services: ApplicationServicesDep,
    user_id: str | None = None,
) -> dict:
    user = await _target(service, services, user_id)
    admin = is_admin(current_user(), service.settings.connector_admins)
    items = []
    for server, catalog in service.registry.catalogs.items():
        remote = service.remotes.get(server)
        endpoint = service.registry.endpoints.get(server)
        auth = ("oauth" if remote.oauth else "bearer") if remote else "service"
        if endpoint:
            auth = (
                "application" if endpoint.application else "bearer" if endpoint.bearer else "public"
            )
        items.append(
            {
                "name": server,
                "transport": "http" if remote or "url" in service.local[server] else "stdio",
                "auth": auth,
                "managed": bool(endpoint),
                "delivery": endpoint.application if endpoint else None,
                "host": endpoint.url.split("/")[2] if endpoint else None,
                "authorized": service.authorized(server, user),
                "source": catalog.source,
                "last_sync": catalog.last_sync,
                "last_error": catalog.last_error,
                "tool_count": len(catalog.tools),
                "tools": [spec.name for spec in catalog.tools],
            }
        )
    return {
        "tenant": getattr(service.settings, "workspace_id", ""),
        "tenant_name": getattr(service.settings, "workspace_name", ""),
        "actor": current_user(),
        "user_id": user,
        "admin": admin,
        "vault_enabled": service.vault.enabled,
        "authenticated": authentication_enabled(service.settings),
        "items": items,
        "pool": service.pool.stats(),
        "calls": service.registry.recent(user),
        "library_available": bool(services.knowledge and services.records),
        "limits": {
            "top_k": service.settings.connector_top_k,
            "searches": DISCOVERY_LIMIT,
            "matches": min(3, service.settings.connector_top_k),
            "schema": service.settings.tool_schema_chars,
            "inline": service.settings.tool_inline_chars,
            "context": service.settings.tool_context_chars,
            "history": service.settings.history_context_chars,
            "window_tokens": service.settings.context_window_tokens,
            "summary_trigger": service.settings.context_summary_trigger,
            "summary_target": service.settings.context_summary_target,
            "summary": service.settings.context_summary_chars
            if service.settings.context_summary_enabled
            else 0,
            "ttl": service.settings.tool_result_ttl_seconds,
            "quota": service.settings.tool_result_quota_mb,
        },
    }


def _manager(service: ConnectorService) -> str:
    _admin(service)
    if not authentication_enabled(service.settings) or not current_user():
        raise CredentialError(403, "auth_disabled", "接入远程 MCP 需要登录工作区管理员账号。")
    return current_user()


@router.post("/servers", status_code=201, summary="接入工作区 MCP 并自动发现工具")
async def register(request: Request, service: Connectors):
    user = _manager(service)
    # 手动解析，避免校验失败时将用户提交的凭据包含在错误详情中。
    try:
        data = await request.json()
        if not isinstance(data, dict) or set(data) - {
            "name",
            "url",
            "token",
            "app_key",
            "delivery",
        }:
            raise ValueError
        application = "app_key" in data
        if (application and "token" in data) or ("delivery" in data and not application):
            raise ValueError
        name, token = data["name"], data.get("app_key" if application else "token")
        if not isinstance(name, str) or (token is not None and not isinstance(token, str)):
            raise ValueError
        if application and data.get("delivery", "query") not in ("query", "bearer", "x-api-key"):
            raise ValueError
        endpoint = WorkspaceEndpoint(
            url=data["url"],
            bearer="token" in data,
            application=data.get("delivery", "query") if application else None,
        )
    except (ValueError, KeyError, RecursionError):
        raise CredentialError(
            422, "invalid_endpoint", "请填写服务标识和公网 HTTPS 地址，不含账号、查询参数或片段。"
        ) from None
    if token and any(
        secrets.compare_digest(token.encode(), k.get_secret_value().encode())
        for k in service.settings.connector_access_keys.values()
    ):
        raise CredentialError(422, "invalid_token", "请使用第三方令牌，勿使用本站访问密钥。")
    catalog = await service.register_endpoint(name, user, endpoint, token)
    return {
        "server": name,
        "tools": [spec.name for spec in catalog.tools],
        "tool_count": len(catalog.tools),
    }


@router.put("/servers/{server}/app-key", summary="验证并更换当前工作区的 MCP 应用 Key")
async def replace_key(server: str, request: Request, service: Connectors):
    user = _manager(service)
    try:
        data = await request.json()
        if (
            not isinstance(data, dict)
            or set(data) != {"app_key"}
            or not isinstance(data["app_key"], str)
        ):
            raise ValueError
    except (ValueError, RecursionError):
        raise CredentialError(422, "invalid_app_key", "请填写应用 Key。") from None
    await service.rotate_app_key(server, user, data["app_key"])
    return {"server": server, "updated": True}


@router.delete("/servers/{server}", summary="移除工作区接入的 MCP 和关联授权")
async def remove(server: str, service: Connectors, services: ApplicationServicesDep):
    _manager(service)
    if server in service.registry.endpoints:
        names = {spec.name for spec in service.registry.catalogs[server].tools}
        if services.agent.uses_tools(names):
            raise CredentialError(
                409, "endpoint_in_use", "仍有 Agent 使用该服务，请先解除工具绑定。"
            )
    await service.remove_endpoint(server)
    return {"server": server, "removed": True}


@router.post("/{server}/sync", summary="以管理员自己的连接更新共享工具目录")
async def sync(server: str, service: Connectors):
    _admin(service)
    catalog = await service.sync(server, current_user())
    return {"server": server, "tool_count": len(catalog.tools), "last_sync": catalog.last_sync}


@router.post("/preview", summary="按 Agent、个人凭据和问题预览候选工具，不调用 MCP")
async def preview(body: Preview, service: Connectors, services: ApplicationServicesDep):
    # 预览会读取 Agent 声明，管理员也不能查看别人创建的 Agent。
    user = selected_actor(body.user_id)
    if services.records:
        await services.records.get_user(user)
    result = {"items": [], "top_k": service.settings.connector_top_k}
    definition = None
    selector = None
    if body.agent_name:
        definition = services.agent.definition(body.agent_name, user_id=user)
        runtime = services.agent.require_agent(body.agent_name, user_id=user)
        if body.agent_name == KNOWLEDGE_AGENT:
            return {**result, "mode": "knowledge", "initial": []}
        selector = getattr(runtime, "tool_selector", None)
    # 草稿只替换可手选工具，专属库、授权记忆等只能来自已装配的运行时。
    registry = services.tool_registry
    if not registry:
        raise ServiceUnavailableError
    registered = {item.name: item for item in registry.describe()}
    bound = definition.tool_names if definition else []
    requested = body.tool_names if body.tool_names is not None else bound
    names = list(dict.fromkeys(requested))
    blocked, missing, permitted = [], [], []
    for name in names:
        meta = registered.get(name)
        if not meta:
            missing.append(name)
        elif meta.source_type == "mcp" and not service.allowed(user, name):
            blocked.append(name)
        else:
            permitted.append(name)
    tools = registry.resolve(permitted, agent_name=body.agent_name or "preview")
    if not definition and body.private_knowledge:
        library = services.agent.draft_library_tool()
        if library is None:
            raise CredentialError(503, "knowledge_unavailable", "专属知识库尚未就绪。")
        tools.append(library)
    catalog = {t.name: describe_tool(t.name, t.description) for t in tools}
    sizes = {t.name: schema_chars(t) for t in tools}
    if selector:
        for name, text in selector.available.items():
            if name not in bound and selector.allowed(user, name):
                catalog[name] = text
                sizes[name] = selector.sizes.get(name, 0)
    else:
        selector = ToolSelectorMiddleware(
            catalog,
            service.settings.connector_top_k,
            allowed=lambda *_: False,
            schema_budget=service.settings.tool_schema_chars,
        )
    plan = await asyncio.to_thread(selector.preview, body.query.strip(), catalog, sizes)
    return {**result, **plan, "mode": "discovery", "blocked": blocked, "missing": missing}
