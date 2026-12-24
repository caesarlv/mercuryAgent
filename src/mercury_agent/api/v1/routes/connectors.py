"""目录、同步、管理授权和检索预览。没有允许任意远程 URL、命令或直接执行的入口。"""

from typing import Annotated

from fastapi import APIRouter, Depends, Request, Response
from pydantic import BaseModel, ConfigDict, Field

from mercury_agent.api.dependencies import ApplicationServicesDep
from mercury_agent.api.identity import selected_actor
from mercury_agent.api.v1.routes.connector_auth import router as auth_router
from mercury_agent.connectors.context import current_user
from mercury_agent.connectors.credentials import CredentialError
from mercury_agent.connectors.feishu import OWNER
from mercury_agent.connectors.feishu_catalog import tool_details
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


class Grant(BaseModel):
    model_config = ConfigDict(extra="forbid")
    user_id: str = Field(min_length=1, max_length=128)
    enabled: bool
    read_only: bool = False
    actions: list[str] | None = Field(default=None, max_length=100)


class FeishuAuthorization(BaseModel):
    incremental: bool = False
    replace_pending: bool = False
    model_config = ConfigDict(extra="forbid")
    actions: list[str] = Field(min_length=1, max_length=100)


class Preview(BaseModel):
    model_config = ConfigDict(extra="forbid")
    agent_name: str
    query: str = Field(min_length=1, max_length=4096)
    user_id: str | None = None


def _admin(service: ConnectorService):
    if current_user() not in service.settings.connector_admins:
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


@router.get("", summary="列出连接器、用户授权、池状态与最近 50 次调用")
async def overview(
    service: Connectors,
    services: ApplicationServicesDep,
    user_id: str | None = None,
) -> dict:
    user = await _target(service, services, user_id)
    admin = current_user() in service.settings.connector_admins
    items = []
    if service.granted("feishu", user) and current_user() == user:
        await service.feishu.refresh(user)
    for server, catalog in service.registry.catalogs.items():
        remote = service.remotes.get(server)
        granted = service.granted(server, user)
        if not admin and not granted:
            continue
        extra = {}
        if server == "feishu":
            owner = user == OWNER and user == current_user()
            binding = service.feishu
            extra = {
                "transport": "cli",
                "auth": "cli",
                "owner": owner,
                "cli_status": binding.state if owner else "unchecked",
                "available_tools": [
                    t.name for t in catalog.tools if owner and service.allowed(user, t.name)
                ],
            }
            if owner:
                ready = granted and binding.state == "ready" and binding.status
                details = tool_details(
                    binding.status.scopes if ready else frozenset(),
                    binding.app_scopes if ready else None,
                )
                extra.update(
                    tool_details=details,
                    actions=[t["name"] for t in details],
                    action_count=len(details),
                    selected_actions=sorted(f"feishu_{n}" for n in binding.selected),
                    available_actions=sorted(f"feishu_{n}" for n in binding.available(user)),
                    app_scopes_checked=bool(ready and binding.app_scopes is not None),
                )
        if server == "weather":
            extra["read_only"] = (server, user) in service.registry.read_only
            extra["available_tools"] = [
                t.name for t in catalog.tools if service.allowed(user, t.name)
            ]
        items.append(
            {
                "name": server,
                "transport": "http" if remote else "stdio",
                "auth": ("oauth" if remote.oauth else "bearer") if remote else "service",
                "granted": granted,
                "authorized": service.authorized(server, user),
                "source": catalog.source,
                "last_sync": catalog.last_sync,
                "last_error": catalog.last_error,
                "tool_count": len(catalog.tools),
                "tools": [spec.name for spec in catalog.tools],
                **extra,
            }
        )
    return {
        "actor": current_user(),
        "user_id": user,
        "admin": admin,
        "authenticated": bool(service.settings.connector_access_keys),
        "items": items,
        "pool": service.pool.stats(),
        "calls": service.registry.recent(user),
    }


@router.put("/{server}/grant", summary="管理员授予或撤销用户的连接器使用权")
async def grant(server: str, body: Grant, service: Connectors, services: ApplicationServicesDep):
    _admin(service)
    user = await _target(service, services, body.user_id)
    if server == "feishu" and user != current_user():
        raise CredentialError(403, "connector_forbidden", "仅允许本机账号管理自己的飞书授权。")
    await service.set_grant(
        server, user, body.enabled, read_only=body.read_only, actions=body.actions
    )
    return {"server": server, "user_id": user, "granted": body.enabled}


def _feishu_owner(service: Connectors, request: Request, response: Response):
    _admin(service)
    if current_user() != OWNER:
        raise CredentialError(403, "connector_forbidden", "只能管理本机账号的飞书登录。")
    # 登录会更新本机 CLI 的登录态，仅接受同源页面或本地客户端。
    origin = request.headers.get("origin")
    if (origin and origin != f"{request.url.scheme}://{request.url.netloc}") or request.headers.get(
        "sec-fetch-site"
    ) in {"same-site", "cross-site"}:
        raise CredentialError(403, "cross_site", "请从当前工作台发起授权。")
    response.headers["Cache-Control"] = "no-store"
    response.headers["Referrer-Policy"] = "no-referrer"
    return service.feishu


@router.post("/feishu/authorize", summary="按选择的操作申请飞书个人授权")
async def authorize_feishu(
    body: FeishuAuthorization, service: Connectors, request: Request, response: Response
):
    return await _feishu_owner(service, request, response).start_login(
        body.actions, incremental=body.incremental, replace_pending=body.replace_pending
    )


@router.post("/feishu/authorize/check", summary="检查飞书授权结果并复核账号")
async def check_feishu(service: Connectors, request: Request, response: Response):
    binding = _feishu_owner(service, request, response)
    return {"state": await binding.check_login(request.headers.get("X-Feishu-Attempt"))}


@router.post("/feishu/authorize/cancel", summary="取消待确认的飞书个人授权")
async def cancel_feishu(service: Connectors, request: Request, response: Response):
    binding = _feishu_owner(service, request, response)
    await binding.cancel_login(request.headers.get("X-Feishu-Attempt"))
    return {"state": "cancelled"}


@router.post("/{server}/sync", summary="以管理员自己的连接更新共享工具目录")
async def sync(server: str, service: Connectors):
    _admin(service)
    catalog = await service.sync(server, current_user())
    return {"server": server, "tool_count": len(catalog.tools), "last_sync": catalog.last_sync}


@router.post("/preview", summary="按 Agent、用户权限和问题预览候选工具，不调用 MCP")
async def preview(body: Preview, service: Connectors, services: ApplicationServicesDep):
    # 预览会读取 Agent 声明，不能用管理员的代授权权限查看别人创建的 Agent。
    user = selected_actor(body.user_id)
    if services.records:
        await services.records.get_user(user)
    definition = services.agent.definition(body.agent_name, user_id=user)
    hits = await service.preview(user, definition.tool_names, body.query)
    return {"items": hits, "top_k": service.settings.connector_top_k}
