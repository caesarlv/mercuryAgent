"""可选的本地 API 身份。令牌只在 HTTP 边界比较，图中只传用户 ID。"""

import asyncio
from collections.abc import AsyncIterator
from secrets import compare_digest
from typing import Annotated

from fastapi import Depends, Request
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from mercury_agent.connectors.context import as_user, current_user
from mercury_agent.connectors.credentials import CredentialError
from mercury_agent.core.request_context import request_id_context

bearer = HTTPBearer(auto_error=False, description="配置 CONNECTOR_ACCESS_KEYS 后使用本地账户密钥")


def require_actor(user_id: str):
    if current_user() and current_user() != user_id:
        raise CredentialError(403, "identity_mismatch", "用户 ID 与登录身份不一致。")


def selected_actor(user_id: str | None = None) -> str:
    """未传用户时取已登录账号，未启用密钥的本地请求回退到默认用户。"""
    if user_id is not None:
        require_actor(user_id)
        if not user_id.strip():
            raise CredentialError(422, "invalid_user", "用户 ID 不能为空。")
        return user_id
    return current_user() or "local-user"


async def credential_error(request: Request, exc: CredentialError) -> JSONResponse:
    return JSONResponse(
        {
            "error": {"code": exc.code, "message": exc.message},
            "request_id": request_id_context.get(),
        },
        status_code=exc.status,
        headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"},
    )


async def identify_actor(
    request: Request,
    auth: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> AsyncIterator[None]:
    """请求级依赖一直保留到 SSE 结束。OAuth 回调另由一次性 state 认证。"""
    path = request.url.path.removeprefix(request.scope.get("root_path", ""))
    if path == "/api/v1/connectors/oauth/callback":
        yield
        return
    settings = getattr(request.app.state, "connector_settings", None)
    keys = settings.connector_access_keys if settings else {}
    connectors = path.startswith("/api/v1/connectors")
    personal = path.startswith(("/api/v1/agent/", "/api/v1/memories", "/api/v1/files"))
    if (connectors or personal) and request.headers.get("sec-fetch-site") == "cross-site":
        raise CredentialError(403, "cross_site", "请从当前工作台访问 Agent 和连接器。")
    if not getattr(settings, "authentication_enabled", bool(keys)):
        # 保持本地多用户演示体验，不能据此导入任何远程私人凭据。
        # actor_id 是操作者，user_id 是管理员查看调用记录时指定的账号。
        # 旧版预览请求只传了 body.user_id，与对话接口保持一致。
        if connectors and (
            path != "/api/v1/connectors/preview" or "actor_id" in request.query_params
        ):
            actor = selected_actor(request.query_params.get("actor_id"))
            services = getattr(request.app.state, "services", None)
            if services and services.records:
                await services.records.get_user(actor)
            with as_user(actor):
                yield
        else:
            yield
        return

    token = auth.credentials if auth else ""
    actor = next(
        (
            user
            for user, key in keys.items()
            if compare_digest(token.encode(), key.get_secret_value().encode())
        ),
        None,
    )
    web_identity = request.scope.get("mercury_identity")
    if web_identity and "authorization" not in request.headers:
        workspace, member = web_identity
        if workspace == settings.workspace_id:
            actor = member
    if not actor:
        raise CredentialError(401, "unauthorized", "请先登录。")
    services = getattr(request.app.state, "services", None)
    if web_identity:
        role = request.scope["mercury_role"]
    else:
        if services and services.records:
            await services.records.get_user(actor)
        accounts = getattr(request.app.state, "account_store", None)
        if accounts is not None:
            record = await asyncio.to_thread(accounts.by_id, actor)
            if not record or not record["enabled"]:
                raise CredentialError(401, "unauthorized", "请先登录。")
            role = record["role"]
        else:
            # Embedders that mount just the API router provide their own bearer identities.
            role = "admin" if actor in settings.connector_admins else "user"
    request.state.role = role
    admin = role in {"admin", "super_admin"}
    with as_user(actor, admin=admin):
        if getattr(settings, "workspace_id", ""):
            if path.startswith("/api/v1/users") and request.method in {"POST", "DELETE"}:
                raise CredentialError(
                    403,
                    "provisioned_members",
                    "请使用注册页面创建账号，账号删除由数据库管理员处理。",
                )
            if request.headers.get("sec-fetch-site") == "cross-site":
                raise CredentialError(403, "cross_site", "请从当前工作台访问。")
        group = path.removeprefix("/api/v1/").split("/", 1)[0]
        if connectors:
            selected_actor(request.query_params.get("actor_id"))
        if group in {"agents", "skills", "memories"}:
            selected_actor(request.query_params.get("user_id"))
        if group in {"knowledge", "conversations", "messages"}:
            if group == "knowledge" or request.method in {"GET", "DELETE"}:
                require_actor(request.query_params.get("user_id", "local-user"))
        if not admin:
            if group == "users" and "user_id" in request.path_params:
                require_actor(request.path_params["user_id"])
            if (
                (group == "local" and request.method != "GET")
                or (group == "users" and request.method != "GET")
                or (group == "skills" and request.method == "POST")
            ):
                raise CredentialError(403, "admin_required", "该操作需要管理员身份。")
        yield
