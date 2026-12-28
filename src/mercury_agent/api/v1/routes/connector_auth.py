"""用户连接器授权。客户端只能指定连接器名称，授权地址和凭据去向由服务配置。"""

import asyncio
import hashlib
import secrets
from urllib.parse import parse_qs, urlsplit

from fastapi import APIRouter, Request, Response

from mercury_agent.connectors.context import active_member, authentication_enabled, current_user
from mercury_agent.connectors.credentials import CredentialError

router = APIRouter()
_CREDENTIAL_SCHEMA = {
    "requestBody": {
        "required": True,
        "content": {
            "application/json": {
                "schema": {
                    "type": "object",
                    "required": ["token"],
                    "additionalProperties": False,
                    "properties": {
                        "token": {"type": "string", "format": "password", "writeOnly": True}
                    },
                }
            }
        },
    }
}


def _service(request: Request):
    service = getattr(request.app.state, "connectors", None)
    if not service or not authentication_enabled(service.settings):
        raise CredentialError(403, "auth_disabled", "请先配置连接器身份验证。")
    return service


async def _account(request: Request, server: str):
    service = _service(request)
    user = current_user()
    if not user or not await asyncio.to_thread(
        active_member, service.settings, getattr(service, "records", None), user
    ):
        raise CredentialError(401, "unauthorized", "请先登录。")
    if server not in service.remotes:
        raise CredentialError(404, "unknown_connector", "远程连接器不存在。")
    if getattr(service.remotes[server], "application", False):
        raise CredentialError(
            409, "application_auth", "应用 Key 由工作区管理员维护，无需个人绑定。"
        )
    if not getattr(service.remotes[server], "bearer", True):
        raise CredentialError(409, "public_endpoint", "公开服务无需个人授权。")
    return service, user, service.remotes[server]


def _cookie(state: str) -> tuple[str, str]:
    # 每次登录独立一枚，避免授权多个连接器时相互覆盖。
    digest = hashlib.sha256(state.encode()).hexdigest()
    return f"mercury_oauth_{digest[:24]}", digest


def _headers(response: Response):
    response.headers["Cache-Control"] = "no-store"
    response.headers["Referrer-Policy"] = "no-referrer"


@router.post("/{server}/oauth/start", summary="为当前用户生成授权链接，在同一浏览器中打开")
async def start(server: str, request: Request, response: Response):
    service, user, remote = await _account(request, server)
    if remote.oauth is None:
        raise CredentialError(409, "oauth_unavailable", "当前连接器未配置 OAuth。")
    redirect = urlsplit(remote.oauth.redirect_uri)
    expected_path = request.url.path.removesuffix(f"/{server}/oauth/start") + "/oauth/callback"
    if (redirect.scheme, redirect.netloc, redirect.path) != (
        request.url.scheme,
        request.url.netloc,
        expected_path,
    ):
        raise CredentialError(409, "redirect_mismatch", "请从已配置回调地址所在的站点发起授权。")
    url = service.vault.start(server, user, remote.oauth, audience=str(remote.url))
    state = parse_qs(urlsplit(url).query)["state"][0]
    key, value = _cookie(state)
    response.set_cookie(
        key,
        value,
        max_age=600,
        httponly=True,
        secure=redirect.scheme == "https",
        samesite="lax",
        path=redirect.path,
    )
    _headers(response)
    return {"url": url}


@router.get("/oauth/callback", summary="接收授权回调，验证浏览器与一次性授权请求")
async def callback(request: Request, response: Response):
    # OAuth 服务商以 GET 回调。避免 Uvicorn 输出完整的 code 及 state 到访问日志。
    params = request.query_params
    request.scope["query_string"] = b""
    service = _service(request)
    if "error" in params:
        raise CredentialError(400, "oauth_denied", "服务商未完成授权，请重新发起。")
    if (
        len(params.getlist("code")) != 1
        or len(params.getlist("state")) != 1
        or len(params.getlist("iss")) > 1
    ):
        raise CredentialError(400, "invalid_callback", "授权回调参数无效。")
    state = params["state"]
    key, expected = _cookie(state)
    if not secrets.compare_digest(request.cookies.get(key, "").encode(), expected.encode()):
        raise CredentialError(400, "invalid_browser", "请使用发起授权的浏览器完成回调。")

    def check_account(server: str, user_id: str):
        if not getattr(request.app.state, "enabled", True) or not active_member(
            service.settings, getattr(service, "records", None), user_id
        ):
            raise CredentialError(403, "unauthorized", "账号已不可用。")
        if service.oauth_configs[server].redirect_uri != str(request.url.replace(query="")):
            raise CredentialError(400, "redirect_mismatch", "回调地址与连接器配置不符。")

    server, user = await service.vault.callback(
        params["code"],
        state,
        service.oauth_configs,
        issuer=params.get("iss"),
        check_account=check_account,
        audiences={name: str(config.url) for name, config in service.remotes.items()},
    )
    await service.invalidate(server, user)
    response.delete_cookie(
        key,
        path=request.url.path,
        secure=request.url.scheme == "https",
        httponly=True,
        samesite="lax",
    )
    _headers(response)
    return {"server": server, "authorized": True}


@router.put(
    "/{server}/credential", summary="绑定个人 Bearer 令牌", openapi_extra=_CREDENTIAL_SCHEMA
)
async def credential(server: str, request: Request, response: Response):
    service, user, remote = await _account(request, server)
    if remote.oauth is not None:
        raise CredentialError(409, "oauth_required", "该连接器仅支持 OAuth 授权。")
    # 手动校验，防止 FastAPI 的 422 输出回显输入的敏感字段。
    try:
        data = await request.json()
    except (ValueError, RecursionError):
        data = None
    if not isinstance(data, dict) or set(data) != {"token"} or not isinstance(data["token"], str):
        raise CredentialError(422, "invalid_token", "仅接受单个字符串 token 字段。")
    for key in service.settings.connector_access_keys.values():
        if secrets.compare_digest(data["token"].encode(), key.get_secret_value().encode()):
            raise CredentialError(422, "invalid_token", "请提供外部服务令牌，勿使用本站登录密钥。")
    service.vault.put(server, user, data["token"], audience=str(remote.url))
    await service.invalidate(server, user)
    _headers(response)
    return {"server": server, "authorized": True}


@router.delete("/{server}/credential", summary="解绑当前用户的本地凭据，关闭关联连接")
async def revoke(server: str, request: Request, response: Response):
    service, user, _ = await _account(request, server)
    service.vault.revoke(server, user)
    await service.invalidate(server, user)
    _headers(response)
    return {"server": server, "authorized": False}
