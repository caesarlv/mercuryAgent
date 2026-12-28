"""Browser authentication runs before tenant dispatch. No credentials enter agent state."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import re
import secrets
import time
from collections import OrderedDict, deque

from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from mercury_agent.application.accounts import USERNAME, check_password, valid_password
from mercury_agent.core.errors import ResourceConflictError

logger = logging.getLogger(__name__)
PATH = "/api/v1/session"
WORKSPACES = PATH + "/workspaces"
REGISTER = PATH + "/register"
PASSWORD = PATH + "/password"
API = "/api/v1/"
TTL = 7 * 24 * 60 * 60
HEADERS = {"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"}


def _error(status: int, message: str = "", *, code: str | None = None) -> JSONResponse:
    default_code, default = {
        401: ("unauthorized", "登录已失效，请重新登录。"),
        403: ("cross_site", "请从当前工作台登录。"),
        405: ("method_not_allowed", "不支持此操作。"),
        409: ("username_taken", "该用户名已被占用，请换一个或直接登录。"),
        413: ("too_large", "请求内容过长。"),
        422: ("invalid_input", "请检查工作区、用户名和密码。"),
        429: ("too_many_requests", "尝试过于频繁，请稍后再试。"),
        503: ("session_unavailable", "暂时无法验证登录状态，请稍后重试。"),
    }[status]
    return JSONResponse(
        {"error": {"code": code or default_code, "message": message or default}},
        status,
        headers=HEADERS,
    )


def _binding(credential: str, digest: str) -> str:
    return hmac.new(credential.encode(), digest.encode(), "sha256").hexdigest()


def _digest(origin, token):
    return hashlib.sha256(f"{origin}\0{token}".encode()).hexdigest()


async def _credentials(request: Request):
    if (
        request.headers.get("content-type", "").partition(";")[0].strip().lower()
        != "application/json"
    ):
        return _error(422)
    raw = bytearray()
    async for block in request.stream():
        if len(raw) + len(block) > 4096:
            return _error(413)
        raw.extend(block)
    try:
        fields = json.loads(raw.decode("utf-8"))
        if not isinstance(fields, dict) or any(not isinstance(v, str) for v in fields.values()):
            return _error(422)
        for value in fields.values():
            value.encode("utf-8")
    except (UnicodeError, ValueError, RecursionError):
        return _error(422)
    return fields


class BrowserSessions:
    def __init__(self, app, workspaces):
        self.app = app
        self.children = workspaces
        # Limit concurrent memory-hard password operations on this single-process server.
        self._password_slots = asyncio.Semaphore(3)
        self._attempts = OrderedDict()

    @property
    def workspaces(self):
        return {
            w.state.connector_settings.workspace_id: w
            for w in self.children
            if getattr(w.state, "enabled", True)
        }

    def _admit(self, request, register):
        # The reverse proxy overwrites X-Forwarded-For. Only Uvicorn's resolved peer is used.
        key = (request.client.host if request.client else "", register)
        now = time.monotonic()
        hits = self._attempts.pop(key, deque())
        while hits and hits[0] < now - 60:
            hits.popleft()
        self._attempts[key] = hits
        if len(self._attempts) > 4096:
            self._attempts.popitem(last=False)
        if len(hits) >= (12 if register else 30):
            return False
        hits.append(now)
        return True

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not scope["path"].startswith(API):
            return await self.app(scope, receive, send)
        request = Request(scope, receive)
        path = scope["path"]
        endpoint = path in {PATH, WORKSPACES, REGISTER, PASSWORD}
        marker = request.headers.get("x-mercury-session", "")
        bearer = "authorization" in request.headers
        if not endpoint and (not marker or bearer or path == API + "connectors/oauth/callback"):
            return await self.app(scope, receive, send)

        origin = f"{request.url.scheme}://{request.url.netloc}"
        if (
            request.headers.get("origin", origin) != origin
            or request.headers.get("sec-fetch-site", "same-origin") != "same-origin"
        ):
            return await _error(403)(scope, receive, send)
        if path == WORKSPACES:
            if request.method != "GET":
                return await _error(405)(scope, receive, send)
            if marker != "browser" or bearer:
                return await _error(403)(scope, receive, send)
            data = [
                {
                    "id": k,
                    "name": w.state.connector_settings.workspace_name or "默认工作区",
                    **(
                        {}
                        if getattr(w.state, "registration_open", True)
                        else {"registration_open": False}
                    ),
                }
                for k, w in self.workspaces.items()
            ]
            return await JSONResponse({"workspaces": data}, headers=HEADERS)(scope, receive, send)
        if path in {REGISTER, PASSWORD} and request.method != "POST":
            return await _error(405)(scope, receive, send)
        signing_in = path in {PATH, REGISTER} and request.method == "POST"
        if signing_in and marker != "browser":
            return await _error(403)(scope, receive, send)
        if path in {REGISTER, PASSWORD} and bearer:
            return await _error(401)(scope, receive, send)
        # A browser shares cookies across ports. Bind both name and digest to the full origin.
        cookie = "mercury_" + hashlib.sha256(origin.encode()).hexdigest()[:16]
        try:
            args = (request, origin, cookie, marker)
            if signing_in or path == PASSWORD:
                if not self._admit(request, path == REGISTER):
                    return await _error(429)(scope, receive, send)
                fields = None if bearer else await _credentials(request)
                if isinstance(fields, Response):
                    return await fields(scope, receive, send)
                async with self._password_slots:
                    result = await asyncio.to_thread(self._check, *args, fields)
            else:
                result = await asyncio.to_thread(self._check, *args, None)
        except ResourceConflictError:
            result = _error(409)
        except Exception as exc:
            logger.error("session_store_unavailable type=%s", type(exc).__name__)
            result = _error(503)
        if isinstance(result, Response):
            return await result(scope, receive, send)
        tenant, actor, role = result
        await self.app(
            dict(scope, mercury_identity=(tenant, actor), mercury_role=role), receive, send
        )

    def _check(self, request, origin, cookie, marker, fields):
        token = request.cookies.get(cookie, "")
        tenant, sep, random_id = token.partition(".")
        workspace = self.workspaces.get(tenant)
        valid_format = sep and re.fullmatch(r"[A-Za-z0-9_-]{43}", random_id)
        previous = workspace.state.services.records if workspace and valid_format else None
        digest = _digest(origin, token)
        path = request.scope["path"]
        requested = request.headers.get("x-tenant-id")
        now = int(time.time())
        if path in {PATH, REGISTER} and request.method == "POST":
            if fields is None:
                auth = self._api_account(request, requested)
            else:
                auth = self._password_account(fields, requested, path == REGISTER)
            if isinstance(auth, Response):
                return auth
            target, account, credential = auth
            return self._issue(
                request,
                origin,
                cookie,
                target,
                account,
                credential,
                previous,
                digest,
            )

        restore = path == PATH and request.method == "GET"
        if path == PATH and request.method not in {"GET", "DELETE"}:
            return _error(405)
        if (
            not previous
            or "authorization" in request.headers
            or marker != ("browser" if restore else digest[:24])
            or (requested is not None and requested != tenant)
        ):
            return _error(401)
        settings = workspace.state.connector_settings
        row = previous.web_session(digest, now)
        if not row:
            return _error(401)
        user = row["user_id"]
        key = settings.connector_access_keys.get(user)
        credentials = [row["password_hash"], key.get_secret_value() if key else None]
        if (row["provisioned"] and not key) or not any(
            c and secrets.compare_digest(_binding(c, digest), row["key_binding"])
            for c in credentials
        ):
            previous.revoke_web_session(digest)
            return _error(401)
        if restore:
            return self._info(settings, row, digest, row["expires_at"])
        if path == PASSWORD:
            if set(fields) != {"current_password", "new_password"}:
                return _error(422)
            if not valid_password(fields["new_password"]):
                return _error(422, "新密码需为 8–128 个字符，不能全为空格。")
            if not row["password_hash"]:
                return _error(403, "此账号尚未设置登录密码，请在服务器上初始化。")
            if not check_password(fields["current_password"], row["password_hash"]):
                return _error(401, "原密码不正确。")
            if fields["current_password"] == fields["new_password"]:
                return _error(422, "新密码不能和原密码相同。")
            updated = previous.accounts.replace_password(row, fields["new_password"])
            if not updated:
                return _error(401)
            return self._issue(
                request,
                origin,
                cookie,
                workspace,
                updated,
                updated["password_hash"],
                previous,
                digest,
            )
        if path == PATH:
            previous.revoke_web_session(digest)
            response = Response(status_code=204, headers=HEADERS)
            response.delete_cookie(
                cookie,
                path=API,
                httponly=True,
                secure=request.url.scheme == "https",
                samesite="strict",
            )
            return response
        return tenant, user, row["role"]

    def _api_account(self, request, requested):
        # Compatibility for existing Bearer clients. No key is included in the web UI.
        scheme, _, supplied = request.headers.get("authorization", "").partition(" ")
        if scheme.lower() != "bearer" or not supplied:
            return _error(401)
        for target in self.workspaces.values():
            settings = target.state.connector_settings
            if requested is not None and requested != settings.workspace_id:
                continue
            for user, key in settings.connector_access_keys.items():
                if secrets.compare_digest(supplied.encode(), key.get_secret_value().encode()):
                    account = target.state.services.records.accounts.by_id(user)
                    if account and account["enabled"]:
                        return target, account, supplied
        return _error(401)

    def _password_account(self, fields, requested, register):
        if set(fields) not in ({"tenant", "username", "password"}, {"username", "password"}):
            return _error(422)
        tenant = fields.get("tenant")
        if tenant is None and len(self.workspaces) == 1:
            tenant = next(iter(self.workspaces))
        workspace = self.workspaces.get(tenant)
        if not workspace or (requested is not None and requested != tenant):
            return _error(422, "请选择有效的工作区。")
        username, password = fields["username"].strip(), fields["password"]
        if not username or len(username) > 128 or not 1 <= len(password) <= 128:
            return _error(422)
        store = workspace.state.services.records.accounts
        keys = workspace.state.connector_settings.connector_access_keys
        if register:
            if not getattr(workspace.state, "registration_open", True):
                return _error(403, "该工作区已暂停注册。")
            if not USERNAME.fullmatch(username):
                return _error(
                    422, "用户名须为 3–32 位，以字母或数字开头，可包含点、下划线和短横线。"
                )
            if not valid_password(password):
                return _error(422, "密码需为 8–128 个字符，不能全为空格。")
            if any(name.lower() == username.lower() for name in keys):
                return _error(409)
            store.register(username, password)
            # A registration is not a sign-in. Keep any existing browser session untouched.
            return JSONResponse(
                {
                    "status": "pending",
                    "tenant": tenant,
                    "tenant_name": workspace.state.connector_settings.workspace_name
                    or "默认工作区",
                    "username": username,
                },
                status_code=202,
                headers=HEADERS,
            )
        account = store.by_username(username)
        if not check_password(password, account["password_hash"] if account else None):
            return _error(401, "工作区、用户名或密码不正确。")
        if account["registration_status"] == "pending":
            return _error(
                403, "注册申请正在等待管理员审核，通过后即可登录。", code="registration_pending"
            )
        if account["registration_status"] == "rejected":
            return _error(
                403,
                "注册申请未通过。如需重新审核，请联系工作区管理员。",
                code="registration_rejected",
            )
        if not account["enabled"] or (account["provisioned"] and account["user_id"] not in keys):
            return _error(401, "工作区、用户名或密码不正确。")
        return workspace, account, account["password_hash"]

    def _issue(
        self,
        request,
        origin,
        cookie,
        workspace,
        account,
        credential,
        previous,
        old_digest,
    ):
        settings = workspace.state.connector_settings
        records = workspace.state.services.records
        now = int(time.time())
        secret = settings.workspace_id + "." + secrets.token_urlsafe(32)
        digest = _digest(origin, secret)
        if not records.issue_web_session(
            account["user_id"],
            digest,
            _binding(credential, digest),
            now,
            now + TTL,
            replace=old_digest if previous is records else None,
        ):
            return _error(401)
        if previous and previous is not records:
            previous.revoke_web_session(old_digest)
        response = self._info(settings, account, digest, now + TTL)
        response.set_cookie(
            cookie,
            secret,
            max_age=TTL,
            path=API,
            httponly=True,
            secure=request.url.scheme == "https",
            samesite="strict",
        )
        return response

    @staticmethod
    def _info(settings, account, digest, expires_at):
        return JSONResponse(
            {
                "actor": account["user_id"],
                "username": account["username"],
                "role": account["role"],
                "password_enabled": bool(account["password_hash"]),
                "tenant": settings.workspace_id,
                "tenant_name": settings.workspace_name,
                "session_id": digest[:24],
                "expires_at": expires_at,
            },
            headers=HEADERS,
        )
