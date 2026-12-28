"""随请求和异步任务传递身份，不在工具参数或模型提示里传递凭据。"""

from collections.abc import Collection
from contextlib import contextmanager
from contextvars import ContextVar

_identity: ContextVar[tuple[str | None, bool | None]] = ContextVar(
    "connector_identity", default=(None, None)
)


def authentication_enabled(settings) -> bool:
    return getattr(
        settings, "authentication_enabled", bool(getattr(settings, "connector_access_keys", {}))
    )


def active_member(settings, records, user_id: str) -> bool:
    """回调和后台任务没有请求身份，须检查停用状态和已撤销的清单账号。"""
    if records is None:
        return user_id in settings.connector_access_keys
    account = records.accounts.by_id(user_id)
    return bool(
        account
        and account["enabled"]
        and (not account["provisioned"] or user_id in settings.connector_access_keys)
    )


def current_user() -> str | None:
    return _identity.get()[0]


def is_admin(user_id: str | None, fallback_admins: Collection[str]) -> bool:
    """认证请求以本次查库结果为准；未启用身份验证的本地调用沿用配置。"""
    actor, admin = _identity.get()
    if not user_id or (actor is not None and actor != user_id):
        return False
    return user_id in fallback_admins if admin is None else admin


@contextmanager
def as_user(user_id: str, *, admin: bool | None = None):
    actor, current_admin = _identity.get()
    if admin is None and current_admin is not None:
        # 业务层会嵌套进入同一身份。换人必须重新验证，不能继承管理员或退回静态配置。
        admin = current_admin if user_id == actor else False
    token = _identity.set((user_id, admin))
    try:
        yield
    finally:
        _identity.reset(token)
