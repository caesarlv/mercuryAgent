"""随请求和异步任务传递身份，不在工具参数或模型提示里传递凭据。"""

from contextlib import contextmanager
from contextvars import ContextVar

_user: ContextVar[str | None] = ContextVar("connector_user", default=None)


def current_user() -> str | None:
    return _user.get()


@contextmanager
def as_user(user_id: str):
    token = _user.set(user_id)
    try:
        yield
    finally:
        _user.reset(token)
