"""供中间件、日志和 API 错误响应共用的请求级上下文。"""

from contextvars import ContextVar

request_id_context: ContextVar[str | None] = ContextVar("request_id", default=None)
