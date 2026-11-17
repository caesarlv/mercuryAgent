"""将应用错误转换为统一且不泄露内部细节的 HTTP 响应。"""

import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from mercury_agent.core.errors import ApplicationError
from mercury_agent.core.request_context import request_id_context

logger = logging.getLogger(__name__)


async def application_error_handler(request: Request, exc: ApplicationError) -> JSONResponse:
    request_id = request_id_context.get()
    logger.warning(
        "application_request_failed",
        extra={"request_id": request_id, "error_code": exc.code, "path": request.url.path},
    )
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {"code": exc.code, "message": exc.message},
            "request_id": request_id,
        },
    )


async def unexpected_error_handler(request: Request, exc: Exception) -> JSONResponse:
    request_id = request_id_context.get()
    logger.exception(
        "unhandled_request_error",
        extra={"request_id": request_id, "path": request.url.path},
    )
    return JSONResponse(
        status_code=500,
        content={
            "error": {"code": "internal_error", "message": "An internal error occurred."},
            "request_id": request_id,
        },
    )


def register_error_handlers(app: FastAPI) -> None:
    """在同一处注册业务错误处理器和兜底错误处理器。"""
    app.add_exception_handler(ApplicationError, application_error_handler)
    app.add_exception_handler(Exception, unexpected_error_handler)
