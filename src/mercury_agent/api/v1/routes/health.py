"""服务存活和就绪检查接口。"""

from fastapi import APIRouter, Request, status
from fastapi.responses import JSONResponse

router = APIRouter(prefix="/health", tags=["health"])


@router.get("", summary="存活检查")
async def liveness() -> dict[str, str]:
    """确认 HTTP 服务进程存活，不检查模型或数据库等外部资源。"""
    return {"status": "ok"}


@router.get("/ready", summary="就绪检查")
async def readiness(request: Request) -> JSONResponse:
    """确认应用服务是否已在启动阶段完成初始化。"""
    ready = getattr(request.app.state, "services", None) is not None
    code = status.HTTP_200_OK if ready else status.HTTP_503_SERVICE_UNAVAILABLE
    return JSONResponse(status_code=code, content={"status": "ready" if ready else "not_ready"})
