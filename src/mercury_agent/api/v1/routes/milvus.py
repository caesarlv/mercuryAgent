"""本机工作台的 Milvus 启停按钮，只接受同源的本地请求。"""

import asyncio
import logging
import subprocess
from typing import Literal

from fastapi import APIRouter, HTTPException, Request

from mercury_agent.api.dependencies import ApplicationServicesDep

router = APIRouter(prefix="/local/milvus", include_in_schema=False)
logger = logging.getLogger(__name__)
_LOCAL = {"127.0.0.1", "::1", "localhost"}


def _local(request: Request) -> bool:
    return bool(request.client and request.client.host in _LOCAL and request.url.hostname in _LOCAL)


@router.get("")
async def milvus_status(request: Request, services: ApplicationServicesDep) -> dict[str, str]:
    control = services.memory.local_milvus if services.memory else None
    if not control or not _local(request):
        return {"status": "unmanaged"}
    return {"status": await control.status()}


@router.post("/{action}")
async def change_milvus(
    action: Literal["start", "stop"], request: Request, services: ApplicationServicesDep
) -> dict[str, str]:
    if (
        not _local(request)
        or request.headers.get("origin") != f"{request.url.scheme}://{request.url.netloc}"
        or request.headers.get("x-mercury-control") != "milvus"
    ):
        raise HTTPException(403, "仅允许从本机工作台操作。")
    control = services.memory.local_milvus if services.memory else None
    if not control:
        raise HTTPException(404, "当前项目没有托管本机 Milvus。")
    try:
        result = await asyncio.shield(control.change(start=action == "start"))
    except (OSError, subprocess.SubprocessError) as exc:
        logger.exception("local_milvus_operation_failed")
        raise HTTPException(503, "操作没有完成，请检查本机服务状态后重试。") from exc
    if result == "busy":
        raise HTTPException(409, "正在处理记忆或切换服务，请稍后再试。")
    return {"status": result}
