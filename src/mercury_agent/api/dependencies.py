"""FastAPI 应用服务依赖。"""

import asyncio
from typing import Annotated

from fastapi import Depends, HTTPException, Request

from mercury_agent.agent_definitions import DEFAULT_AGENT_NAME
from mercury_agent.application.research import AGENT_NAME as SEARCH_AGENT
from mercury_agent.application.services import ApplicationServices
from mercury_agent.core.errors import ServiceUnavailableError


def get_application_services(request: Request) -> ApplicationServices:
    """从应用生命周期中取得进程级服务容器。"""
    services = getattr(request.app.state, "services", None)
    if services is None:
        raise ServiceUnavailableError
    return services


ApplicationServicesDep = Annotated[ApplicationServices, Depends(get_application_services)]


def default_agent_name(request: Request) -> str:
    settings = getattr(request.app.state, "connector_settings", None)
    return SEARCH_AGENT if getattr(settings, "workspace_id", "") else DEFAULT_AGENT_NAME


async def while_connected(request: Request, coroutine):
    """客户端离开后中断尚未完成的模型调用，不再发起后续补检。"""
    task = asyncio.create_task(coroutine)
    try:
        while not task.done():
            await asyncio.wait({task}, timeout=0.4)
            if await request.is_disconnected():
                raise HTTPException(499, "客户端已断开。")
        return task.result()
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
