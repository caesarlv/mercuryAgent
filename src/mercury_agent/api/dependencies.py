"""FastAPI 应用服务依赖。"""

from typing import Annotated

from fastapi import Depends, Request

from mercury_agent.application.services import ApplicationServices
from mercury_agent.core.errors import ServiceUnavailableError


def get_application_services(request: Request) -> ApplicationServices:
    """从应用生命周期中取得进程级服务容器。"""
    services = getattr(request.app.state, "services", None)
    if services is None:
        raise ServiceUnavailableError
    return services


ApplicationServicesDep = Annotated[ApplicationServices, Depends(get_application_services)]
