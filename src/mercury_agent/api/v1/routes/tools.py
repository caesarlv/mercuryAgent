"""查看当前注册的 Python、CLI 和 MCP 工具目录。"""

from fastapi import APIRouter, Request

from mercury_agent.api.dependencies import ApplicationServicesDep
from mercury_agent.api.identity import selected_actor
from mercury_agent.api.v1.schemas import ToolCatalogItem
from mercury_agent.core.errors import ServiceUnavailableError

router = APIRouter(prefix="/tools", tags=["tools"])


@router.get(
    "",
    response_model=list[ToolCatalogItem],
    summary="查看已注册工具及其输入参数",
    description=(
        "返回当前已登记的 Python/MCP/CLI 工具目录。"
        "某个工具已注册不代表每个 Agent 都获准使用；各 Agent 的授权清单见其 TOML 定义。"
    ),
)
async def list_tools(
    services: ApplicationServicesDep, request: Request, user_id: str | None = None
) -> list[ToolCatalogItem]:
    """提供工具说明和 JSON Schema，便于在 Swagger 中检查注册结果。"""
    if services.tool_registry is None:
        raise ServiceUnavailableError

    service = getattr(request.app.state, "connectors", None)
    user = selected_actor(user_id)
    restrict = service and user not in service.settings.connector_admins
    if restrict and service.granted("feishu", user):
        await service.feishu.refresh(user)
    return [
        ToolCatalogItem(
            name=item.name,
            source_type=item.source_type,
            source_name=item.source_name,
            upstream_name=item.upstream_name,
            description=item.description,
            parameters=item.parameters,
        )
        for item in services.tool_registry.describe()
        if not restrict or item.source_type == "python" or service.allowed(user, item.name)
    ]
