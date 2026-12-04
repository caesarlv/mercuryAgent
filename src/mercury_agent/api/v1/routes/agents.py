"""列出服务启动时已装配的 Agent。"""

from fastapi import APIRouter

from mercury_agent.agent_definitions import DEFAULT_AGENT_NAME
from mercury_agent.api.dependencies import ApplicationServicesDep
from mercury_agent.api.v1.schemas import AgentCatalogResponse, AgentDefinitionView

router = APIRouter(prefix="/agents", tags=["agents"])


@router.get("", response_model=AgentCatalogResponse, summary="列出可用 Agent")
async def list_agents(services: ApplicationServicesDep) -> AgentCatalogResponse:
    """供 H5 对话页读取 Agent 选择列表。"""
    return AgentCatalogResponse(
        agents=list(services.agent.list_agents()),
        default_agent=DEFAULT_AGENT_NAME,
        definitions=[
            AgentDefinitionView.model_validate(definition.model_dump())
            for definition in services.agent.describe_agents()
        ],
    )
