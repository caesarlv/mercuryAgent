"""第一版 API 路由组装。"""

from fastapi import APIRouter, Depends

from mercury_agent.api.identity import identify_actor
from mercury_agent.api.v1.routes.agent import router as agent_router
from mercury_agent.api.v1.routes.agents import router as agents_router
from mercury_agent.api.v1.routes.connectors import router as connectors_router
from mercury_agent.api.v1.routes.files import router as files_router
from mercury_agent.api.v1.routes.llm import router as llm_router
from mercury_agent.api.v1.routes.management import router as management_router
from mercury_agent.api.v1.routes.memories import router as memories_router
from mercury_agent.api.v1.routes.milvus import router as milvus_router
from mercury_agent.api.v1.routes.records import router as records_router
from mercury_agent.api.v1.routes.skills import router as skills_router
from mercury_agent.api.v1.routes.tools import router as tools_router
from mercury_agent.knowledge.routes import router as knowledge_router

router = APIRouter(prefix="/api/v1", dependencies=[Depends(identify_actor)])
router.include_router(management_router)
router.include_router(connectors_router)
router.include_router(agents_router)
router.include_router(llm_router)
router.include_router(agent_router)
router.include_router(files_router)
router.include_router(tools_router)
router.include_router(memories_router)
router.include_router(milvus_router)
router.include_router(knowledge_router)
router.include_router(records_router)
router.include_router(skills_router)
