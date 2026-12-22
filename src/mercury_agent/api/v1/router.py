"""第一版 API 路由组装。"""

from fastapi import APIRouter

from mercury_agent.api.v1.routes.agent import router as agent_router
from mercury_agent.api.v1.routes.agents import router as agents_router
from mercury_agent.api.v1.routes.llm import router as llm_router
from mercury_agent.api.v1.routes.memories import router as memories_router
from mercury_agent.api.v1.routes.milvus import router as milvus_router
from mercury_agent.api.v1.routes.records import router as records_router
from mercury_agent.api.v1.routes.skills import router as skills_router
from mercury_agent.api.v1.routes.tools import router as tools_router
from mercury_agent.knowledge.routes import router as knowledge_router

router = APIRouter(prefix="/api/v1")
router.include_router(agents_router)
router.include_router(llm_router)
router.include_router(agent_router)
router.include_router(tools_router)
router.include_router(memories_router)
router.include_router(milvus_router)
router.include_router(knowledge_router)
router.include_router(records_router)
router.include_router(skills_router)
