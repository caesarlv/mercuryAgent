"""HTTP 总路由，负责汇总健康检查和各版本 API。"""

from fastapi import APIRouter

from mercury_agent.api.v1.router import router as v1_router
from mercury_agent.api.v1.routes.health import router as health_router
from mercury_agent.api.web import router as web_router

router = APIRouter()
router.include_router(web_router)
router.include_router(health_router)
router.include_router(v1_router)
