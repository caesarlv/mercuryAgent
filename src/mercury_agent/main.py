"""FastAPI 应用工厂和进程级资源生命周期管理。"""

import asyncio
import logging
import shutil
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from langchain.mcp import MCPAdapter
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from mercury_agent.api.error_handlers import register_error_handlers
from mercury_agent.api.router import router as api_router
from mercury_agent.application.local_data import LocalDataService
from mercury_agent.application.memory import MemoryService
from mercury_agent.application.services import ApplicationServices
from mercury_agent.application.skills import SkillManagementService, prepare_managed_skills
from mercury_agent.core.config import Settings
from mercury_agent.infra.local_milvus import LocalMilvus, is_local_milvus
from mercury_agent.infra.mcp import mcp_server_config
from mercury_agent.infra.memory import create_mem0_client
from mercury_agent.infra.runtime import _create_chat_model, build_application_services
from mercury_agent.infra.tos import TosSkillStorage
from mercury_agent.knowledge.config import Problem
from mercury_agent.knowledge.routes import problem_handler
from mercury_agent.knowledge.service import KnowledgeService
from mercury_agent.knowledge.vectors import KnowledgeVectors
from mercury_agent.middleware.request_id import RequestIdMiddleware
from mercury_agent.skill_definitions import SkillRegistry

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    services_override: ApplicationServices | None = None,
) -> FastAPI:
    """创建 FastAPI 应用；可注入服务，让接口测试不依赖真实模型密钥。"""
    app_settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        if services_override is not None:
            application.state.services = services_override
            logger.info("application_started", extra={"mode": "injected"})
            try:
                yield
            finally:
                application.state.services = None
            return

        database_path = Path(app_settings.sqlite_db_path).expanduser()
        if not database_path.is_absolute():
            database_path = Path.cwd() / database_path
        database_path.parent.mkdir(parents=True, exist_ok=True)
        local_data = LocalDataService(database_path)
        await local_data.initialize()

        project_root = Path(__file__).resolve().parents[2]
        skill_cache_root = database_path.parent / "skill-cache"
        skill_cache_root.mkdir(parents=True, exist_ok=True)
        shutil.copytree(project_root / "skills", skill_cache_root, dirs_exist_ok=True)
        skill_registry = SkillRegistry.load(
            project_root / "skill_definitions",
            skills_root=skill_cache_root,
        )
        tos_storage = TosSkillStorage(
            access_key=app_settings.tos_access_key,
            secret_key=app_settings.tos_secret_key,
            endpoint=app_settings.tos_endpoint,
            region=app_settings.tos_region,
            bucket=app_settings.tos_skill_bucket,
        )
        managed_skills = await local_data.list_managed_skills()
        if managed_skills:
            await prepare_managed_skills(
                records=local_data,
                storage=tos_storage,
                cache_root=skill_cache_root,
                registry=skill_registry,
            )
        persisted_skill_bindings = await local_data.list_agent_skill_binding_sets()

        filesystem_root = Path(app_settings.mcp_filesystem_root).expanduser()
        if not filesystem_root.is_absolute():
            filesystem_root = Path.cwd() / filesystem_root
        filesystem_root.mkdir(parents=True, exist_ok=True)

        knowledge: KnowledgeService | None = None
        memory_service: MemoryService | None = None
        try:
            if app_settings.memory_enabled:
                mem0_client = await asyncio.to_thread(create_mem0_client, app_settings)
                memory_service = MemoryService(
                    mem0_client,
                    user_id=app_settings.memory_user_id,
                    app_id=app_settings.memory_app_id,
                    search_top_k=app_settings.memory_search_top_k,
                    local_milvus=LocalMilvus()
                    if is_local_milvus(app_settings.memory_milvus_uri)
                    else None,
                )
                logger.info(
                    "Mem0 memory service initialized",
                    extra={"user_id": app_settings.memory_user_id},
                )

            async with AsyncSqliteSaver.from_conn_string(str(database_path)) as checkpointer:
                mcp_config = mcp_server_config(
                    filesystem_root,
                    app_settings.volcengine_search_api_key,
                )
                mcp_server_names = list(mcp_config["mcpServers"])
                logger.info("正在启动并连接 MCP 服务: %s", mcp_server_names)
                async with MCPAdapter(mcp_config) as mcp_adapter:
                    mcp_tools = await mcp_adapter.list_tools()
                    mcp_tool_names = [tool.name for tool in mcp_tools]
                    logger.info("MCP 工具发现完成: %s", mcp_tool_names)
                    application.state.services = build_application_services(
                        app_settings,
                        checkpointer,
                        mcp_tools=mcp_tools,
                        mcp_server_names=mcp_server_names,
                        memory_service=memory_service,
                        skills_root=skill_cache_root,
                        managed_skills=managed_skills,
                        skill_bindings=persisted_skill_bindings,
                        skill_registry=skill_registry,
                    )
                    knowledge = KnowledgeService(
                        database_path.parent / "knowledge.sqlite3",
                        KnowledgeVectors(app_settings),
                        _create_chat_model(app_settings, app_settings.openai_model),
                    )
                    await asyncio.to_thread(knowledge.start)
                    application.state.services.knowledge = knowledge
                    application.state.services.records = local_data
                    application.state.services.skills = SkillManagementService(
                        records=local_data,
                        storage=tos_storage,
                        registry=skill_registry,
                        cache_root=skill_cache_root,
                        agents=application.state.services.agent,
                    )
                    logger.info(
                        "application_started",
                        extra={
                            "mode": "configured",
                            "sqlite_db_path": str(database_path),
                            "mcp_filesystem_root": str(filesystem_root),
                            "mcp_servers": mcp_server_names,
                            "mcp_tool_names": mcp_tool_names,
                            "memory_enabled": memory_service is not None,
                        },
                    )
                    try:
                        yield
                    finally:
                        application.state.services = None
                        logger.info("application_stopped")
        finally:
            if knowledge is not None:
                await asyncio.to_thread(knowledge.close)
            if memory_service is not None:
                await memory_service.close()

    application = FastAPI(
        title="MercuryAgent Learning API",
        description="以清晰的 FastAPI 分层组织 LangChain 与 DeepAgents 学习示例。",
        version="0.1.0",
        lifespan=lifespan,
    )
    application.add_middleware(RequestIdMiddleware)
    application.include_router(api_router)
    register_error_handlers(application)
    application.add_exception_handler(Problem, problem_handler)
    return application


app = create_app()
