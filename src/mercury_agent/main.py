"""FastAPI 应用工厂和进程级资源生命周期管理。"""

import asyncio
import logging
import shutil
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from mercury_agent.api.error_handlers import register_error_handlers
from mercury_agent.api.identity import credential_error
from mercury_agent.api.router import router as api_router
from mercury_agent.application.local_data import LocalDataService
from mercury_agent.application.memory import MemoryService
from mercury_agent.application.memory_worker import MemoryWorker
from mercury_agent.application.services import ApplicationServices
from mercury_agent.application.skills import SkillManagementService, prepare_managed_skills
from mercury_agent.connectors.credentials import CredentialError
from mercury_agent.connectors.service import ConnectorService
from mercury_agent.core.config import Settings
from mercury_agent.infra.local_milvus import LocalMilvus, is_local_milvus
from mercury_agent.infra.mcp import mcp_server_config
from mercury_agent.infra.memory import create_mem0_client, milvus_catalog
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
                    min_score=app_settings.memory_min_score,
                    recall_timeout=app_settings.memory_recall_timeout,
                    records=local_data,
                    catalog=lambda user: milvus_catalog(mem0_client, user),
                    local_milvus=LocalMilvus()
                    if is_local_milvus(app_settings.memory_milvus_uri)
                    else None,
                )
                logger.info("memory_service_initialized")

            async with AsyncSqliteSaver.from_conn_string(str(database_path)) as checkpointer:
                mcp_config = mcp_server_config(
                    filesystem_root,
                    app_settings.volcengine_search_api_key,
                )
                vectors = KnowledgeVectors(app_settings)
                # 启动只装配目录和代理，连接在真正调用或管理员同步时创建。
                async with ConnectorService(
                    app_settings,
                    database_path.with_suffix(".connectors.sqlite3"),
                    mcp_config["mcpServers"],
                    embed=vectors.embed_tool,
                ) as connectors:
                    application.state.connectors = connectors
                    knowledge = KnowledgeService(
                        database_path.parent / "knowledge.sqlite3",
                        vectors,
                        _create_chat_model(app_settings, app_settings.openai_model),
                    )
                    await asyncio.to_thread(knowledge.start)
                    application.state.services = build_application_services(
                        app_settings,
                        checkpointer,
                        knowledge=knowledge,
                        records=local_data,
                        connectors=connectors,
                        memory_service=memory_service,
                        skills_root=skill_cache_root,
                        managed_skills=managed_skills,
                        skill_bindings=persisted_skill_bindings,
                        skill_registry=skill_registry,
                    )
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
                            "mcp_servers": list(connectors.registry.catalogs),
                            "mcp_tool_count": len(connectors.registry.tools),
                            "memory_enabled": memory_service is not None,
                        },
                    )
                    if memory_service:
                        memory_service.worker = MemoryWorker(
                            memory_service,
                            _create_chat_model(
                                app_settings,
                                app_settings.memory_llm_model or app_settings.openai_model,
                            ),
                            app_settings.memory_dream_interval_seconds,
                            auto_capture=app_settings.memory_auto_capture_enabled,
                            idle_seconds=app_settings.memory_session_idle_seconds,
                            max_turns=app_settings.memory_session_max_turns,
                            can_write=application.state.services.agent.can_write_memory,
                        )
                        await memory_service.worker.start()
                    try:
                        yield
                    finally:
                        application.state.connectors = None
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
    application.state.require_api_key = bool(app_settings.connector_access_keys)
    application.state.connector_settings = app_settings
    application.add_middleware(RequestIdMiddleware)
    application.include_router(api_router)
    register_error_handlers(application)
    application.add_exception_handler(Problem, problem_handler)
    application.add_exception_handler(CredentialError, credential_error)
    return application


app = create_app()
