"""FastAPI 应用工厂和进程级资源生命周期管理。"""

import asyncio
import logging
import os
import shutil
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI

from mercury_agent.api.error_handlers import register_error_handlers
from mercury_agent.api.identity import credential_error
from mercury_agent.api.router import router as api_router
from mercury_agent.api.web_sessions import BrowserSessions
from mercury_agent.application.local_data import LocalDataService
from mercury_agent.application.memory import MemoryService
from mercury_agent.application.memory_worker import MemoryWorker
from mercury_agent.application.services import ApplicationServices
from mercury_agent.application.skills import SkillManagementService, prepare_managed_skills
from mercury_agent.connectors.credentials import CredentialError
from mercury_agent.connectors.service import ConnectorService
from mercury_agent.core.config import Settings
from mercury_agent.core.errors import GraphUnavailableError
from mercury_agent.infra.bailian import BailianReranker
from mercury_agent.infra.local_milvus import LocalMilvus, is_local_milvus
from mercury_agent.infra.local_stores import prepare_local_stores
from mercury_agent.infra.mcp import mcp_server_config
from mercury_agent.infra.memory import create_mem0_client, milvus_catalog
from mercury_agent.infra.memory_log import start_memory_log, stop_memory_log
from mercury_agent.infra.runtime import (
    _create_chat_model,
    build_application_services,
    create_context_summary_model,
    create_memory_model,
)
from mercury_agent.infra.sql_store import MySQLDatabase, database_for
from mercury_agent.infra.tos import TosSkillStorage
from mercury_agent.knowledge import graph_log
from mercury_agent.knowledge.config import Problem
from mercury_agent.knowledge.graphiti_graph import GraphitiGraph
from mercury_agent.knowledge.routes import problem_handler
from mercury_agent.knowledge.service import KnowledgeService
from mercury_agent.knowledge.vectors import KnowledgeVectors
from mercury_agent.middleware.request_id import RequestIdMiddleware
from mercury_agent.skill_definitions import SkillRegistry

logger = logging.getLogger(__name__)


def _checkpoints(database):
    if isinstance(database, MySQLDatabase):
        from mercury_agent.infra.mysql_checkpoint import mysql_checkpointer

        return mysql_checkpointer(database)
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    return AsyncSqliteSaver.from_conn_string(str(database))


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

        def workspace_enabled():
            return getattr(application.state, "enabled", True)

        # Settings 已按项目路径加载 .env。避免 pymilvus 再把密钥复制到全局环境及子进程。
        os.environ.setdefault("PYTHON_DOTENV_DISABLED", "1")
        if not app_settings.workspace_id:
            await prepare_local_stores(app_settings)
        database = database_for(app_settings)
        root = app_settings.runtime_root
        root.mkdir(parents=True, exist_ok=True)
        mysql = isinstance(database, MySQLDatabase)
        local_data = LocalDataService(database)
        await local_data.initialize()
        application.state.account_store = local_data.accounts
        if app_settings.workspace_id:
            from mercury_agent.tenancy import seed

            seed(app_settings)
            await asyncio.to_thread(local_data.provision, app_settings.connector_access_keys)

        if app_settings.connector_access_keys:
            await asyncio.to_thread(
                local_data.accounts.provision,
                app_settings.connector_access_keys,
                app_settings.connector_admins,
            )

        project_root = Path(__file__).resolve().parents[2]
        skill_cache_root = root / "skill-cache"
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
        memory_log = None
        graph_handler = None
        graph: GraphitiGraph | None = None
        try:
            if app_settings.memory_enabled:
                if not app_settings.workspace_id:
                    memory_log = start_memory_log(root / "logs")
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
                    if not app_settings.workspace_id
                    and app_settings.app_env == "dev"
                    and is_local_milvus(app_settings.memory_milvus_uri)
                    else None,
                )
                logger.info("memory_service_initialized")

            async with _checkpoints(database) as checkpointer:
                mcp_config = mcp_server_config(
                    filesystem_root,
                    app_settings.volcengine_search_api_key,
                    base_url=app_settings.mcp_http_base_url,
                    token=app_settings.mcp_http_token,
                )
                vectors = KnowledgeVectors(app_settings)
                reranker = BailianReranker(app_settings)
                if app_settings.graph_enabled:
                    if not app_settings.workspace_id:
                        graph_handler = graph_log.start(root / "logs")
                    try:
                        with graph_log.stage(
                            "graph.init",
                            model=app_settings.graph_extraction_model or app_settings.openai_model,
                            embedding=app_settings.memory_embedder_model,
                            episode_timeout_s=app_settings.graph_episode_timeout_seconds,
                            model_timeout_s=app_settings.graph_model_timeout_seconds,
                        ):
                            # Neo4jDriver 构造时会向当前事件循环提交建索引任务。
                            # 在线程池构造，确保首次连接仅由 Graphiti 专用循环建立。
                            graph = await asyncio.to_thread(
                                GraphitiGraph, app_settings, vectors, reranker
                            )
                            await asyncio.to_thread(graph.verify)
                    except Exception as exc:
                        logger.error(
                            "graph_store_init_failed (%s: %s)",
                            type(exc).__name__,
                            str(exc)[:200],
                        )
                        raise GraphUnavailableError from exc
                # 启动只装配目录和代理，连接在真正调用或管理员同步时创建。
                async with ConnectorService(
                    app_settings,
                    database if mysql else database.with_suffix(".connectors.sqlite3"),
                    mcp_config["mcpServers"],
                    embed=vectors.embed_tool,
                    enabled=workspace_enabled,
                    records=local_data,
                    summary_model=create_context_summary_model(app_settings),
                ) as connectors:
                    application.state.connectors = connectors
                    knowledge = KnowledgeService(
                        database if mysql else root / "knowledge.sqlite3",
                        vectors,
                        _create_chat_model(app_settings, app_settings.openai_model, "extraction"),
                        graph=graph,
                        reranker=reranker,
                        graph_max_hops=app_settings.graph_search_max_hops,
                    )
                    knowledge.db.tenant = app_settings.workspace_id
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
                        graph=graph,
                    )
                    application.state.services.skills = SkillManagementService(
                        records=local_data,
                        storage=tos_storage,
                        registry=skill_registry,
                        cache_root=skill_cache_root,
                        agents=application.state.services.agent,
                        tenant=app_settings.workspace_id,
                    )
                    logger.info(
                        "application_started",
                        extra={
                            "mode": "configured",
                            "database_backend": app_settings.database_backend,
                            "mcp_filesystem_root": str(filesystem_root),
                            "mcp_servers": list(connectors.registry.catalogs),
                            "mcp_tool_count": len(connectors.registry.tools),
                            "memory_enabled": memory_service is not None,
                            "graph_enabled": graph is not None,
                        },
                    )
                    if memory_service:
                        memory_service.worker = MemoryWorker(
                            memory_service,
                            create_memory_model(app_settings),
                            app_settings.memory_dream_interval_seconds,
                            extraction_timeout=app_settings.memory_extraction_timeout_seconds,
                            auto_capture=app_settings.memory_auto_capture_enabled,
                            per_turn=app_settings.memory_capture_mode == "mem0",
                            idle_seconds=app_settings.memory_session_idle_seconds,
                            max_turns=app_settings.memory_session_max_turns,
                            can_write=application.state.services.agent.can_write_memory,
                            enabled=workspace_enabled,
                        )
                        await memory_service.worker.start()
                    images = application.state.services.images
                    stop = asyncio.Event()
                    cleanup = None
                    if images.objects:
                        cleanup = asyncio.create_task(
                            images.run_cleanup(stop), name="image-cleanup"
                        )
                    try:
                        yield
                    finally:
                        if cleanup and images.objects:
                            stop.set()
                            await cleanup
                            await asyncio.to_thread(images.objects.close)
                        application.state.connectors = None
                        application.state.services = None
                        logger.info("application_stopped")
        finally:
            # 逆序释放：初始化顺序为 memory → graph → knowledge，释放正好相反。
            if knowledge is not None:
                await asyncio.to_thread(knowledge.close)
            try:
                if graph is not None:
                    await asyncio.to_thread(graph.close)
            finally:
                graph_log.stop(graph_handler)
            if memory_service is not None:
                await memory_service.close()
            stop_memory_log(memory_log)

    application = FastAPI(
        title="MercuryAgent Learning API",
        description="以清晰的 FastAPI 分层组织 LangChain 与 DeepAgents 学习示例。",
        version="0.1.0",
        lifespan=lifespan,
    )
    application.state.require_api_key = app_settings.authentication_enabled
    application.state.connector_settings = app_settings
    application.add_middleware(RequestIdMiddleware)
    application.include_router(api_router)
    register_error_handlers(application)
    application.add_exception_handler(Problem, problem_handler)
    application.add_exception_handler(CredentialError, credential_error)
    if app_settings.tenants:
        from mercury_agent.tenancy import configure

        children = configure(application, app_settings, create_app)
        application.add_middleware(BrowserSessions, workspaces=children)
    elif application.state.require_api_key and not app_settings.workspace_id:
        application.add_middleware(BrowserSessions, workspaces=[application])
    return application


app = create_app()
