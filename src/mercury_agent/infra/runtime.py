"""创建外部模型客户端和应用服务。"""

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI

from mercury_agent.agent_definitions import load_agent_definitions
from mercury_agent.agent_definitions.loader import AgentDefinitionLoadError, publish_definition
from mercury_agent.agent_definitions.models import KNOWLEDGE_AGENT, AgentDefinition
from mercury_agent.application.local_data import LocalDataService
from mercury_agent.application.memory import MemoryService
from mercury_agent.application.run_policy import RunPolicies
from mercury_agent.application.services import (
    AgentRuntimeService,
    AgentService,
    ApplicationServices,
    LangChainService,
)
from mercury_agent.connectors.service import ConnectorService
from mercury_agent.core.config import Settings
from mercury_agent.core.errors import ConfigurationError, VisionModelNotConfiguredError
from mercury_agent.core.thinking import extraction_body
from mercury_agent.infra.image_objects import TosImageObjects
from mercury_agent.infra.runtime_factories import (
    DeepAgentsRuntimeFactory,
    ReActRuntimeFactory,
    RuntimeFactoryRegistry,
)
from mercury_agent.infra.uploads import ImageStore
from mercury_agent.infra.volcengine_search import MCP_NAME
from mercury_agent.knowledge.agent import KnowledgeAgent
from mercury_agent.knowledge.bound_search import SEARCH_TOOL_NAME, build_knowledge_search
from mercury_agent.knowledge.graph_search import GRAPH_TOOL_NAME, build_graph_search
from mercury_agent.knowledge.service import KnowledgeService
from mercury_agent.skill_definitions import SkillRegistry
from mercury_agent.skill_definitions.registry import SkillDefinitionLoadError
from mercury_agent.tools.delegation import (
    agent_library_tool,
    knowledge_delegation,
    private_delegation,
)
from mercury_agent.tools.registry import ToolRegistry, ToolRegistryError
from mercury_agent.tools.word_count import count_words

logger = logging.getLogger(__name__)


def build_application_services(
    settings: Settings,
    checkpointer: Any,
    mcp_tools: Sequence[BaseTool] = (),
    mcp_server_names: Sequence[str] = (),
    memory_service: MemoryService | None = None,
    skills_root: Path | None = None,
    managed_skills: Sequence[Mapping[str, Any]] = (),
    skill_bindings: Mapping[str, Sequence[str]] | None = None,
    skill_registry: SkillRegistry | None = None,
    knowledge: KnowledgeService | None = None,
    records: LocalDataService | None = None,
    connectors: ConnectorService | None = None,
    graph: Any = None,
) -> ApplicationServices:
    """在 FastAPI 启动时加载 Agent 定义并创建进程级应用服务。"""
    api_key = settings.openai_api_key.get_secret_value()
    if not api_key:
        raise ConfigurationError

    model = _create_chat_model(settings, settings.openai_model)
    if body := extraction_body(getattr(model, "model_name", None)):
        model = model.bind(extra_body=body)
    prompt = PromptTemplate.from_template(
        "You are a concise and helpful assistant. Answer the user's request.\n\nUser: {message}"
    )
    chain = prompt | model | StrOutputParser()

    project_root = Path(__file__).resolve().parents[3]
    skills_root = skills_root or project_root / "skills"
    skill_definitions_root = project_root / "skill_definitions"
    definitions_root = Path(settings.agent_definitions_dir).expanduser()
    if not definitions_root.is_absolute():
        definitions_root = project_root / definitions_root

    definitions = load_agent_definitions(definitions_root)
    if skill_registry is None:
        skill_registry = SkillRegistry.load(
            skill_definitions_root,
            skills_root=skills_root,
        )
        for item in managed_skills:
            skill_registry.register_external(
                name=str(item["name"]),
                version=str(item["version"]),
                source="tos",
                source_path=skills_root / str(item["name"]),
            )
    logger.info(
        "Skill Registry 初始化完成: %s",
        [f"{item.name} ({item.source})" for item in skill_registry.describe()],
    )

    def build_registry() -> ToolRegistry:
        registry = ToolRegistry()
        try:
            registry.register_python(count_words, source_name="mercury_agent.tools.word_count")
            for tool in mcp_tools:
                registry.register_discovered_mcp(tool, server_names=mcp_server_names)
            if connectors:
                for spec in connectors.registry.tools.values():
                    registry.register_mcp(
                        connectors.proxy(spec), server_name=spec.server, upstream_name=spec.upstream
                    )
            if graph is not None:
                registry.register_python(
                    build_graph_search(
                        graph, settings.graph_search_max_hops, knowledge.db if knowledge else None
                    ),
                    source_name="mercury_agent.knowledge.graph_search",
                )
            if knowledge is not None:
                # 常备工具：有没有绑定由这次运行的作用域决定，不影响工具是否可选。
                registry.register_python(
                    build_knowledge_search(knowledge),
                    source_name="mercury_agent.knowledge.bound_search",
                )
        except ToolRegistryError as exc:
            raise AgentDefinitionLoadError(f"工具目录初始化失败：{exc}") from exc
        return registry

    tool_registry = build_registry()

    memory_enabled = bool(getattr(memory_service, "store", None))
    policies = RunPolicies(
        settings.runtime_root / "agent-run-settings.json",
        settings.tool_context_chars - 160,
        settings.tool_inline_chars - 160,
    )
    runtime_factories = RuntimeFactoryRegistry(
        {
            "deepagents": DeepAgentsRuntimeFactory(
                connectors,
                memory_enabled=memory_enabled,
                policies=policies,
                context_settings=settings,
            ),
            "react": ReActRuntimeFactory(
                connectors,
                memory_enabled=memory_enabled,
                policies=policies,
                context_settings=settings,
            ),
        }
    )
    agent_services: dict[str, AgentRuntimeService | KnowledgeAgent] = {}
    effective_definitions: dict[str, Any] = {}
    child = KnowledgeAgent(knowledge, records, policies) if knowledge and records else None

    def make_runtime(
        current: AgentDefinition, *, saver=checkpointer, registry=None, policy_key=None
    ):
        registry = registry or tool_registry
        try:
            names = current.tool_names
            # 可选的火山搜索未配置时，其余已声明的工具仍可使用。
            if connectors and "volcengine_search" not in connectors.local:
                names = [name for name in names if name != MCP_NAME]
            # 知识图谱未启用时同样跳过，避免引用未注册工具导致服务起不来。
            if graph is None:
                names = [name for name in names if name != GRAPH_TOOL_NAME]
            tools = list(registry.resolve(names, agent_name=current.name))
        except ToolRegistryError as exc:
            raise AgentDefinitionLoadError(str(exc)) from exc
        if current.private_agents:
            workers = {}
            for spec in current.private_agents:
                if spec.name in workers or current.name == KNOWLEDGE_AGENT:
                    raise AgentDefinitionLoadError("私有子 Agent 的名称、工具或父级配置无效")
                child_definition = AgentDefinition(
                    name="private-worker",
                    memory_mode="off",
                    version=current.version,
                    runtime_type="deepagents",
                    model=spec.model or current.model,
                    system_prompt=spec.system_prompt,
                    tool_names=spec.tool_names,
                    skill_names=spec.skill_names,
                    managed=True,
                    approval_required_tools=spec.approval_required_tools,
                )
                workers[spec.name] = make_runtime(
                    child_definition,
                    saver=None,
                    registry=registry,
                    policy_key=f"{current.name}/{spec.name}",
                )
            tools.append(private_delegation(workers, current.private_agents))
        if current.knowledge_base_ids:
            if child is None:
                raise AgentDefinitionLoadError("知识库检索服务未就绪")
            # 直连绑定沿用旧行为自动挂载；模型主动勾选时已在 tools 里，不重复加。
            if SEARCH_TOOL_NAME not in {item.name for item in tools}:
                try:
                    tools.extend(registry.resolve([SEARCH_TOOL_NAME], agent_name=current.name))
                except ToolRegistryError as exc:
                    raise AgentDefinitionLoadError(str(exc)) from exc
        if current.knowledge_delegate or current.private_knowledge:
            if child is None:
                raise AgentDefinitionLoadError("知识库问答服务未就绪")
            if current.knowledge_delegate:
                tools.append(knowledge_delegation(current.knowledge_delegate, child))
            if current.private_knowledge:
                tools.append(agent_library_tool(current.name, child))
        return runtime_factories.create(
            runtime_type=current.runtime_type,
            policy_key=policy_key or current.name,
            definition=current,
            model=_create_chat_model(settings, current.model),
            tools=tools,
            skill_sources=skill_registry.resolve_sources(
                current.skill_names, agent_name=current.name
            ),
            approval_required_tools=[n for n in current.approval_required_tools if n in names],
            checkpointer=saver,
            skills_root=skills_root,
        )

    for definition in definitions.values():
        if definition.name == KNOWLEDGE_AGENT or definition.runtime_type == "agentic_rag":
            if (
                definition.name != KNOWLEDGE_AGENT
                or definition.runtime_type != "agentic_rag"
                or definition.tool_names
                or definition.approval_required_tools
                or definition.skill_names
                or definition.private_agents
                or definition.private_knowledge
                or definition.knowledge_base_ids
                or definition.knowledge_delegate
            ):
                raise AgentDefinitionLoadError(
                    "知识库问答使用专用只读运行时，不支持外部工具或技能。"
                )
            effective_definitions[definition.name] = definition.model_copy(
                update={"model": settings.openai_model}
            )
            if child is not None:
                knowledge.instructions = definition.system_prompt
                agent_services[definition.name] = child
            continue
        if len(set(definition.approval_required_tools)) != len(definition.approval_required_tools):
            raise AgentDefinitionLoadError(
                f"Agent {definition.name!r} 的 approval_required_tools 中有重复工具名。"
            )
        unknown_approval_tools = sorted(
            set(definition.approval_required_tools) - set(definition.tool_names)
        )
        if unknown_approval_tools:
            raise AgentDefinitionLoadError(
                f"Agent {definition.name!r} 的审批工具必须同时出现在 tool_names 中；"
                f"未声明的工具：{', '.join(unknown_approval_tools)}。"
            )
        skill_names = (
            definition.skill_names
            if definition.edit_revision
            else list((skill_bindings or {}).get(definition.name, definition.skill_names))
        )
        effective_definition = definition.model_copy(update={"skill_names": skill_names})
        effective_definitions[definition.name] = effective_definition
        if (
            definition.knowledge_base_ids
            or definition.knowledge_delegate
            or definition.private_knowledge
        ) and child is None:
            continue
        try:
            runtime = make_runtime(effective_definition)
        except (AgentDefinitionLoadError, SkillDefinitionLoadError):
            if not (
                definition.managed
                or definition.edit_revision
                or definition.name in (skill_bindings or {})
            ):
                raise
            logger.warning("Agent %s 的已保存配置未能装配，可在后台修复", definition.name)
            continue
        if runtime is not None:
            agent_services[definition.name] = AgentRuntimeService(runtime)

    logger.info("Agent 定义加载完成: %s", sorted(agent_services))
    images = ImageStore(tenant=settings.workspace_id)
    if settings.image_storage == "tos":
        if records is None:
            raise ConfigurationError("image_catalog_missing")
        images = ImageStore(
            records.images(settings.tos_upload_bucket),
            TosImageObjects(settings),
            tenant=settings.workspace_id,
        )
    services = ApplicationServices(
        run_policies=policies,
        images=images,
        langchain=LangChainService(chain),
        records=records,
        knowledge=knowledge,
        agent=AgentService(
            agent_services,
            memory=memory_service,
            admin_users=settings.connector_admins,
            knowledge_child=child,
            definitions=effective_definitions,
            runtime_builder=make_runtime,
            definition_writer=lambda d: publish_definition(definitions_root, d),
            image_store=images,
            vision_model_factory=lambda: create_vision_chat_model(settings),
        ),
        tool_registry=tool_registry,
        memory=memory_service,
        skill_registry=skill_registry,
    )

    if connectors:

        def refresh(server: str) -> None:
            nonlocal tool_registry
            candidate = build_registry()
            services.agent.refresh_connector(server, lambda d: make_runtime(d, registry=candidate))
            services.tool_registry = tool_registry = candidate

        connectors.on_change = refresh
    return services


def create_vision_chat_model(settings: Settings) -> ChatOpenAI:
    """创建带图片附件的对话轮次使用的视觉模型。"""
    if not settings.openai_vision_model:
        raise VisionModelNotConfiguredError
    return _create_chat_model(settings, settings.openai_vision_model)


def create_memory_model(settings: Settings) -> ChatOpenAI:
    """后台只提取结构化事实。队列统一重试，避免 SDK 在一次尝试内反复发请求。"""
    name = settings.memory_llm_model or settings.openai_model
    return _create_chat_model(settings, name, "extraction", max_retries=0)


def create_context_summary_model(settings: Settings) -> ChatOpenAI:
    """摘要在单次总超时内完成，避免 SDK 在网关故障时重复请求。"""
    name = settings.context_summary_model or settings.openai_model
    return _create_chat_model(settings, name, "summary")


def _create_chat_model(
    settings: Settings, model_name: str, purpose: str = "agent", **options: Any
) -> ChatOpenAI:
    """用 Agent 定义的模型名和应用级凭据创建 OpenAI 兼容模型。"""
    model_options: dict[str, Any] = {
        "model": model_name,
        "api_key": settings.openai_api_key.get_secret_value(),
        "temperature": 0,
        # 项目使用 OpenAI 兼容接口；显式要求流式响应附带 usage，供 Token middleware 统计。
        "stream_usage": True,
    }
    if purpose == "summary":
        model_options["max_retries"] = 0
    if purpose in {"extraction", "summary"} and (body := extraction_body(model_name)):
        model_options["extra_body"] = body
    if settings.openai_base_url:
        model_options["base_url"] = settings.openai_base_url
    return ChatOpenAI(**model_options, **options)
