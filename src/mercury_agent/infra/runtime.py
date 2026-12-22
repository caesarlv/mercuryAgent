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
from mercury_agent.agent_definitions.loader import AgentDefinitionLoadError
from mercury_agent.application.memory import MemoryService
from mercury_agent.application.research import AGENT_NAME
from mercury_agent.application.services import (
    AgentRuntimeService,
    AgentService,
    ApplicationServices,
    LangChainService,
)
from mercury_agent.core.config import Settings
from mercury_agent.core.errors import ConfigurationError
from mercury_agent.infra.runtime_factories import (
    DeepAgentsRuntimeFactory,
    ReActRuntimeFactory,
    RuntimeFactoryRegistry,
)
from mercury_agent.infra.volcengine_search import MCP_NAME
from mercury_agent.skill_definitions import SkillRegistry
from mercury_agent.tools.registry import ToolRegistry, ToolRegistryError
from mercury_agent.tools.research import research_tools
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
) -> ApplicationServices:
    """在 FastAPI 启动时加载 Agent 定义并创建进程级应用服务。"""
    api_key = settings.openai_api_key.get_secret_value()
    if not api_key:
        raise ConfigurationError

    model = _create_chat_model(settings, settings.openai_model)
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

    tool_registry = ToolRegistry()
    try:
        tool_registry.register_python(
            count_words,
            source_name="mercury_agent.tools.word_count",
        )
        for tool in mcp_tools:
            tool_registry.register_discovered_mcp(
                tool,
                server_names=mcp_server_names,
            )
        if any(t.name == MCP_NAME for t in mcp_tools):
            (provider,) = tool_registry.resolve([MCP_NAME], agent_name=AGENT_NAME)
            for research_tool in research_tools(provider):
                tool_registry.register_python(
                    research_tool, source_name="mercury_agent.tools.research"
                )
    except ToolRegistryError as exc:
        raise AgentDefinitionLoadError(f"Tool Registry 初始化失败：{exc}") from exc

    logger.info(
        "Tool Registry 初始化完成: %s",
        [
            f"{item.name} ({item.source_type}:{item.source_name})"
            for item in tool_registry.describe()
        ],
    )

    runtime_factories = RuntimeFactoryRegistry(
        {
            "deepagents": DeepAgentsRuntimeFactory(),
            "react": ReActRuntimeFactory(),
        }
    )
    agent_services: dict[str, AgentRuntimeService] = {}
    effective_definitions: dict[str, Any] = {}
    runtime_builders: dict[str, Any] = {}
    for definition in definitions.values():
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
        try:
            selected_tools = tool_registry.resolve(
                definition.tool_names,
                agent_name=definition.name,
            )
        except ToolRegistryError as exc:
            raise AgentDefinitionLoadError(str(exc)) from exc
        skill_names = list((skill_bindings or {}).get(definition.name, definition.skill_names))
        effective_definition = definition.model_copy(update={"skill_names": skill_names})
        effective_definitions[definition.name] = effective_definition

        def make_runtime(current: Any, selected_tools: Sequence[BaseTool] = selected_tools) -> Any:
            sources = skill_registry.resolve_sources(
                current.skill_names,
                agent_name=current.name,
            )
            current_model = _create_chat_model(settings, current.model)
            return runtime_factories.create(
                runtime_type=current.runtime_type,
                definition=current,
                model=current_model,
                tools=selected_tools,
                skill_sources=sources,
                approval_required_tools=current.approval_required_tools,
                checkpointer=checkpointer,
                skills_root=skills_root,
            )

        runtime_builders[definition.name] = make_runtime
        runtime = make_runtime(effective_definition)
        agent_services[definition.name] = AgentRuntimeService(runtime)

    logger.info("Agent 定义加载完成: %s", sorted(agent_services))
    return ApplicationServices(
        langchain=LangChainService(chain),
        agent=AgentService(
            agent_services,
            memory=memory_service,
            definitions=effective_definitions,
            runtime_builder=lambda current: runtime_builders[current.name](current),
        ),
        tool_registry=tool_registry,
        memory=memory_service,
        skill_registry=skill_registry,
    )


def _create_chat_model(settings: Settings, model_name: str) -> ChatOpenAI:
    """用 Agent 定义的模型名和应用级凭据创建 OpenAI 兼容模型。"""
    model_options: dict[str, Any] = {
        "model": model_name,
        "api_key": settings.openai_api_key.get_secret_value(),
        "temperature": 0,
        # 项目使用 OpenAI 兼容接口；显式要求流式响应附带 usage，供 Token middleware 统计。
        "stream_usage": True,
    }
    if settings.openai_base_url:
        model_options["base_url"] = settings.openai_base_url
    return ChatOpenAI(**model_options)
