"""DeepAgents 和 ReAct 的具体 RuntimeFactory 实现。"""

from collections.abc import AsyncIterator, Mapping, Sequence
from pathlib import Path
from typing import Any, TypedDict

from deepagents import FilesystemPermission, create_deep_agent
from deepagents.backends import CompositeBackend, StateBackend
from deepagents.middleware.skills import SkillsMiddleware
from deepagents.middleware.summarization import create_summarization_middleware
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, HumanInTheLoopMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.config import get_config

from mercury_agent.agent_definitions import AgentDefinition
from mercury_agent.agent_definitions.loader import AgentDefinitionLoadError
from mercury_agent.agent_definitions.models import KNOWLEDGE_AGENT
from mercury_agent.application.run_policy import GraphBudget, RunPolicies, RunPolicy
from mercury_agent.connectors.config import ConnectorSettings
from mercury_agent.connectors.context_summary import ContextCompactor
from mercury_agent.connectors.context_window import ModelContext
from mercury_agent.connectors.selection import ToolSelectorMiddleware
from mercury_agent.connectors.service import ConnectorService
from mercury_agent.infra.middleware.configured_tools import ConfiguredTools
from mercury_agent.infra.middleware.dsml_guard import DsmlLeakGuard
from mercury_agent.infra.middleware.memory_prompt import memory_prompt_middleware
from mercury_agent.infra.middleware.recursion_guard import RecursionGuardMiddleware
from mercury_agent.infra.middleware.skill_files import SkillFiles
from mercury_agent.infra.middleware.token_usage import TokenUsageMiddleware
from mercury_agent.infra.middleware.vision_model import VisionModelMiddleware
from mercury_agent.runtime.contracts import AgentRuntime, RuntimeFactory
from mercury_agent.tools.memory import MEMORY_TOOLS, MemoryTools


class CompiledGraphRuntime:
    """把 LangGraph 编译图适配到项目的 AgentRuntime 接口。"""

    def __init__(
        self,
        graph: Any,
        *,
        has_skills: bool = False,
        middleware=(),
        name: str = "",
        policies: RunPolicies | None = None,
    ) -> None:
        self.tool_selector = next(
            (layer for layer in middleware if isinstance(layer, ToolSelectorMiddleware)), None
        )
        self.name, self.policies = name, policies
        if policies:
            policies.register(
                name,
                [
                    GraphBudget,
                    *(
                        layer.policy_component
                        for layer in middleware
                        if hasattr(layer, "policy_component")
                    ),
                ],
            )
        self._graph = graph
        self._has_skills = has_skills

    def _run_options(self, config, context):
        context = dict(context or {})
        policy = context.get("run_policy")
        if policy is None and self.policies:
            policy = self.policies.effective(self.name)
        if policy:
            context["run_policy"] = policy
            config = {**config, "recursion_limit": policy.graph_steps}
        return config, context

    def _payload(self, value: Any) -> Any:
        if not isinstance(value, Mapping):
            return value  # HITL 的 Command 必须原样传递。
        payload = dict(value)
        if self._has_skills:
            # DeepAgents 会沿用 checkpoint 中的旧目录（包括空列表）。新一轮从当前绑定重读。
            payload["skills_metadata"] = None
        return payload

    async def ainvoke(
        self,
        input: Any,
        *,
        config: RunnableConfig,
        context: Mapping[str, Any] | None = None,
    ) -> Mapping[str, Any]:
        config, context = self._run_options(config, context)
        return await self._graph.ainvoke(self._payload(input), config=config, context=context)

    def astream_events(
        self,
        input: Mapping[str, Any],
        *,
        config: RunnableConfig,
        version: str = "v2",
        context: Mapping[str, Any] | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """将编译图的标准事件流暴露给应用层。"""
        config, context = self._run_options(config, context)
        return self._graph.astream_events(
            self._payload(input), config=config, version=version, context=context
        )

    async def aget_state(self, config: RunnableConfig) -> Any:
        """读取 LangGraph checkpointer 中保存的最新状态快照。"""
        return await self._graph.aget_state(config)


class AgentRunContext(TypedDict, total=False):
    """单次运行上下文；不写入 LangGraph checkpoint。"""

    user_id: str
    delegations: list[str]
    graph_scopes: list[tuple[str, str]]
    knowledge_scopes: list[tuple[str, str]]
    retrieval_mode: str
    run_policy: RunPolicy
    memory_context: str
    memory_turn: Any
    token_usage: dict[str, int]
    vision_model: Any
    vision_message_id: str
    vision_content: list[dict[str, Any]]


def _approval_middleware(tool_names: Sequence[str]) -> HumanInTheLoopMiddleware:
    """只在定义明确要求审批的工具调用前暂停，允许批准或拒绝。"""
    return HumanInTheLoopMiddleware(
        interrupt_on={name: {"allowed_decisions": ["approve", "reject"]} for name in tool_names},
        interrupt_mode="per_call",
    )


class _SubagentSummaries(AgentMiddleware):
    """按名替换 Deep Agents 默认摘要层。内建 task 子图没有 Mercury 的预算层。"""

    name = "SummarizationMiddleware"

    def __init__(self, model, backend):
        self.native = create_summarization_middleware(model, backend)
        self.state_schema = self.native.state_schema

    async def awrap_model_call(self, request, handler):
        if get_config().get("configurable", {}).get("ls_agent_type") == "subagent":
            return await self.native.awrap_model_call(request, handler)
        return await handler(request)


class _ConnectorFactory:
    def __init__(
        self,
        connectors: ConnectorService | None = None,
        *,
        memory_enabled=False,
        policies: RunPolicies | None = None,
        context_settings: ConnectorSettings | None = None,
    ):
        self.policies = policies
        self.connectors = connectors
        self.memory_enabled = memory_enabled
        self.context_settings = context_settings or ConnectorSettings()

    def base_middleware(self, definition, tools):
        if any(t.name in {"search_tools", "read_result"} for t in tools):
            raise AgentDefinitionLoadError("工具发现与结果分页名称为系统保留。")
        if any(t.name in MEMORY_TOOLS for t in tools):
            raise AgentDefinitionLoadError("记忆工具名称为系统保留，不能用普通工具覆盖。")
        enabled = self.memory_enabled and definition.name != KNOWLEDGE_AGENT
        mode = definition.memory_mode if enabled else "off"
        memory = MemoryTools(mode)
        prompt = memory_prompt_middleware(definition.system_prompt, mode)
        layers = [
            VisionModelMiddleware(),
            prompt,
            DsmlLeakGuard(),
            TokenUsageMiddleware(),
        ]
        if memory.tools:
            layers.append(memory)
        return layers, memory.tools

    def connector_middleware(
        self,
        tools,
        approval_required_tools,
        definition,
        memory_tools,
        middleware,
        model,
        skills=None,
    ):
        support = {t.name for t in memory_tools}
        if definition.skill_names:
            support.add("read_file")
        layers = (
            self.connectors.middleware(
                [*tools, *memory_tools],
                definition.name,
                support,
                framework=definition.runtime_type == "deepagents" and not definition.managed,
            )
            if self.connectors
            else []
        )
        window = next((m for m in layers if isinstance(m, ModelContext)), None)
        if window is None:
            settings = self.context_settings
            window = ModelContext(
                settings,
                ContextCompactor(
                    model,
                    summary_chars=settings.context_summary_chars,
                    timeout=settings.context_summary_timeout_seconds,
                    settings=settings,
                ),
            )
            layers.append(window)
        if approval_required_tools:
            layers.insert(1, _approval_middleware(approval_required_tools))
        # 收尾使用已经过权限筛选与上下文裁剪的工具正文。
        if not any(getattr(layer, "manages_tool_budget", False) for layer in middleware):
            guard = RecursionGuardMiddleware()
            layers.append(guard)
            window.preview = (guard.prepare_request,)
        if skills:
            # Deep Agents 在用户中间件之后注入技能目录，预算需计入同一份目录。
            window.preview += (skills.modify_request,)
            layers.append(skills)
        return layers


class DeepAgentsRuntimeFactory(_ConnectorFactory):
    """构造带 Skills、虚拟文件系统和权限配置的 DeepAgents Runtime。"""

    def create(
        self,
        *,
        definition: AgentDefinition,
        model: BaseChatModel,
        tools: Sequence[BaseTool],
        skill_sources: Sequence[str],
        approval_required_tools: Sequence[str],
        checkpointer: Any,
        skills_root: Path,
        policy_key: str | None = None,
    ) -> AgentRuntime:
        skills = SkillFiles(skills_root, skill_sources)
        backend = CompositeBackend(
            default=StateBackend(),
            routes={"/skills/": skills},
        )
        middleware, memory_tools = self.base_middleware(definition, tools)
        middleware.append(_SubagentSummaries(model, backend))
        skill_layer = (
            SkillsMiddleware(backend=backend, sources=skills.sources) if skills.sources else None
        )
        if definition.managed:
            middleware.insert(1, ConfiguredTools([*tools, *memory_tools], skill_sources))
        middleware.extend(
            self.connector_middleware(
                tools,
                approval_required_tools,
                definition,
                memory_tools,
                middleware,
                model,
                skill_layer,
            )
        )

        graph = create_deep_agent(
            model=model,
            system_prompt=definition.system_prompt,
            middleware=middleware,
            context_schema=AgentRunContext,
            tools=list(tools),
            # 空列表也会启用 SkillsMiddleware 并产生一段无用的系统提示。
            skills=skills.sources or None,
            backend=backend,
            permissions=[
                FilesystemPermission(
                    operations=["write"],
                    paths=["/skills/**"],
                    mode="deny",
                )
            ],
            checkpointer=checkpointer,
            name=definition.name,
        )
        runtime = CompiledGraphRuntime(
            graph,
            has_skills=bool(skill_sources),
            middleware=middleware,
            name=policy_key or definition.name,
            policies=self.policies,
        )
        return runtime


class ReActRuntimeFactory(_ConnectorFactory):
    """构造 LangChain 的基础 ReAct 风格 Agent，不带 DeepAgents 扩展。"""

    def create(
        self,
        *,
        definition: AgentDefinition,
        model: BaseChatModel,
        tools: Sequence[BaseTool],
        skill_sources: Sequence[str],
        approval_required_tools: Sequence[str],
        checkpointer: Any,
        skills_root: Path,
        policy_key: str | None = None,
    ) -> AgentRuntime:
        if skill_sources:
            raise AgentDefinitionLoadError(
                f"Agent {definition.name!r} 使用 react runtime，但它声明了 Skill；"
                "当前 react runtime 不支持 DeepAgents Skill，请移除 skill_names 或改用 deepagents。"
            )

        middleware, memory_tools = self.base_middleware(definition, tools)
        middleware.extend(
            self.connector_middleware(
                tools, approval_required_tools, definition, memory_tools, middleware, model
            )
        )

        graph = create_agent(
            model=model,
            tools=list(tools),
            system_prompt=definition.system_prompt,
            middleware=middleware,
            context_schema=AgentRunContext,
            checkpointer=checkpointer,
            name=definition.name,
        )
        return CompiledGraphRuntime(
            graph, middleware=middleware, name=policy_key or definition.name, policies=self.policies
        )


class RuntimeFactoryRegistry:
    """按 runtime_type 查找工厂；未知类型会在应用启动时明确失败。"""

    def __init__(self, factories: Mapping[str, RuntimeFactory]) -> None:
        self._factories = dict(factories)

    def create(
        self,
        *,
        runtime_type: str,
        definition: AgentDefinition,
        model: BaseChatModel,
        tools: Sequence[BaseTool],
        skill_sources: Sequence[str],
        approval_required_tools: Sequence[str],
        checkpointer: Any,
        skills_root: Path,
        policy_key: str | None = None,
    ) -> AgentRuntime:
        factory = self._factories.get(runtime_type)
        if factory is None:
            supported = ", ".join(sorted(self._factories))
            raise AgentDefinitionLoadError(
                f"Agent {definition.name!r} 使用了未知 runtime_type {runtime_type!r}；"
                f"当前支持：{supported}。"
            )
        return factory.create(
            definition=definition,
            model=model,
            tools=tools,
            skill_sources=skill_sources,
            approval_required_tools=approval_required_tools,
            checkpointer=checkpointer,
            skills_root=skills_root,
            **({"policy_key": policy_key} if policy_key else {}),
        )
