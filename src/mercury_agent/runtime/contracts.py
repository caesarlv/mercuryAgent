"""运行时和工厂共用的最小接口，避免应用服务依赖具体 Agent 框架。"""

from collections.abc import AsyncIterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool

from mercury_agent.agent_definitions import AgentDefinition


class AgentRuntime(Protocol):
    """一次可以通过 ainvoke 执行的 Agent。"""

    async def ainvoke(
        self,
        input: Any,
        *,
        config: RunnableConfig,
        context: Mapping[str, Any] | None = None,
    ) -> Mapping[str, Any]:
        """执行 Agent 图并返回包含 messages 的最终状态。"""

    def astream_events(
        self,
        input: Mapping[str, Any],
        *,
        config: RunnableConfig,
        version: str = "v2",
        context: Mapping[str, Any] | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """流式返回 LangGraph/LangChain 生命周期事件。"""

    async def aget_state(self, config: RunnableConfig) -> Any:
        """读取 checkpoint 当前图状态，用于识别待处理的人类审批中断。"""


class RuntimeFactory(Protocol):
    """根据 Agent 定义创建一种具体执行引擎。"""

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
        """构造并返回统一接口下的运行时。"""
