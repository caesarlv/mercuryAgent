"""Agent 的静态定义：描述它是什么，不负责创建运行时。"""

from pydantic import BaseModel, ConfigDict, Field

DEFAULT_AGENT_NAME = "learning-agent"


class AgentDefinition(BaseModel):
    """一个可由本地 TOML 文件描述的 Agent。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(pattern=r"^[a-z][a-z0-9-]{0,62}$")
    version: str = Field(min_length=1, max_length=32)
    runtime_type: str = Field(min_length=1, max_length=32, pattern=r"^[a-z][a-z0-9_-]*$")
    system_prompt: str = Field(min_length=1)
    model: str = Field(min_length=1, max_length=128)
    tool_names: list[str]
    skill_names: list[str]
    approval_required_tools: list[str] = Field(default_factory=list)
