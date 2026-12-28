"""Agent 的静态定义：描述它是什么，不负责创建运行时。"""

from typing import Annotated, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    model_validator,
)

KNOWLEDGE_AGENT = "knowledge-agent"
DEFAULT_AGENT_NAME = KNOWLEDGE_AGENT
MemoryMode = Literal["off", "read", "write", "read_write"]
DisplayName = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True, min_length=1, max_length=64, pattern=r"^[^\p{Cc}\p{Zl}\p{Zp}]+$"
    ),
]


def _unique_libraries(ids: list[str]) -> list[str]:
    if len(ids) != len(set(ids)):
        raise ValueError("同一知识库只能绑定一次")
    return ids


KnowledgeBaseIds = Annotated[
    list[Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)]],
    Field(max_length=12),
    AfterValidator(_unique_libraries),
]
RetrievalMode = Literal["hybrid", "lexical", "dense"]


class KnowledgeDelegate(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    name: Literal["knowledge-agent"] = "knowledge-agent"
    kb_id: str = Field(min_length=1, max_length=128)
    description: str = Field(min_length=1, max_length=500)


class PrivateAgent(BaseModel):
    """只随所属父 Agent 保存和装配，名称在该父级内解析。"""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)
    name: str = Field(min_length=1, max_length=64)
    description: str = Field(min_length=1, max_length=500)
    system_prompt: str = Field(min_length=1)
    model: str | None = Field(default=None, min_length=1, max_length=128)
    tool_names: list[str] = Field(default_factory=list)
    skill_names: list[str] = Field(default_factory=list)
    approval_required_tools: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_permissions(self) -> "PrivateAgent":
        for names in (self.tool_names, self.approval_required_tools, self.skill_names):
            if len(set(names)) != len(names):
                raise ValueError(f"子 Agent「{self.name}」的工具、审批或 Skill 清单中有重复名称")
        if not set(self.approval_required_tools) <= set(self.tool_names):
            raise ValueError(f"子 Agent「{self.name}」只能审批自己已启用的工具")
        return self


class AgentCreateRequest(BaseModel):
    """创建时由用户填写的声明，不能提交创建人或指定其他账户。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(pattern=r"^[a-z][a-z0-9-]{0,62}$")
    display_name: DisplayName | None = None
    version: str = Field(min_length=1, max_length=32)
    runtime_type: str = Field(min_length=1, max_length=32, pattern=r"^[a-z][a-z0-9_-]*$")
    system_prompt: str = Field(min_length=1)
    model: str = Field(min_length=1, max_length=128)
    tool_names: list[str]
    skill_names: list[str]
    approval_required_tools: list[str] = Field(default_factory=list)
    knowledge_base_ids: KnowledgeBaseIds = Field(default_factory=list)
    retrieval_mode: RetrievalMode = "hybrid"
    knowledge_delegate: KnowledgeDelegate | None = None
    private_knowledge: bool = Field(default=False, strict=True)
    private_agents: list[PrivateAgent] = Field(default_factory=list)
    memory_mode: MemoryMode = "read_write"
    managed: bool = False
    context_revision: int = Field(default=0, ge=0)
    edit_revision: int = Field(default=0, ge=0)


class AgentDefinition(AgentCreateRequest):
    """由服务端保存归属。仅允许部署者在本地 TOML 声明共享模板。"""

    owner_id: str | None = Field(default=None, min_length=1, max_length=128)
    shared: bool = Field(default=False, strict=True)
