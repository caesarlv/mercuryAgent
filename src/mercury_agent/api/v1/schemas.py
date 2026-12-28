"""第一版接口公开使用的请求和响应模型。"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from mercury_agent.agent_definitions import DEFAULT_AGENT_NAME
from mercury_agent.agent_definitions.models import (
    DisplayName,
    KnowledgeBaseIds,
    KnowledgeDelegate,
    MemoryMode,
    PrivateAgent,
    RetrievalMode,
)
from mercury_agent.knowledge.scope import QueryScope


class StrictRequest(BaseModel):
    """在 HTTP 边界拒绝拼错或未定义的请求字段。"""

    model_config = ConfigDict(extra="forbid")


class InvokeRequest(StrictRequest):
    message: str = Field(min_length=1, max_length=20_000)


class InvokeResponse(BaseModel):
    answer: str


class AgentChatRequest(StrictRequest):
    message: str = Field(min_length=1, max_length=20_000)
    attachments: list[str] = Field(default_factory=list, max_length=5)
    user_id: str = Field(
        default="local-user",
        min_length=1,
        max_length=128,
        description="本地用户 ID。启用 API 密钥后，必须与登录身份一致。",
    )
    agent_name: str = Field(
        default=DEFAULT_AGENT_NAME,
        min_length=1,
        max_length=63,
        description="默认 knowledge-agent，使用知识库问答时同时指定 kb_id。",
    )
    kb_id: str | None = Field(default=None, min_length=1, max_length=128)
    scope: QueryScope | None = None
    strategy: Literal["agentic", "direct"] | None = None
    thread_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        description=(
            "客户端持有的对话 ID。首次请求省略时由应用服务生成；后续请求原样传回。"
            "服务会在内部加上 Agent 名称，生成 LangGraph checkpoint 使用的线程 ID。"
        ),
    )


class AgentChatResponse(BaseModel):
    memory_event: dict[str, Any] | None = Field(
        default=None, description="应用返回的记忆处理结果，事件格式与流式接口一致。"
    )
    knowledge: dict[str, Any] | None = Field(
        default=None, description="知识库回答的状态、逐字引文、版本、检索过程与调用计数。"
    )
    thread_id: str = Field(
        description=(
            "本轮对话 ID。客户端应保存并在下一轮请求中原样传回；"
            "它与内部的 LangGraph checkpoint 线程 ID 分开管理。"
        )
    )
    answer: str | None = Field(
        default=None, description="执行完成时的最终文本回答；等待审批时为空。"
    )
    status: Literal["completed", "waiting_approval"] = "completed"
    approval: dict[str, Any] | None = Field(
        default=None,
        description="待审批工具调用；仅 status=waiting_approval 时提供。",
    )
    token_usage: dict[str, int] | None = Field(
        default=None,
        description="本次 Agent 执行中模型报告的 Token 用量。",
    )


class AgentApprovalRequest(StrictRequest):
    thread_id: str = Field(min_length=1, max_length=128)
    user_id: str = Field(default="local-user", min_length=1, max_length=128)
    agent_name: str = Field(default=DEFAULT_AGENT_NAME, min_length=1, max_length=63)
    interrupt_id: str = Field(min_length=1, max_length=256)
    decision: Literal["approve", "reject"]
    reason: str | None = Field(default=None, max_length=2000)


class AgentApprovalResponse(BaseModel):
    memory_event: dict | None = None
    thread_id: str
    status: Literal["completed", "waiting_approval"]
    answer: str | None = None
    approval: dict[str, Any] | None = None
    token_usage: dict[str, int] | None = None


class AgentStopRequest(StrictRequest):
    user_id: str | None = Field(default=None, min_length=1, max_length=128)
    run_id: str = Field(min_length=1, max_length=128, description="流式请求返回的运行 ID。")


class AgentStopResponse(BaseModel):
    run_id: str
    cancellation_requested: bool = Field(
        description="true 表示本进程找到了该运行并发出了取消请求。"
    )


class AgentDefinitionView(BaseModel):
    """供本地页面只读展示的 Agent 声明。"""

    name: str
    owner_id: str | None = None
    display_name: DisplayName | None = None
    version: str
    runtime_type: str
    system_prompt: str
    model: str
    tool_names: list[str]
    skill_names: list[str]
    approval_required_tools: list[str] = Field(default_factory=list)

    memory_mode: MemoryMode = "read_write"
    private_agents: list[PrivateAgent] = Field(default_factory=list)
    knowledge_base_ids: KnowledgeBaseIds = Field(default_factory=list)
    retrieval_mode: RetrievalMode = "hybrid"
    knowledge_delegate: KnowledgeDelegate | None = None
    private_knowledge: bool = False
    edit_revision: int = 0


class AgentEditRequest(StrictRequest):
    original: AgentDefinitionView
    display_name: DisplayName | None = None
    model: str = Field(min_length=1, max_length=128)
    system_prompt: str = Field(min_length=1)
    tool_names: list[str]
    skill_names: list[str]
    approval_required_tools: list[str]
    memory_mode: MemoryMode = "read_write"
    private_agents: list[PrivateAgent] = Field(default_factory=list)
    knowledge_base_ids: KnowledgeBaseIds = Field(default_factory=list)
    retrieval_mode: RetrievalMode = "hybrid"
    knowledge_delegate: KnowledgeDelegate | None = None
    private_knowledge: bool = Field(default=False, strict=True)


class AgentCatalogResponse(BaseModel):
    agents: list[str]
    can_manage_shared: bool = False
    memory_available: bool = False
    default_agent: str = DEFAULT_AGENT_NAME
    definitions: list[AgentDefinitionView] = Field(default_factory=list)


class ToolCatalogItem(BaseModel):
    """注册工具的来源、说明和模型可见输入参数 schema。"""

    name: str
    source_type: str
    source_name: str
    upstream_name: str | None = None
    description: str
    parameters: dict[str, Any]


class SkillCatalogItem(BaseModel):
    name: str
    version: str
    description: str
    source: str
    managed: bool
    bound_agents: list[str] = Field(default_factory=list)


class AgentSkillBindingRequest(StrictRequest):
    skill_names: list[str] = Field(max_length=50)
    expected_revision: int | None = Field(default=None, ge=0)


class AgentSkillBindingResponse(BaseModel):
    agent_name: str
    skill_names: list[str]
    edit_revision: int


class SkillUploadResponse(BaseModel):
    name: str
    version: str
    description: str
    source: str
    object_key: str


class FileUploadResponse(BaseModel):
    file_id: str
    filename: str
    content_type: str
    size: int


class MemoryText(StrictRequest):
    text: str | None = Field(default=None, min_length=1, max_length=500)

    @model_validator(mode="after")
    def validate_memory(self):
        from mercury_agent.application.memory_policy import safe_text

        if self.text is not None and not safe_text(self.text):
            raise ValueError("请填写简短的个人事实，避免敏感信息和外部链接")
        return self


class MemoryAddRequest(MemoryText):
    text: str = Field(min_length=1, max_length=500)


class MemorySearchRequest(StrictRequest):
    query: str = Field(min_length=1, max_length=20_000)
    top_k: int = Field(default=5, ge=1, le=20)


class MemoryUpdateRequest(MemoryText):
    metadata: dict[Literal["label"], str] | None = None

    @model_validator(mode="after")
    def require_change(self) -> "MemoryUpdateRequest":
        if self.text is None and self.metadata is None:
            raise ValueError("text or metadata must be provided")
        return self


class MemoryDeleteAllRequest(StrictRequest):
    confirm: Literal[True] = Field(
        description="必须显式设为 true，确认删除当前配置用户的全部长期记忆。"
    )


class MemorySearchResponse(BaseModel):
    results: list[dict[str, Any]]


class MemoryListResponse(BaseModel):
    count: int
    results: list[dict[str, Any]]
    next: str | None = None
    previous: str | None = None


class MemoryRecordResponse(BaseModel):
    memory: dict[str, Any]


class MemoryHistoryResponse(BaseModel):
    history: list[dict[str, Any]]


class UserCreateRequest(StrictRequest):
    username: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")
    display_name: str = Field(min_length=1, max_length=100)


class UserUpdateRequest(StrictRequest):
    display_name: str = Field(min_length=1, max_length=100)


class UserRecord(BaseModel):
    id: str
    username: str
    display_name: str
    created_at: str
    updated_at: str


class UserListResponse(BaseModel):
    users: list[UserRecord]


class ConversationCreateRequest(StrictRequest):
    user_id: str = Field(default="local-user", min_length=1, max_length=128)
    title: str = Field(default="新会话", min_length=1, max_length=200)
    agent_name: str = Field(default=DEFAULT_AGENT_NAME, min_length=1, max_length=63)


class ConversationUpdateRequest(StrictRequest):
    user_id: str = Field(default="local-user", min_length=1, max_length=128)
    title: str = Field(min_length=1, max_length=200)


class ConversationRecord(BaseModel):
    id: str
    user_id: str
    title: str
    agent_name: str
    created_at: str
    updated_at: str


class ConversationListResponse(BaseModel):
    conversations: list[ConversationRecord]


class MessageRecord(BaseModel):
    id: str
    conversation_id: str
    user_id: str
    role: Literal["user", "assistant"]
    content: str
    status: str
    metadata: dict[str, Any]
    created_at: str


class MessageListResponse(BaseModel):
    messages: list[MessageRecord]


class MemoryOperationResponse(BaseModel):
    result: dict[str, Any]


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorDetail
    request_id: str | None = None
