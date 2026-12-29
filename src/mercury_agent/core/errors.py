"""应用层错误；由 API 边界转换为稳定的 HTTP 错误响应。"""


class ApplicationError(Exception):
    """可预期应用错误的基类。"""

    code = "application_error"
    message = "The request could not be completed."
    status_code = 500

    def __init__(self, code: str | None = None) -> None:
        super().__init__(code or self.code)
        if code is not None:
            self.code = code


class ConfigurationError(ApplicationError):
    """运行所需配置缺失或无效时抛出。"""

    code = "configuration_error"
    message = "The service is not configured."
    status_code = 503


class VisionModelNotConfiguredError(ApplicationError):
    """带图片附件的请求需要视觉模型，但尚未配置。"""

    code = "vision_model_not_configured"
    message = "The vision model is not configured."
    status_code = 422


class UpstreamModelError(ApplicationError):
    """模型服务调用失败时抛出。"""

    code = "upstream_model_error"
    message = "The model provider request failed."
    status_code = 502


class ContextWindowError(ApplicationError):
    code = "context_window_exceeded"
    message = "本轮输入超过模型可用窗口。请缩短问题、减少附件或缩小工具查询范围。"
    status_code = 422


class AgentStepLimitError(ApplicationError):
    code = "agent_step_limit"
    message = "本次任务达到执行步数上限，未能生成完整回答。"
    status_code = 503


class AgentNotFoundError(ApplicationError):
    """请求引用了当前服务未加载的 Agent。"""

    code = "agent_not_found"
    message = "The requested agent does not exist."
    status_code = 404


class ApprovalNotFoundError(ApplicationError):
    """当前 checkpoint 中不存在该审批请求，可能已处理或 ID 不匹配。"""

    code = "approval_not_found"
    message = "The approval request does not exist or was already handled."
    status_code = 404


class ServiceUnavailableError(ApplicationError):
    """应用服务尚未完成启动时抛出。"""

    code = "service_unavailable"
    message = "The service is not ready."
    status_code = 503


class MemoryUnavailableError(ApplicationError):
    """记忆功能未启用，或 Mem0 后端暂时不可用。"""

    code = "memory_unavailable"
    message = "The memory service is unavailable."
    status_code = 503


class GraphUnavailableError(ApplicationError):
    """知识图谱已启用但 Neo4j 不可达，或鉴权失败。"""

    code = "graph_unavailable"
    message = "The knowledge graph service is unavailable."
    status_code = 503


class MemoryNotFoundError(ApplicationError):
    """当前用户范围内不存在指定记忆。"""

    code = "memory_not_found"
    message = "The requested memory does not exist."
    status_code = 404


class ResourceNotFoundError(ApplicationError):
    """用户、会话或消息不存在，或不属于当前用户。"""

    code = "resource_not_found"
    message = "The requested resource does not exist."
    status_code = 404


class ResourceConflictError(ApplicationError):
    """创建资源冲突或会话归属不匹配。"""

    code = "resource_conflict"
    message = "The resource conflicts with existing data."
    status_code = 409


class AgentEditConflict(ResourceConflictError):
    code = "agent_edit_conflict"
    message = "配置已变更，请刷新并核对最新配置。"


class LocalDataUnavailableError(ApplicationError):
    """本地业务数据存储尚未初始化。"""

    code = "local_data_unavailable"
    message = "The local data service is unavailable."
    status_code = 503


class SkillStorageError(ApplicationError):
    """TOS 对象操作失败。"""

    code = "skill_storage_error"
    message = "The Skill file storage operation failed."
    status_code = 502


class SkillValidationError(ApplicationError):
    """上传的 Skill 名称或 SKILL.md 格式不合法。"""

    code = "invalid_skill"
    message = "The uploaded Skill is invalid."
    status_code = 422

    def __init__(self, code: str | None = None, message: str | None = None) -> None:
        super().__init__(code)
        if message is not None:
            self.message = message


class ImageStorageError(ApplicationError):
    """图片服务错误与 Skill 错误分开，避免向客户端泄露上游响应。"""

    code = "image_storage_failed"
    message = "图片存储服务暂时不可用，请稍后重试。"
    status_code = 502


class UploadValidationError(ApplicationError):
    """图片类型、大小或存储用户标识不合法。"""

    code = "invalid_upload"
    message = "The uploaded file is invalid."
    status_code = 422

    def __init__(self, code: str, message: str) -> None:
        super().__init__(code)
        self.message = message


class UploadNotFoundError(ApplicationError):
    """当前存储中不存在指定图片或其元数据。"""

    code = "file_not_found"
    message = "The requested file does not exist."
    status_code = 404


class UploadAccessDeniedError(ApplicationError):
    """指定图片存在，但属于另一个用户。"""

    code = "file_access_denied"
    message = "The requested file belongs to another user."
    status_code = 403
