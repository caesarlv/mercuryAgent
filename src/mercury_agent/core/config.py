"""从环境变量和可选的 .env 文件加载并校验配置。"""

from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from mercury_agent.connectors.config import ConnectorSettings

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings, ConnectorSettings):
    """运行配置；密钥在转换为字符串时仍保持遮蔽。"""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
        hide_input_in_errors=True,
    )

    openai_api_key: SecretStr = SecretStr("")
    openai_base_url: str | None = None
    openai_model: str = "gpt-4o-mini"
    openai_vision_model: str = ""
    volcengine_search_api_key: SecretStr | None = None
    # TOS 为 Skill 正文提供对象存储；endpoint 不包含 bucket 名。
    tos_access_key: SecretStr | None = None
    tos_secret_key: SecretStr | None = None
    tos_endpoint: str = "https://tos-cn-beijing.volces.com"
    tos_region: str = "cn-beijing"
    tos_skill_bucket: str = "skill-container"
    # 多模态图片附件的 TOS bucket，与 Skill 存储同账号不同桶。
    tos_upload_bucket: str = "upload-container"
    sqlite_db_path: str = "./data/mercury_agent.sqlite3"
    memory_enabled: bool = True
    memory_milvus_uri: str = "./data/mem0_milvus.db"
    memory_history_db_path: str = "./data/mem0_history.db"
    memory_runtime_dir: str = "./data/mem0_runtime"
    memory_user_id: str = "local-user"
    memory_app_id: str = "mercury-agent"
    memory_llm_model: str | None = None
    memory_embedder_model: str = "doubao-embedding-vision-251215"
    memory_embedding_dimensions: int = 2048
    memory_auto_capture_enabled: bool = True
    memory_session_idle_seconds: int = Field(default=600, ge=0, le=86400)
    memory_session_max_turns: int = Field(default=24, ge=2, le=48)
    memory_dream_interval_seconds: int = Field(default=21600, ge=60, le=604800)
    memory_search_top_k: int = Field(default=5, ge=1, le=20)
    memory_min_score: float = Field(default=0.45, ge=0, le=1)
    memory_recall_timeout: float = Field(default=3, gt=0, le=30)
    ark_api_key: SecretStr | None = None
    mcp_filesystem_root: str = "./mcp_workspace"
    agent_definitions_dir: str = "./agent_definitions"
    # 评估基线（P0）：黄金集路径、judge 模型与单条超时。
    eval_golden_set_path: str = "./eval/golden_set.jsonl"
    eval_judge_model: str | None = None
    eval_case_timeout_seconds: int = 120
