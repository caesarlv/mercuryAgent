"""从环境变量和可选的 .env 文件加载并校验配置。"""

from pathlib import Path
from typing import Literal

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

    # 只有显式配置 dev 才允许应用启动本地容器。
    app_env: Literal["dev", "prod"] = "prod"
    tenants: list[dict] = Field(default_factory=list, repr=False, exclude=True)
    workspace_id: str = Field(default="", pattern="^([a-z][a-z0-9-]{0,39})?$")
    workspace_name: str = ""

    @property
    def authentication_enabled(self) -> bool:
        return bool(
            self.tenants
            or self.workspace_id
            or self.connector_access_keys
            or self.database_backend == "mysql"
        )

    @property
    def collection_suffix(self) -> str:
        return "_tenant_" + self.workspace_id.replace("-", "_") if self.workspace_id else ""

    openai_api_key: SecretStr = SecretStr("")
    openai_base_url: str | None = None
    openai_model: str = "gpt-4o-mini"
    openai_vision_model: str = ""
    volcengine_search_api_key: SecretStr | None = None
    # 图片和 Skill 可分桶部署。显式选择 TOS 后，不允许故障时静默落盘。
    tos_access_key: SecretStr | None = None
    tos_secret_key: SecretStr | None = None
    tos_endpoint: str = "https://tos-cn-beijing.volces.com"
    tos_region: str = "cn-beijing"
    tos_skill_bucket: str = "skill-container"
    tos_upload_bucket: str = "user-file"
    image_storage: Literal["local", "tos"] = "local"
    database_backend: Literal["mysql", "sqlite"] = Field(
        default_factory=lambda data: "sqlite" if data.get("app_env") == "dev" else "mysql"
    )
    data_dir: str = "./data"
    mysql_host: str = "127.0.0.1"
    mysql_port: int = Field(default=13306, ge=1, le=65535)
    mysql_database: str = Field(default="mercury", pattern=r"^[a-z][a-z0-9_]{0,20}$")
    mysql_user: str = "mercury"
    mysql_password: SecretStr | None = None

    @property
    def runtime_root(self) -> Path:
        if self.database_backend == "sqlite":
            return Path(self.sqlite_db_path).expanduser().resolve().parent
        return Path(self.data_dir).expanduser().resolve()

    # 开发环境使用 SQLite，租户数据按工作区隔离。
    sqlite_db_path: str = "./data/mercury_agent.sqlite3"
    memory_enabled: bool = True
    memory_milvus_uri: str = "http://127.0.0.1:19530"
    memory_history_db_path: str = "./data/mem0_history.db"
    memory_runtime_dir: str = "./data/mem0_runtime"
    memory_user_id: str = "local-user"
    memory_app_id: str = "mercury-agent"
    memory_llm_model: str | None = None
    memory_extraction_timeout_seconds: int = Field(default=90, ge=1, le=300)
    memory_embedder_model: str = "doubao-embedding-vision-251215"
    memory_embedding_dimensions: int = 2048
    memory_auto_capture_enabled: bool = True
    memory_capture_mode: Literal["mem0", "batch"] = "mem0"
    memory_session_idle_seconds: int = Field(default=600, ge=0, le=86400)
    memory_session_max_turns: int = Field(default=24, ge=2, le=48)
    memory_dream_interval_seconds: int = Field(default=21600, ge=60, le=604800)
    memory_search_top_k: int = Field(default=5, ge=1, le=20)
    memory_min_score: float = Field(default=0.45, ge=0, le=1)
    memory_recall_timeout: float = Field(default=3, gt=0, le=30)
    ark_api_key: SecretStr | None = None
    # 知识图谱（Neo4j）：默认关闭。dev 按需启动本地容器。
    graph_enabled: bool = False
    # 可只启用文档图谱。个人图谱还要求 MEMORY_ENABLED、GRAPH_ENABLED 均开启。
    memory_graph_enabled: bool = True
    neo4j_uri: str = "bolt://127.0.0.1:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: SecretStr = SecretStr("mercury-kg")
    # 留空走 OPENAI_MODEL；Graphiti 抽取对结构化输出能力敏感，可单独指定更强模型。
    graph_extraction_model: str | None = None
    # 每段包含实体、关系、去重等多次请求。总预算和单次 HTTP 读取超时分开设置。
    graph_episode_timeout_seconds: int = Field(default=900, ge=1, le=3600)
    graph_model_timeout_seconds: int = Field(default=600, ge=1, le=1800)
    # 百炼文本重排：知识库检索与图谱检索的候选重排。不配置 key 则全部走本地融合。
    # DashScope 原生接口（兼容层没有 /rerank 端点），base_url 可指向专属网关。
    bailian_rerank_api_key: SecretStr | None = None
    bailian_rerank_base_url: str = "https://dashscope.aliyuncs.com"
    bailian_rerank_model: str = "qwen3.7-text-rerank"
    # graph_search 从种子实体向外扩展的最大跳数。
    graph_search_max_hops: int = Field(default=2, ge=1, le=3)
    # 单次图谱检索超时，超时后由工具或知识库问答降级为普通原文检索。
    graph_search_timeout_seconds: int = Field(default=15, ge=1, le=300)
    # 图谱检索阈值：向量余弦下限、Graphiti 重排/融合分数下限、合并重排的绝对与相对下限。
    graph_search_sim_min_score: float = Field(default=0.6, ge=0, le=1)
    graph_rerank_min_score: float = Field(default=0.3, ge=0, le=1)
    graph_merge_rerank_min_score: float = Field(default=0.2, ge=0, le=1)
    graph_merge_rerank_ratio: float = Field(default=0.5, ge=0, le=1)
    mcp_filesystem_root: str = "./mcp_workspace"
    agent_definitions_dir: str = "./agent_definitions"
    # 评估基线（P0）：黄金集路径、judge 模型与单条超时。
    eval_golden_set_path: str = "./eval/golden_set.jsonl"
    eval_judge_model: str | None = None
    eval_case_timeout_seconds: int = 120
