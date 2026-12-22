"""Mem0 OSS 与 Milvus 服务或本地 Milvus Lite 的资源装配。"""

import os
from pathlib import Path
from typing import Any

from langchain_core.embeddings import Embeddings

from mercury_agent.core.config import PROJECT_ROOT, Settings
from mercury_agent.infra.local_milvus import is_local_milvus, start_local_milvus


def _milvus_uri(value: str, project_root: Path) -> str:
    """仅为 Lite 数据文件创建目录，服务地址直接交给 PyMilvus。"""
    if value.startswith(("http://", "https://")):
        return value
    path = _absolute_path(value, project_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    return str(path)


def create_mem0_client(settings: Settings) -> Any:
    """创建 Mem0 SDK，历史记录和运行文件仍保存在本地。"""
    milvus_uri = _milvus_uri(settings.memory_milvus_uri, PROJECT_ROOT)
    history_db_path = _absolute_path(settings.memory_history_db_path, PROJECT_ROOT)
    runtime_dir = _absolute_path(settings.memory_runtime_dir, PROJECT_ROOT)
    history_db_path.parent.mkdir(parents=True, exist_ok=True)
    runtime_dir.mkdir(parents=True, exist_ok=True)

    # Mem0 defaults to ~/.mem0 and enables anonymous telemetry. Keep both local
    # to this project and opt out before importing Mem0 (its setup runs at import).
    os.environ["MEM0_DIR"] = str(runtime_dir)
    os.environ.setdefault("MEM0_TELEMETRY", "false")

    from mem0 import Memory
    from volcenginesdkarkruntime import Ark

    openai_key = settings.openai_api_key.get_secret_value()
    ark_api_key = settings.ark_api_key.get_secret_value() if settings.ark_api_key else ""
    if not ark_api_key:
        raise ValueError("ARK_API_KEY is required when Mem0 uses the Volcano Ark embedder")

    if is_local_milvus(milvus_uri):
        start_local_milvus()

    llm_config: dict[str, Any] = {
        "model": settings.memory_llm_model or settings.openai_model,
        "temperature": 0,
        "api_key": openai_key,
    }
    if settings.openai_base_url:
        llm_config["openai_base_url"] = settings.openai_base_url

    ark_embeddings = VolcengineArkEmbeddings(
        client=Ark(api_key=ark_api_key),
        model=settings.memory_embedder_model,
        dimensions=settings.memory_embedding_dimensions,
    )

    config = {
        "llm": {"provider": "openai", "config": llm_config},
        "embedder": {"provider": "langchain", "config": {"model": ark_embeddings}},
        "vector_store": {
            "provider": "milvus",
            "config": {
                "collection_name": "mercury_agent_memories",
                "embedding_model_dims": settings.memory_embedding_dimensions,
                "url": milvus_uri,
            },
        },
        "history_db_path": str(history_db_path),
    }
    return Memory.from_config(config)


class VolcengineArkEmbeddings(Embeddings):
    """将 LangChain Embeddings 接口适配到火山方舟多模态向量 API。"""

    def __init__(self, *, client: Any, model: str, dimensions: int) -> None:
        self._client = client
        self._model = model
        self._dimensions = dimensions

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """逐条文本调用多模态接口，避免把多条记忆合成同一个向量。"""
        return [self._embed_one(text, query=False) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        """向量化当前对话查询。"""
        return self._embed_one(text, query=True)

    def _embed_one(self, text: str, *, query: bool) -> list[float]:
        response = self._client.multimodal_embeddings.create(
            model=self._model,
            dimensions=self._dimensions,
            encoding_format="float",
            instructions=(
                "Target_modality: text.\nInstruction:根据用户的问题检索相关的长期记忆\nQuery:"
                if query
                else "Instruction:为后续语义检索表示这条长期记忆的主要含义\nQuery:"
            ),
            input=[{"type": "text", "text": text}],
        )
        data = _field(response, "data")
        embedding = _field(data, "embedding")
        if embedding is None and isinstance(data, list) and len(data) == 1:
            embedding = _field(data[0], "embedding")
        if not isinstance(embedding, (list, tuple)) or not embedding:
            raise ValueError("Ark multimodal embedding response has no embedding vector")
        return [float(value) for value in embedding]


def _field(value: Any, name: str) -> Any:
    if isinstance(value, dict):
        return value.get(name)
    return getattr(value, name, None)


def _absolute_path(path_value: str, project_root: Path) -> Path:
    path = Path(path_value).expanduser()
    return path if path.is_absolute() else project_root / path
