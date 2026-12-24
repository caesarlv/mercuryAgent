"""Mem0 OSS 与 Milvus 服务或本地 Milvus Lite 的资源装配。"""

import json
import logging
import os
import re
import subprocess
import threading
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from langchain_core.embeddings import Embeddings

from mercury_agent.core.config import PROJECT_ROOT, Settings
from mercury_agent.core.errors import MemoryUnavailableError
from mercury_agent.infra.local_milvus import is_local_milvus, start_local_milvus

logger = logging.getLogger(__name__)


def _milvus_uri(value: str, project_root: Path) -> str:
    """仅为 Lite 数据文件创建目录，服务地址直接交给 PyMilvus。"""
    if value.startswith(("http://", "https://")):
        parts = urlsplit(value)
        if not parts.hostname or parts.port == 0:
            raise ValueError("请检查 MEMORY_MILVUS_URI 的主机和端口")
        return value
    path = _absolute_path(value, project_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    return str(path)


def _connection_failure(exc: Exception) -> bool:
    """只对连接和本地启动脚本故障重试。配置、鉴权及集合结构错误应直接报告。"""
    if isinstance(exc, (ConnectionError, TimeoutError, subprocess.SubprocessError)):
        return True
    if isinstance(exc, (ValueError, TypeError, ImportError, OSError)):
        return False
    from grpc import RpcError, StatusCode
    from pymilvus.client.types import Status
    from pymilvus.exceptions import ConnectError, MilvusException, MilvusUnavailableException

    # PyMilvus 会将底层 gRPC 鉴权失败也包装成 CONNECT_FAILED，优先看根因。
    cause = exc.__cause__ or exc
    if isinstance(cause, RpcError) and hasattr(cause, "code"):
        return cause.code() in (StatusCode.UNAVAILABLE, StatusCode.DEADLINE_EXCEEDED)
    return isinstance(exc, (ConnectError, MilvusUnavailableException)) or (
        type(exc) is MilvusException and exc.code == Status.CONNECT_FAILED
    )


class ConnectingMem0:
    """仅在 Milvus 服务冷启动缓慢或断开时代理 SDK。调用方不等待重连。"""

    def __init__(self):
        self._client = None
        self._error = None
        self._lock = threading.Lock()
        self._closed = threading.Event()
        self._first = threading.Event()

    @property
    def connecting(self) -> bool:
        return self._client is None and self._error is None

    def __getattr__(self, name):
        client = self._client
        if client is None:
            raise MemoryUnavailableError
        return getattr(client, name)

    def start(self, connect: Callable[[bool], Any], *, timeout=3.0, retry=5.0):
        # 首次正常连接仍返回原 SDK。慢启动沿用同一个连接尝试，避免超时后重复建库。
        thread = threading.Thread(
            target=self._run, args=(connect, retry), name="mem0-connect", daemon=True
        )
        thread.start()
        if self._first.wait(timeout):
            if self._error is not None:
                raise self._error
            if self._client is not None:
                return self._client
        logger.warning("memory_index_start_deferred")
        return self

    def _run(self, connect, retry):
        while not self._closed.is_set():
            try:
                client = connect(not self._first.is_set())
            except Exception as exc:
                if not _connection_failure(exc):
                    self._error = exc
                    logger.error(
                        "memory_index_start_failed", extra={"error_type": type(exc).__name__}
                    )
                    return
            else:
                with self._lock:
                    if not self._closed.is_set():
                        self._client = client
                        logger.info("memory_index_connected")
                        return
                # 关闭服务后才返回的 SDK 也必须释放。
                if close := getattr(client, "close", None):
                    close()
                return
            finally:
                self._first.set()
            self._closed.wait(retry)
            retry = min(60, retry * 2)

    def close(self):
        with self._lock:
            self._closed.set()
            client, self._client = self._client, None
        if close := getattr(client, "close", None):
            close()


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

    def connect(first: bool):
        # 只在进程启动时尝试拉起本机服务。手动停库后不由重连循环重新启动。
        if first and is_local_milvus(milvus_uri):
            start_local_milvus()
        client = Memory.from_config(config)
        client.llm = ChineseExtraction(client.llm)
        return client

    if milvus_uri.startswith(("http://", "https://")):
        return ConnectingMem0().start(connect)
    return connect(True)


class ChineseExtraction:
    """在 Mem0 将事实向量化之前校验语言。模型沿用英文模板时，仅重试一次。"""

    def __init__(self, llm: Any):
        self.llm = llm

    def generate_response(self, messages, **kwargs):
        if kwargs.get("response_format") != {"type": "json_object"}:
            return self.llm.generate_response(messages=messages, **kwargs)
        instruction = (
            "请保持原有 JSON 结构。memory 数组内每条 text 一律使用简体中文陈述，"
            "保留人名、产品名、代码和数值。无符合条件的事实就返回空数组。"
        )
        for _ in range(2):
            prompt = [*messages, {"role": "user", "content": instruction}]
            raw = self.llm.generate_response(messages=prompt, **kwargs)
            try:
                data = json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip()))
                entries = data["memory"]
                if isinstance(entries, list) and all(
                    isinstance(e, dict)
                    and isinstance(e.get("text"), str)
                    and re.search("[一-鿿]", e["text"])
                    and not re.search(
                        r"(?i)^(?:user |the user |in (?:the |20)|on [a-z]+ \d)", e["text"].strip()
                    )
                    for e in entries
                ):
                    return json.dumps(data, ensure_ascii=False)
            except (ValueError, KeyError, TypeError, AttributeError):
                pass
            instruction = "上一次结果不符合要求。" + instruction
        raise ValueError("记忆提取未返回合规的中文事实")


def milvus_catalog(client: Any, user_id: str) -> list[dict]:
    """常用小集合走 SDK。大集合通过游标分批读取元数据，避免 Milvus 单次查询上限。"""
    first = client.get_all(filters={"user_id": user_id}, top_k=256, show_expired=True)["results"]
    today = datetime.now(UTC).date()

    def active(row):
        try:
            return (
                not row.get("expiration_date")
                or date.fromisoformat(row["expiration_date"]) >= today
            )
        except (TypeError, ValueError):
            return True

    if len(first) < 256:
        return [row for row in first if active(row)]
    store = client.vector_store
    iterator = store.client.query_iterator(
        collection_name=store.collection_name,
        filter='metadata["user_id"] == ' + json.dumps(user_id, ensure_ascii=False),
        output_fields=["id", "metadata"],
        batch_size=256,
    )
    records = []
    try:
        while batch := iterator.next():
            for row in batch:
                meta = dict(row["metadata"])
                if meta.get("user_id") != user_id or not active(meta):
                    continue
                item = {"id": row["id"], "memory": meta.pop("data", "")}
                meta.pop("text_lemmatized", None)
                for key in (
                    "user_id",
                    "agent_id",
                    "run_id",
                    "actor_id",
                    "role",
                    "attributed_to",
                    "created_at",
                    "updated_at",
                    "hash",
                    "expiration_date",
                ):
                    if key in meta:
                        item[key] = meta.pop(key)
                if meta:
                    item["metadata"] = meta
                records.append(item)
    finally:
        iterator.close()
    return records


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
