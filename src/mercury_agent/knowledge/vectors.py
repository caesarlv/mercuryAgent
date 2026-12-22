"""知识库的同步向量边界。文件正文留在本地文档库，Milvus 仅存向量和检索键。"""

from __future__ import annotations

import hashlib
import math
import re
import threading
from collections.abc import Iterator
from contextlib import closing, contextmanager, suppress
from http.client import HTTPConnection, HTTPException
from typing import TYPE_CHECKING

from mercury_agent.core.config import Settings

if TYPE_CHECKING:
    from pymilvus import MilvusClient
    from volcenginesdkarkruntime import Ark

_QUERY = "Target_modality: text.\nInstruction:检索能够回答该问题的相关技术文档片段\nQuery:"
_DOCUMENT = "Instruction:为技术文档检索表示片段中的核心原理、关键术语与实现细节\nQuery:"
_SCOPE = "kb_id == {kb} and version_id in {versions} and fingerprint == {signature}"
_TIMEOUT = 3.0
_INDEX = "embedding_hnsw"


class KnowledgeVectors:
    """工作线程与检索线程共享一条专用 Milvus 连接，Ark 客户端按线程复用。"""

    def __init__(
        self, settings: Settings, *, collection_name: str = "mercury_agent_knowledge"
    ) -> None:
        if (
            not re.fullmatch(r"[a-zA-Z_][a-zA-Z_0-9]{0,254}", collection_name)
            or collection_name.lower() == "mercury_agent_memories"
        ):
            raise ValueError("知识库必须使用独立的 Milvus 集合")
        self._name = collection_name
        self._uri = settings.memory_milvus_uri.rstrip("/")
        self._key = settings.ark_api_key
        self._model = settings.memory_embedder_model.strip()
        self._dim = settings.memory_embedding_dimensions
        pipeline = f"knowledge-v1|{self._model}|{self._dim}|{_QUERY}|{_DOCUMENT}"
        self._fingerprint = hashlib.sha256(pipeline.encode()).hexdigest()
        self._lock = threading.Lock()
        self._client: MilvusClient | None = None
        self._offline = threading.Event()
        self._ark_lock = threading.Lock()
        self._ark: dict[threading.Thread, Ark] = {}

    @property
    def fingerprint(self) -> str:
        return self._fingerprint

    @property
    def configured(self) -> bool:
        return bool(
            self._uri in {"http://127.0.0.1:19530", "http://localhost:19530"}
            and self._key
            and self._key.get_secret_value().strip()
            and self._model
            and self._dim > 0
        )

    def available(self) -> bool:
        """仅探测本机状态，不发起模型调用，也不唤醒 Colima。"""
        if not self.configured:
            return False
        try:
            with closing(HTTPConnection("127.0.0.1", 9091, timeout=0.4)) as conn:
                conn.request("GET", "/healthz")
                with conn.getresponse() as response:
                    if response.status == 200 and response.read(16).strip() == b"OK":
                        return True
        except (OSError, HTTPException):
            pass
        self._offline.set()
        return False

    def _ark_client(self) -> Ark:
        from volcenginesdkarkruntime import Ark

        if self._key is None:
            raise RuntimeError("知识库向量服务未配置")
        thread = threading.current_thread()
        with self._ark_lock:
            if thread not in self._ark:
                self._ark[thread] = Ark(
                    api_key=self._key.get_secret_value(), timeout=8.0, max_retries=0
                )
            return self._ark[thread]

    def _validate(self, vector: list[float]) -> list[float]:
        if len(vector) != self._dim or not all(map(math.isfinite, vector)) or not any(vector):
            raise ValueError("知识库向量格式不正确")
        return vector

    def embed(self, text: str, *, query: bool = False) -> list[float]:
        if not self.available():
            raise RuntimeError("本机知识库向量服务不可用")
        try:
            result = self._ark_client().multimodal_embeddings.create(
                model=self._model,
                dimensions=self._dim,
                encoding_format="float",
                instructions=_QUERY if query else _DOCUMENT,
                input=[{"type": "text", "text": text}],
            )
            data = result.data
            if isinstance(data, list):
                data = data[0]
            values = data["embedding"] if isinstance(data, dict) else data.embedding
            return self._validate([float(x) for x in values])
        except Exception:
            raise RuntimeError("知识库向量生成失败") from None

    def _prepare(self, client: MilvusClient) -> None:
        from pymilvus import DataType

        name = self._name
        keys = ("chunk_id", "kb_id", "version_id", "fingerprint")
        index = None
        if not client.has_collection(name, timeout=_TIMEOUT):
            schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
            for key in keys:
                schema.add_field(
                    key, DataType.VARCHAR, is_primary=key == "chunk_id", max_length=128
                )
            schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=self._dim)
            client.create_collection(
                name, schema=schema, consistency_level="Strong", timeout=_TIMEOUT
            )
        else:
            info = client.describe_collection(name, timeout=_TIMEOUT)
            fields = {f["name"]: f for f in info["fields"]}
            if (
                set(fields) != {*keys, "embedding"}
                or not fields["chunk_id"].get("is_primary")
                or any(fields[key]["type"] != DataType.VARCHAR for key in keys)
                or fields["embedding"]["type"] != DataType.FLOAT_VECTOR
                or int(fields["embedding"]["params"]["dim"]) != self._dim
            ):
                raise ValueError("已有知识库集合结构不匹配")
            index = client.describe_index(name, _INDEX, timeout=_TIMEOUT)

        # 建表与索引是不同的 RPC，中断后从缺失的索引继续，不删除或替换已有集合。
        if index is None:
            params = client.prepare_index_params()
            params.add_index(
                field_name="embedding",
                index_name=_INDEX,
                index_type="HNSW",
                metric_type="COSINE",
                params={"M": 16, "efConstruction": 200},
            )
            client.create_index(name, params, timeout=10)
        elif (
            index["field_name"] != "embedding"
            or index["index_type"] != "HNSW"
            or index["metric_type"] != "COSINE"
        ):
            raise ValueError("已有知识库索引结构不匹配")
        client.load_collection(name, timeout=10)

    def _disconnect(self) -> None:
        if self._client is not None:
            with suppress(Exception):
                self._client.close()
            self._client = None

    @contextmanager
    def _session(self) -> Iterator[MilvusClient]:
        if not self.available():
            raise RuntimeError("本机知识库向量服务不可用")
        with self._lock:
            try:
                if self._offline.is_set():
                    self._disconnect()
                    self._offline.clear()
                if self._client is None:
                    from pymilvus import MilvusClient

                    self._client = MilvusClient(uri=self._uri, dedicated=True, timeout=_TIMEOUT)
                    self._prepare(self._client)
                yield self._client
            except Exception:
                self._disconnect()
                raise RuntimeError("知识库向量操作失败") from None

    def upsert(self, kb_id: str, version_id: str, rows: list[tuple[str, list[float]]]) -> None:
        if not rows:
            return
        data = [
            {
                "chunk_id": chunk_id,
                "kb_id": kb_id,
                "version_id": version_id,
                "fingerprint": self.fingerprint,
                "embedding": self._validate(vector),
            }
            for chunk_id, vector in rows
        ]
        with self._session() as client:
            result = client.upsert(self._name, data=data, timeout=_TIMEOUT)
            if result["upsert_count"] != len(rows):
                raise RuntimeError("未写入全部知识片段")

    def search(
        self, kb_id: str, version_ids: list[str], vector: list[float], limit: int
    ) -> list[tuple[str, float]]:
        if not version_ids or limit < 1:
            return []
        with self._session() as client:
            hits = client.search(
                self._name,
                data=[self._validate(vector)],
                anns_field="embedding",
                filter=_SCOPE,
                filter_params={"kb": kb_id, "versions": version_ids, "signature": self.fingerprint},
                search_params={"metric_type": "COSINE", "params": {"ef": max(limit, 128)}},
                consistency_level="Strong",
                limit=limit,
                timeout=_TIMEOUT,
            )
            # 不同版本的服务端可能返回主键原名或兼容字段 id。
            pairs = [
                (str(hit["chunk_id"] if "chunk_id" in hit else hit["id"]), float(hit["distance"]))
                for hit in hits[0]
            ]
            return sorted(pairs, key=lambda pair: pair[1], reverse=True)[:limit]

    def delete_version(self, kb_id: str, version_id: str) -> None:
        with self._session() as client:
            client.delete(
                self._name,
                filter="kb_id == {kb} and version_id == {version}",
                filter_params={"kb": kb_id, "version": version_id},
                consistency_level="Strong",
                timeout=_TIMEOUT,
            )

    def close(self) -> None:
        with self._lock:
            self._disconnect()
        with self._ark_lock:
            for ark in self._ark.values():
                with suppress(Exception):
                    ark.close()
            self._ark.clear()
