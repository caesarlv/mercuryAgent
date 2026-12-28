"""本机 Milvus 混合索引。存储词元、稠密向量和检索键，按当前版本回关系库取原文。"""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
from collections.abc import Iterator
from contextlib import closing, contextmanager, suppress
from http.client import HTTPConnection, HTTPException
from typing import TYPE_CHECKING

from mercury_agent.core.config import Settings

from .ranking import RRF_K, bm25_text

if TYPE_CHECKING:
    from pymilvus import MilvusClient
    from volcenginesdkarkruntime import Ark

_QUERY = "Target_modality: text.\nInstruction:检索能够回答该问题的相关技术文档片段\nQuery:"
_DOCUMENT = "Instruction:为技术文档检索表示片段中的核心原理、关键术语与实现细节\nQuery:"
_SCOPE = "kb_id == {kb} and version_id in {versions} and fingerprint == {signature}"
_TIMEOUT = 3.0
_COLLECTION = "mercury_agent_knowledge_v2"
_LEGACY = "mercury_agent_knowledge"
_INDEXES = (
    ("embedding", "embedding_hnsw", "HNSW", "COSINE", {"M": 16, "efConstruction": 200}),
    (
        "sparse",
        "sparse_bm25",
        "SPARSE_INVERTED_INDEX",
        "BM25",
        {"inverted_index_algo": "DAAT_MAXSCORE"},
    ),
)
_ANALYZER = {"tokenizer": "whitespace"}
_KEYS = ("chunk_id", "kb_id", "version_id", "fingerprint")


class KnowledgeVectors:
    """工作线程与检索线程共享一条专用 Milvus 连接，Ark 客户端按线程复用。"""

    def __init__(self, settings: Settings, *, collection_name: str = _COLLECTION) -> None:
        if not re.fullmatch(
            r"[a-zA-Z_][a-zA-Z_0-9]{0,254}", collection_name
        ) or collection_name.lower() in {"mercury_agent_memories", _LEGACY}:
            raise ValueError("知识库必须使用独立的 Milvus 集合")
        self._name = collection_name + getattr(settings, "collection_suffix", "")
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
    def collection_name(self) -> str:
        return self._name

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
        return self._embed_text(text, _QUERY if query else _DOCUMENT)

    def embed_tool(self, text: str) -> list[float]:
        """连接器只借用 Ark 客户端，不需要启动 Milvus 或创建知识库索引。"""
        return self._embed_text(text, "Instruction:表示用户需求或工具用途，匹配相关工具\nQuery:")

    def embed_graph(self, text: str) -> list[float]:
        """图谱 episode 与事实向量只走 Ark，不依赖 Milvus 在线。"""
        return self._embed_text(
            text, "Instruction:表示知识文档片段中的实体与关系，用于图谱检索\nQuery:"
        )

    def _embed_text(self, text: str, instructions: str) -> list[float]:
        try:
            result = self._ark_client().multimodal_embeddings.create(
                model=self._model,
                dimensions=self._dim,
                encoding_format="float",
                instructions=instructions,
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
        from pymilvus import DataType, Function, FunctionType

        name = self._name
        exists = client.has_collection(name, timeout=_TIMEOUT)
        if not exists:
            schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
            for key in _KEYS:
                schema.add_field(
                    key, DataType.VARCHAR, is_primary=key == "chunk_id", max_length=128
                )
            # 复用关键词检索的中文二元组和完整技术编号。两路用同样的词界，BM25 由 Milvus 计算。
            schema.add_field(
                "tokens",
                DataType.VARCHAR,
                max_length=65535,
                enable_analyzer=True,
                analyzer_params=_ANALYZER,
            )
            schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)
            schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=self._dim)
            schema.add_function(
                Function(
                    name="tokens_bm25",
                    input_field_names=["tokens"],
                    output_field_names=["sparse"],
                    function_type=FunctionType.BM25,
                )
            )
            client.create_collection(name, schema=schema, consistency_level="Strong", timeout=10)
        else:
            info = client.describe_collection(name, timeout=_TIMEOUT)
            fields = {f["name"]: f for f in info["fields"]}
            analyzer = fields.get("tokens", {}).get("params", {}).get("analyzer_params")
            if isinstance(analyzer, str):
                analyzer = json.loads(analyzer)
            if (
                set(fields) != {*_KEYS, "tokens", "sparse", "embedding"}
                or not fields["chunk_id"].get("is_primary")
                or any(fields[key]["type"] != DataType.VARCHAR for key in (*_KEYS, "tokens"))
                or fields["embedding"]["type"] != DataType.FLOAT_VECTOR
                or int(fields["embedding"]["params"]["dim"]) != self._dim
                or fields["sparse"]["type"] != DataType.SPARSE_FLOAT_VECTOR
                or analyzer != _ANALYZER
                or not any(
                    f["type"] == FunctionType.BM25
                    and list(f["input_field_names"]) == ["tokens"]
                    and list(f["output_field_names"]) == ["sparse"]
                    for f in info.get("functions", [])
                )
            ):
                raise ValueError("已有知识库集合结构不匹配")

        # 两个索引独立创建。重连时只补齐缺失的索引，拒绝覆盖已有异构集合。
        additions = client.prepare_index_params()
        for field, key, kind, metric, options in _INDEXES:
            index = client.describe_index(name, key, timeout=_TIMEOUT) if exists else None
            if index is None:
                additions.add_index(
                    field_name=field,
                    index_name=key,
                    index_type=kind,
                    metric_type=metric,
                    params=options,
                )
            elif (index["field_name"], index["index_type"], index["metric_type"]) != (
                field,
                kind,
                metric,
            ):
                raise ValueError("已有知识库索引结构不匹配")
        if len(additions):
            client.create_index(name, additions, timeout=15)
        client.load_collection(name, timeout=15)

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

    def upsert(self, kb_id: str, version_id: str, rows: list[tuple[str, list[float], str]]) -> None:
        if not rows:
            return
        data = [
            {
                "chunk_id": chunk_id,
                "kb_id": kb_id,
                "version_id": version_id,
                "fingerprint": self.fingerprint,
                "embedding": self._validate(vector),
                "tokens": bm25_text(content),
            }
            for chunk_id, vector, content in rows
        ]
        with self._session() as client:
            result = client.upsert(self._name, data=data, timeout=_TIMEOUT)
            if result["upsert_count"] != len(rows):
                raise RuntimeError("未写入全部知识片段")

    @staticmethod
    def _pairs(hits: list, limit: int) -> list[tuple[str, float]]:
        pairs = [
            (str(h["chunk_id"] if "chunk_id" in h else h["id"]), float(h["distance"]))
            for h in hits[0]
        ]
        return sorted(pairs, key=lambda pair: pair[1], reverse=True)[:limit]

    def _retrieve(
        self,
        kb_id: str,
        version_ids: list[str],
        limit: int,
        *,
        text: str | None = None,
        vector: list[float] | None = None,
        excluded_chunks: frozenset[str] = frozenset(),
    ) -> list[tuple[str, float]]:
        from pymilvus import AnnSearchRequest, RRFRanker

        if not version_ids or limit < 1:
            return []
        scope = {"kb": kb_id, "versions": version_ids, "signature": self.fingerprint}
        expression = _SCOPE
        if excluded_chunks:
            expression += " and chunk_id not in {excluded}"
            scope["excluded"] = sorted(excluded_chunks)
        branches = []
        if text is not None:
            tokens = bm25_text(text, query=True)
            if not tokens:
                return []
            branches.append(("sparse", [tokens], {"metric_type": "BM25"}))
        if vector is not None:
            branches.append(
                (
                    "embedding",
                    [self._validate(vector)],
                    {"metric_type": "COSINE", "params": {"ef": max(limit, 128)}},
                )
            )
        with self._session() as client:
            if len(branches) == 2:
                # Milvus 对两个子查询分别过滤。一次 RPC 完成召回和 RRF，返回的是融合分。
                reqs = [
                    AnnSearchRequest(data, field, params, limit, expr=expression, expr_params=scope)
                    for field, data, params in branches
                ]
                hits = client.hybrid_search(
                    self._name,
                    reqs=reqs,
                    ranker=RRFRanker(k=RRF_K),
                    limit=limit,
                    consistency_level="Strong",
                    timeout=_TIMEOUT,
                )
            else:
                field, data, params = branches[0]
                hits = client.search(
                    self._name,
                    data=data,
                    anns_field=field,
                    filter=expression,
                    filter_params=scope,
                    search_params=params,
                    consistency_level="Strong",
                    limit=limit,
                    timeout=_TIMEOUT,
                )
            return self._pairs(hits, limit)

    def search(
        self,
        kb_id: str,
        version_ids: list[str],
        vector: list[float],
        limit: int,
        *,
        excluded_chunks: frozenset[str] = frozenset(),
    ) -> list[tuple[str, float]]:
        return self._retrieve(
            kb_id, version_ids, limit, vector=vector, excluded_chunks=excluded_chunks
        )

    def bm25(
        self,
        kb_id: str,
        version_ids: list[str],
        query: str,
        limit: int,
        *,
        excluded_chunks: frozenset[str] = frozenset(),
    ) -> list[tuple[str, float]]:
        return self._retrieve(
            kb_id, version_ids, limit, text=query, excluded_chunks=excluded_chunks
        )

    def hybrid(
        self,
        kb_id: str,
        version_ids: list[str],
        query: str,
        vector: list[float],
        limit: int,
        *,
        excluded_chunks: frozenset[str] = frozenset(),
    ) -> list[tuple[str, float]]:
        return self._retrieve(
            kb_id, version_ids, limit, text=query, vector=vector, excluded_chunks=excluded_chunks
        )

    def delete_version(self, kb_id: str, version_id: str) -> None:
        with self._session() as client:
            names = [self._name]
            # 升级期间也要清除旧版同一文档的投影；独立测试集合绝不会操作生产集合。
            if self._name == _COLLECTION and client.has_collection(_LEGACY, timeout=_TIMEOUT):
                legacy = client.describe_collection(_LEGACY, timeout=_TIMEOUT)
                if {f["name"] for f in legacy["fields"]} != {*_KEYS, "embedding"}:
                    raise ValueError("旧版集合结构不匹配")
                names.append(_LEGACY)
            for name in names:
                client.delete(
                    name,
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
