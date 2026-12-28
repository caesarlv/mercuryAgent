"""只适配当前 Mem0 实例的 Milvus 全文索引，不修改已有集合或历史记录。"""

import json
import logging
from copy import copy

logger = logging.getLogger(__name__)


def _analyzer(store) -> str:
    """读取实际字段配置。自定义分词器沿用建库时的设置。"""
    try:
        schema = store.client.describe_collection(store.collection_name, timeout=2)
        field = next(f for f in schema["fields"] if f["name"] == "text")
        params = field.get("params", {})
        if params.get("multi_analyzer_params"):
            return "custom"
        analyzer = params.get("analyzer_params") or {}
        if isinstance(analyzer, str):
            analyzer = json.loads(analyzer)
        if analyzer in ({}, {"type": "standard"}):
            return "standard"
        return analyzer.get("type", "custom")
    except Exception as exc:
        logger.warning("memory_analyzer_check_failed error=%s", type(exc).__name__)
        return "unknown"


def configure_memory_store(client) -> bool:
    """Mem0 创建完集合再调用。返回是否已配置中文 BM25，旧版纯向量集合照常使用。"""
    store = getattr(client, "vector_store", None)
    if isinstance(store, _MemoryMilvus):
        return store.chinese_bm25
    if getattr(store, "_has_bm25_schema", None) is not True:
        return False
    vector_config = getattr(getattr(client, "config", None), "vector_store", None)
    url = getattr(getattr(vector_config, "config", None), "url", None)
    if not isinstance(url, str):
        return False
    # Lite 不保证有 RunAnalyzer RPC。仍需修正 L2 分数对稀疏排序的影响。
    mode = _analyzer(store) if url.startswith(("http://", "https://")) else "lite"
    client.vector_store = _MemoryMilvus(store, mode)
    return client.vector_store.chinese_bm25


class _MemoryMilvus:
    """保留 SDK 的过滤、持久化和融合逻辑。只处理分词输入与稀疏分数方向。"""

    def __init__(self, store, mode):
        self._store = store
        self._mode = mode
        self.chinese_bm25 = mode in ("standard", "chinese")
        # Mem0 2.2.1 共用 _parse_output，把稀疏命中也按 L2 距离取了倒数。
        # 只给关键词检索使用的浅副本标注 BM25，复用连接，避免并发修改稠密度量。
        self._sparse = copy(store)
        self._sparse.metric_type = "BM25"

    def __getattr__(self, name):
        return getattr(self._store, name)

    def _analyze(self, texts):
        """默认字段按空格识别词界，先用同一 Milvus 的中文分词器拆词。"""
        if self._mode == "chinese":
            return texts
        if self._mode == "standard":
            if all(text.isascii() for text in texts):
                return texts
            try:
                rows = self.client.run_analyzer(
                    texts=texts, analyzer_params={"type": "chinese"}, timeout=1
                )
                # PyMilvus 2.6 返回 AnalyzeResult，部分版本直接返回词元列表。
                return [
                    " ".join(getattr(row, "tokens", row)) or None
                    for _, row in zip(texts, rows, strict=True)
                ]
            except Exception as exc:
                logger.warning("memory_tokenization_failed error=%s", type(exc).__name__)
        return [None] * len(texts)

    def _payloads(self, payloads):
        texts = [p.get("text_lemmatized") or p.get("data", "") for p in payloads]
        prepared = []
        for payload, tokens in zip(payloads, self._analyze(texts), strict=True):
            # Mem0 只使用 text_lemmatized 构造全文字段。保留 data 原文及其哈希。
            row = dict(payload)
            row.pop("mercury_bm25", None)
            if tokens and len(tokens.encode()) <= 65535:
                row.update(text_lemmatized=tokens, mercury_bm25="zh-v1")
            prepared.append(row)
        return prepared

    def insert(self, ids, vectors, payloads, **kwargs):
        return self._store.insert(ids, vectors, self._payloads(payloads), **kwargs)

    def update(self, vector_id=None, vector=None, payload=None):
        if payload is not None:
            payload = self._payloads([payload])[0]
        return self._store.update(vector_id=vector_id, vector=vector, payload=payload)

    def keyword_search(self, query, top_k=5, filters=None):
        tokens = self._analyze([query])[0]
        # 携带整句兼容未分词的旧记录。新记录和查询使用相同的中文词界。
        if tokens and tokens != query:
            query = tokens + " " + query
        hits = self._sparse.keyword_search(query, top_k=top_k, filters=filters)
        if hits is None:
            logger.warning("memory_bm25_unavailable")
        return hits
