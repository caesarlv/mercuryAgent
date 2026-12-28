"""百炼文本重排客户端。

知识库检索与图谱检索共用的候选重排。百炼的 rerank 模型只有 DashScope 原生接口
（OpenAI 兼容层没有 /rerank 端点），请求体与返回示例：

    POST {base}/api/v1/services/rerank/text-rerank/text-rerank
    {"model": "...", "input": {"query": "...", "documents": ["...", ...]}}
    {"output": {"results": [{"index": 0, "relevance_score": 0.87}, ...]}}
"""

import logging
from time import perf_counter

import httpx

from mercury_agent.core.config import Settings

_log = logging.getLogger(__name__)

_RERANK_PATH = "/api/v1/services/rerank/text-rerank/text-rerank"
_TIMEOUT = httpx.Timeout(10.0)


class BailianReranker:
    """同步客户端；图谱适配器在自己的事件循环线程里包一层即可复用。"""

    def __init__(self, settings: Settings) -> None:
        self._api_key = (
            settings.bailian_rerank_api_key.get_secret_value()
            if settings.bailian_rerank_api_key
            else None
        )
        self._base_url = settings.bailian_rerank_base_url.rstrip("/")
        self._model = settings.bailian_rerank_model

    @property
    def enabled(self) -> bool:
        return bool(self._api_key)

    def rerank(self, query: str, documents: list[str]) -> list[float]:
        """返回与输入文档顺序一一对应的相关性分数；调用方自行决定排序取舍。"""
        if not documents:
            return []
        started = perf_counter()
        response = httpx.post(
            f"{self._base_url}{_RERANK_PATH}",
            headers={"Authorization": f"Bearer {self._api_key}"},
            json={
                "model": self._model,
                "input": {"query": query, "documents": documents},
                "parameters": {"return_documents": False},
            },
            timeout=_TIMEOUT,
        )
        response.raise_for_status()
        scores = [0.0] * len(documents)
        for item in response.json()["output"]["results"]:
            scores[item["index"]] = float(item["relevance_score"])
        _log.info(
            "bailian rerank model=%s query=%r docs=%d best=%.4f elapsed_ms=%d",
            self._model,
            query,
            len(documents),
            max(scores, default=0.0),
            round((perf_counter() - started) * 1000),
        )
        return scores
