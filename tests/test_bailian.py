"""百炼 rerank 客户端与两处检索接入的单元测试，不连接真实服务。"""

from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from mercury_agent.core.config import Settings
from mercury_agent.infra.bailian import BailianReranker
from mercury_agent.knowledge.graphiti_graph import BailianCrossEncoder
from mercury_agent.knowledge.search import _rerank_hits


def _settings(key="sk-test", base="https://bailian.example"):
    return Settings(
        bailian_rerank_api_key=key,
        bailian_rerank_base_url=base,
        bailian_rerank_model="qwen3.7-text-rerank",
    )


def _post_response(payload, status=200):
    return httpx.Response(
        status, json=payload, request=httpx.Request("POST", "https://bailian.example/x")
    )


def test_disabled_without_key():
    assert not BailianReranker(Settings(bailian_rerank_api_key=None)).enabled
    assert BailianReranker(_settings()).enabled


def test_rerank_maps_scores_by_document_order(monkeypatch):
    calls = {}

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.update(url=url, headers=headers, body=json)
        return _post_response(
            {
                "output": {
                    "results": [
                        {"index": 2, "relevance_score": 0.003},
                        {"index": 0, "relevance_score": 0.91},
                        {"index": 1, "relevance_score": 0.42},
                    ]
                },
                "usage": {"prompt_tokens": 9, "total_tokens": 9},
            }
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    reranker = BailianReranker(_settings())
    scores = reranker.rerank("网关故障找谁", ["林晓维护网关", "订单依赖网关", "今天天气好"])
    assert scores == [0.91, 0.42, 0.003]
    assert calls["url"].endswith("/api/v1/services/rerank/text-rerank/text-rerank")
    assert calls["headers"]["Authorization"] == "Bearer sk-test"
    assert calls["body"]["model"] == "qwen3.7-text-rerank"
    assert calls["body"]["input"]["documents"] == ["林晓维护网关", "订单依赖网关", "今天天气好"]
    assert calls["body"]["parameters"] == {"return_documents": False}


def test_rerank_empty_documents_skip_http(monkeypatch):
    called = Mock()
    monkeypatch.setattr(httpx, "post", called)
    assert BailianReranker(_settings()).rerank("q", []) == []
    called.assert_not_called()


def test_rerank_hits_orders_by_relevance_and_keeps_context():
    reranker = SimpleNamespace(rerank=lambda query, docs: [0.1, 0.9, 0.5])
    hits = [
        {"chunk_id": "a", "text": "林晓维护网关", "filename": "值班表.md", "section": "网关"},
        {"chunk_id": "b", "text": "订单依赖网关", "filename": "手册.md", "section": "依赖"},
        {"chunk_id": "c", "text": "对账说明", "filename": "财务.md", "section": "对账"},
    ]
    ranked, warning = _rerank_hits(reranker, "网关故障找谁", hits, top_k=2)
    assert warning is None
    assert [hit["chunk_id"] for hit in ranked] == ["b", "c"]
    assert ranked[0]["rerank_score"] == 0.9 and "rerank_score" not in hits[0]


def test_rerank_hits_downgrades_on_error():
    def boom(query, docs):
        raise TimeoutError("bailian")

    hits = [
        {"chunk_id": "a", "text": "一"},
        {"chunk_id": "b", "text": "二"},
        {"chunk_id": "c", "text": "三"},
    ]
    ranked, warning = _rerank_hits(SimpleNamespace(rerank=boom), "q", hits, top_k=2)
    assert [hit["chunk_id"] for hit in ranked] == ["a", "b"]
    assert "重排服务暂不可用" in warning


@pytest.mark.anyio
async def test_cross_encoder_ranks_passages():
    reranker = SimpleNamespace(rerank=lambda query, docs: [0.2, 0.8])
    ranked = await BailianCrossEncoder(reranker).rank("找谁", ["林晓维护网关", "陈雨值班"])
    assert ranked == [("陈雨值班", 0.8), ("林晓维护网关", 0.2)]
