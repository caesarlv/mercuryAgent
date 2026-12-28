"""使用安装好的 Mem0 适配器，替换底层 Milvus 网络客户端。"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from mercury_agent.infra.memory_milvus import configure_memory_store


@pytest.fixture
def sdk(monkeypatch, tmp_path):
    monkeypatch.setenv("MEM0_DIR", str(tmp_path))
    monkeypatch.setenv("MEM0_TELEMETRY", "false")
    from mem0.vector_stores import milvus

    rpc = Mock()
    rpc.has_collection.return_value = True
    fields = [{"name": "text", "params": {"enable_analyzer": "true"}}, {"name": "sparse"}]
    rpc.describe_collection.return_value = {"fields": fields}
    monkeypatch.setattr(milvus, "MilvusClient", Mock(return_value=rpc))
    params = SimpleNamespace(url="http://example.invalid:19530")
    store = milvus.MilvusDB(params.url, None, "memories", 2, "L2", "")
    config = SimpleNamespace(vector_store=SimpleNamespace(config=params))
    rpc.reset_mock()
    return SimpleNamespace(vector_store=store, config=config)


def test_chinese_bm25_keeps_raw_memory_vectors_and_legacy_query(sdk):
    assert configure_memory_store(sdk)
    store = sdk.vector_store
    assert configure_memory_store(sdk) and sdk.vector_store is store
    rpc = store.client
    rpc.run_analyzer.side_effect = [
        [SimpleNamespace(tokens=["小林", "负责", "销售", "助手"]), ["小王", "写", "文档"]],
        [["小林", "负责", "前端"]],
        [["小林", "负责", "什么"]],
    ]
    originals = [{"data": "小林负责销售助手", "hash": "h"}, {"data": "小王写文档"}]
    store.insert(["1", "2"], [[0.9, 0.1], [0.2, 0.8]], originals)
    first, second = rpc.insert.call_args.kwargs["data"]
    assert first["text"] == "小林 负责 销售 助手"
    assert first["metadata"]["mercury_bm25"] == "zh-v1"
    assert first["metadata"]["data"] == "小林负责销售助手"
    assert first["metadata"]["hash"] == "h"
    assert originals[0] == {"data": "小林负责销售助手", "hash": "h"}
    assert first["vectors"] == [0.9, 0.1]
    assert second["text"] == "小王 写 文档"
    store.update("1", [0.5, 0.5], {"data": "小林负责前端"})
    assert rpc.upsert.call_args.kwargs["data"]["text"] == "小林 负责 前端"

    rpc.search.return_value = [[{"id": "1", "distance": 4.0}, {"id": "2", "distance": 1.0}]]
    options = {"filters": {"user_id": "owner", "app_id": "test"}, "top_k": 2}
    sparse = store.keyword_search("小林负责什么", **options)
    assert [hit.score for hit in sparse] == [4.0, 1.0]
    query = rpc.search.call_args.kwargs
    assert query["data"] == ["小林 负责 什么 小林负责什么"]
    assert query["anns_field"] == "sparse"
    assert query["limit"] == 2
    assert query["filter"] == '(metadata["user_id"] == "owner") and (metadata["app_id"] == "test")'
    dense = store.search("小林负责什么", [0.9, 0.1], **options)
    assert [hit.score for hit in dense] == [0.2, 0.5]
    assert rpc.search.call_args.kwargs["anns_field"] == "vectors"
    assert store.metric_type == "L2"
    assert rpc.run_analyzer.call_count == 3
    assert all(
        call.kwargs["analyzer_params"] == {"type": "chinese"}
        for call in rpc.run_analyzer.call_args_list
    )


def test_failure_keeps_raw_input_without_false_marker_or_logging(sdk, caplog):
    assert configure_memory_store(sdk)
    store = sdk.vector_store
    body = "不应出现在日志的测试句子"
    store.client.run_analyzer.side_effect = TimeoutError(body)
    store.update("1", [1.0, 0.0], {"data": body, "mercury_bm25": "zh-v1"})
    row = store.client.upsert.call_args.kwargs["data"]
    assert row["text"] == body and "mercury_bm25" not in row["metadata"]
    store.client.search.return_value = [[]]
    assert store.keyword_search(body) == []
    assert store.client.search.call_args.kwargs["data"] == [body]
    assert body not in caplog.text and "memory_tokenization_failed" in caplog.text


@pytest.mark.parametrize(
    ("analyzer", "enabled"), [('{"type":"chinese"}', True), ({"tokenizer": "whitespace"}, False)]
)
def test_existing_analyzer_is_preserved(sdk, analyzer, enabled):
    rpc = sdk.vector_store.client
    rpc.describe_collection.return_value["fields"][0]["params"]["analyzer_params"] = analyzer
    assert configure_memory_store(sdk) is enabled
    sdk.vector_store.insert(["1"], [[0.2, 0.8]], [{"data": "小林负责前端"}])
    row = rpc.insert.call_args.kwargs["data"][0]
    assert row["text"] == "小林负责前端"
    assert ("mercury_bm25" in row["metadata"]) is enabled
    rpc.run_analyzer.assert_not_called()


def test_skip_mock_legacy_and_lite(sdk):
    assert not configure_memory_store(Mock())
    legacy = SimpleNamespace(_has_bm25_schema=False)
    assert not configure_memory_store(SimpleNamespace(vector_store=legacy))
    sdk.config.vector_store.config.url = "memory.db"
    assert not configure_memory_store(sdk)
    sdk.vector_store.insert(["1"], [[0.2, 0.8]], [{"data": "小林负责前端"}])
    sdk.vector_store.client.describe_collection.assert_not_called()
    sdk.vector_store.client.run_analyzer.assert_not_called()
