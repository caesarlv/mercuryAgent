"""离线验证知识向量边界。真实 PyMilvus 生成 schema，所有网络入口均用替身。"""

import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pymilvus
import pytest
import volcenginesdkarkruntime
from pydantic import SecretStr

from mercury_agent.core.config import Settings
from mercury_agent.knowledge import vectors
from mercury_agent.knowledge.vectors import KnowledgeVectors

NAME = "mercury_agent_knowledge_v2"
VECTOR = [0.5, 0.0, 0.3]


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,
        memory_milvus_uri="http://127.0.0.1:19530",
        memory_embedder_model="embedding-test",
        memory_embedding_dimensions=len(VECTOR),
        ark_api_key=SecretStr("private-key"),
    )


@pytest.fixture
def services(monkeypatch):
    connection = MagicMock()
    response = connection.return_value.getresponse.return_value.__enter__.return_value
    response.status = 200
    response.read.return_value = b"OK\n"
    monkeypatch.setattr(vectors, "HTTPConnection", connection)
    db = Mock(spec=pymilvus.MilvusClient)
    db.create_schema = pymilvus.MilvusClient.create_schema
    db.prepare_index_params = pymilvus.MilvusClient.prepare_index_params
    db.has_collection.return_value = False
    db.describe_index.return_value = None
    db.upsert.return_value = {"upsert_count": 1}
    db.search.return_value = [[{"id": "a", "distance": -0.5}, {"chunk_id": "b", "distance": 0.9}]]
    connect = Mock(return_value=db)
    monkeypatch.setattr(pymilvus, "MilvusClient", connect)
    ark = Mock()
    monkeypatch.setattr(volcenginesdkarkruntime, "Ark", ark)
    return SimpleNamespace(db=db, connect=connect, ark=ark, health=connection)


def test_only_local_standalone_and_independent_space(settings, services):
    for update in (
        {"memory_milvus_uri": "./data/mem0_milvus.db"},
        {"memory_milvus_uri": "http://external.example.org:19530"},
        {"ark_api_key": None},
        {"ark_api_key": SecretStr(" ")},
    ):
        store = KnowledgeVectors(settings.model_copy(update=update))
        assert not store.configured and not store.available()
    for reserved in ("mercury_agent_memories", "mercury_agent_knowledge", "a;drop", ""):
        with pytest.raises(ValueError):
            KnowledgeVectors(settings, collection_name=reserved)
    assert not services.health.called
    store = KnowledgeVectors(settings)
    assert store.configured and store.available()
    services.health.return_value.request.assert_called_once_with("GET", "/healthz")
    assert not services.connect.called and not services.ark.called
    for update in ({"memory_embedding_dimensions": 6}, {"memory_embedder_model": "new-model"}):
        assert KnowledgeVectors(settings.model_copy(update=update)).fingerprint != store.fingerprint


def test_ark_document_query_validation_and_redaction(settings, services):
    store = KnowledgeVectors(settings)
    api = services.ark.return_value.multimodal_embeddings.create
    api.return_value = SimpleNamespace(data=SimpleNamespace(embedding=VECTOR))
    assert store.embed("技术文档") == VECTOR
    api.return_value = SimpleNamespace(data=[{"embedding": VECTOR}])
    assert store.embed("检索问题", query=True) == VECTOR
    doc, query = [call.kwargs for call in api.call_args_list]
    assert doc["instructions"] != query["instructions"]
    assert query["dimensions"] == 3 and query["model"] == "embedding-test"
    assert query["input"] == [{"type": "text", "text": "检索问题"}]
    assert services.ark.call_count == 1 and services.ark.call_args.kwargs["max_retries"] == 0
    for values in ([0.1], [0.0] * 3, [1.0, float("nan"), 2.0]):
        api.return_value = SimpleNamespace(data=SimpleNamespace(embedding=values))
        with pytest.raises(RuntimeError):
            store.embed("无效向量")
    api.side_effect = OSError("private-key")
    with pytest.raises(RuntimeError) as error:
        store.embed("private-content")
    assert "private" not in str(error.value) and error.value.__suppress_context__
    store.close()
    services.ark.return_value.close.assert_called_once()
    assert not services.connect.called


def test_schema_index_filter_parameters_and_deletion(settings, services):
    db = services.db
    store = KnowledgeVectors(settings)
    assert store.search("kb", [], VECTOR, 5) == []
    store.upsert("kb", "version", [])
    assert not services.connect.called
    kb = 'kb" or kb_id != "'
    version = 'v1"] or chunk_id in ["x'
    store.upsert(kb, version, [("a", VECTOR, "支付 PAY-409")])
    call = db.create_collection.call_args
    assert call.args == (NAME,) and call.kwargs["consistency_level"] == "Strong"
    schema = call.kwargs["schema"]
    schema.verify()
    assert schema.primary_field.name == "chunk_id"
    assert schema.fields[-1].params["dim"] == len(VECTOR)
    index = db.create_index.call_args.args[1][0].to_dict()
    assert index["index_type"] == "HNSW" and index["metric_type"] == "COSINE"
    sparse = db.create_index.call_args.args[1][1].to_dict()
    assert sparse["index_type"] == "SPARSE_INVERTED_INDEX" and sparse["metric_type"] == "BM25"
    (fn,) = schema.to_dict()["functions"]
    assert fn["type"] == pymilvus.FunctionType.BM25
    assert fn["input_field_names"] == ["tokens"] and fn["output_field_names"] == ["sparse"]
    assert db.upsert.call_args.kwargs["data"] == [
        dict(
            chunk_id="a",
            kb_id=kb,
            version_id=version,
            fingerprint=store.fingerprint,
            embedding=VECTOR,
            tokens="支付 zzq7061792d343039",
        )
    ]
    assert store.search(kb, [version], VECTOR, 5) == [("b", 0.9), ("a", -0.5)]
    params = db.search.call_args.kwargs
    assert params["filter_params"] == {
        "kb": kb,
        "versions": [version],
        "signature": store.fingerprint,
    }
    assert params["consistency_level"] == "Strong"
    assert kb not in params["filter"] and version not in params["filter"]
    store.delete_version(kb, version)
    delete = db.delete.call_args.kwargs
    assert delete["filter_params"] == {"kb": kb, "version": version}
    assert kb not in delete["filter"] and version not in delete["filter"]
    assert db.delete.call_args.args == (NAME,)
    assert services.connect.call_count == 1 and services.connect.call_args.kwargs["dedicated"]


def test_outage_reconnect_and_unrelated_collection_guard(settings, services):
    store = KnowledgeVectors(settings)
    store.search("kb", ["v"], VECTOR, 1)
    db = services.db
    schema = db.create_collection.call_args.kwargs["schema"]
    db.has_collection.return_value = True
    db.describe_collection.return_value = schema.to_dict()
    indexes = {
        idx.to_dict()["index_name"]: idx.to_dict() for idx in db.create_index.call_args.args[1]
    }
    db.describe_index.side_effect = lambda name, index, **kwargs: indexes.get(index)
    services.health.side_effect = ConnectionRefusedError()
    assert not store.available()
    with pytest.raises(RuntimeError):
        store.embed("停库时不应调用方舟")
    assert not services.ark.called
    services.health.side_effect = None
    assert store.search("kb", ["v"], VECTOR, 1) == [("b", 0.9)]
    db.close.assert_called_once()
    assert services.connect.call_count == 2
    assert db.create_collection.call_count == db.create_index.call_count == 1
    db.search.side_effect = OSError("private input")
    with pytest.raises(RuntimeError) as error:
        store.search("kb", ["v"], VECTOR, 1)
    assert "private" not in str(error.value)
    db.describe_collection.return_value = {"fields": [{"name": "id"}]}
    with pytest.raises(RuntimeError):
        store.delete_version("kb", "v")
    assert not db.delete.called and not db.drop_collection.called


def test_concurrent_clients_are_lazy_and_ark_is_thread_local(settings, services):
    store = KnowledgeVectors(settings)
    barrier = threading.Barrier(2)
    services.ark.return_value.multimodal_embeddings.create.return_value = SimpleNamespace(
        data=SimpleNamespace(embedding=VECTOR)
    )

    def run(_):
        barrier.wait(timeout=3)
        return store.search("kb", ["v"], store.embed("test"), 1)

    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(run, range(2))) == [[("b", 0.9)], [("b", 0.9)]]
    assert services.connect.call_count == 1
    assert services.ark.call_count == 2
    store.close()
    store.close()
    services.db.close.assert_called_once()


def test_one_native_hybrid_call_filters_both_branches_and_preserves_rrf(settings, services):
    store = KnowledgeVectors(settings)
    db = services.db
    db.hybrid_search.return_value = [
        [{"id": "b", "distance": 0.031}, {"id": "a", "distance": 0.059}]
    ]
    kb, jobs = 'kb" or 1==1', ['v" or true']
    assert store.hybrid(kb, jobs, "支付 PAY-409", VECTOR, 24) == [("a", 0.059), ("b", 0.031)]
    assert not db.search.called
    call = db.hybrid_search.call_args
    assert call.args == (NAME,)
    assert call.kwargs["consistency_level"] == "Strong"
    assert call.kwargs["ranker"].dict()["params"]["k"] == 32
    sparse, dense = call.kwargs["reqs"]
    for r in (sparse, dense):
        assert kb not in r.expr and jobs[0] not in r.expr and r.limit == 24
        assert r.expr_params == {"kb": kb, "versions": jobs, "signature": store.fingerprint}
    assert sparse.anns_field == "sparse" and sparse.param["metric_type"] == "BM25"
    assert dense.anns_field == "embedding" and dense.param["metric_type"] == "COSINE"
    assert sparse.data == ["支付 zzq7061792d343039"] and dense.data == [VECTOR]
    store.bm25(kb, jobs, "支付 PAY-409", 6)
    assert db.search.call_args.kwargs["anns_field"] == "sparse"
    assert db.search.call_args.kwargs["filter_params"] == sparse.expr_params
    assert not services.ark.called


def test_sparse_index_repaired_without_recreating_existing_collection(settings, services):
    store = KnowledgeVectors(settings)
    db = services.db
    store.bm25("kb", ["v"], "测试", 1)
    store.close()
    schema = db.create_collection.call_args.kwargs["schema"].to_dict()
    db.has_collection.return_value = True
    db.describe_collection.return_value = schema
    current = db.create_index.call_args.args[1][0].to_dict()
    db.describe_index.side_effect = lambda name, index, **kw: (
        current if index == "embedding_hnsw" else None
    )
    store.bm25("kb", ["v"], "测试", 1)
    assert db.create_collection.call_count == 1
    (new_index,) = db.create_index.call_args.args[1]
    assert new_index.to_dict()["index_name"] == "sparse_bm25"
    store.close()
    schema["functions"] = []
    with pytest.raises(RuntimeError):
        store.bm25("kb", ["v"], "测试", 1)
    assert not db.drop_collection.called
