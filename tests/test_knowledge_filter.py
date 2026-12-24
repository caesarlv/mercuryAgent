"""文档范围须前置到召回、回表和降级路径。使用真实临时索引，Milvus 只记录参数。"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from mercury_agent.knowledge import documents, fulltext
from mercury_agent.knowledge.config import Identity, Problem
from mercury_agent.knowledge.search import hydrate
from mercury_agent.knowledge.service import KnowledgeService
from mercury_agent.knowledge.vectors import KnowledgeVectors

OWNER = Identity("reader")
QUERY = "站点回执"


@pytest.fixture
def library(tmp_path):
    vectors = Mock(spec=KnowledgeVectors, fingerprint="test")
    vectors.available.return_value = True
    vectors.embed.return_value = [0.5, 1.0]
    svc = KnowledgeService(tmp_path / "kb.sqlite3", vectors, None)
    svc.db.initialize()
    kb = svc.db.create_base(OWNER, "当前", semantic=True)["id"]

    def publish(name, text=None, *, base=kb, native=True):
        vectors.available.return_value = native
        job = svc.upload(OWNER, base, name + ".md", (text or QUERY + "来自" + name).encode())
        assert svc.indexer._claim() == job["id"]
        svc.indexer._process(job["id"])
        vectors.available.return_value = True
        with svc.db.scope(OWNER, base) as conn:
            ids = {
                row[0]
                for row in conn.execute("SELECT chunk_id FROM chunks WHERE job_id=?", (job["id"],))
            }
        assert ids
        return SimpleNamespace(doc=job["doc_id"], version=job["id"], ids=ids)

    def lookup(*entries, mode="hybrid", base=kb, top_k=5):
        return svc.search(
            OWNER,
            base,
            QUERY,
            mode=mode,
            top_k=top_k,
            allowed_docs=frozenset(item.doc for item in entries),
        )

    try:
        yield SimpleNamespace(svc=svc, v=vectors, kb=kb, publish=publish, lookup=lookup)
    finally:
        svc.close()


@pytest.mark.parametrize("mode", ["lexical", "dense", "hybrid"])
def test_empty_or_outside_scope_checks_authorization_and_does_no_retrieval(library, mode):
    lib = library
    lib.publish("甲")
    other = lib.svc.db.create_base(OWNER, "其他")["id"]
    foreign = lib.publish("乙", base=other)
    lib.v.reset_mock()
    for result in (lib.lookup(mode=mode), lib.lookup(foreign, mode=mode)):
        assert result["hits"] == [] and not any(result["candidates"].values())
    with pytest.raises(Problem) as denied:
        lib.svc.search(Identity("other"), lib.kb, QUERY, mode=mode, allowed_docs=frozenset())
    assert denied.value.status == 404
    assert not lib.v.mock_calls


def test_fts_filters_before_limit_and_intersects_supplemental_version_ids(library):
    lib = library
    kb = lib.svc.db.create_base(OWNER, "本地", semantic=False)["id"]
    noisy = lib.publish("重复", "\n".join(f"# {i}\n{QUERY * 6}" for i in range(35)), base=kb)
    target = lib.publish("规则", QUERY + "只在登记后可查。" + ("其他说明" * 50), base=kb)
    with lib.svc.db.scope(OWNER, kb) as conn:
        assert len(noisy.ids) > 24
        assert {cid for cid, _ in fulltext.recall(conn, kb, QUERY, 24)} <= noisy.ids
        # 非法 ID 与大量不存在的 ID 不会扩大范围或耗尽 SQL 参数名额。
        allowed = frozenset({target.doc, "') OR 1=1 --", *(str(i) for i in range(2000))})
        assert not fulltext.recall(
            conn, kb, QUERY, 1, versions=[noisy.version], allowed_docs=allowed
        )
        matches = fulltext.recall(
            conn, kb, QUERY, 1, versions=[target.version], allowed_docs=allowed
        )
        assert {cid for cid, _ in matches} == target.ids
        assert set(hydrate(conn, kb, target.ids | noisy.ids, allowed_docs=allowed)) == target.ids
        assert not hydrate(conn, kb, target.ids, allowed_docs=frozenset())
    reply = lib.lookup(target, mode="lexical", base=kb, top_k=1)
    assert [hit["doc_id"] for hit in reply["hits"]] == [target.doc]
    assert reply["candidates"]["lexical"] == 1
    assert lib.svc.search(OWNER, kb, QUERY, mode="lexical")["hits"][0]["doc_id"] == noisy.doc


@pytest.mark.parametrize(
    ("mode", "method", "backend"),
    [
        ("lexical", "bm25", "milvus_bm25"),
        ("dense", "search", "milvus_dense"),
        ("hybrid", "hybrid", "milvus_hybrid"),
    ],
)
def test_native_requests_use_only_allowed_active_versions_and_recheck_answers(
    library, mode, method, backend
):
    lib = library
    previous = lib.publish("甲")
    current = lib.publish("甲", QUERY + "已更新。")
    forbidden = lib.publish("乙")
    lib.publish("未建向量", native=False)
    other = lib.svc.db.create_base(OWNER, "其他")["id"]
    foreign = lib.publish("丙", base=other)
    endpoint = getattr(lib.v, method)
    # 模拟外部索引错发旧版、同库范围之外、其他库的主键。
    endpoint.return_value = [
        (cid, 2 / 33 if mode == "hybrid" else 0.98)
        for row in [previous, forbidden, foreign, current]
        for cid in row.ids
    ]
    result = lib.lookup(current, foreign, mode=mode)
    assert endpoint.call_args.args[:2] == (lib.kb, [current.version])
    assert result["backend"] == backend
    assert [hit["version_id"] for hit in result["hits"]] == [current.version]
    assert result["candidates"]["unique"] == 1
    assert result["candidates"]["fused" if mode == "hybrid" else mode] == 1


def test_partial_native_and_all_fallback_routes_preserve_the_same_scope(library):
    lib = library
    ready = lib.publish("甲")
    missing = lib.publish("乙", native=False)
    lib.publish("丙")
    lib.publish("丁", native=False)
    lib.v.hybrid.return_value = [(cid, 2 / 33) for cid in ready.ids]
    mixed = lib.lookup(ready, missing)
    assert lib.v.hybrid.call_args.args[:2] == (lib.kb, [ready.version])
    assert mixed["backend"] == "mixed" and mixed["candidates"]["supplemental"] == 1
    assert {hit["doc_id"] for hit in mixed["hits"]} == {ready.doc, missing.doc}
    lib.v.reset_mock()
    only_missing = lib.lookup(missing)
    assert only_missing["backend"] == "sqlite_fts5" and not lib.v.mock_calls
    assert [hit["doc_id"] for hit in only_missing["hits"]] == [missing.doc]
    for method in ("hybrid", "bm25"):
        getattr(lib.v, method).side_effect = ConnectionError()
    for mode in ("hybrid", "lexical"):
        reply = lib.lookup(ready, mode=mode)
        assert reply["backend"] == "sqlite_fts5" and reply["warning"]
        assert [hit["doc_id"] for hit in reply["hits"]] == [ready.doc]
    lib.v.embed.side_effect = ConnectionError()
    lib.v.bm25.side_effect = None
    lib.v.bm25.return_value = [(cid, 1.0) for cid in ready.ids]
    fallback = lib.lookup(ready)
    assert fallback["backend"] == "milvus_bm25"
    assert lib.v.bm25.call_args.args[:2] == (lib.kb, [ready.version])
    assert [hit["doc_id"] for hit in fallback["hits"]] == [ready.doc]


def test_scope_stays_bound_to_document_during_active_version_switch(library):
    lib = library
    earlier = lib.publish("甲")
    newer = lib.publish("甲", QUERY + "新版")
    lib.publish("乙")

    def toggle(kb, versions, *_):
        if versions == [newer.version]:
            documents.activate(lib.svc.db, OWNER, kb, earlier.version)
            return [(cid, 2 / 33) for cid in newer.ids]
        return [(cid, 2 / 33) for cid in earlier.ids]

    lib.v.hybrid.side_effect = toggle
    reply = lib.lookup(newer)
    assert [c.args[1] for c in lib.v.hybrid.call_args_list] == [[newer.version], [earlier.version]]
    assert [hit["version_id"] for hit in reply["hits"]] == [earlier.version]
