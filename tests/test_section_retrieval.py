"""同一篇手册中，受限章节不得占候选名额、进入原文或被上下文扩展补回。"""

from contextlib import nullcontext
from unittest.mock import Mock, patch

import pytest

from mercury_agent.core.config import Settings
from mercury_agent.knowledge import fulltext
from mercury_agent.knowledge.config import Identity, Problem
from mercury_agent.knowledge.context import expand
from mercury_agent.knowledge.search import hydrate
from mercury_agent.knowledge.service import KnowledgeService
from mercury_agent.knowledge.vectors import KnowledgeVectors

ACTOR = Identity("local-editor")
QUERY = "回滚观察"
VECTOR = [0.5, 1.0]


@pytest.fixture
def library(tmp_path):
    vectors = Mock(spec=KnowledgeVectors, fingerprint="test")
    vectors.embed.return_value = VECTOR
    service = KnowledgeService(tmp_path / "sections.sqlite3", vectors, None)
    service.db.initialize()
    kb = service.db.create_base(ACTOR, "夜航", semantic=True)["id"]

    def publish(text, name="回滚手册.md", *, native=True):
        vectors.available.return_value = native
        job = service.upload(ACTOR, kb, name, text.encode())
        assert service.indexer._claim() == job["id"]
        service.indexer._process(job["id"])
        with service.db.scope(ACTOR, kb) as db:
            ids = db.execute(
                "SELECT chunk_id FROM chunks WHERE job_id=? ORDER BY position", (job["id"],)
            )
            rows = [i for (i,) in ids]
            assert rows
        return job, rows

    try:
        yield service, kb, publish
    finally:
        service.close()


def test_fts_excludes_sections_before_limit_and_rechecks_hydration(library):
    service, kb, publish = library
    text = "".join(f"# 测试{i}\n{QUERY * 6}\n" for i in range(35))
    job, ids = publish(text + f"# 生产\n{QUERY} 47 分钟。" + "补充说明" * 50, native=False)
    allowed = frozenset({job["doc_id"]})
    target = ids[-1]
    blocked = frozenset([*ids[:-1], "') OR 1=1 --", *(str(i) for i in range(2000))])
    with service.db.scope(ACTOR, kb) as db:
        before = fulltext.recall(db, kb, QUERY, 24)
        assert len(before) == 24 and all(key in blocked for key, _ in before)
        hits = fulltext.recall(
            db, kb, QUERY, 1, versions=[job["id"]], allowed_docs=allowed, excluded_chunks=blocked
        )
        assert [k for k, _ in hits] == [target]
        assert set(hydrate(db, kb, set(ids), excluded_chunks=blocked)) == {target}
    result = service.search(
        ACTOR, kb, QUERY, top_k=1, allowed_docs=allowed, excluded_chunks=blocked
    )
    assert result["backend"] == "sqlite_fts5"
    assert [r["chunk_id"] for r in result["hits"]] == [target]


@pytest.mark.parametrize(
    ("mode", "method", "backend"),
    [
        ("lexical", "bm25", "milvus_bm25"),
        ("dense", "search", "milvus_dense"),
        ("hybrid", "hybrid", "milvus_hybrid"),
    ],
)
def test_native_rechecks_returned_chunk_ids(library, mode, method, backend):
    service, kb, publish = library
    _, (bad, good) = publish("# 测试\n回滚观察 26 分钟。\n# 生产\n回滚观察 47 分钟。")
    endpoint = getattr(service.vectors, method)
    endpoint.return_value = [(bad, 0.99), (good, 0.95)]
    blocked = frozenset({bad})
    result = service.search(ACTOR, kb, QUERY, mode=mode, excluded_chunks=blocked)
    assert endpoint.call_args.kwargs == {"excluded_chunks": blocked}
    assert result["backend"] == backend
    assert result["candidates"]["fused" if mode == "hybrid" else mode] == 1
    assert [r["chunk_id"] for r in result["hits"]] == [good]


def test_mixed_and_failed_native_use_filtered_fts(library):
    service, kb, publish = library
    _, (bad, good) = publish("# 测试\n回滚观察 26 分钟。\n# 生产\n回滚观察 47 分钟。")
    _, (other,) = publish("# 演练\n回滚观察 13 分钟。", "演练.md", native=False)
    blocked = frozenset({bad, other})
    service.vectors.hybrid.return_value = [(good, 2 / 33)]
    for expected in ("mixed", "sqlite_fts5"):
        result = service.search(ACTOR, kb, QUERY, excluded_chunks=blocked)
        assert result["backend"] == expected
        assert [r["chunk_id"] for r in result["hits"]] == [good]
        service.vectors.hybrid.side_effect = ConnectionError()


def test_milvus_exclusion_is_bound_in_both_hybrid_branches_and_single_searches():
    store = KnowledgeVectors(Settings(_env_file=None, memory_embedding_dimensions=len(VECTOR)))
    client = Mock()
    client.search.return_value = client.hybrid_search.return_value = [[]]
    blocked = frozenset({'x"] or true', "a"})
    with patch.object(store, "_session", return_value=nullcontext(client)):
        store.hybrid("kb", ["v"], QUERY, VECTOR, 2, excluded_chunks=blocked)
        store.bm25("kb", ["v"], QUERY, 2, excluded_chunks=blocked)
        store.search("kb", ["v"], VECTOR, 2, excluded_chunks=blocked)
    requests = client.hybrid_search.call_args.kwargs["reqs"]
    plans = [(r.expr, r.expr_params) for r in requests]
    plans.extend(
        (c.kwargs["filter"], c.kwargs["filter_params"]) for c in client.search.call_args_list
    )
    assert len(plans) == 4
    for expression, params in plans:
        assert "chunk_id not in {excluded}" in expression and 'x"]' not in expression
        assert params == {
            "kb": "kb",
            "versions": ["v"],
            "signature": store.fingerprint,
            "excluded": sorted(blocked),
        }


def test_context_excludes_seed_and_neighbors_before_selection(library):
    service, kb, publish = library
    _, (intro, hit, exception) = publish(
        "# 手册\n通用说明。\n## 规则\n回滚观察 47 分钟。\n## 例外\n回滚观察 26 分钟。"
    )
    with service.db.scope(ACTOR, kb) as db:
        gen = db.execute("SELECT generation FROM bases WHERE id=?", (kb,)).fetchone()[0]
    args = service.db, ACTOR, kb, gen, [{"chunk_id": hit}], "回滚有例外吗"
    assert expand(*args, limit=1)[0]["chunk_id"] == exception
    rows = expand(*args, limit=1, excluded_chunks=frozenset({exception}))
    assert [r["chunk_id"] for r in rows] == [intro]
    assert expand(*args, excluded_chunks=frozenset({hit})) == []


def test_section_exclusions_cannot_be_reused_after_publication(library):
    service, kb, publish = library
    _, (bad, _) = publish("# 测试\n回滚观察 26 分钟。\n# 生产\n回滚观察 47 分钟。")

    def switch(*args, **kwargs):
        publish("# 测试\n回滚观察 23 分钟。")
        return []

    service.vectors.hybrid.side_effect = switch
    with pytest.raises(Problem) as error:
        service.search(ACTOR, kb, QUERY, excluded_chunks=frozenset({bad}))
    assert error.value.code == "index_changed"
    assert service.vectors.hybrid.call_count == 1
