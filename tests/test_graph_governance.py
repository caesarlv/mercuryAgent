"""图谱治理回归，真实 SQLite、真实建图队列和 Graphiti 数据模型。"""

from datetime import UTC, date, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from test_knowledge_graph import FakeGraphiti, Vectors

from mercury_agent.knowledge import documents
from mercury_agent.knowledge import graph_facts as gf
from mercury_agent.knowledge import graph_insights as gi
from mercury_agent.knowledge.config import Identity, Problem
from mercury_agent.knowledge.service import KnowledgeService

owner = Identity("alice")


class Graph(FakeGraphiti):
    extract_model = "fake"

    def __init__(self):
        super().__init__()
        self.calls = []

    def extract_chunk(self, text, reference, policy):
        self.calls.append(text)
        batch = gf.Facts(
            facts=[
                gf.Fact(
                    head="水星",
                    head_type="项目",
                    relation="负责人",
                    tail=name,
                    tail_type="员工",
                    quote=name + "负责水星",
                    start=date(2025, 1, 1),
                )
                for name in ("张三", "李四", "王五")
                if name + "负责水星" in text
            ]
        )
        for f in batch.facts:
            f.check(policy, text)
        return batch

    def project_chunk(self, group, name, body, reference, facts, *, episode_id):
        self.episodes[episode_id] = (group, body)
        return episode_id, 2, len(facts)


@pytest.fixture
def library(tmp_path):
    s = KnowledgeService(tmp_path / "k.db", Vectors(), None, Graph())
    s.db.initialize()
    k = s.db.create_base(owner, "共享资料")["id"]
    return s, k


def publish(s, k, content, filename="说明.md"):
    job = s.upload(owner, k, filename, content.encode())
    assert s.indexer._claim() == job["id"]
    s.indexer._process(job["id"])
    return job["id"]


def drain(s):
    for _ in range(15):
        built = s.indexer._process_graph()
        repaired = s.indexer._process_repair()
        if not built and not repaired:
            return
    pytest.fail("没有结束建图")


def test_version_history_reuse_and_rollback(library):
    s, k = library
    first = publish(s, k, "张三负责水星")
    publish(s, k, "张三负责水星", "公告.md")
    before = gi.inspect(s.db, owner, k)
    assert before["counts"]["multi_source"] == 1
    old = before["items"][0]
    point = datetime.now(UTC)
    import time

    time.sleep(0.01)
    second = publish(s, k, "李四负责水星")
    with s.db.connect() as c:
        assert (
            c.execute(
                "select status from graph_groups where group_id=?", (old["group"],)
            ).fetchone()[0]
            == "retired"
        )
    drain(s)
    assert len(s.graph.calls) == 3
    current = gi.inspect(s.db, owner, k)
    assert {i["fact"]["tail"] for i in current["items"]} == {"张三", "李四"}
    assert first not in {i["job"] for i in current["items"]}
    assert sum(d["reused"] for d in current["documents"]) == 1
    # 同组公告也曾重新投影，按来源应只有三个文档版本。
    history = gi.inspect(s.db, owner, k, history=True)["items"]
    assert len({i["job"] for i in history}) == 3
    assert {i["fact"]["tail"] for i in gi.inspect(s.db, owner, k, known_at=point)["items"]} == {
        "张三"
    }
    assert not gi.inspect(s.db, owner, k, as_of=date(2024, 12, 31))["analysis"]
    documents.activate(s.db, owner, k, first, graph_enabled=True)
    drain(s)
    assert len(s.graph.calls) == 3
    current = gi.inspect(s.db, owner, k)
    assert current["counts"]["multi_source"] == 1
    assert second not in {i["job"] for i in current["items"]}
    s.remove(owner, k, next(i["doc"] for i in current["items"] if i["job"] == first))
    drain(s)
    assert {i["filename"] for i in gi.inspect(s.db, owner, k, history=True)["items"]} == {"公告.md"}


def test_review_alias_conflict_and_rules(library):
    s, k = library
    policy = gf.Policy(
        rules=[gf.Rule(head="项目", relation="负责人", tail="员工", exclusive=True)],
        aliases={"水星": "Mercury"},
    )
    assert gf.save_policy(s, owner, k, 0, policy) == 1
    with pytest.raises(Problem):
        gf.save_policy(s, owner, k, 0, policy)
    publish(s, k, "张三负责水星")
    publish(s, k, "李四负责水星", "变更.md")
    report = gi.inspect(s.db, owner, k)
    assert report["conflicts"][0]["head"] == "Mercury"
    item = report["items"][0]

    def edit(action, fact=None):
        gf.decide(
            s,
            owner,
            k,
            item["job"],
            item["chunk"],
            item["key"],
            gf.Decision(action=action, fact=fact),
        )
        drain(s)
        return gi.inspect(s.db, owner, k)

    with pytest.raises(Problem):
        edit("correct", {**item["fact"], "quote": "不存在"})
    stamp = datetime.now(UTC)
    import time

    time.sleep(0.01)
    assert edit("reject")["counts"]["active"] == 1
    assert gi.inspect(s.db, owner, k, known_at=stamp)["counts"]["active"] == 2
    assert not edit("correct", {**item["fact"], "head": "另一个水星"})["conflicts"]
    assert edit("reset")["conflicts"]
    policy.aliases = {}
    gf.save_policy(s, owner, k, 1, policy)
    drain(s)
    assert gi.inspect(s.db, owner, k)["items"][0]["fact"]["head"] == "水星"
    assert len(s.graph.calls) == 2


def test_review_rebuild_scope(library):
    """确认只是信任标记，不重建；驳回只重投影来源切片，不整组重建。"""
    s, k = library
    publish(s, k, "张三负责水星")
    publish(s, k, "李四负责水星", "变更.md")
    drain(s)
    item = gi.inspect(s.db, owner, k)["items"][0]

    def status():
        with s.db.connect() as c:
            return c.execute(
                "SELECT status FROM graph_groups WHERE group_id=?", (item["group"],)
            ).fetchone()[0]

    def decide(action):
        return gf.decide(
            s,
            owner,
            k,
            item["job"],
            item["chunk"],
            item["key"],
            gf.Decision(action=action),
        )

    # 确认不改变生效事实：不停用图组、不排队、不唤醒建图。
    assert decide("confirm") is False
    assert status() == "active"
    assert not s.indexer._process_graph()
    assert not s.indexer._process_repair()

    # 驳回只登记来源切片的重投影，图组保持生效，其他章节的 episode 原样保留。
    before = set(s.graph.episodes)
    assert decide("reject") is True
    with s.db.connect() as c:
        assert c.execute("SELECT count(*) FROM graph_repairs").fetchone()[0] == 1
    drain(s)
    assert status() == "active"
    assert gi.inspect(s.db, owner, k)["counts"]["active"] == 1
    # 只替换来源那一个切片：删一个 episode、写一个，其他来源不动。
    assert len(before - set(s.graph.episodes)) == 1
    assert len(set(s.graph.episodes) - before) == 1
    with s.db.connect() as c:
        assert c.execute("SELECT count(*) FROM graph_repairs").fetchone()[0] == 0


def test_analytics():
    result = gi.analyze([("A", "依赖", "B"), ("B", "依赖", "C"), ("X", "依赖", "Y")], "C", "A", 1)
    assert len(result["path"]) == 2
    assert result["impact"] == [("B", 1)]
    assert result["centrality"][0][0] == "B"
    assert len(result["communities"]) == 2


@pytest.mark.asyncio
async def test_real_schema_and_graphiti_payload(monkeypatch):
    def reply(content):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    facts = Graph().extract_chunk("张三负责水星", None, gf.Policy())
    create = AsyncMock(side_effect=[reply("not-json"), reply(facts.model_dump_json())])
    graph = SimpleNamespace(
        extract_model="fixture",
        _model_client=SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        ),
        _graphiti=SimpleNamespace(driver=None, embedder=None),
    )
    assert await gf.extract(graph, "张三负责水星", None, gf.Policy()) == facts
    bulk = AsyncMock()
    monkeypatch.setattr(gf, "add_nodes_and_edges_bulk", bulk)
    ep = str(uuid4())
    assert await gf.project(
        graph, "group", ep, "说明", "张三负责水星", datetime.now(UTC), facts.facts
    ) == (ep, 2, 1)
    _, episodes, links, nodes, edges, _ = bulk.await_args.args
    assert len(links) == len(nodes) == 2 and episodes[0].uuid == edges[0].episodes[0] == ep


def test_agent_as_of_and_rebuild(library):
    from mercury_agent.knowledge.graph_search import build_graph_search

    s, k = library
    j = publish(s, k, "张三负责水星")
    tool = build_graph_search(s.graph, 2, s.db)
    runtime = SimpleNamespace(
        context={"user_id": "alice", "graph_scopes": [(k, "knowledge-agent")]}
    )
    assert "张三" in tool.func("水星", runtime, as_of="2025-02-01")
    assert "张三" not in tool.func("水星", runtime, as_of="2024-01-01")
    s.enqueue_graph(owner, k, j)
    assert not gi.inspect(s.db, owner, k)["items"]
    drain(s)
    assert len(s.graph.calls) == 2
    assert len(gi.inspect(s.db, owner, k)["items"]) == 1


def test_align_whitespace_without_inventing_quotes():
    fact = Graph().extract_chunk("张三负责水星", None, gf.Policy()).facts[0]
    original = "张三负责\n水星"
    assert gf.align_quote(fact, original).quote == original
    with pytest.raises(ValueError):
        gf.align_quote(fact, "李四负责水星").check(gf.Policy(), "李四负责水星")
    with pytest.raises(ValueError):
        gf.align_quote(fact.model_copy(update={"quote": "icecream"}), "ice cream").check(
            gf.Policy(), "ice cream"
        )


def test_changed_chunk_only_reextracts_changed_content(library):
    s, k = library
    for who in ("张三", "李四"):
        body = (
            "王五负责水星。" + "稳定内容。" * 28 + "\n\n" + who + "负责水星。" + "项目说明。" * 29
        )
        job = s.upload(owner, k, "分段.md", body.encode(), size=160, overlap=0)
        assert s.indexer._claim() == job["id"]
        s.indexer._process(job["id"])
        drain(s)
    stats = gi.inspect(s.db, owner, k)["documents"][0]
    assert stats["chunks"] >= 2
    assert stats["reused"] >= 1
    assert sum("王五" in text for text in s.graph.calls) == 1
    assert any("李四" in text for text in s.graph.calls)


def test_lost_ack_is_cleaned(library, monkeypatch):
    s, k = library

    def fail(group, name, body, ref, facts, *, episode_id):
        s.graph.episodes[episode_id] = (group, body)
        raise TimeoutError

    monkeypatch.setattr(s.graph, "project_chunk", fail)
    publish(s, k, "张三负责水星")
    assert len(s.graph.episodes) == 1
    assert not gi.inspect(s.db, owner, k)["items"]
    s.indexer._drain_graph_cleanup()
    assert not s.graph.episodes
