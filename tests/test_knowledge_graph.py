"""知识图谱（Graphiti 版）单元测试：图组生命周期、episode 写入与幂等、检索核验。

不依赖真实 Neo4j 或模型服务：Graphiti 适配器用替身记录调用，episode 映射走真实 SQLite。
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from mercury_agent.agent_definitions.models import KNOWLEDGE_AGENT, AgentDefinition
from mercury_agent.application.services import AgentService
from mercury_agent.knowledge import documents, graph_groups
from mercury_agent.knowledge.agent import KnowledgeAgent
from mercury_agent.knowledge.config import Identity
from mercury_agent.knowledge.database import Database
from mercury_agent.knowledge.graph_search import GRAPH_TOOL_NAME, build_graph_search
from mercury_agent.knowledge.indexer import Indexer

OWNER = Identity("alice")


class FakeGraphiti:
    """记录 episode 写入、删除与检索调用；检索结果按调用顺序预置。"""

    def __init__(self, failures=0):
        self.episodes: dict[str, tuple[str, str]] = {}
        self.removed: list[tuple[str, str]] = []
        self.searches: list[tuple[str, list[str]]] = []
        self.results: list[dict] = []
        self.failures = failures
        self._counter = 0

    def add_episode(self, *, name, body, group_id, source_description):
        if self.failures:
            self.failures -= 1
            raise RuntimeError("模型调用失败")
        self._counter += 1
        episode = f"ep-{self._counter}"
        self.episodes[episode] = (group_id, body)
        return episode, 2, 1

    def remove_episode(self, episode_uuid, group_id):
        self.removed.append((episode_uuid, group_id))
        self.episodes.pop(episode_uuid, None)

    def search(self, query, group_ids, *, limit=15):
        self.searches.append((query, list(group_ids)))
        return self.results.pop(0) if self.results else {"edges": [], "nodes": []}

    def browse(self, group_ids, term, *, limit=200):
        return {"entities": [], "relations": [], "truncated": False}


class Vectors:
    """向量端内存替身，与 test_knowledge_index 保持一致的接口。"""

    configured = True
    fingerprint = "model-a"

    def available(self):
        return True

    def embed(self, text, *, query=False):
        return [1.0, 0.25]

    def upsert(self, kb, job, rows):
        pass

    def delete_version(self, kb, job):
        pass


def _library(tmp_path: Path, graph=None):
    db = Database(tmp_path / "knowledge.sqlite3")
    db.initialize()
    kb = db.create_base(OWNER, "手册", semantic=True)["id"]
    return db, Indexer(db, Vectors(), graph=graph), kb


def _publish(indexer: Indexer, owner: Identity, kb: str, filename: str, text: str) -> dict:
    """入队并同步完成索引；图谱开启时自动登记建图任务。"""
    with indexer.db.scope(owner, kb, write=True) as conn:
        task = documents.enqueue(conn, owner, kb, filename, text.encode(), "model-a")
    assert indexer._claim() == task["id"]
    indexer._process(task["id"])
    return task


def _rows(db: Database, sql: str, params=()) -> list:
    with db.connect() as conn:
        return conn.execute(sql, params).fetchall()


def _episodes_of(db: Database, job_id: str) -> list[str]:
    return [
        row[0]
        for row in _rows(
            db,
            "SELECT episode_uuid FROM graph_episodes WHERE job_id=? ORDER BY created_at",
            (job_id,),
        )
    ]


def _group_of_job(db: Database, job_id: str) -> str:
    return _rows(db, "SELECT group_id FROM graph_jobs WHERE job_id=?", (job_id,))[0][0]


def _groups(db: Database, kb: str) -> dict[str, str]:
    return dict(
        _rows(
            db,
            "SELECT group_id,status FROM graph_groups WHERE kb_id=? AND status!='retired'",
            (kb,),
        )
    )


# ---------------------------------------------------------------------------
# 图组生命周期
# ---------------------------------------------------------------------------


def test_scope_metadata_splits_groups(tmp_path):
    """适用范围不同的文档分属不同组；换范围后旧组停用、重建到新组。"""
    graph = FakeGraphiti()
    db, indexer, kb = _library(tmp_path, graph=graph)
    _publish(indexer, OWNER, kb, "系统手册.md", "订单系统依赖支付网关。")
    roster = _publish(indexer, OWNER, kb, "值班表.md", "林晓维护支付网关。")
    assert len(_groups(db, kb)) == 1
    with db.scope(OWNER, kb, write=True) as conn:
        conn.execute(
            """INSERT INTO document_metadata(doc_id,dimensions,valid_from,valid_to,revision)
               VALUES (?,?,'2026-01-01',NULL,1)""",
            (roster["doc_id"], json.dumps({"部门": ["运维部"]}, ensure_ascii=False)),
        )
        assert graph_groups.retire_groups(conn, kb, (roster["doc_id"],)) == 1
        assert graph_groups.queue_current(conn, kb, roster["doc_id"])
    assert indexer._process_graph() and indexer._process_graph() and not indexer._process_graph()
    # 手册（默认范围）与值班表（运维部）各自成组，互相不可见。
    keys = {
        row[0]
        for row in _rows(
            db,
            """SELECT DISTINCT g.group_key FROM graph_groups g
               JOIN graph_episodes e ON e.group_id=g.group_id
               JOIN versions v ON v.job_id=e.job_id
               WHERE g.kb_id=? AND g.status!='retired'""",
            (kb,),
        )
    }
    assert len(keys) == 2 and len(_groups(db, kb)) == 2


def test_assign_and_complete_group_lifecycle(tmp_path):
    graph = FakeGraphiti()
    db, indexer, kb = _library(tmp_path, graph=graph)
    task = _publish(indexer, OWNER, kb, "指南.md", "张三负责工单系统。")
    group = _group_of_job(db, task["id"])
    assert _groups(db, kb)[group] == "active"
    with db.connect(write=True) as conn:
        # 新任务领取时生效组回到构建中；组内仍有排队任务时不能转正。
        graph_groups.assign_job(conn, task["id"], group)
        conn.execute("UPDATE graph_jobs SET status='queued' WHERE job_id=?", (task["id"],))
        assert (
            conn.execute("SELECT status FROM graph_groups WHERE group_id=?", (group,)).fetchone()[0]
            == "building"
        )
        graph_groups.complete_job(conn, group)
        assert (
            conn.execute("SELECT status FROM graph_groups WHERE group_id=?", (group,)).fetchone()[0]
            == "building"
        )
        conn.execute("UPDATE graph_jobs SET status='ready' WHERE job_id=?", (task["id"],))
        graph_groups.complete_job(conn, group)
        assert (
            conn.execute("SELECT status FROM graph_groups WHERE group_id=?", (group,)).fetchone()[0]
            == "active"
        )


def test_retire_requeues_other_docs_and_enqueues_cleanup(tmp_path):
    """换版停用整组：其余文档任务重新排队，全部 episode 登记异步清理。"""
    graph = FakeGraphiti()
    db, indexer, kb = _library(tmp_path, graph=graph)
    manual = _publish(indexer, OWNER, kb, "系统手册.md", "订单系统依赖支付网关。")
    roster = _publish(indexer, OWNER, kb, "值班表.md", "林晓维护支付网关。")
    with db.connect(write=True) as conn:
        assert graph_groups.retire_groups(conn, kb, (roster["doc_id"],)) == 1
        queued = [
            row[0] for row in conn.execute("SELECT job_id FROM graph_jobs WHERE status='queued'")
        ]
    assert queued == [manual["id"]]
    assert {row[0] for row in _rows(db, "SELECT episode_uuid FROM graph_cleanup")} == set(
        graph.episodes
    )


def test_permission_change_retires_whole_kb(tmp_path):
    """Agent 授权变化改变权限视图：整库图组停用，全部有效文档重建。"""
    graph = FakeGraphiti()
    db, indexer, kb = _library(tmp_path, graph=graph)
    first = _publish(indexer, OWNER, kb, "系统手册.md", "订单系统依赖支付网关。")
    second = _publish(indexer, OWNER, kb, "值班表.md", "林晓维护支付网关。")
    db.set_agent_access(OWNER, kb, KNOWLEDGE_AGENT, False)
    assert not _groups(db, kb)
    with db.connect(write=True) as conn:
        queued = [
            row[0] for row in conn.execute("SELECT job_id FROM graph_jobs WHERE status='queued'")
        ]
    assert set(queued) == {first["id"], second["id"]}


# ---------------------------------------------------------------------------
# 建图任务：写入、幂等与失败
# ---------------------------------------------------------------------------


def test_build_writes_episodes_mapping_and_activates_group(tmp_path):
    graph = FakeGraphiti()
    db, indexer, kb = _library(tmp_path, graph=graph)
    task = _publish(indexer, OWNER, kb, "指南.md", "张三负责工单系统。")
    assert len(graph.episodes) == 1
    job = _rows(db, "SELECT * FROM graph_jobs WHERE job_id=?", (task["id"],))[0]
    mapping = _rows(
        db, "SELECT episode_uuid,chunk_id FROM graph_episodes WHERE job_id=?", (task["id"],)
    )[0]
    chunk = _rows(db, "SELECT chunk_id FROM chunks WHERE job_id=?", (task["id"],))[0]
    assert job["status"] == "ready" and job["entity_count"] == 2 and job["relation_count"] == 1
    assert mapping["chunk_id"] == chunk["chunk_id"]
    assert graph.episodes[mapping["episode_uuid"]][1] == "指南\n张三负责工单系统。"
    assert _groups(db, kb)[job["group_id"]] == "active"


def test_rebuild_clears_previous_episodes_exactly_once(tmp_path):
    """重试先删旧 episode 再重写：无论重跑几次，对外可见的只有一次构建结果。"""
    graph = FakeGraphiti()
    db, indexer, kb = _library(tmp_path, graph=graph)
    task = _publish(indexer, OWNER, kb, "指南.md", "张三负责工单系统。")
    first = _episodes_of(db, task["id"])
    group = _group_of_job(db, task["id"])
    assert len(first) == 1

    with db.connect(write=True) as conn:
        conn.execute("UPDATE graph_jobs SET status='queued' WHERE job_id=?", (task["id"],))
    assert indexer._process_graph()
    second = _episodes_of(db, task["id"])
    assert len(second) == 1 and second[0] != first[0]
    assert graph.removed == [(first[0], group)]
    assert len(graph.episodes) == 1

    with db.connect(write=True) as conn:
        conn.execute("UPDATE graph_jobs SET status='queued' WHERE job_id=?", (task["id"],))
    assert indexer._process_graph()
    assert len(_episodes_of(db, task["id"])) == 1
    assert len(graph.episodes) == 1


def test_build_failure_keeps_version_ready_and_group_partial(tmp_path):
    """失败任务不阻塞整组：一个文档抽取失败，其余文档的关系仍可查。"""
    graph = FakeGraphiti(failures=99)
    db, indexer, kb = _library(tmp_path, graph=graph)
    task = _publish(indexer, OWNER, kb, "指南.md", "张三负责工单系统。")
    job = _rows(db, "SELECT * FROM graph_jobs WHERE job_id=?", (task["id"],))[0]
    version = _rows(db, "SELECT status FROM versions WHERE job_id=?", (task["id"],))[0]
    assert version["status"] == "ready"
    assert job["status"] == "failed" and job["error"].startswith("RuntimeError")
    assert _groups(db, kb)[job["group_id"]] == "active"
    # 组内没有任何 episode 时不可读，检索侧自然降级。
    with db.connect() as conn:
        readable = conn.execute(
            """SELECT count(*) FROM graph_groups g JOIN graph_episodes e
               ON e.group_id=g.group_id WHERE g.status='active'"""
        ).fetchone()[0]
    assert readable == 0


def test_drain_cleanup_removes_episodes_and_group_rows(tmp_path):
    graph = FakeGraphiti()
    db, indexer, kb = _library(tmp_path, graph=graph)
    task = _publish(indexer, OWNER, kb, "指南.md", "张三负责工单系统。")
    episodes = _episodes_of(db, task["id"])
    group = _group_of_job(db, task["id"])
    documents.remove(db, OWNER, kb, task["doc_id"])
    assert not graph.removed  # 删除只登记队列，不立刻写 Neo4j
    indexer._drain_graph_cleanup()
    assert graph.removed == [(episodes[0], group)]
    assert _rows(db, "SELECT count(*) FROM graph_cleanup")[0][0] == 0
    assert _rows(db, "SELECT count(*) FROM graph_episodes")[0][0] == 0
    assert _rows(db, "SELECT count(*) FROM graph_groups")[0][0] == 0


def test_cleanup_failure_is_retried(tmp_path):
    class Flaky(FakeGraphiti):
        def __init__(self):
            super().__init__()
            self.attempts = 0

        def remove_episode(self, episode_uuid, group_id):
            self.attempts += 1
            if self.attempts == 1:
                raise ConnectionError("neo4j")
            return super().remove_episode(episode_uuid, group_id)

    graph = Flaky()
    db, indexer, kb = _library(tmp_path, graph=graph)
    task = _publish(indexer, OWNER, kb, "指南.md", "张三负责工单系统。")
    documents.remove(db, OWNER, kb, task["doc_id"])
    indexer._drain_graph_cleanup()
    assert _rows(db, "SELECT count(*) FROM graph_cleanup")[0][0] == 1
    indexer._drain_graph_cleanup()
    assert _rows(db, "SELECT count(*) FROM graph_cleanup")[0][0] == 0


# ---------------------------------------------------------------------------
# graph_search：可读组、逐边核验、两跳续查与撤权
# ---------------------------------------------------------------------------


def _runtime(db: Database, kb: str, agent=KNOWLEDGE_AGENT, user="alice"):
    return SimpleNamespace(context={"user_id": user, "graph_scopes": [(kb, agent)]})


def _linxiao_library(tmp_path):
    """两份文档同组建图：手册写依赖，值班表写维护人。"""
    graph = FakeGraphiti()
    db, indexer, kb = _library(tmp_path, graph=graph)
    manual = _publish(indexer, OWNER, kb, "系统手册.md", "订单系统依赖支付网关。")
    roster = _publish(indexer, OWNER, kb, "值班表.md", "林晓负责维护支付网关。")
    return graph, db, indexer, kb, manual, roster


def test_graph_search_returns_verified_edges_with_sources(tmp_path):
    graph, db, indexer, kb, manual, roster = _linxiao_library(tmp_path)
    graph.results = [
        {
            "edges": [
                {
                    "fact": "订单系统依赖支付网关",
                    "relation": "依赖",
                    "source": "订单系统",
                    "target": "支付网关",
                    "episodes": _episodes_of(db, manual["id"]),
                }
            ],
            "nodes": ["订单系统", "支付网关"],
        },
        {
            "edges": [
                {
                    "fact": "林晓维护支付网关",
                    "relation": "维护",
                    "source": "林晓",
                    "target": "支付网关",
                    "episodes": _episodes_of(db, roster["id"]),
                }
            ],
            "nodes": ["林晓", "支付网关"],
        },
    ]
    tool = build_graph_search(graph, max_hops=2, db=db)
    text = tool.func("订单系统依赖的网关出了故障，找谁？", _runtime(db, kb))
    assert "（订单系统）-[依赖]->（支付网关）" in text
    assert "（林晓）-[维护]->（支付网关）" in text
    assert "来源文档：值班表.md、系统手册.md" in text
    # 首轮语义检索后，用中间实体“支付网关”续查第二跳。
    assert graph.searches[0][0].startswith("订单系统")
    assert graph.searches[1][0] == "支付网关"


def test_two_hop_edge_survives_truncation_and_excerpts_are_returned(tmp_path):
    """首轮命中已满输出上限时，续查到的第二跳关系不能被截掉，并回带原文片段。"""
    graph, db, indexer, kb, manual, roster = _linxiao_library(tmp_path)
    first_edges = [
        {
            "fact": f"系统{i}依赖支付网关",
            "relation": "依赖",
            "source": f"系统{i}",
            "target": "支付网关",
            "episodes": _episodes_of(db, manual["id"]),
        }
        for i in range(12)
    ]
    graph.results = [
        {"edges": first_edges, "nodes": []},
        {
            "edges": [
                {
                    "fact": "林晓维护支付网关",
                    "relation": "维护",
                    "source": "林晓",
                    "target": "支付网关",
                    "episodes": _episodes_of(db, roster["id"]),
                }
            ],
            "nodes": [],
        },
    ]
    tool = build_graph_search(graph, max_hops=2, db=db)
    text = tool.func("支付网关出故障找谁", _runtime(db, kb))
    assert "（林晓）-[维护]->（支付网关）" in text
    assert "来源片段：" in text and "林晓负责维护支付网关。" in text
    assert "来源文档：值班表.md、系统手册.md" in text


def test_retire_during_build_clears_partial_and_requeues(tmp_path):
    """建图途中图组被停用：清掉写入已停用组的 episode 并重新排队到新组。"""
    graph = FakeGraphiti()
    db, indexer, kb = _library(tmp_path, graph=graph)
    task = _publish(indexer, OWNER, kb, "指南.md", "张三负责工单系统。")
    with db.connect(write=True) as conn:
        conn.execute("UPDATE graph_jobs SET status='queued' WHERE job_id=?", (task["id"],))
    original = graph.add_episode

    def retire(*, name, body, group_id, source_description):
        db.set_agent_access(OWNER, kb, KNOWLEDGE_AGENT, False)
        return original(
            name=name, body=body, group_id=group_id, source_description=source_description
        )

    graph.add_episode = retire
    assert indexer._process_graph()
    job = _rows(db, "SELECT * FROM graph_jobs WHERE job_id=?", (task["id"],))[0]
    assert job["status"] == "queued"
    assert _rows(db, "SELECT count(*) FROM graph_episodes WHERE job_id=?", (task["id"],))[0][0] == 0
    assert not graph.episodes
    assert indexer._process_graph()
    job = _rows(db, "SELECT * FROM graph_jobs WHERE job_id=?", (task["id"],))[0]
    assert job["status"] == "ready" and _groups(db, kb)[job["group_id"]] == "active"


def test_fulltext_indexes_are_rebuilt_with_cjk_analyzer():
    from mercury_agent.knowledge.graphiti_graph import _cjk_rebuilds

    rows = [
        {
            "name": "edge_name_and_fact",
            "options": {"indexConfig": {"fulltext.analyzer": "cjk"}},
        },
        {
            "name": "node_name_and_summary",
            "options": {"indexConfig": {"fulltext.analyzer": "standard-no-stop-words"}},
        },
    ]
    planned = dict(_cjk_rebuilds(rows))
    assert "edge_name_and_fact" not in planned
    assert set(planned) == {"node_name_and_summary", "episode_content"}
    assert all("`fulltext.analyzer`: 'cjk'" in ddl for ddl in planned.values())


def test_merge_rerank_drops_edges_below_threshold():
    from mercury_agent.knowledge.graphiti_graph import GraphitiGraph

    class Reranker:
        enabled = True

        def __init__(self, scores):
            self.scores = scores

        def rerank(self, query, documents):
            return self.scores[: len(documents)]

    graph = object.__new__(GraphitiGraph)
    graph._merge_min_score = 0.2
    graph._merge_ratio = 0.5
    edges = [
        {"source": "A", "relation": "R", "target": "B", "fact": "a"},
        {"source": "C", "relation": "R", "target": "D", "fact": "c"},
        {"source": "E", "relation": "R", "target": "F", "fact": "e"},
    ]
    graph._reranker = Reranker([0.9, 0.46, 0.1])
    ranked = graph.rerank("q", edges)
    # top 0.9 时阈值为 0.45：0.1 的无关边被丢弃。
    assert [edge["fact"] for edge in ranked] == ["a", "c"]
    # 全场低分时按绝对下限 0.2 过滤，不硬留低相关边。
    graph._reranker = Reranker([0.15, 0.05])
    assert graph.rerank("q", edges[:2]) == []
    # 未配置百炼时保持原顺序，不做阈值过滤。
    graph._reranker = Reranker([0.0, 0.0, 0.0])
    graph._reranker.enabled = False
    assert graph.rerank("q", edges) == edges


def test_graph_search_drops_edges_without_valid_episode(tmp_path):
    graph, db, indexer, kb, manual, roster = _linxiao_library(tmp_path)
    graph.results = [
        {
            "edges": [
                {
                    "fact": "陈雨维护支付网关",
                    "relation": "维护",
                    "source": "陈雨",
                    "target": "支付网关",
                    "episodes": ["ep-not-mapped"],
                },
                {
                    "fact": "订单系统依赖支付网关",
                    "relation": "依赖",
                    "source": "订单系统",
                    "target": "支付网关",
                    "episodes": _episodes_of(db, manual["id"]),
                },
            ],
            "nodes": ["订单系统", "支付网关", "陈雨"],
        }
    ]
    tool = build_graph_search(graph, max_hops=1, db=db)
    text = tool.func("订单系统依赖什么", _runtime(db, kb))
    assert "订单系统" in text and "陈雨" not in text


def test_revoked_access_never_leaks_roster(tmp_path):
    graph, db, indexer, kb, manual, roster = _linxiao_library(tmp_path)
    graph.results = [
        {
            "edges": [
                {
                    "fact": "林晓维护支付网关",
                    "relation": "维护",
                    "source": "林晓",
                    "target": "支付网关",
                    "episodes": _episodes_of(db, roster["id"]),
                }
            ],
            "nodes": ["林晓"],
        }
    ]
    db.set_agent_access(OWNER, kb, KNOWLEDGE_AGENT, False)
    tool = build_graph_search(graph, max_hops=2, db=db)
    text = tool.func("网关维护人是谁", _runtime(db, kb))
    assert "无权访问" in text and "林晓" not in text
    assert graph.searches == []


def test_rebuilt_group_hides_old_version_edges(tmp_path):
    """值班表换人重建后：旧版本的边不再可查，新版本只包含陈雨。"""
    graph, db, indexer, kb, manual, roster = _linxiao_library(tmp_path)
    old = _episodes_of(db, roster["id"])
    updated = _publish(indexer, OWNER, kb, "值班表.md", "陈雨负责维护支付网关。")
    documents.activate(db, OWNER, kb, updated["id"], graph_enabled=True)
    assert indexer._process_graph()  # 手册重建到新组
    assert indexer._process_graph()  # 值班表新版本建图
    new = _episodes_of(db, updated["id"])
    assert new and new[0] not in old
    graph.results = [
        {
            "edges": [
                {
                    "fact": "林晓维护支付网关",
                    "relation": "维护",
                    "source": "林晓",
                    "target": "支付网关",
                    "episodes": old,
                },
                {
                    "fact": "陈雨维护支付网关",
                    "relation": "维护",
                    "source": "陈雨",
                    "target": "支付网关",
                    "episodes": new,
                },
            ],
            "nodes": ["林晓", "陈雨", "支付网关"],
        }
    ]
    tool = build_graph_search(graph, max_hops=1, db=db)
    text = tool.func("网关维护人是谁", _runtime(db, kb))
    assert "陈雨" in text and "林晓" not in text
    # 旧组 episode 走异步清理，登记的清理队列随后被消费。
    indexer._drain_graph_cleanup()
    assert all(episode not in graph.episodes for episode in old)


def test_graph_search_rechecks_state_when_query_returns(tmp_path):
    graph, db, indexer, kb, manual, roster = _linxiao_library(tmp_path)

    class Delayed(FakeGraphiti):
        def search(self, query, group_ids, *, limit=15):
            db.set_agent_access(OWNER, kb, KNOWLEDGE_AGENT, False)
            return super().search(query, group_ids, limit=limit)

    delayed = Delayed()
    delayed.results = [
        {
            "edges": [
                {
                    "fact": "林晓维护支付网关",
                    "relation": "维护",
                    "source": "林晓",
                    "target": "支付网关",
                    "episodes": _episodes_of(db, roster["id"]),
                }
            ],
            "nodes": ["林晓"],
        }
    ]
    tool = build_graph_search(delayed, max_hops=1, db=db)
    text = tool.func("网关维护人是谁", _runtime(db, kb))
    assert "无权访问" in text and "林晓" not in text


@pytest.mark.parametrize(
    ("case", "notice"),
    [
        ("no_scope", "没有绑定"),
        ("no_db", "没有绑定"),
        ("not_ready", "暂无可查询"),
    ],
)
def test_graph_search_guards(case, notice, tmp_path):
    graph, db, indexer, kb, manual, _ = _linxiao_library(tmp_path)
    runtime = _runtime(db, kb)
    if case == "no_scope":
        runtime.context.pop("graph_scopes")
    elif case == "not_ready":
        with db.connect(write=True) as conn:
            conn.execute("UPDATE graph_groups SET status='building'")
    tool = build_graph_search(graph, max_hops=2, db=None if case == "no_db" else db)
    text = tool.func("网关维护人是谁", runtime)
    assert notice in text and "林晓" not in text
    assert graph.searches == []


def _limit_runtime(kb, calls):
    """带本轮消息历史的运行时，用于验证图谱工具的单轮调用上限。"""
    messages = [HumanMessage(content="谁维护网关")]
    for i in range(calls):
        messages.append(
            ToolMessage(content="结果", name=GRAPH_TOOL_NAME, tool_call_id=f"call-{i}")
        )
    return SimpleNamespace(
        context={"user_id": "alice", "graph_scopes": [(kb, KNOWLEDGE_AGENT)]},
        state={"messages": messages},
    )


def test_graph_search_turn_limit(tmp_path):
    """单轮超过调用上限直接终止；没有消息状态时不设限，照常检索。"""
    graph, db, indexer, kb, manual, _ = _linxiao_library(tmp_path)
    tool = build_graph_search(graph, max_hops=1, db=db)
    assert "已达上限" in tool.func("网关维护人是谁", _limit_runtime(kb, calls=3))
    assert graph.searches == []
    # 两次以内照常执行检索替身。
    assert "已达上限" not in tool.func("网关维护人是谁", _limit_runtime(kb, calls=2))
    assert len(graph.searches) == 1


def test_graph_search_parallel_two_libraries(tmp_path):
    """两个库并行检索：结果按绑定顺序拼装，各带库名前缀且互不干扰。

    并行调用替身的完成顺序不确定，因此两个库的边同时挂两份 episode，
    各自核验时只认自己库的有效版本，先到先取都能通过。
    """
    graph, db, indexer, kb, manual, roster = _linxiao_library(tmp_path)
    other = db.create_base(OWNER, "第二手册", semantic=True)["id"]
    other_doc = _publish(indexer, OWNER, other, "第二手册.md", "备份系统依赖支付网关。")
    edge = {
        "fact": "系统依赖支付网关",
        "relation": "依赖",
        "source": "系统",
        "target": "支付网关",
        "episodes": _episodes_of(db, manual["id"]) + _episodes_of(db, other_doc["id"]),
    }
    result = {"edges": [edge], "nodes": ["系统"]}
    graph.results = [result, {"edges": [dict(edge)], "nodes": ["系统"]}]
    tool = build_graph_search(graph, max_hops=1, db=db)
    runtime = SimpleNamespace(
        context={
            "user_id": "alice",
            "graph_scopes": [(kb, KNOWLEDGE_AGENT), (other, KNOWLEDGE_AGENT)],
        }
    )
    text = tool.func("谁依赖支付网关", runtime)
    # 每个库一个小节：前缀行恰好在文本开头和分节处各出现一次。
    assert text.startswith("【手册】") and "\n\n【第二手册】" in text
    assert "（系统）-[依赖]->（支付网关）" in text
    assert "来源文档：系统手册.md" in text and "来源文档：第二手册.md" in text
    # 两个库各触发一次语义检索，总次数与串行一致，不重复检索。
    assert len(graph.searches) == 2


def test_langgraph_injects_only_bound_libraries(tmp_path):
    """让实际的 ToolNode 注入服务端上下文，模型只提交自然语言问题。"""
    graph, db, indexer, kb, manual, roster = _linxiao_library(tmp_path)
    graph.results = [
        {
            "edges": [
                {
                    "fact": "订单系统依赖支付网关",
                    "relation": "依赖",
                    "source": "订单系统",
                    "target": "支付网关",
                    "episodes": _episodes_of(db, manual["id"]),
                }
            ],
            "nodes": ["订单系统"],
        }
    ]
    definition = AgentDefinition(
        name="tester",
        version="1",
        runtime_type="deepagents",
        model="test",
        system_prompt="test",
        tool_names=[GRAPH_TOOL_NAME],
        skill_names=[],
        knowledge_delegate={"kb_id": kb, "description": "手册"},
    )
    service = AgentService({KNOWLEDGE_AGENT: KnowledgeAgent(SimpleNamespace(db=db), None)})
    context = service._delegation_context(definition, "alice")
    state = StateGraph(MessagesState, context_schema=dict)
    state.add_node("tools", ToolNode([build_graph_search(graph, 2, db)]))
    state.add_edge(START, "tools")
    state.add_edge("tools", END)
    call = {"name": GRAPH_TOOL_NAME, "args": {"query": "订单系统"}, "id": "t1"}
    result = state.compile().invoke(
        {"messages": [AIMessage(content="", tool_calls=[call])]}, context=context
    )
    assert "（订单系统）-[依赖]->（支付网关）" in result["messages"][-1].content
    assert graph.searches and graph.searches[0][1] == list(_groups(db, kb))
