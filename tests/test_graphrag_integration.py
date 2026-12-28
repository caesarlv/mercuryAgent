"""GraphRAG 真实联调：两份虚构文档跑通 Graphiti 写入、检索与溯源。

设置 MERCURY_GRAPH_INTEGRATION=1 才执行；需要本地 Neo4j（deploy/neo4j.sh）、
OpenAI 兼容网关和 Ark embedding 均可用。对应 README 第一步与验收清单 1~4。
"""

import os
from contextlib import suppress
from types import SimpleNamespace

import pytest

from mercury_agent.agent_definitions.models import KNOWLEDGE_AGENT
from mercury_agent.core.config import PROJECT_ROOT, Settings
from mercury_agent.infra.bailian import BailianReranker
from mercury_agent.knowledge import documents
from mercury_agent.knowledge.config import Identity
from mercury_agent.knowledge.database import Database
from mercury_agent.knowledge.graph_search import build_graph_search
from mercury_agent.knowledge.graphiti_graph import GraphitiGraph
from mercury_agent.knowledge.indexer import Indexer
from mercury_agent.knowledge.vectors import KnowledgeVectors

pytestmark = pytest.mark.skipif(
    not os.environ.get("MERCURY_GRAPH_INTEGRATION"),
    reason="设置 MERCURY_GRAPH_INTEGRATION=1 启用真实 Graphiti 联调",
)

OWNER = Identity("alice")
MANUAL = """# 订单系统手册

## 系统依赖
订单系统的支付链路依赖支付网关完成扣款。支付网关不可用时，订单系统收银台
下单会直接失败，属于最高优先级故障。
"""
ROSTER = """# 运维值班表

## 支付网关
支付网关由林晓负责维护。支付网关故障时请第一时间联系林晓处理。
"""


class OfflineVectors:
    """联调只验证图谱链路，向量端保持离线，episode 向量走 Ark。"""

    configured = False
    fingerprint = "integration-off"

    def available(self):
        return False


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    # conftest 禁用了 .env 自动注入；联调需要真实凭据，显式指定 env 文件。
    settings = Settings(_env_file=PROJECT_ROOT / ".env")
    reranker = BailianReranker(settings)
    assert reranker.enabled, "联调需要 .env 配置 BAILIAN_RERANK_API_KEY"
    graph = GraphitiGraph(settings, KnowledgeVectors(settings), reranker)
    graph.verify()
    db = Database(tmp_path_factory.mktemp("graphrag") / "integration.sqlite3")
    db.initialize()
    kb = db.create_base(OWNER, "联调手册", semantic=True)["id"]
    try:
        yield SimpleNamespace(
            graph=graph, db=db, kb=kb, indexer=Indexer(db, OfflineVectors(), graph=graph)
        )
    finally:
        # 尽力清理本次联调写入 Neo4j 的 episode，避免残留本地容器。
        with db.connect() as conn:
            rows = conn.execute("SELECT episode_uuid,group_id FROM graph_episodes").fetchall()
        for episode, group in rows:
            with suppress(Exception):
                graph.remove_episode(episode, group)
        graph.close()


def _publish(env, filename, text):
    with env.db.scope(OWNER, env.kb, write=True) as conn:
        task = documents.enqueue(conn, OWNER, env.kb, filename, text.encode(), "integration-off")
    assert env.indexer._claim() == task["id"]
    env.indexer._process(task["id"])
    with env.db.connect() as conn:
        state = conn.execute(
            "SELECT status,error FROM graph_jobs WHERE job_id=?", (task["id"],)
        ).fetchone()
    assert state["status"] == "ready", state["error"]
    return task


def test_linxiao_scenario_end_to_end(env):
    """手册写依赖、值班表写维护人：两跳关联出林晓，换版后旧答案立即失效。"""
    _publish(env, "系统手册.md", MANUAL)
    roster = _publish(env, "值班表.md", ROSTER)
    with env.db.connect() as conn:
        group = conn.execute(
            "SELECT group_id,status FROM graph_groups WHERE status!='retired'"
        ).fetchone()
        episodes = conn.execute("SELECT count(*) FROM graph_episodes").fetchone()[0]
    assert group["status"] == "active" and episodes == 2

    tool = build_graph_search(env.graph, max_hops=2, db=env.db)

    class Runtime:
        context = {"user_id": "alice", "graph_scopes": [(env.kb, KNOWLEDGE_AGENT)]}

    question = "订单系统依赖的网关出了故障，找谁？"
    answer = tool.func(question, Runtime())
    print(f"\n[首轮] {answer}")
    assert "林晓" in answer
    assert "系统手册.md" in answer and "值班表.md" in answer

    # 撤销 Agent 授权后，答案不能再透露林晓。
    env.db.set_agent_access(OWNER, env.kb, KNOWLEDGE_AGENT, False)
    revoked = tool.func(question, Runtime())
    print(f"[撤权] {revoked}")
    assert "林晓" not in revoked
    # 恢复授权会整库重排队；排空后恢复可查。
    env.db.set_agent_access(OWNER, env.kb, KNOWLEDGE_AGENT, True)
    while env.indexer._process_graph():
        pass

    # 值班表换版：维护人改为陈雨。旧组停用重建，新答案只引用新版。
    updated = _publish(env, "值班表.md", ROSTER.replace("林晓", "陈雨"))
    documents.activate(env.db, OWNER, env.kb, updated["id"], graph_enabled=True)
    while env.indexer._process_graph():
        pass
    with env.db.connect() as conn:
        states = dict(
            conn.execute("SELECT job_id,status FROM graph_jobs WHERE group_id IS NOT NULL")
        )
        groups = conn.execute("SELECT status FROM graph_groups WHERE status!='retired'").fetchall()
    assert {state for state in states.values()} == {"ready"}
    assert len(groups) == 1 and groups[0][0] == "active"
    rebuilt = tool.func(question, Runtime())
    print(f"[换版] {rebuilt}")
    assert "陈雨" in rebuilt and "林晓" not in rebuilt

    # 异步清理旧组的 episode，清理完成后旧版映射与队列归零。
    for _ in range(4):
        env.indexer._drain_graph_cleanup()
    with env.db.connect() as conn:
        assert conn.execute("SELECT count(*) FROM graph_cleanup").fetchone()[0] == 0
        assert (
            conn.execute(
                "SELECT count(*) FROM graph_episodes WHERE job_id=?", (roster["id"],)
            ).fetchone()[0]
            == 0
        )
