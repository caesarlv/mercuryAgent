"""个人记忆图谱契约。真实 Cypher 仅在明确启用的临时容器中执行。"""

import os
import secrets
import socket
import subprocess
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from neo4j import GraphDatabase
from neo4j.exceptions import ServiceUnavailable

from mercury_agent.infra.memory_graph_neo4j import MemoryGraphStore


@pytest.fixture
def offline():
    graph = MagicMock()
    tx = graph.session.return_value.__enter__.return_value
    tx.execute_read.side_effect = tx.execute_write.side_effect = lambda fn: fn(tx)
    return MemoryGraphStore(graph), tx


def test_empty_scope_does_not_query(offline):
    store, tx = offline
    args = dict(user_id="alice", memory_ids=[], query="示例")
    assert store.view(**args) == {"entities": [], "relations": [], "truncated": False}
    assert not store.paths(**args, max_hops=1)
    with pytest.raises(ValueError):
        store.paths(**args, max_hops=4)
    with pytest.raises(ValueError):
        store.delete(user_id="", memory_id="xx")
    tx.run.assert_not_called()


def test_only_graph_fields_are_written_and_schema_is_initialized_once(offline):
    store, tx = offline
    entity = {"name": "小林", "type": "人物", "content": "正文不能传入图存储"}
    edge = {"head": "小林", "relation": "负责", "tail": "北斗", "evidence": "原始证据"}
    store.replace(user_id="alice", memory_id="m1", entities=[entity], relations=[edge, edge])
    store.delete(user_id="alice", memory_id="m1")
    assert tx.execute_write.call_count == 2
    queries = tx.run.call_args_list
    assert sum(q.args[0].startswith("CREATE") for q in queries) == 3
    assert "正文不能传入图存储" not in str(queries) and "原始证据" not in str(queries)
    assert all(
        call.kwargs["user"] == "alice" and call.kwargs["source"] == "m1"
        for call in queries
        if call.kwargs and "names" not in call.kwargs
    )
    nodes, edges = [q.kwargs["items"] for q in queries if "items" in q.kwargs]
    assert {n["name"] for n in nodes} == {"小林", "北斗"}
    assert edges == [{"head": "小林", "kind": "负责", "tail": "北斗"}]


def test_preinstalled_schema_uses_no_ddl(offline):
    store, tx = offline
    tx.run.return_value.value.return_value = [
        "personal_entity_owner_name",
        "memory_card_owner_id",
        "memory_relation_owner_id",
    ]
    store.replace(
        user_id="alice",
        memory_id="m1",
        entities=[{"name": "小林", "type": "人物"}],
        relations=[],
    )
    assert not any(call.args[0].startswith("CREATE") for call in tx.run.call_args_list)


def test_bound_read_and_limits(offline):
    store, tx = offline
    args = dict(user_id="alice", memory_ids=["a", "b"], query="北斗' OR true")
    edges = [
        dict(head="北斗", relation="维护", tail=str(i), memory_ids=["b", "a"]) for i in range(301)
    ]
    nodes = [dict(name="北斗", type="组织", memory_ids=["a"])]
    nodes.extend(dict(name=str(i), type="其他", memory_ids=["a"]) for i in range(200))
    tx.run.return_value.data.side_effect = [edges, nodes, [{"name": "北斗"}], edges[:300]]
    result = store.view(**args)
    assert len(result["entities"]) == 200 and len(result["relations"]) == 199
    assert result["truncated"]
    assert result["relations"][0]["memory_ids"] == ["a", "b"]
    assert len(store.paths(**args, max_hops=3)) == 50
    for call in tx.run.call_args_list:
        assert args["query"] not in call.args[0]
        assert call.kwargs["term"] == args["query"]
        assert call.kwargs["ids"] == args["memory_ids"]
        assert call.kwargs["user"] == args["user_id"]


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture(scope="module")
def isolated_graph():
    """临时 Neo4j 容器。设置 MERCURY_GRAPH_INTEGRATION=1 才执行真实 Cypher。"""
    if not os.environ.get("MERCURY_GRAPH_INTEGRATION"):
        pytest.skip("设置 MERCURY_GRAPH_INTEGRATION=1 启用真实 Neo4j 契约测试")
    password = secrets.token_hex(8)
    container = f"neo4j-contract-{secrets.token_hex(4)}"
    port = _free_port()
    subprocess.run(
        [
            "docker",
            "run",
            "-d",
            "--name",
            container,
            "-p",
            f"127.0.0.1:{port}:7687",
            "-e",
            f"NEO4J_AUTH=neo4j/{password}",
            "neo4j:5-community",
        ],
        check=True,
    )
    driver = GraphDatabase.driver(f"bolt://127.0.0.1:{port}", auth=("neo4j", password))
    try:
        for _ in range(60):
            try:
                driver.verify_connectivity()
                break
            except ServiceUnavailable:
                time.sleep(1)
        else:
            raise RuntimeError("临时 Neo4j 容器未就绪")
        yield SimpleNamespace(driver=driver, port=port)
    finally:
        driver.close()
        subprocess.run(["docker", "rm", "-f", container], check=False)


def test_personal_graph_neo4j(isolated_graph):
    """真实库只使用临时容器。覆盖同名不同账号、同账号不同授权、去重、重建、清理。"""
    store = MemoryGraphStore(isolated_graph.driver)

    def write(owner, mid, head, kind, tail, category="组织"):
        store.replace(
            user_id=owner,
            memory_id=mid,
            entities=[dict(name=head, type=category)],
            relations=[dict(head=head, relation=kind, tail=tail)],
        )

    # 文档图已迁到 Graphiti（Entity/Episodic 标签），个人图独占 PersonalEntity/MemoryCard 标签。
    for _ in range(2):
        write("alice", "a", "北斗", "维护", "API")
    write("alice", "b", "API", "依赖", "数据库", "系统")
    write("alice", "c", "北斗", "维护", "API")
    write("alice", "d", "北斗", "负责", "API", "人物")
    write("bob", "a", "北斗", "维护", "威胁模型", "人物")
    write("alice", "e", "我", "参与", "北斗")
    write("alice", "f", "我", "喜欢", "苹果")
    scoped = dict(user_id="alice", memory_ids=["a", "b", "c"])
    view = store.view(**scoped, query="api")
    assert not view["truncated"]
    assert {n["name"] for n in view["entities"]} == {"北斗", "API", "数据库"}
    assert {r["relation"] for r in view["relations"]} == {"维护", "依赖"}
    assert len(view["relations"]) == 2
    focused = store.view(**scoped, query="维")
    assert focused["relations"] == [
        dict(head="北斗", relation="维护", tail="API", memory_ids=["a", "c"])
    ]
    assert {n["name"]: n["type"] for n in focused["entities"]} == {"北斗": "组织", "API": "系统"}
    assert len(store.view(user_id="alice", memory_ids=["a", "d"], query="北")["relations"]) == 2
    assert store.paths(user_id="alice", memory_ids=["a"], query="北斗依赖谁", max_hops=2) == [
        dict(entities=["北斗", "API"], kinds=["维护"], forward=[True], memory_ids=["a"])
    ]
    paths = store.paths(**scoped, query="我想知道北斗依赖谁", max_hops=2)
    assert len(paths) == 2
    assert paths[-1] == dict(
        entities=["北斗", "API", "数据库"],
        kinds=["维护", "依赖"],
        forward=[True, True],
        memory_ids=["a", "b", "c"],
    )
    reverse = store.paths(**scoped, query="数据库", max_hops=3)
    assert reverse[-1]["forward"] == [False, False]
    assert not store.paths(**scoped, query="北", max_hops=3)
    mine = dict(user_id="alice", memory_ids=["e", "f"])
    assert not store.paths(**mine, query="我想问个问题", max_hops=2)
    assert len(store.paths(**mine, query="本人", max_hops=1)) == 2
    assert len(store.paths(**mine, query="北斗", max_hops=2)) == 1
    store.delete(user_id="alice", memory_id="a")
    assert store.view(**scoped, query="维护")["relations"][0]["memory_ids"] == ["c"]
    assert (
        store.view(user_id="bob", memory_ids=["a"], query="")["relations"][0]["tail"] == "威胁模型"
    )
    # 个人图写入不会触碰 Graphiti 文档图的标签空间。
    with isolated_graph.driver.session() as session:
        labels = session.run("MATCH (n) RETURN DISTINCT labels(n) AS labels").data()
    assert all("PersonalEntity" in row["labels"] or "MemoryCard" in row["labels"] for row in labels)
    write("alice", "c", "小周", "管理", "中台", "人物")
    assert not store.paths(**scoped, query="北斗", max_hops=1)
    store.replace(user_id="alice", memory_id="c", entities=[], relations=[])
    assert not store.view(**scoped, query="中台")["entities"]
