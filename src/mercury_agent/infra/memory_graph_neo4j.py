"""个人记忆的 Neo4j 投影。只存实体、关系和来源 ID，读取范围始终由业务层给出。"""

from collections import defaultdict
from threading import Lock

from neo4j import Driver, unit_of_work

_NODES, _EDGES, _PATHS = 200, 300, 50
_SCHEMA = {
    "personal_entity_owner_name": """CREATE CONSTRAINT personal_entity_owner_name IF NOT EXISTS
       FOR (e:PersonalEntity) REQUIRE (e.user_id, e.name) IS UNIQUE""",
    "memory_card_owner_id": """CREATE CONSTRAINT memory_card_owner_id IF NOT EXISTS
       FOR (c:MemoryCard) REQUIRE (c.user_id, c.memory_id) IS UNIQUE""",
    "memory_relation_owner_id": """CREATE INDEX memory_relation_owner_id IF NOT EXISTS
       FOR ()-[r:MEMORY_RELATION]-() ON (r.user_id, r.memory_id)""",
}

# 每一条来源独立持有类型和关系。只查获准的卡片，不会从同名实体读到其它范围的属性。
_MENTIONS = """
UNWIND $ids AS id
MATCH (c:MemoryCard {user_id: $user, memory_id: id})
      <-[m:MEMORY_MENTION {user_id: $user, memory_id: id}]-(n:PersonalEntity {user_id: $user})
"""
_NODES_QUERY = (
    _MENTIONS
    + """
WHERE n.name IN $endpoints OR $term = '' OR toLower(n.name) CONTAINS toLower($term)
WITH n.name AS name, collect(DISTINCT id) AS memory_ids,
     min(CASE WHEN m.type <> '其他' THEN m.type END) AS category
RETURN name, coalesce(category, '其他') AS type, memory_ids
ORDER BY name IN $endpoints DESC, name LIMIT $limit
"""
)
_SEEDS = (
    _MENTIONS
    + """
WHERE CASE WHEN n.name = '我' THEN $term IN ['我', '本人']
           ELSE toLower($term) CONTAINS toLower(n.name) END
RETURN DISTINCT n.name AS name ORDER BY size(name) DESC, name LIMIT 8
"""
)

# 视图和多跳检索共用相同的可见性条件。每层只查一跳，避免先枚举全库路径再检查权限。
_EDGES_QUERY = """
UNWIND $ids AS id
MATCH (a:PersonalEntity {user_id: $user})
      -[r:MEMORY_RELATION {user_id: $user, memory_id: id}]->(b:PersonalEntity {user_id: $user})
WHERE (CASE WHEN $frontier IS NULL THEN
       $term = '' OR toLower(a.name) CONTAINS toLower($term)
       OR toLower(b.name) CONTAINS toLower($term) OR toLower(r.kind) CONTAINS toLower($term)
       ELSE a.name IN $frontier OR b.name IN $frontier END)
  AND EXISTS {
    MATCH (a)-[:MEMORY_MENTION {user_id: $user, memory_id: id}]->
          (:MemoryCard {user_id: $user, memory_id: id})
          <-[:MEMORY_MENTION {user_id: $user, memory_id: id}]-(b)
  }
RETURN a.name AS head, r.kind AS relation, b.name AS tail, collect(DISTINCT id) AS memory_ids
ORDER BY head, relation, tail LIMIT $limit
"""


class MemoryGraphStore:
    """共用 Neo4j 实例，标签、关系和权限独立于 Graphiti 文档图。没有可见来源时不发查询。"""

    def __init__(self, driver: Driver):
        self._driver = driver
        self._schema_lock = Lock()
        self._ready = False

    def _ensure_schema(self):
        # 仅首次写入时触发。约束避免并发构建同名实体时分裂出多个节点。
        with self._schema_lock:
            if not self._ready:
                with self._driver.session() as session:
                    # Neo4j 的唯一约束自带同名索引。管理员已预建时，应用无需 DDL 权限。
                    names = session.run(
                        "SHOW INDEXES YIELD name WHERE name IN $names RETURN name",
                        names=list(_SCHEMA),
                    ).value()
                    for name, statement in _SCHEMA.items():
                        if name not in names:
                            session.run(statement).consume()
                self._ready = True

    def replace(
        self, *, user_id: str, memory_id: str, entities: list[dict], relations: list[dict]
    ) -> None:
        """一条卡片一次事务。重新抽取后用完整结果替换，包括抽取出空图的情况。"""
        if not user_id or not memory_id:
            raise ValueError("缺少个人图谱的账号或记忆 ID")
        types = {e["name"]: e["type"] for e in entities}
        triples = {(r["head"], r["relation"], r["tail"]) for r in relations}
        for head, _, tail in triples:
            types.setdefault(head, "其他")
            types.setdefault(tail, "其他")
        params = dict(user=user_id, source=memory_id)

        def write(tx):
            tx.run(
                """MATCH (:PersonalEntity {user_id: $user})
                   -[r:MEMORY_RELATION {user_id: $user, memory_id: $source}]->()
                   DELETE r""",
                **params,
            ).consume()
            tx.run(
                """MATCH (c:MemoryCard {user_id: $user, memory_id: $source})
                   OPTIONAL MATCH (n:PersonalEntity {user_id: $user})-[:MEMORY_MENTION]->(c)
                   WITH c, collect(DISTINCT n) AS touched DETACH DELETE c
                   WITH touched UNWIND touched AS n
                   WITH n WHERE NOT (n)--() DELETE n""",
                **params,
            ).consume()
            if not types:
                return
            tx.run(
                """MERGE (c:MemoryCard {user_id: $user, memory_id: $source})
                   WITH c UNWIND $items AS item
                   MERGE (n:PersonalEntity {user_id: $user, name: item.name})
                   MERGE (n)-[m:MEMORY_MENTION {user_id: $user, memory_id: $source}]->(c)
                   SET m.type = item.type""",
                **params,
                items=[dict(name=name, type=types[name]) for name in sorted(types)],
            ).consume()
            if triples:
                tx.run(
                    """UNWIND $items AS item
                       MATCH (a:PersonalEntity {user_id: $user, name: item.head})
                       MATCH (b:PersonalEntity {user_id: $user, name: item.tail})
                       MERGE (a)-[:MEMORY_RELATION {
                           user_id: $user, memory_id: $source, kind: item.kind}]->(b)""",
                    **params,
                    items=[dict(head=h, kind=k, tail=t) for h, k, t in sorted(triples)],
                ).consume()

        if types:
            self._ensure_schema()
        with self._driver.session() as session:
            session.execute_write(write)

    def delete(self, *, user_id: str, memory_id: str) -> None:
        self.replace(user_id=user_id, memory_id=memory_id, entities=[], relations=[])

    def view(self, *, user_id: str, memory_ids: list[str], query: str) -> dict:
        """命中关系或实体时保留邻居，其余名额可容纳无关系的独立实体。"""
        if not user_id or not memory_ids:
            return {"entities": [], "relations": [], "truncated": False}
        params = dict(user=user_id, ids=sorted(set(memory_ids)), term=query.strip())

        @unit_of_work(timeout=5)
        def read(tx):
            edges = tx.run(_EDGES_QUERY, **params, frontier=None, limit=_EDGES + 1).data()
            endpoints, kept = set(), []
            for edge in edges[:_EDGES]:
                pair = {edge["head"], edge["tail"]}
                if len(endpoints | pair) <= _NODES:
                    endpoints.update(pair)
                    kept.append(edge)
            nodes = tx.run(
                _NODES_QUERY, **params, endpoints=sorted(endpoints), limit=_NODES + 1
            ).data()
            visible = nodes[:_NODES]
            names = {n["name"] for n in visible}
            links = [r for r in kept if r["head"] in names and r["tail"] in names]
            for row in visible + links:
                row["memory_ids"].sort()
            return dict(
                entities=visible,
                relations=links,
                truncated=len(visible) < len(nodes) or len(links) < len(edges),
            )

        with self._driver.session() as session:
            return session.execute_read(read)

    def paths(
        self, *, user_id: str, memory_ids: list[str], query: str, max_hops: int
    ) -> list[dict]:
        """从问题中的实体全名出发逐层扩展。限制种子、每层边数和最终路径数。"""
        if type(max_hops) is not int or not 1 <= max_hops <= 3:
            raise ValueError("个人记忆图谱只支持 1 至 3 跳")
        if not user_id or not memory_ids or not query.strip():
            return []
        params = dict(user=user_id, ids=sorted(set(memory_ids)), term=query.strip())

        @unit_of_work(timeout=5)
        def read(tx):
            seeds = tx.run(_SEEDS, **params).data()
            paths = [dict(entities=[s["name"]], kinds=[], forward=[], memory_ids=[]) for s in seeds]
            results = []
            for _ in range(max_hops):
                if not paths:
                    break
                frontier = sorted({p["entities"][-1] for p in paths})
                edges = tx.run(_EDGES_QUERY, **params, frontier=frontier, limit=_EDGES).data()
                neighbors = defaultdict(list)
                for edge in edges:
                    for start, end in (("head", "tail"), ("tail", "head")):
                        neighbors[edge[start]].append(
                            (edge[end], edge["relation"], start == "head", edge["memory_ids"])
                        )
                next_paths = []
                for path in paths:
                    for name, kind, forward, sources in neighbors[path["entities"][-1]]:
                        if name in path["entities"]:
                            continue
                        step = dict(
                            entities=[*path["entities"], name],
                            kinds=[*path["kinds"], kind],
                            forward=[*path["forward"], forward],
                            memory_ids=sorted(set(path["memory_ids"]).union(sources)),
                        )
                        results.append(step)
                        if len(results) >= _PATHS:
                            return results
                        # 可以抵达本人，但不要经由「我」把不相关的所有个人事实串起来。
                        if name != "我":
                            next_paths.append(step)
                paths = next_paths
            return results

        with self._driver.session() as session:
            return session.execute_read(read)
