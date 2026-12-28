"""知识库图谱视图。关系库决定可读图组与当前版本，Graphiti 只提供组内实体与关系。"""

from __future__ import annotations

import sqlite3
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, Field

from . import graph_insights, graph_log
from .config import Identity, Problem
from .database import Database, missing

if TYPE_CHECKING:
    from .service import KnowledgeService


# 只连接已生效版本，避免新版仍在索引时覆盖当前版本。列表还要保留尚无版本的文档。
_CURRENT = """
    FROM documents d
    LEFT JOIN versions v ON v.document_id=d.id AND v.version=d.active_version AND v.status='ready'
    LEFT JOIN graph_jobs g ON g.job_id=v.job_id
    WHERE d.kb_id=?
"""


def ready_jobs(conn: sqlite3.Connection, kb: str) -> dict[str, str]:
    """在调用方完成库和 Agent 授权的同一事务内，取得可读的文档与图版本。"""
    return dict(conn.execute("SELECT d.id, v.job_id " + _CURRENT + " AND g.status='ready'", (kb,)))


class DocumentStatus(BaseModel):
    id: str
    filename: str
    version: int | None
    job_id: str | None
    status: Literal["indexing", "unbuilt", "queued", "processing", "ready", "failed"]
    entity_count: int
    relation_count: int
    updated_at: str


class GroupStatus(BaseModel):
    group_id: str
    status: Literal["building", "active", "retired"]
    document_count: int
    updated_at: str


class Entity(BaseModel):
    name: str
    type: str
    document_ids: list[str] = Field(min_length=1)


class Relation(BaseModel):
    head: str
    relation: str
    tail: str
    fact: str = ""
    document_ids: list[str] = Field(min_length=1)


class IndexTask(BaseModel):
    """保留当前可读版本，另外展示新文件或换版的准备进度。"""

    doc_id: str
    job_id: str
    version: int
    status: Literal["pending", "processing", "failed"]
    error: str | None = None


class GraphView(BaseModel):
    index_tasks: list[IndexTask] = Field(default_factory=list)
    enabled: bool
    documents: list[DocumentStatus]
    groups: list[GroupStatus] = Field(default_factory=list)
    entities: list[Entity] = Field(default_factory=list)
    relations: list[Relation] = Field(default_factory=list)
    truncated: bool = False
    unavailable: bool = False


def _snapshot(db: Database, actor: Identity, kb: str) -> tuple[int, list[DocumentStatus]]:
    """保留正在索引的文档和未建图的版本，不能用未发布的新版覆盖仍生效的旧版。"""
    with db.scope(actor, kb) as conn:
        generation = conn.execute("SELECT generation FROM bases WHERE id=?", (kb,)).fetchone()[0]
        rows = conn.execute(
            """SELECT d.id, d.filename, v.version, v.job_id,
                      CASE WHEN v.job_id IS NULL THEN 'indexing'
                           ELSE COALESCE(g.status, 'unbuilt') END AS status,
                      COALESCE(g.entity_count, 0) AS entity_count,
                      COALESCE(g.relation_count, 0) AS relation_count,
                      COALESCE(g.updated_at, v.updated_at, d.updated_at) AS updated_at"""
            + _CURRENT
            + " ORDER BY d.updated_at DESC, d.id",
            (kb,),
        )
        return generation, [DocumentStatus(**dict(row)) for row in rows]


def _group_snapshot(conn: sqlite3.Connection, kb: str) -> list[GroupStatus]:
    rows = conn.execute(
        """SELECT g.group_id,g.status,g.updated_at,COUNT(DISTINCT v.document_id) AS document_count
           FROM graph_groups g
           LEFT JOIN graph_episodes e ON e.group_id=g.group_id
           LEFT JOIN versions v ON v.job_id=e.job_id
           WHERE g.kb_id=? AND g.status!='retired'
           GROUP BY g.group_id ORDER BY g.created_at""",
        (kb,),
    ).fetchall()
    return [GroupStatus(**dict(row)) for row in rows]


def _active_groups(conn: sqlite3.Connection, kb: str, document_id: str | None) -> list[str]:
    """生效图组；指定文档筛选时只保留包含该文档 episode 的组。"""
    if document_id is None:
        rows = conn.execute(
            "SELECT group_id FROM graph_groups WHERE kb_id=? AND status='active'", (kb,)
        )
        return [row[0] for row in rows]
    rows = conn.execute(
        """SELECT DISTINCT g.group_id FROM graph_groups g
           JOIN graph_episodes e ON e.group_id=g.group_id
           JOIN versions v ON v.job_id=e.job_id
           WHERE g.kb_id=? AND g.status='active' AND v.document_id=?""",
        (kb, document_id),
    )
    return [row[0] for row in rows]


def _episode_documents(conn: sqlite3.Connection, episodes: list[str]) -> dict[str, list[str]]:
    """episode → 来源文档。管理页据此展示关系出处并核验当前版本。"""
    result: dict[str, list[str]] = {}
    for start in range(0, len(episodes), 200):
        batch = episodes[start : start + 200]
        placeholders = ",".join("?" * len(batch))
        for episode, doc in conn.execute(
            f"""SELECT e.episode_uuid,v.document_id FROM graph_episodes e
                JOIN versions v ON v.job_id=e.job_id
                JOIN graph_jobs j ON j.job_id=e.job_id AND j.group_id=e.group_id
                     AND j.status='ready'
                JOIN documents d ON d.id=v.document_id AND d.active_version=v.version
                WHERE e.episode_uuid IN ({placeholders})""",
            batch,
        ):
            result.setdefault(episode, []).append(doc)
    return result


def read(
    service: KnowledgeService,
    actor: Identity,
    kb: str,
    document_id: str | None,
    query: str,
) -> GraphView:
    """筛选只影响图中的来源，文档列表始终保留本库全部当前状态供页面切换。"""
    generation, documents = _snapshot(service.db, actor, kb)
    if document_id is not None and not any(d.id == document_id for d in documents):
        raise missing()
    jobs = {
        d.id: d.job_id
        for d in documents
        if d.status == "ready" and d.job_id and (document_id is None or d.id == document_id)
    }
    with service.db.scope(actor, kb) as conn:
        # 只展示每份文件最近一次尚未成功的索引任务，失败不会造成无限轮询。
        tasks = conn.execute(
            """SELECT d.id doc_id, w.job_id, w.version, w.status, w.error
               FROM documents d JOIN versions w ON w.document_id=d.id
               WHERE d.kb_id=? AND w.status IN ('pending','processing','failed')
                 AND w.version=(SELECT MAX(version) FROM versions WHERE document_id=d.id)""",
            (kb,),
        ).fetchall()
        groups = _group_snapshot(conn, kb)
        active = _active_groups(conn, kb, document_id)
    view = GraphView(
        enabled=service.graph is not None,
        documents=documents,
        groups=groups,
        index_tasks=[IndexTask(**dict(row)) for row in tasks],
    )
    if service.graph is None or not jobs or not active:
        return view

    # 网络等待期间不占用数据库事务。即使图服务异常，也必须再核对权限和版本。
    try:
        result = service.graph.browse(active, query.strip())
        with service.db.scope(actor, kb) as conn:
            episode_docs = _episode_documents(
                conn, [episode for item in result["relations"] for episode in item["episodes"]]
            )
            checks = graph_insights.date_filter(conn, list(episode_docs))
        relations = []
        merged = {}
        for item in result["relations"]:
            key = (item["head"], item["relation"], item["tail"], item.get("fact", ""))
            docs = {
                doc
                for episode in item["episodes"]
                if episode not in checks or key in checks[episode]
                for doc in episode_docs.get(episode, [])
            }
            docs &= jobs.keys()
            if not docs:
                continue
            if key[:3] in merged:
                edge = merged[key[:3]]
                edge.document_ids = sorted(set(edge.document_ids) | docs)
                continue
            relations.append(
                Relation(
                    head=item["head"],
                    relation=item["relation"],
                    tail=item["tail"],
                    fact=item.get("fact", ""),
                    document_ids=sorted(docs),
                )
            )
            merged[key[:3]] = relations[-1]
        # 实体只保留仍在关系里出现的，出处沿用其相邻关系的来源文档。
        by_name: dict[str, set[str]] = {}
        for relation in relations:
            by_name.setdefault(relation.head, set()).update(relation.document_ids)
            by_name.setdefault(relation.tail, set()).update(relation.document_ids)
        entities = [
            Entity(name=item["name"], type=item["type"], document_ids=sorted(by_name[item["name"]]))
            for item in result["entities"]
            if item["name"] in by_name
        ]
        view.truncated = bool(result["truncated"])
        view.entities = entities
        view.relations = relations
    except Exception as exc:
        graph_log.failure("graph.browse.failed", exc, kb=kb, document_id=document_id)
        view.unavailable = True

    if _snapshot(service.db, actor, kb) != (generation, documents):
        raise Problem(409, "index_changed", "资料或建图状态已变更，请刷新后重试。")
    return view
