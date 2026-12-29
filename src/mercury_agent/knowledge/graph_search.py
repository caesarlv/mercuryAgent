"""graph_search：Graphiti 关系检索工具，供通用 Agent 在对话中按需调用。

服务端先解析可读图组再查关系；命中的每条边都要回查当前有效版本的 episode，
与普通 RAG 各管各的，图谱结果不进入个人记忆写入链路。知识库问答通过
graph_evidence 复用同一检索链路，把命中关系的原文切片并入证据池。
"""

import logging
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from itertools import zip_longest

from langchain.tools import ToolRuntime, tool
from langchain_core.tools import BaseTool

from . import graph_insights, params
from .config import Identity, Problem
from .database import Database, require_agent_access
from .retrieval import tool_calls_used
from .search import hydrate

_log = logging.getLogger(__name__)

GRAPH_TOOL_NAME = "graph_search"
_MAX_EPISODE_LOOKUP = 200
_MAX_OUTPUT_EDGES = params.MAX_OUTPUT_EDGES
_MAX_EVIDENCE = params.MAX_EVIDENCE
_EXCERPT_CHARS = params.EXCERPT_CHARS
_QUERY_BATCH = 200


def _chunks(values: list, size: int = _QUERY_BATCH):
    for start in range(0, len(values), size):
        yield values[start : start + size]


def _readable(conn: sqlite3.Connection, kb: str) -> dict[str, list[str]]:
    """生效图组 → 组内当前版本的建图任务。返回前调用方可对比快照感知变化。"""
    group_ids = [
        row[0]
        for row in conn.execute(
            "SELECT group_id FROM graph_groups WHERE kb_id=? AND status='active'", (kb,)
        )
    ]
    if not group_ids:
        return {}
    jobs: dict[str, str] = {}
    for batch in _chunks(group_ids):
        placeholders = ",".join("?" * len(batch))
        for group, job in conn.execute(
            f"""SELECT DISTINCT e.group_id,e.job_id FROM graph_episodes e JOIN graph_jobs j
                ON j.group_id=e.group_id AND j.job_id=e.job_id
                WHERE e.group_id IN ({placeholders})""",
            batch,
        ):
            jobs.setdefault(job, group)
    if not jobs:
        return {}
    job_ids = sorted(jobs)
    ready = set()
    for batch in _chunks(job_ids):
        placeholders = ",".join("?" * len(batch))
        ready.update(
            row[0]
            for row in conn.execute(
                "SELECT job_id FROM graph_jobs "
                f"WHERE status='ready' AND job_id IN ({placeholders})",
                batch,
            )
        )
    active = dict(conn.execute("SELECT id,active_version FROM documents WHERE kb_id=?", (kb,)))
    versions = {}
    for batch in _chunks(job_ids):
        placeholders = ",".join("?" * len(batch))
        for job, doc, version in conn.execute(
            f"SELECT job_id,document_id,version FROM versions WHERE job_id IN ({placeholders})",
            batch,
        ):
            versions[job] = (doc, version)
    groups: dict[str, list[str]] = {}
    for job, group in jobs.items():
        if job not in ready:
            continue
        doc, version = versions.get(job, (None, None))
        if doc is None or active.get(doc) != version:
            continue
        groups.setdefault(group, []).append(job)
    return groups


def _documents_for_jobs(conn: sqlite3.Connection, jobs: list[str]) -> dict[str, dict]:
    versions = {}
    for batch in _chunks(jobs):
        placeholders = ",".join("?" * len(batch))
        for job, doc, version in conn.execute(
            f"SELECT job_id,document_id,version FROM versions WHERE job_id IN ({placeholders})",
            batch,
        ):
            versions[job] = (doc, version)
    doc_ids = sorted({doc for doc, _ in versions.values()})
    names = {}
    for batch in _chunks(doc_ids):
        placeholders = ",".join("?" * len(batch))
        for doc, filename in conn.execute(
            f"SELECT id,filename FROM documents WHERE id IN ({placeholders})", batch
        ):
            names[doc] = filename
    return {
        job: {"filename": names.get(doc, ""), "version": version, "doc_id": doc}
        for job, (doc, version) in versions.items()
    }


def _verify_edges(
    db: Database, groups: dict[str, list[str]], edges: list[dict]
) -> tuple[list[dict], set[str], list[list[str]]]:
    """每条边至少一个 episode 指向当前有效版本才保留；同时收集来源文档与切片。"""
    valid = {job for jobs in groups.values() for job in jobs}
    if not edges or not valid:
        return [], set(), []
    episode_ids: list[str] = []
    seen: set[str] = set()
    for edge in edges:
        for episode in (edge.get("episodes") or [])[:_MAX_EPISODE_LOOKUP]:
            if episode not in seen:
                seen.add(episode)
                episode_ids.append(episode)
    mapping: dict[str, tuple[str, str]] = {}
    with db.connect() as conn:
        for batch in _chunks(episode_ids):
            placeholders = ",".join("?" * len(batch))
            for episode, job, chunk in conn.execute(
                f"""SELECT e.episode_uuid,e.job_id,e.chunk_id FROM graph_episodes e
                   JOIN graph_jobs j ON j.job_id=e.job_id AND j.group_id=e.group_id
                   WHERE e.episode_uuid IN ({placeholders})""",
                batch,
            ):
                mapping[episode] = (job, chunk)
        documents = _documents_for_jobs(conn, sorted(valid))
        checks = graph_insights.date_filter(conn, episode_ids)
    kept: list[dict] = []
    sources: set[str] = set()
    chunks_per_edge: list[list[str]] = []
    for edge in edges:
        episodes = (edge.get("episodes") or [])[:_MAX_EPISODE_LOOKUP]
        key = (edge.get("source"), edge.get("relation"), edge.get("target"), edge.get("fact"))
        hits = [
            mapping[e]
            for e in episodes
            if e in mapping and mapping[e][0] in valid and (e not in checks or key in checks[e])
        ]
        if not hits:
            _log.info("graph 边核验丢弃 relation=%s", edge.get("relation"))
            continue
        kept.append(edge)
        chunks: list[str] = []
        for job, chunk in hits:
            if chunk not in chunks:
                chunks.append(chunk)
            filename = documents.get(job, {}).get("filename", "")
            if filename:
                sources.add(filename)
        chunks_per_edge.append(chunks)
    return kept, sources, chunks_per_edge


def _intermediates(edges: list[dict], query: str) -> list[str]:
    """首轮边的端点中不在问题里的实体，按出现次数排序，作为二跳种子。"""
    counts: dict[str, int] = {}
    for edge in edges:
        for name in (edge.get("source"), edge.get("target")):
            if name and name not in query:
                counts[name] = counts.get(name, 0) + 1
    return [name for name, _ in sorted(counts.items(), key=lambda item: -item[1])]


def _merge(edges: list[dict], extra: list[dict]) -> list[dict]:
    """按轮次交错合并两跳候选，避免续查结果被首轮长列表整体挤出输出上限。"""
    seen = {}
    merged = []
    for first, second in zip_longest(edges, extra):
        for edge in (first, second):
            if edge is None:
                continue
            key = (edge["source"], edge["relation"], edge["target"], edge.get("fact"))
            if key in seen:
                saved = seen[key]
                saved["episodes"] = list(
                    dict.fromkeys((saved.get("episodes") or []) + (edge.get("episodes") or []))
                )
                continue
            seen[key] = dict(edge)
            merged.append(seen[key])
    return merged


def _retrieve_edges(graph, query: str, group_ids: list[str], max_hops: int) -> list[dict]:
    """首轮语义检索，必要时用中间实体续查，并对合并后的候选统一重排。"""
    result = graph.search(query, group_ids)
    edges = list(result["edges"])
    explored = set()
    frontier = edges
    for _ in range(1, max_hops):
        # 每次只沿本轮发现的新实体扩展，第三跳不能重复检索第二跳种子。
        seeds = [n for n in _intermediates(frontier, query) if n not in explored][:3]
        if not seeds:
            break
        explored.update(seeds)
        frontier = graph.search("、".join(seeds), group_ids)["edges"]
        edges = _merge(edges, frontier)
    rerank = getattr(graph, "rerank", None)
    if callable(rerank) and edges:
        edges = rerank(query, edges)
    return edges


def _excerpts(db: Database, kb: str, chunk_ids: list[str]) -> list[str]:
    """按边命中顺序取来源切片原文，供模型引用和核对。"""
    ids = list(dict.fromkeys(chunk_ids))[:_MAX_EVIDENCE]
    if not ids:
        return []
    with db.connect() as conn:
        rows = hydrate(conn, kb, set(ids))
    lines = []
    for cid in ids:
        row = rows.get(cid)
        if not row:
            continue
        text = " ".join((row["text"] or "").split())
        lines.append(
            f"【{row['filename']} · 版本 {row['version']} · 片段 {row['ordinal'] + 1}】"
            f"{text[:_EXCERPT_CHARS]}"
        )
    return lines


def _search(graph, db: Database, query: str, kb: str, groups: dict[str, list[str]], max_hops: int):
    """语义检索加一轮中间实体续查；跳数上限之外的查询不做扩展。"""
    edges = _retrieve_edges(graph, query, list(groups), max_hops)
    edges, sources, edge_chunks = _verify_edges(db, groups, edges)
    if not edges:
        return "图谱中未找到与当前有效资料相关的关系。"
    # 候选已按相关性排序；限制输出行数，避免命中过多时被展示层截断丢内容。
    edges = edges[:_MAX_OUTPUT_EDGES]
    edge_chunks = edge_chunks[:_MAX_OUTPUT_EDGES]
    lines = [f"（{edge['source']}）-[{edge['relation']}]->（{edge['target']}）" for edge in edges]
    facts = "；".join(dict.fromkeys(edge["fact"] for edge in edges if edge.get("fact")))
    blocks = ["图谱命中：", *lines]
    if facts:
        blocks.append(f"事实：{facts}")
    if sources:
        blocks.append("来源文档：" + "、".join(sorted(sources)))
    excerpts = _excerpts(db, kb, [cid for chunk in edge_chunks for cid in chunk])
    if excerpts:
        blocks.append("来源片段：")
        blocks.extend(excerpts)
    return "\n".join(blocks)


def graph_evidence(
    graph,
    db: Database,
    actor: Identity,
    kb: str,
    query: str,
    max_hops: int = 2,
    *,
    allowed_docs: frozenset[str] | None = None,
    excluded_chunks: frozenset[str] = frozenset(),
) -> list[dict]:
    """按问题检索图谱，把命中关系的当前版本切片返回给知识库问答作为补充证据。

    只回带原文切片，不把模型抽取的关系文本直接当证据，引用仍由原文核验。
    """
    with db.scope(actor, kb) as conn:
        require_agent_access(conn, kb, actor.agent_name)
        groups = _readable(conn, kb)
    if not groups:
        return []
    edges = _retrieve_edges(graph, query, list(groups), max_hops)
    _, _, edge_chunks = _verify_edges(db, groups, edges)
    chunk_ids = list(dict.fromkeys(cid for chunk in edge_chunks for cid in chunk))
    if not chunk_ids:
        return []
    with db.connect() as conn:
        rows = hydrate(
            conn,
            kb,
            set(chunk_ids),
            allowed_docs=allowed_docs,
            excluded_chunks=excluded_chunks,
        )
    # 检索期间发生撤权或换组时丢弃结果，由调用方按快照复核决定是否重试。
    with db.scope(actor, kb) as conn:
        require_agent_access(conn, kb, actor.agent_name)
        if _readable(conn, kb) != groups:
            return []
    return [rows[cid] for cid in chunk_ids if cid in rows]


def _search_one(
    graph, db: Database, user_id: str, kb: str, agent: str, query: str, day, max_hops: int
):
    """单库图谱检索：权限核验、可读组解析、时点或语义检索。

    返回 (actor, kb, groups, name, result)；该库没有可读图谱时返回 None。
    Problem 与其他异常原样上抛，由调用方决定整轮终止还是逐库降级。
    """
    actor = Identity(user_id, agent_name=agent)
    with db.scope(actor, kb) as conn:
        require_agent_access(conn, kb, agent)
        name = conn.execute("SELECT name FROM bases WHERE id=?", (kb,)).fetchone()[0]
        groups = _readable(conn, kb)
    if not groups:
        return None
    if day is not None:
        with db.scope(actor, kb) as conn:
            require_agent_access(conn, kb, agent)
            lines = []
            for item in graph_insights.records(conn, kb, as_of=day):
                f = item["fact"]
                if (
                    item["active"]
                    and item["group"] in groups
                    and any(query.casefold() in f[end].casefold() for end in ("head", "tail"))
                ):
                    lines.append(
                        f"{f['head']} → {f['relation']} → {f['tail']} "
                        f"【{item['filename']} v{item['version']} "
                        f"片段 {item['ordinal'] + 1}】{f['quote'][:_EXCERPT_CHARS]}"
                    )
                if len(lines) >= _MAX_OUTPUT_EDGES:
                    break
            result = "\n".join(lines) or "该业务日期未找到有效证据。"
    else:
        result = _search(graph, db, query, kb, groups, max_hops)
    return actor, kb, groups, name, result


def build_graph_search(graph, max_hops: int, db: Database | None) -> BaseTool:
    """每次工具调用都从运行上下文取绑定，多库并行检索，不能由模型填写用户或库 ID。"""

    @tool
    def graph_search(query: str, runtime: ToolRuntime[dict], as_of: str = "") -> str:
        """在当前 Agent 已绑定的知识库中检索实体关系。输入含实体名的问题，
        例如“支付网关依赖哪些系统”，返回关系路径与来源文档。
        按业务日期查询时，as_of 填 YYYY-MM-DD，query 只填实体名，查询当前文档在当日有效的关系。"""
        context = runtime.context or {}
        if not db or not context.get("user_id") or not context.get("graph_scopes"):
            return "此 Agent 没有绑定可查询的知识库。"
        if tool_calls_used(runtime, GRAPH_TOOL_NAME) >= params.TOOL_CALL_LIMIT:
            return "本轮图谱查询已达上限，请基于已有结果直接作答，勿再检索。"
        _log.info(
            "graph_search start query=%r scopes=%d", query[:200], len(context["graph_scopes"])
        )
        day = None
        if as_of:
            try:
                day = date.fromisoformat(as_of)
            except ValueError:
                return "业务日期请使用 YYYY-MM-DD 格式。"
        scopes = list(context["graph_scopes"])
        multi = len(scopes) > 1
        results = []
        snapshots = []
        try:
            if multi:
                # 多库并行：单库故障只降级为跳过，撤权等权限异常仍然整轮终止。
                workers = min(params.MAX_LIBRARY_WORKERS, len(scopes))
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futures = [
                        pool.submit(
                            _search_one,
                            graph,
                            db,
                            context["user_id"],
                            kb,
                            agent,
                            query,
                            day,
                            max_hops,
                        )
                        for kb, agent in scopes
                    ]
                    outcomes = []
                    for future in futures:
                        try:
                            outcomes.append(future.result())
                        except Problem:
                            raise
                        except Exception as exc:
                            _log.warning("graph_search 单库降级 error=%s", type(exc).__name__)
                            outcomes.append(None)
            else:
                kb, agent = scopes[0]
                outcomes = [
                    _search_one(graph, db, context["user_id"], kb, agent, query, day, max_hops)
                ]
            for outcome in outcomes:
                if outcome is None:
                    continue
                actor, kb, groups, name, text = outcome
                snapshots.append((actor, kb, groups))
                results.append(f"【{name}】\n{text}" if multi else text)
            # 等所有图库读取结束后再复核，避免等待第二个库时第一个库已经撤权。
            for actor, kb, groups in snapshots:
                with db.scope(actor, kb) as conn:
                    require_agent_access(conn, kb, actor.agent_name)
                    if _readable(conn, kb) != groups:
                        return "知识库的图谱已更新，请重新查询。"
        except Problem:
            return "当前知识库不存在或无权访问。"
        except Exception as exc:
            _log.warning("graph_search_failed error=%s", type(exc).__name__)
            return "图谱查询暂不可用，请稍后重试。"
        _log.info("graph_search done query=%r results=%d", query[:200], len(results))
        return "\n\n".join(results) or "绑定的知识库暂无可查询的图谱，请先完成建图。"

    return graph_search
