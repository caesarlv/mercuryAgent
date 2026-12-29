"""多库检索门面：统一逐库范围、并行召回、跨库合并与降级提示。

单个库的检索语义仍由 `search` 决定，这里只负责把多个已核验的绑定库结果
拼成一份可引用的候选集，并保证任一库失败都不拖垮整轮检索。
"""

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import zip_longest
from time import perf_counter

from langchain_core.messages import HumanMessage, ToolMessage

from . import params
from .config import Identity, Problem
from .scope import plan
from .service import KnowledgeService

_log = logging.getLogger(__name__)


def tool_calls_used(runtime, name: str) -> int:
    """统计本轮对话中某工具已完成的调用次数（与 memory_search 的上限机制一致）。

    runtime 没有 state（测试替身或旧运行时）时返回 0，表示不设限；
    实际运行态由 LangGraph 注入 state，消息以最近一条 HumanMessage 为本轮边界。
    """
    state = getattr(runtime, "state", None)
    messages = (
        state.get("messages") if isinstance(state, dict) else getattr(state, "messages", None)
    )
    if not messages:
        return 0
    used = 0
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            break
        if isinstance(msg, ToolMessage) and getattr(msg, "name", None) == name:
            used += 1
    return used


@dataclass
class ScopeOutcome:
    """一个知识库在一次检索中的结果，失败原因同样落在这里，便于逐库降级。"""

    kb: str
    agent: str
    name: str = ""
    generation: int = 0
    hits: list = field(default_factory=list)
    backend: str = ""
    reranked: bool = False
    warning: str | None = None
    message: str = ""
    error: str | None = None
    fatal: bool = False
    changed: bool = False
    elapsed_ms: float = 0.0


def _outcome(
    service: KnowledgeService, actor: Identity, kb: str, query: str, mode: str, top_k: int
):
    outcome = ScopeOutcome(kb=kb, agent=actor.agent_name)
    start = perf_counter()
    try:
        scope = plan(service.db, actor, kb, query, answer=True)
        outcome.generation = scope.generation
        with service.db.scope(actor, kb) as conn:
            outcome.name = conn.execute("SELECT name FROM bases WHERE id=?", (kb,)).fetchone()[0]
        if scope.ambiguous:
            outcome.message = scope.ambiguous
            return outcome
        result = service.search(
            actor,
            kb,
            scope.retrieval_text(query),
            mode=mode,
            top_k=top_k,
            allowed_docs=scope.allowed,
            excluded_chunks=scope.excluded_chunks,
        )
        outcome.hits = result["hits"]
        outcome.backend = result["backend"]
        outcome.reranked = bool(result.get("reranked"))
        outcome.warning = result.get("warning")
        # 检索期间换版或改库时，调用方需要重新检索而不是引用旧片段。
        outcome.changed = result["generation"] != scope.generation
        if question := scope.clarification(outcome.hits):
            outcome.message = question
    except Problem as exc:
        outcome.error = "当前知识库不存在或无权访问。" if exc.status in (403, 404) else exc.message
        outcome.fatal = exc.status in (403, 404)
    except Exception as exc:
        # 单库失败不影响其他库，异常类型进日志，正文不进用户可见输出。
        _log.warning("多库检索单库失败 kb=%s error=%s", kb, type(exc).__name__)
        outcome.error = "检索暂时不可用，请稍后重试。"
    finally:
        outcome.elapsed_ms = round(1000 * (perf_counter() - start), 2)
    return outcome


def search_scopes(
    service: KnowledgeService,
    actor: Identity,
    scopes: list[tuple[str, str]],
    query: str,
    *,
    mode: str = "hybrid",
    top_k: int = 4,
) -> list[ScopeOutcome]:
    """并行检索多个作用域。作用域必须已经过发布声明和访问权核验。

    `actor` 提供默认身份；每个作用域可以带自己的 Agent 名（专属库用 Agent 名，
    共享库用知识库问答运行时），因此按作用域重建 Identity。
    """
    if not scopes:
        return []
    actors = [Identity(actor.user_id, agent_name=agent) for _, agent in scopes]
    start = perf_counter()
    if len(scopes) == 1:
        outcomes = [_outcome(service, actors[0], scopes[0][0], query, mode, top_k)]
    else:
        workers = min(params.MAX_LIBRARY_WORKERS, len(scopes))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(_outcome, service, identity, kb, query, mode, top_k)
                for identity, (kb, _) in zip(actors, scopes, strict=True)
            ]
            outcomes = [future.result() for future in futures]
    _log.info(
        "多库检索 query=%r 作用域=%d 命中=%d 降级=%d 耗时=%.1fms",
        query[:200],
        len(scopes),
        sum(len(item.hits) for item in outcomes),
        sum(1 for item in outcomes if item.error or item.warning or item.changed),
        round(1000 * (perf_counter() - start), 1),
    )
    return outcomes


def merge_hits(
    outcomes: list[ScopeOutcome], limit: int = params.MERGE_LIMIT
) -> list[tuple[str, dict]]:
    """跨库合并，返回 (库 ID, 片段) 对，调用方自己决定怎么加出处头。

    都经过重排时按重排分统一排序，否则各库轮流取：不同库的单路原始分数不可比，
    直接全局排序会让某个库的分数尺度独占结果；重排分来自同一个交叉编码模型，可跨库比较。
    同一份资料被绑到多个库时只保留排在最前的那一条，避免上下文里出现重复原文。
    """
    live = [item for item in outcomes if item.hits]
    if not live:
        return []
    if all(item.reranked for item in live):
        pool = [
            (hit.get("rerank_score", hit["score"]), order, item.kb, hit)
            for order, item in enumerate(live)
            for hit in item.hits
        ]
        pool.sort(key=lambda row: (-row[0], row[1]))
        candidates = [(kb, hit) for _, _, kb, hit in pool]
    else:
        columns = [item.hits for item in live]
        candidates = [
            (item.kb, hit)
            for row in zip_longest(*columns)
            for item, hit in zip(live, row, strict=True)
            if hit
        ]
    picked: list[tuple[str, dict]] = []
    seen: set[tuple[str, str]] = set()
    for kb, hit in candidates:
        key = ((hit.get("filename") or ""), " ".join((hit.get("text") or "").split()))
        if key in seen:
            continue
        seen.add(key)
        picked.append((kb, hit))
        if len(picked) >= limit:
            break
    return picked
