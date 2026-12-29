"""有界、只读、限定单库的检索循环。生成器只提交动作，控制器决定执行与发布。"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Callable
from itertools import zip_longest
from time import perf_counter
from typing import TYPE_CHECKING

from mercury_agent.application.run_policy import DEFAULT_POLICY, RunPolicy

from . import evidence, self_query
from .config import Identity, Problem
from .context import expand
from .database import require_agent_access
from .graph_search import graph_evidence
from .ranking import bm25_text
from .scope import Plan, QueryScope, plan
from .search import elapsed
from .temporal import bind_temporal_reply, temporal_scope

if TYPE_CHECKING:
    from .service import KnowledgeService

_log = logging.getLogger(__name__)
MAX_EVIDENCE = 16
MAX_CHARACTERS = 14000
_MESSAGES = {
    "insufficient": "现有资料不足以回答这个问题。可以补充相关条款或换个问法。",
    "conflict": "资料中的适用条款存在冲突，暂时无法确定结论。请核对生效版本或补充权威依据。",
    "degraded": "这次未能完成证据核验，暂不提供结论。请稍后重试。",
}
_FINISH = {
    "answered": "已核对结论与原文",
    "clarify": "需要补充条件",
    "insufficient": "缺少充分依据",
    "conflict": "条款存在冲突",
    "degraded": "核验未完成",
}


def _key(text: str) -> str:
    return bm25_text(text, query=True) or "".join(text.casefold().split())


def _search_text(query: str) -> str:
    # 年月日是业务条件，不能被完整编号匹配误当成 ERR-123 一类的强约束。
    return re.sub(
        r"(?<![A-Za-z0-9_-])(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?![\d.])",
        r"\1年\2月\3日",
        query,
    )


def _rewrite(question: str, prior: list[str], clarification: str) -> str:
    """只将用户陈述送去检索。澄清轮保留原问题，独立新问题避免串用旧主体。"""
    if not prior:
        return question
    reply = bind_temporal_reply(question, clarification)
    if clarification and reply == question:
        # 新话题不能再次触发上轮的缺日期追问；短条件或显式补充日期仍然承接。
        asks = re.search(r"什么|怎样|怎么|多久|多少|[？?]$", question)
        condition = re.search(r"\d{1,4}[-/年月日时点:]|^(如果|假设|要是|换成|改成)", question)
        if asks and not condition:
            return question
    if (
        not clarification
        and not re.match(
            r"^(那|它|这|还|他们|如果|具体呢|上面|上述|第二次|换成|改成|刚才)", question
        )
        and not (len(question) < 30 and question.endswith(("呢", "呢？", "呢?")))
    ):
        return question
    anchor = prior[-1][:360]
    if len(prior) > 1 and len(anchor) < 40 and anchor.startswith(("那", "这", "它", "如果")):
        anchor = prior[-2][:240] + " " + anchor
    if (
        len(prior) > 1
        and clarification
        and re.fullmatch(r"(?:是|北京时间)?\d{4}[-/年.]\d{1,2}[-/月.]\d{1,2}[日号。]?", anchor)
    ):
        anchor = prior[-2][:360]
    return (anchor + " " + reply)[-1500:]


def _pack(groups: list[list[dict]]) -> list[dict]:
    """轮流从各子问题和补充上下文取证，去重并保证引用只对应模型实际看到的完整原文。"""
    result: dict[str, dict] = {}
    used = 0
    for rows in zip_longest(*groups):
        for row in rows:
            if not row or row["chunk_id"] in result:
                continue
            size = len(row["text"]) + len(row["section"]) + len(row["filename"])
            if used + size > MAX_CHARACTERS:
                continue
            result[row["chunk_id"]] = row
            used += size
            if len(result) >= MAX_EVIDENCE:
                return list(result.values())
    return list(result.values())


class AgenticRun:
    """每次提问独享状态。已检索的证据只在本轮有效，历史回答不能作为来源。"""

    def __init__(
        self,
        service: KnowledgeService,
        actor: Identity,
        kb: str,
        question: str,
        prior: list[str],
        clarification: str = "",
        *,
        policy: RunPolicy = DEFAULT_POLICY,
        scope: QueryScope | None = None,
        on_step: Callable[[dict], None] | None = None,
    ):
        self.policy = policy
        self.service = service
        self.requested = scope
        self.pending_scope = False
        self.filter_question: str | None = None
        self.search_question: str | None = None
        self.pending_revision: int | None = None
        self.selected: Plan
        self.on_step = on_step
        self.actor, self.kb, self.question = actor, kb, question
        self.prior = [q[:500] for q in prior[-2:]]
        self.clarification = clarification[:180]
        self.query = _rewrite(question, self.prior, self.clarification)
        if self.clarification and self.query == question:
            self.prior, self.clarification = [], ""
        self.started = perf_counter()
        self.generation = 0
        self.mode = "hybrid"
        self.queries: list[str] = []
        self.backends: list[str] = []
        self.warnings: list[str] = []
        self.trace: list[dict] = []
        self.calls = 0
        self.tokens: dict[str, int] = {}
        self.turns = 0
        self.groups: list[list[dict]] = []

    def resume_scope(self, pending: dict) -> None:
        """维度回复只用于收窄范围，保留原始检索问题，防止第 N 个条件淹没主题。"""
        if not pending or not self.clarification:
            return
        self.query = pending["question"]
        self.search_question = pending.get("search_question") or self.query
        self.pending_revision = pending.get("schema_revision")
        self.prior = [self.query]
        self.filter_question = self.question
        self.requested = QueryScope.resume(pending, self.requested)

    def event(self, stage: str, label: str, start: float, **values) -> None:
        self.trace.append({"stage": stage, "label": label, "ms": elapsed(start), **values})
        if self.on_step:
            self.on_step(self.trace[-1])

    def finish(self, status: str, text: str = "", sources: list[dict] | None = None) -> dict:
        self.event("finish", _FINISH[status], perf_counter())
        return {
            "strategy": "agentic",
            **self.selected.details(),
            "scope": self.selected.scope.model_dump(),
            "status": status,
            "answer": text or _MESSAGES.get(status, _MESSAGES["degraded"]),
            "sources": sources or [],
            "grounded": status == "answered",
            "backend": self.backends[0] if self.backends else None,
            "warning": " ".join(dict.fromkeys(self.warnings)) or None,
            "trace": self.trace,
            "generation": self.generation,
            "usage": {
                "model_calls": self.calls,
                "searches": len(self.queries),
                "rounds": self.turns,
                **self.tokens,
            },
            "timings_ms": {"total": elapsed(self.started)},
        }

    def _snapshot(self) -> tuple[int, bool]:
        with self.service.db.scope(self.actor, self.kb) as conn:
            require_agent_access(conn, self.kb, self.actor.agent_name)
            row = conn.execute(
                "SELECT generation, semantic FROM bases WHERE id=?", (self.kb,)
            ).fetchone()
            return row[0], bool(row[1])

    def _check(self, generation: int) -> None:
        if generation != self.generation:
            raise Problem(409, "index_changed", "资料在检索期间发生了变化，请重新提问。")

    async def _retrieve(self, proposed: list[str]) -> bool:
        start = perf_counter()
        queries = []
        seen = {_key(q) for q in self.queries}
        for q in proposed:
            q = _search_text(q)
            key = _key(q)
            if (
                key
                and key not in seen
                and len(queries) + len(self.queries) < self.policy.rag_searches
            ):
                queries.append(q)
                seen.add(key)
        if not queries:
            return False
        self.turns += 1
        label = "按问题检索" if self.turns == 1 else "根据证据缺口补充检索"
        if self.turns == 1 and self.query != self.question:
            label = "结合前文补全检索问题"
        self.event("plan", label, start, count=len(queries))
        self.queries.extend(queries)

        async def one(q: str):
            started = perf_counter()
            result = await asyncio.to_thread(
                self.service.search,
                self.actor,
                self.kb,
                q,
                mode=self.mode,
                top_k=6,
                allowed_docs=self.selected.allowed,
                excluded_chunks=self.selected.excluded_chunks,
            )
            return started, result

        # 同一轮的多个检索问题互不依赖，并行召回后按问题顺序登记轨迹。
        results = await asyncio.gather(*(one(q) for q in queries))
        batch = []
        for started, result in results:
            self._check(result["generation"])
            self.backends.append(result["backend"])
            if result.get("warning"):
                self.warnings.append(result["warning"])
            hits = result["hits"]
            batch.append(hits)
            self.event(
                "retrieve", "检索当前生效资料", started, count=len(hits), backend=result["backend"]
            )
        graph_hits: list[dict] = []
        if self.service.graph is not None:
            start = perf_counter()
            try:
                # 图谱检索在 Graphiti 专用事件循环上并发执行，多个问题不会互相等待。
                found = await asyncio.gather(
                    *(
                        asyncio.to_thread(
                            graph_evidence,
                            self.service.graph,
                            self.service.db,
                            self.actor,
                            self.kb,
                            q,
                            getattr(self.service, "graph_max_hops", 2),
                            allowed_docs=self.selected.allowed,
                            excluded_chunks=self.selected.excluded_chunks,
                        )
                        for q in queries
                    )
                )
                for items in found:
                    graph_hits.extend(items)
            except Problem:
                raise
            except Exception as exc:
                _log.warning("知识问答图谱检索失败 (%s)", type(exc).__name__)
            if graph_hits:
                revision, _ = await asyncio.to_thread(self._snapshot)
                self._check(revision)
                batch.append(graph_hits)
                self.event("retrieve", "补充图谱关联证据", start, count=len(graph_hits))
        start = perf_counter()
        hits = _pack(batch)
        extra = []
        if hits:
            extra = await asyncio.to_thread(
                expand,
                self.service.db,
                self.actor,
                self.kb,
                self.generation,
                hits,
                self.query,
                limit=8,
                excluded_chunks=self.selected.excluded_chunks,
            )
            self.event("expand", "核对适用范围、关联章节和例外", start, count=len(extra))
        self.groups = [*batch, extra, *self.groups]
        return True

    async def _decide(self, payload: dict, *, verify: bool = False):
        revision, _ = await asyncio.to_thread(self._snapshot)
        self._check(revision)
        self.calls += 1
        start = perf_counter()
        async with asyncio.timeout(35):
            decision = await evidence.decide(
                self.service.model,
                payload,
                verify=verify,
                tokens=self.tokens,
                instructions=self.service.instructions,
            )
        label = "核验结论与引用是否相符" if verify else "检查证据是否覆盖问题"
        if isinstance(decision, evidence.Search):
            label = "发现缺失依据，准备补查"
        self.event("verify" if verify else "review", label, start)
        return decision

    def _terminal(self, decision) -> dict:
        if isinstance(decision, evidence.Clarify):
            question = decision.question
            if not question.endswith(("?", "？")) or re.search(
                r"[。！？!?\n]|https?://|\[\d+\]", question[:-1]
            ):
                question = "请补充你要查询的具体对象和适用条件，好吗？"
            return self.finish("clarify", question)
        if isinstance(decision, evidence.Abstain):
            return self.finish(decision.action)
        return self.finish("insufficient")

    async def _loop(self) -> dict:
        queries = [self.search_question or self.query]
        while self.turns < self.policy.rag_rounds and self.calls < self.policy.rag_calls:
            if not await self._retrieve(queries):
                break
            candidates = _pack(self.groups)
            start = perf_counter()
            if prompt := self.selected.clarification(candidates):
                self.pending_scope = True
                self.event("review", "适用范围缺少必要条件", start)
                return self.finish("clarify", prompt)
            self.selected.annotate(candidates)
            scope = temporal_scope(self.query, candidates)
            if scope["needs_clarification"]:
                self.event("review", "适用版本取决于缺失的时间条件", start)
                return self.finish("clarify", scope["clarification"])
            if scope["excluded"]:
                skip = set(scope["excluded"])
                candidates = [c for c in candidates if c["chunk_id"] not in skip]
                self.event("review", "按业务时间排除不适用的条款", start)
            can_search = (
                self.turns < self.policy.rag_rounds
                and len(self.queries) < self.policy.rag_searches
                and self.calls + 2 < self.policy.rag_calls
            )
            if not candidates and not can_search:
                break
            payload = {
                "question": self.question,
                "scope": self.selected.scope.model_dump(),
                "prior_questions": self.prior,
                "previous_clarification": self.clarification,
                "tried_queries": self.queries,
                "can_search": can_search,
                "sources": evidence.source_payload(candidates),
            }
            action = await self._decide(payload)
            if isinstance(action, evidence.Answer):
                if self.calls >= self.policy.rag_calls:
                    break
                action = evidence.with_scopes(action, candidates, temporal=bool(scope["excluded"]))
                text, sources = evidence.render(action, candidates)
                draft = action
                payload["draft"] = draft.model_dump()
                payload["can_search"] = can_search and self.calls + 2 < self.policy.rag_calls
                action = await self._decide(payload, verify=True)
                if isinstance(action, evidence.Supported):
                    evidence.check_quantities(draft, self.query)
                    return self.finish("answered", text, sources)
            if not isinstance(action, evidence.Search):
                return self._terminal(action)
            if not payload["can_search"]:
                break
            queries = action.queries
        return self.finish("insufficient")

    async def _interpret(self) -> None:
        selected = self.selected
        compiled = selected.compiled
        if not compiled:
            return
        start = perf_counter()
        if selected.allowed and not selected.ambiguous:
            unresolved = compiled.pending(selected.active_fields())
            if unresolved and self.calls + 2 < self.policy.rag_calls:
                question = self.filter_question or self.query
                revision, _ = await asyncio.to_thread(self._snapshot)
                self._check(revision)
                self.calls += 1
                try:
                    async with asyncio.timeout(15):
                        additions = await self_query.infer(
                            self.service.model, question, unresolved, self.tokens
                        )
                    self_query.apply_proposals(compiled, unresolved, question, additions)
                    selected.narrow()
                except (TimeoutError, ValueError):
                    self.warnings.append("未能核实语义条件，本次只采用已确认的筛选条件。")
                revision, _ = await asyncio.to_thread(self._snapshot)
                self._check(revision)
                self.event("plan", "按库内字段定义识别隐含条件", start)
        if not self.search_question:
            self.search_question = selected.retrieval_text(self.query)

    async def run(self) -> dict:
        self.selected = await asyncio.to_thread(
            plan,
            self.service.db,
            self.actor,
            self.kb,
            self.filter_question or self.query,
            self.requested,
            answer=bool(self.filter_question),
            expected_revision=self.pending_revision,
        )
        self.generation = self.selected.generation
        try:
            async with asyncio.timeout(self.policy.rag_seconds):
                await self._interpret()
                if self.selected.ambiguous:
                    self.pending_scope = True
                    return self.finish("clarify", self.selected.ambiguous)
                if self.selected.allowed is not None:
                    self.event("plan", "按适用范围与生效日期筛选文档", self.started)
                    if self.selected.excluded_chunks:
                        self.event(
                            "plan",
                            "按章节适用范围排除片段",
                            self.started,
                            count=len(self.selected.excluded_chunks),
                        )
                    if not self.selected.allowed:
                        if (
                            self.selected.incomplete
                            and len(self.selected.incomplete) == self.selected.total
                        ):
                            return self.finish(
                                "insufficient",
                                "当前生效资料都缺少问答必填字段，请先在文档或章节范围中补充。",
                            )
                        return self.finish(
                            "insufficient", "在指定条件和日期下没有适用的资料，请核对查询范围。"
                        )
                return await self._loop()
        except Problem:
            raise
        except TimeoutError:
            self.warnings.append("已达到问答时限。")
        except evidence.EvidenceError as exc:
            self.warnings.append(str(exc))
            return self.finish("degraded", "这次回答未通过证据核验，暂时无法给出有原文支持的结论。")
        except ValueError:
            self.warnings.append("检索数据或审查结果的格式无效。")
        except Exception as exc:
            _log.warning("知识问答未能完成 (%s)", type(exc).__name__)
            self.warnings.append("检索或问答服务暂时不可用。")
        return self.finish("degraded")
