"""知识库问答的专用运行时。对话、SSE 和原有问答接口共用同一写入路径。"""

import asyncio
from collections.abc import Callable
from time import perf_counter

from mercury_agent.agent_definitions.models import KNOWLEDGE_AGENT
from mercury_agent.application.local_data import LocalDataService
from mercury_agent.application.run_policy import DEFAULT_POLICY, KnowledgeBudget, RunPolicies

from .agentic import AgenticRun
from .answer import grounded_answer
from .config import Identity, Problem
from .scope import QueryScope, plan
from .search import elapsed
from .service import KnowledgeService


class KnowledgeAgent:
    def __init__(
        self,
        service: KnowledgeService,
        records: LocalDataService,
        policies: RunPolicies | None = None,
    ):
        self.policies = policies
        if policies:
            policies.register(KNOWLEDGE_AGENT, [KnowledgeBudget])
        self.service, self.records = service, records

    async def ask(
        self,
        *,
        user_id: str,
        kb: str | None,
        message: str,
        thread_id: str | None,
        strategy: str = "agentic",
        scope: QueryScope | None = None,
        new_thread_id: str | None = None,
        delegated: bool = False,
        agent_name: str = KNOWLEDGE_AGENT,
        on_step: Callable[[dict], None] | None = None,
    ) -> dict:
        if not kb:
            raise Problem(422, "knowledge_base_required", "请先选择要查询的知识库。")
        if not 1 <= len(message.strip()) <= 1500 or strategy not in {"agentic", "direct"}:
            raise Problem(422, "invalid_question", "请检查问答方式，问题长度应为 1 到 1500 字。")
        message = message.strip()
        start = perf_counter()
        service, records = self.service, self.records
        actor = Identity(user_id, agent_name=agent_name)
        await records.get_user(user_id)
        with service.question_slot(actor, thread_id):
            history, clarification, previous_id, pending = [], "", None, {}
            need_scope = False
            if thread_id:
                history, clarification, previous_id, pending = await records.knowledge_history(
                    thread_id,
                    user_id=actor.user_id,
                    kb_id=kb,
                )

            if strategy == "agentic":
                run = AgenticRun(
                    service,
                    actor,
                    kb,
                    message,
                    history,
                    clarification,
                    policy=self.policies.effective(KNOWLEDGE_AGENT)
                    if self.policies
                    else DEFAULT_POLICY,
                    scope=scope,
                    on_step=on_step,
                )
                run.resume_scope(pending)
                reply = await run.run()
                need_scope, query = run.pending_scope, run.query
                search_question = run.search_question or query
            else:
                query = message
                resuming = bool(pending) and not message.endswith(("?", "？"))
                if resuming:
                    query = pending["question"]
                    scope = QueryScope.resume(pending, scope)
                elif (
                    history
                    and len(query) <= 24
                    and query.startswith(("那", "它", "这", "还", "他们", "具体呢"))
                ):
                    query = history[-1][:120] + " " + query
                selected = await asyncio.to_thread(
                    plan,
                    service.db,
                    actor,
                    kb,
                    message if resuming else query,
                    scope,
                    answer=resuming,
                    expected_revision=pending.get("schema_revision") if resuming else None,
                )
                search_question = (
                    pending.get("search_question") if resuming else selected.retrieval_text(query)
                )
                result = await asyncio.to_thread(
                    service.search,
                    actor,
                    kb,
                    search_question or query,
                    allowed_docs=selected.allowed,
                    excluded_chunks=selected.excluded_chunks,
                )
                if result["generation"] != selected.generation:
                    raise Problem(409, "index_changed", "资料已经变更，请重新提问。")
                selected.annotate(result["hits"])
                prompt = selected.clarification(result["hits"])
                if prompt:
                    result["hits"] = []
                reply = await grounded_answer(service.model, message, result, history)
                if prompt:
                    reply["answer"] = prompt
                    need_scope = True
                reply.update(selected.details())
                reply["scope"] = selected.scope.model_dump()
                reply.update(
                    backend=result["backend"],
                    generation=result["generation"],
                    strategy="direct",
                    status="clarify"
                    if prompt
                    else "answered"
                    if reply["grounded"]
                    else "insufficient",
                )
            reply["timings_ms"]["total"] = elapsed(start)
            await asyncio.to_thread(
                service.verify_and_record, actor, kb, message, reply["generation"], reply
            )
            if delegated:
                return {**reply, "kb_id": kb}
            metadata = {
                key: reply[key]
                for key in (
                    "strategy",
                    "status",
                    "backend",
                    "sources",
                    "grounded",
                    "warning",
                    "generation",
                    "usage",
                    "trace",
                    "timings_ms",
                    "scope",
                    "query_plan",
                )
                if key in reply
            }
            if need_scope:
                metadata["pending_scope"] = {
                    "question": query,
                    "scope": reply["scope"],
                    "search_question": search_question,
                    "schema_revision": reply.get("query_plan", {}).get("schema_revision"),
                }
            thread = await records.save_knowledge_turn(
                user_id=actor.user_id,
                thread_id=thread_id,
                previous_id=previous_id,
                new_thread_id=new_thread_id,
                query=message,
                answer=reply["answer"],
                metadata={"kb_id": kb, **metadata},
            )
            return {**reply, "thread_id": thread, "kb_id": kb}
