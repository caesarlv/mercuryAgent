"""只向所属父运行时提供知识库及私有子 Agent 的委派工具。"""

from collections.abc import Mapping, Sequence

from langchain.tools import ToolRuntime, tool
from langchain_core.messages import AIMessage, HumanMessage

from mercury_agent.agent_definitions.models import KNOWLEDGE_AGENT, KnowledgeDelegate, PrivateAgent
from mercury_agent.knowledge.agent import KnowledgeAgent
from mercury_agent.knowledge.config import Identity
from mercury_agent.knowledge.database import require_agent_access
from mercury_agent.runtime.contracts import AgentRuntime

KNOWLEDGE_TOOLS = frozenset({"ask_knowledge_agent", "query_agent_library"})


def check_delegation(child: KnowledgeAgent, kb_id: str, user_id: str) -> str:
    with child.service.db.scope(Identity(user_id), kb_id) as conn:
        require_agent_access(conn, kb_id, KNOWLEDGE_AGENT)
        return conn.execute("SELECT name FROM bases WHERE id=?", (kb_id,)).fetchone()[0]


def knowledge_delegation(binding: KnowledgeDelegate, child: KnowledgeAgent):
    @tool("ask_knowledge_agent", description=binding.description)
    async def delegate(question: str, runtime: ToolRuntime[dict]) -> str:
        """向知识库问答 Agent 请求带原文依据的回答。"""
        user_id = runtime.context["user_id"]
        name = check_delegation(child, binding.kb_id, user_id)
        return await _ask_library(
            child,
            runtime,
            question,
            binding.kb_id,
            KNOWLEDGE_AGENT,
            f"委派给知识库问答 Agent · {name}",
        )

    return delegate


def agent_library_tool(agent_name: str, child: KnowledgeAgent):
    @tool("query_agent_library")
    async def query_library(question: str, runtime: ToolRuntime[dict]) -> str:
        """查询当前 Agent 的专属资料并核对原文。遇到涉及其内部资料的问题时调用，注明来源。"""
        actor = Identity(runtime.context["user_id"], agent_name=agent_name)
        kb = child.service.db.agent_library(actor, agent_name)
        return await _ask_library(
            child, runtime, question, kb, agent_name, f"{agent_name} 专属知识库"
        )

    return query_library


async def _ask_library(
    child: KnowledgeAgent,
    runtime: ToolRuntime[dict],
    question: str,
    kb: str,
    agent_name: str,
    title: str,
) -> str:
    result = await child.ask(
        user_id=runtime.context["user_id"],
        agent_name=agent_name,
        kb=kb,
        message=question,
        thread_id=None,
        delegated=True,
    )
    report = [title, result["answer"]]
    for index, source in enumerate(result["sources"], 1):
        location = " · ".join(str(source[k]) for k in ("filename", "section") if source.get(k))
        report.append(f"[{index}] {location}")
    text = "\n".join(report)
    runtime.context["delegations"].append(text)
    return text


def private_delegation(workers: Mapping[str, AgentRuntime], definitions: Sequence[PrivateAgent]):
    """闭包只持有所属父 Agent 的子运行时。每次调用从本次任务开始。"""
    descriptions = "\n".join(f"- {child.name}：{child.description}" for child in definitions)

    @tool(
        "delegate_private_agent",
        description="按名称向当前父 Agent 的私有子 Agent 分派任务。\n" + descriptions,
    )
    async def delegate(name: str, task: str, runtime: ToolRuntime[dict]) -> str:
        worker = workers.get(name)
        if worker is None:
            raise ValueError("此父 Agent 没有这个私有子 Agent")
        # 只传递本次用户身份、授权恢复标识和用量统计，不传父级记忆或工具清单。
        context = runtime.context or {}
        result = await worker.ainvoke(
            {"messages": [HumanMessage(content=task)]},
            config=runtime.config,
            context={
                key: context[key]
                for key in ("user_id", "feishu_review_id", "token_usage")
                if key in context
            },
        )
        answer = result["messages"][-1]
        if not isinstance(answer, AIMessage) or answer.tool_calls:
            raise ValueError("子 Agent 尚未给出最终答复")
        return answer.text

    return delegate
