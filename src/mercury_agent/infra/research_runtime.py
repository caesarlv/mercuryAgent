"""为联网问答注入当轮状态，并将图事件转换为客户端可展示的活动。"""

import json
from collections.abc import AsyncIterator
from typing import Any

from langchain_core.messages import AIMessage

from mercury_agent.application.research import AGENT_NAME, RESEARCH_TOOLS, SearchRun
from mercury_agent.application.run_policy import DEFAULT_POLICY, RunPolicies
from mercury_agent.runtime.contracts import AgentRuntime


def public_reason(tool: str, problem: str) -> str:
    """工具回给模型的修正指令无需出现在用户的活动记录里。"""
    if tool == "search_web":
        if problem in {"检索超时", "网页链接未通过检查", "搜索服务未返回有效结果"}:
            return problem
        if "已查过" in problem:
            return "已检索相同条件"
        if "敏感" in problem:
            return "检索词可能含有隐私信息，未发送"
        return "本次检索未返回可用资料"
    return "找不到对应的原文段落" if "偏移量" in problem else problem


class ResearchRuntime:
    """保留工具进度，但只把校验后的最终报告作为 SSE 回复及会话内容。"""

    def __init__(
        self,
        runtime: AgentRuntime,
        policies: RunPolicies | None = None,
        *,
        policy_key: str = AGENT_NAME,
    ) -> None:
        self.runtime = runtime
        self.policies = policies
        self.policy_key = policy_key

    def _start(self):
        policy = self.policies.effective(self.policy_key) if self.policies else DEFAULT_POLICY
        return SearchRun.start(policy)

    async def aget_state(self, config):
        return await self.runtime.aget_state(config)

    async def ainvoke(self, input, *, config, context=None):
        run = self._start()
        return await self.runtime.ainvoke(
            input,
            config={**config, "recursion_limit": run.policy.graph_steps},
            context={**(context or {}), "research": run, "run_policy": run.policy},
        )

    async def astream_events(
        self, input, *, config, version="v2", context=None
    ) -> AsyncIterator[dict[str, Any]]:
        run = self._start()
        calls = {}
        async for event in self.runtime.astream_events(
            input,
            config={**config, "recursion_limit": run.policy.graph_steps},
            version=version,
            context={**(context or {}), "research": run, "run_policy": run.policy},
        ):
            if event.get("name") not in RESEARCH_TOOLS:
                continue
            kind = event.get("event")
            key = str(event.get("run_id"))
            meta = {"name": event["name"], "run_id": key}
            if kind == "on_tool_start":
                raw = event.get("data", {}).get("input") or {}
                args = raw if isinstance(raw, dict) else {}
                source_id = args.get("source_id", "")
                calls[key] = source_id
                info = {}
                if event["name"] == "search_web":
                    info = {
                        "关键词": args.get("query"),
                        "范围": "公开网页",
                        "时间": f"近 {args['days']} 天" if args.get("days") else "不限日期",
                    }
                elif source := run.sources.get(source_id):
                    info = {"文章": source.title}
                    if args.get("offset") and str(args["offset"]).isdigit():
                        info["从第几字符续读"] = int(args["offset"]) + 1
                yield {**meta, "event": kind, "data": {"input": info}}
            elif kind in {"on_tool_end", "on_tool_error"}:
                source_id = calls.pop(key, "")
                output = event.get("data", {}).get("output")
                content = getattr(output, "content", output)
                if isinstance(content, str) and content.startswith("{"):
                    try:
                        content = json.loads(content)
                    except ValueError:
                        content = None
                result = content if isinstance(content, dict) else {}
                ids = [source_id or result.get("source_id")]
                for group in ("read_articles", "untrusted_results"):
                    ids.extend(x.get("source_id") for x in result.get(group, []))
                links = []
                for sid in dict.fromkeys(ids):
                    source = run.sources.get(sid)
                    if not source:
                        continue
                    links.append(
                        {
                            "title": source.title[:140],
                            "url": source.url,
                            "date": str(source.published or ""),
                            "state": "已读"
                            if source.passages
                            else "待阅读"
                            if source.text
                            else "摘要",
                        }
                    )
                problem = result.get("error")
                if kind == "on_tool_error" or getattr(output, "status", None) == "error":
                    problem = {
                        "read_source": "未能完成正文读取",
                        "search_web": "本次检索未返回结果",
                    }[event["name"]]
                if problem:
                    yield {
                        **meta,
                        "event": "on_tool_error",
                        "data": {"error": public_reason(event["name"], problem), "sources": links},
                    }
                    continue
                if event["name"] == "search_web":
                    count = len(result.get("untrusted_results", []))
                    count += len(result.get("read_articles", []))
                    detail = f"命中 {count} 条候选资料"
                    if articles := result.get("read_articles"):
                        detail += f"，已读 {len(articles)} 篇原文"
                else:
                    body = "".join(result.get("passages", {}).values())
                    detail = f"读到 {len(body)} 字符"
                    if links and body:
                        links[0]["quote"] = " ".join(body.split())[:160] + "…"
                    if result.get("published"):
                        detail += f"，发布日期 {result['published']}"
                    else:
                        detail += "，未找到可核实的发布日期"
                yield {**meta, "event": kind, "data": {"output": detail, "sources": links}}
        if run.answer:
            yield {
                "event": "on_chat_model_stream",
                "data": {"chunk": AIMessage(content=run.answer)},
            }
