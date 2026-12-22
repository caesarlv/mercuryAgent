"""在 DeepAgents 的自主工具循环上施加单轮边界。"""

import asyncio
import json
from collections.abc import AsyncIterator, Sequence
from datetime import datetime
from time import monotonic
from typing import Any

from langchain.agents.middleware import AgentMiddleware, ModelResponse
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage

from mercury_agent.application.research import BEIJING, RESEARCH_TOOLS, SearchRun
from mercury_agent.runtime.contracts import AgentRuntime


def public_reason(tool: str, problem: str) -> str:
    """工具回给模型的修正指令无需出现在用户的活动记录里。"""
    if tool == "search_frontier":
        if "已查过" in problem:
            return "已检索相同条件"
        if "敏感" in problem:
            return "检索词可能含有隐私信息，未发送"
        return "本次检索未返回可用资料"
    if tool == "read_source":
        return "找不到对应的原文段落" if "偏移量" in problem else problem
    if "日期" in problem or "早于" in problem or "晚于" in problem:
        return "发布日期不明或不在指定范围内"
    if "已收录" in problem or "这家已有" in problem:
        return "与已收录内容重复"
    if "引文" in problem or "引号" in problem:
        return "引文与原文或所列数据不符"
    if "论文" in problem or "开发工作流" in problem:
        return "无法确认是团队的实际开发流程"
    if "先读取" in problem:
        return "缺少可核对的原文"
    return "这条建议暂未通过收录检查"


class ResearchGuard(AgentMiddleware):
    def __init__(self, skill_sources: Sequence[str]) -> None:
        self.skill_files = {f"{path.rstrip('/')}/SKILL.md" for path in skill_sources}
        self.allowed = RESEARCH_TOOLS | ({"read_file"} if self.skill_files else set())

    async def awrap_model_call(self, request: Any, handler: Any) -> ModelResponse:
        run: SearchRun = request.runtime.context["research"]
        saved = sum(bool(s.insight) for s in run.sources.values())
        if run.release_target and saved >= run.release_target:
            return self._finish(run)
        available = run.available()
        remaining = run.deadline - monotonic()
        if run.overview and (saved >= 3 or (saved >= 2 and not available)):
            return self._finish(run)
        if run.development and (saved >= 2 or (saved and not available)):
            return self._finish(run)
        limit = 7 if run.development or run.overview else 16
        if run.model_calls >= limit or remaining <= 0:
            run.issues.add("已达到研究预算")
            return self._finish(run)
        run.model_calls += 1
        visible = [t for t in request.tools if getattr(t, "name", None) in self.allowed]
        prompt = request.system_prompt or ""
        prompt += f"\n现在是北京时间 {datetime.now(BEIJING):%Y-%m-%d %H:%M}。"
        if run.overview:
            prompt += (
                "用户问各家实践，按跨公司开发流程比较，不限发布日期。"
                "先调用一次 search_frontier(area=methods,days=0)，系统同时预读几家公司的工程文章。"
                "read_articles 是本轮已读的一手材料，给出的片段可引用，日期缺失时不要猜。"
                "优先用 save_insight 保存三家不同团队的方法，每次提交一到两条，"
                "如有缺口再找其他公司。只能把工程团队的实践归给对应团队，别把厂商客户写成厂商。"
                "标题写谁改变了哪个开发环节，fact 用两句说明现有痛点和做法，"
                "benefit 是明天能试的第一步，risk 写边界。category 选方法，quote 只摘 10 到 18 词。"
                "不用收集发布消息、产品文档或评测论文。只写有实证的做法。"
                "单个项目的做法不能推断为公司全部仓库的规定。只说原文明确的范围和效果。"
                "fact 不超过90字，story 60至100字，steps 两步，提示词限100字，表述直接简洁。"
            )
        else:
            prompt += f"查询窗口近 {run.days} 天。"
        prompt += f"本轮已用工具次数 {run.counts}。剩余决策次数 {limit - run.model_calls}。"
        if run.development:
            prompt += (
                " 这是 AI 软件开发工作流选题。只写方法。找具体工程实践，避开泛化 Agent 新闻。"
                "优先 coding agent orchestration、coding agents evaluation、parallel subagents。"
                "只做两轮搜索和最多三次读取，优先查署名工程案例。明确分工、验收和代价。"
                "未标日期的原文不要重读、不要保存。窗口内没有新证据就结束，系统另有编辑选读。"
                "标题必须和引用的比较条件一致，区分实际开销与预算上限。"
                "不要用同等预算代替增加的实际成本，研究结论要写适用任务和限制。"
            )
            if len(run.queries) >= 2:
                visible = [t for t in visible if t.name != "search_frontier"]
            if run.counts.get("read_source", 0) >= 3:
                visible = [t for t in visible if t.name == "save_insight"]
        if run.recent_models:
            if run.release_target:
                prompt += f" 本轮最多选 {run.release_target} 条，优先不同厂商。"
            verified = [
                key
                for key, s in run.sources.items()
                if s.text and s.published and run.start <= s.published <= run.today
            ]
            if verified:
                prompt += f" 已读且日期在窗口内的原文编号为 {verified}。"
            # 给写作和修正留出预算，避免反复搜索挤掉第一张卡片。
            if verified and (
                len(run.queries) >= 4
                or run.deadline - monotonic() < 55
                or (len(verified) >= 3 and len(run.queries) >= 2 and run.release_target == 4)
            ):
                visible = [t for t in visible if t.name == "save_insight"]
                prompt += " 检索已完成，逐条提交已读原文中符合用户条件的模型，别再搜索或读取。"
            elif len(verified) >= 3 and not saved and run.release_target == 4:
                prompt += " 优先提交已读原文，只有与用户要求无关时才补搜。"
                visible = [t for t in visible if t.name != "read_source"]
            prompt += (
                f" 本轮是模型发布查询。时间范围 {run.start} 至 {run.today}。已提交 {saved} 条。"
                "首次仅调一次 search_frontier(area=models)，会并行核对厂商目录。"
                "read_articles 是已读的带日期原文，可直接引用，无需重读。"
                "untrusted_results 只是摘要。"
                "优先连续调用 save_insight 提交相关的 read_articles，再考虑补搜。每批一至两条。"
                "定向问题严格限于所问。优先通用编程、推理和多模态，避免小众受限产品。"
                "同一公告合并成一篇，只选最影响读者决定的一点。subject 填模型名和版本。"
                "标题直接写读者关心的具体结果，带产品名，允许自然的问句。"
                "fact 是独立导语，50 至 95 字，给出主角、对比和适用条件。"
                "story 是另一段正文，80 至 150 字，解释原因、真实例子或容易误判的细节。"
                "写明官方测试与使用条件。不要在标题和摘要中堆功能、照搬发布会口号。"
                "百分比要在 quote 中原样出现。quote 选支持文章核心的连续原文，英文不超 25 词。"
                "benefit 和 risk 各一句。steps 写两步可验证的操作，prompt 限 100 字。"
            )
        # 普通查新也要留足写作时间。可用材料不足时仍允许继续选取原文。
        write_only = available and (
            run.overview
            or run.model_calls >= limit - 2
            or remaining < 40
            or (not saved and (len(run.queries) >= 4 or run.counts.get("read_source", 0) >= 4))
        )
        if write_only and not run.recent_models:
            visible = [t for t in visible if t.name == "save_insight"]
            prompt += (
                f" 已提交 {saved} 条，当前仅从尚未提交的 {available} 中选取相关原文，逐条提交。"
                "不要用搜索摘要代替原文。若都不相关则直接结束。"
            )
        try:
            async with asyncio.timeout_at(run.deadline):
                response = await handler(
                    request.override(tools=visible, system_message=SystemMessage(content=prompt))
                )
                message = response.result[-1]
                # 模型偶尔直接写结论或只返回来源编号。只能通过原有工具及引文校验入库。
                if (
                    isinstance(message, AIMessage)
                    and not message.tool_calls
                    and not saved
                    and available
                    and not run.retried_writing
                    and run.model_calls < limit
                    and run.deadline - monotonic() > 8
                ):
                    run.retried_writing = True
                    run.model_calls += 1
                    prompt += (
                        f" 尚未保存任何卡片。已读来源 {available} 中若有直接回应问题的材料，"
                        "请现在用 save_insight 提交一条。没有符合条件的证据就结束，严禁硬凑。"
                    )
                    response = await handler(
                        request.override(
                            tools=[t for t in request.tools if t.name == "save_insight"],
                            system_message=SystemMessage(content=prompt),
                        )
                    )
                    message = response.result[-1]
        except TimeoutError:
            run.issues.add("模型调用超时")
            return self._finish(run)
        if isinstance(message, AIMessage) and message.tool_calls:
            if len(message.tool_calls) > 10:
                run.issues.add("单次请求工具过多")
                return self._finish(run)
            return response
        return self._finish(run, message.text)

    @staticmethod
    def _finish(run: SearchRun, selection: str = "") -> ModelResponse:
        run.answer = run.report(selection)
        return ModelResponse(result=[AIMessage(content=run.answer)])

    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        run: SearchRun = request.runtime.context["research"]
        call = request.tool_call
        name = call["name"]
        if name not in self.allowed or (
            name == "read_file" and str(call["args"].get("file_path")) not in self.skill_files
        ):
            reason = "该工具或文件未授权。"
        elif (
            (run.overview or run.development)
            and name == "search_frontier"
            and run.counts.get(name, 0) >= 2
        ):
            reason = "检索已完成，请整理已读且相关的原文。"
        elif not run.reserve(name):
            reason = "该工具的本轮预算已耗尽，请结束或使用已有证据。"
        elif monotonic() >= run.deadline:
            reason = "研究已超时。"
        else:
            try:
                async with asyncio.timeout_at(run.deadline):
                    return await handler(request)
            except TimeoutError:
                run.issues.add("工具调用超时")
                reason = "工具调用超时。"
        return ToolMessage(content=reason, tool_call_id=call["id"], name=name, status="error")


class ResearchRuntime:
    """保留工具进度，但只把校验后的最终报告作为 SSE 回复及会话内容。"""

    def __init__(self, runtime: AgentRuntime) -> None:
        self.runtime = runtime

    async def aget_state(self, config):
        return await self.runtime.aget_state(config)

    async def ainvoke(self, input, *, config, context=None):
        return await self.runtime.ainvoke(
            input,
            config={**config, "recursion_limit": 128},
            context={**(context or {}), "research": SearchRun.from_input(input)},
        )

    async def astream_events(
        self, input, *, config, version="v2", context=None
    ) -> AsyncIterator[dict[str, Any]]:
        run = SearchRun.from_input(input)
        preview_count = 0
        calls = {}
        async for event in self.runtime.astream_events(
            input,
            config={**config, "recursion_limit": 128},
            version=version,
            context={**(context or {}), "research": run},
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
                if event["name"] == "search_frontier":
                    info = {
                        "关键词": args.get("query"),
                        "范围": {"models": "模型", "methods": "方法", "tools": "工具"}.get(
                            args.get("area"), "全部"
                        ),
                        "时间": (f"近 {args['days']} 天" if args.get("days") else "不限日期")
                        if args.get("days") is not None
                        else ("不限日期" if run.overview else f"近 {run.days} 天"),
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
                            "state": "已采纳"
                            if source.insight
                            else "已读"
                            if source.text
                            else "候选",
                        }
                    )
                problem = result.get("error")
                if kind == "on_tool_error" or getattr(output, "status", None) == "error":
                    problem = {
                        "read_source": "未能完成正文读取",
                        "search_frontier": "本次检索未返回结果",
                        "save_insight": "建议的内容或格式未通过检查",
                    }[event["name"]]
                if event["name"] == "save_insight" and not str(content).startswith("已保存"):
                    problem = problem or str(content)[:160]
                if problem:
                    yield {
                        **meta,
                        "event": "on_tool_error",
                        "data": {"error": public_reason(event["name"], problem), "sources": links},
                    }
                    continue
                if event["name"] == "search_frontier":
                    detail = f"命中 {len(result.get('untrusted_results', []))} 条候选资料"
                    if articles := result.get("read_articles"):
                        detail += f"，已读 {len(articles)} 篇原文"
                elif event["name"] == "save_insight":
                    detail = "原句已核对"
                    if (source := run.sources.get(source_id)) and source.insight:
                        links[0].update(title=source.insight.title, quote=source.insight.quote)
                else:
                    detail = f"读到 {len(result.get('untrusted_text', ''))} 字符"
                    if links and result.get("untrusted_text"):
                        links[0]["quote"] = " ".join(result["untrusted_text"].split())[:160] + "…"
                    if result.get("published"):
                        detail += f"，发布日期 {result['published']}"
                    else:
                        detail += "，未找到可核实的发布日期"
                yield {**meta, "event": kind, "data": {"output": detail, "sources": links}}
                if (
                    (run.overview or run.development or run.recent_models)
                    and event["name"] == "save_insight"
                    and detail == "原句已核对"
                ):
                    run.report(preview=True)
                    if len(run.cards) == preview_count:
                        continue
                    preview_count = len(run.cards)
                    yield {
                        "event": "on_custom_event",
                        "name": "frontier_cards",
                        "data": {"cards": run.cards, "preview": True},
                    }
        if run.answer:
            yield {
                "event": "on_custom_event",
                "name": "frontier_cards",
                "data": {
                    "cards": run.cards,
                    "preview": False,
                    "start": None if run.overview else str(run.start),
                    "end": None if run.overview else str(run.today),
                    "empty_reason": "" if run.cards else run.empty_reason(),
                },
            }
        if run.answer:
            yield {
                "event": "on_chat_model_stream",
                "data": {"chunk": AIMessage(content=run.answer)},
            }
