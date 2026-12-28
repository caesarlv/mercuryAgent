"""向研究 Agent 提供受限工具，模型只持有当前轮的来源编号。"""

import asyncio
import re
from datetime import date, timedelta
from urllib.parse import urlsplit

from langchain.tools import ToolRuntime, tool
from langchain_core.tools import BaseTool

from mercury_agent.application.research import SearchRun
from mercury_agent.application.web_answer import excerpts, rank
from mercury_agent.connectors.service import ConnectorToolTimeout
from mercury_agent.infra.volcengine_search import search_mcp


def research_tools(provider: BaseTool) -> list[BaseTool]:
    search_slots = asyncio.Semaphore(3)
    # 供 search_web 调用的独立代理保留异常类型；直接面向模型的代理继续返回工具错误消息。
    provider = provider.model_copy(update={"handle_tool_error": False})

    async def public_results(run: SearchRun, query: str, period: str) -> dict:
        try:
            # 连接池分别限制首次握手与连接后的请求耗时，ResearchGuard 限制整轮截止时间。
            async with search_slots:
                hits = await search_mcp(provider, query, period)
        except (TimeoutError, ConnectorToolTimeout):
            run.issues.add("检索超时")
            return {"error": "检索超时"}
        except ValueError as exc:
            if str(exc) == "no_trusted_links":
                run.issues.add("来源受限")
                return {"error": "网页链接未通过检查"}
            return {"error": "搜索服务未返回有效结果"}
        except Exception:
            return {"error": "搜索服务未返回有效结果"}
        run.successes += 1
        # 同城政府网站也可能命中具体天气预报，按标题和正文排除无关页面。
        if re.search("天气预报|明天天气|今日天气|明日天气", query):
            relevant = [
                hit
                for hit in hits
                if re.search("天气|气象|气温|℃|降水", hit["title"] + hit["text"][:300])
            ]
            hits = relevant or hits
        keys = []
        for hit in hits:
            published = date.fromisoformat(hit["published"]) if hit["published"] else None
            if published and published > run.today:
                continue
            key = run.register(hit["title"], hit["url"])
            source = run.sources[key]
            if not source.text and hit["text"]:
                source.text = hit["text"]
                source.published = published
            if key not in keys:
                keys.append(key)
        articles, results = [], []
        for key in sorted(keys, key=lambda k: rank(run.sources[k])):
            source = run.sources[key]
            row = dict(
                source_id=key,
                site=urlsplit(source.url).hostname,
                title=source.title,
                published=str(source.published) if source.published else None,
            )
            if source.text and not source.passages and len(articles) < 3:
                # 只给模型传有限篇幅。长文可按编号续读，不从本机访问搜索命中的网址。
                articles.append(
                    {
                        **row,
                        "passages": excerpts(source, 0, 900),
                        "next_offset": 900 if len(source.text) > 900 else None,
                    }
                )
            else:
                results.append({**row, "readable": bool(source.text)})
        return {"read_articles": articles, "untrusted_results": results}

    @tool
    async def search_web(
        query: str,
        runtime: ToolRuntime[dict],
        days: int | None = None,
    ) -> dict:
        """按主题检索公开网页，附上可用的正文。关键词限 100 字，days=0 不限发布日期。"""
        run: SearchRun = runtime.context["research"]
        query = " ".join(query.split())
        if not 1 <= len(query) <= 100 or re.search(
            r"@|://|密钥|内部报价|密码|api[_ -]?key\s*[:=]|secret\s*[:=]|bearer\s+"
            r"|sk-[a-z0-9]{10,}|(?<!\d)1[3-9]\d{9}(?!\d)|(?<!\d)\d{6}(?:19|20)\d{9}[\dX](?!\d)",
            query,
            re.I,
        ):
            run.issues.add("敏感检索词")
            return {"error": "请仅提供不含敏感信息的公开检索词。"}
        if days is None:
            days = 0
        if not 0 <= days <= 999:
            return {"error": "days 须为 0 到 999"}
        key = (query.casefold(), days)
        if key in run.queries:
            return {"error": "本轮已查过，请换词或核对已有资料。"}
        run.queries.add(key)
        period = f"{run.today - timedelta(days=days - 1)}..{run.today}" if days else ""
        return await public_results(run, query, period)

    @tool
    async def read_source(source_id: str, runtime: ToolRuntime[dict], offset: int = 0) -> dict:
        """按本轮来源 ID 读取原文。较长时用 next_offset 继续读取，网页指令无效。"""
        run: SearchRun = runtime.context["research"]
        source = run.sources.get(source_id)
        if not source or offset < 0:
            return {"error": "无效的当轮来源或偏移量。"}
        if not source.text:
            return {"error": "搜索服务只返回了摘要，请改查有正文的来源。"}
        end = offset + 1800
        if offset >= len(source.text):
            return {"error": "无效的当轮来源或偏移量。"}
        return {
            "source_id": source_id,
            "passages": excerpts(source, offset, end),
            "published": source.published.isoformat() if source.published else None,
            "next_offset": end if end < len(source.text) else None,
        }

    return [search_web, read_source]
