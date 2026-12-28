"""只在 Agent 可用的工具中做混合检索。工具目录不需要连接 MCP 服务。"""

import asyncio
import json
import logging
import math
import re
from collections import Counter
from collections.abc import Awaitable, Callable, Sequence
from itertools import islice

from langchain.agents.middleware import AgentMiddleware, ModelRequest
from langchain.tools import ToolRuntime, tool
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_tool

from mercury_agent.knowledge.ranking import RRF_K, bm25_text, cosine, terms

from .config import WEB_SEARCH_TOOL
from .context import current_user
from .results import RESULT_KEY

Embed = Callable[[str], Sequence[float]]
logger = logging.getLogger(__name__)

# 连接器原始说明常常只有英文。补充中文检索词，不改变公开工具名或 MCP 参数。
_HINTS = {
    WEB_SEARCH_TOOL: "搜索网页 联网搜索 网上查资料 新闻 网络资讯",
    "local_filesystem_read_file": "旧版文本读取",
    "local_filesystem_read_text_file": "读取文件 读取文本 打开文本 读一下文件 查看文件内容",
    "local_filesystem_read_media_file": "读取媒体文件 图片 音频",
    "local_filesystem_read_multiple_files": "批量读取多个文件",
    "local_filesystem_write_file": "写入文件 保存文件 创建新文件 覆盖文件",
    "local_filesystem_append_file": "追加文件内容 在末尾添加",
    "local_filesystem_edit_file": "修改文件 编辑文件 替换内容",
    "local_filesystem_create_directory": "创建目录 新建文件夹",
    "local_filesystem_list_directory": "列出目录 查看文件夹 文件列表",
    "local_filesystem_list_directory_with_sizes": "列出文件和大小",
    "local_filesystem_directory_tree": "目录树 文件夹结构",
    "local_filesystem_move_file": "移动文件 重命名 改名",
    "local_filesystem_copy_file": "复制文件 拷贝文件 副本",
    "local_filesystem_search_files": "查找文件 搜索文件",
    "local_filesystem_get_file_info": "文件信息 文件属性 修改时间 文件大小",
    "local_filesystem_list_allowed_directories": "允许访问的目录",
    "weather_get_weather_summary": "天气 天气概况 天气汇总 天气怎么样",
    "weather_get_forecast": "天气预报 降雨 下雨 带伞 气温 温度",
    "weather_get_current_conditions": "实时天气 当前天气 气温 温度 湿度 风力",
    "weather_get_alerts": "气象预警 灾害警报",
    "weather_get_historical_weather": "历史天气 气象记录",
    "weather_check_service_status": "气象服务状态 检查服务",
    "weather_search_location": "搜索地点 城市 经纬度 地理位置",
    "weather_get_air_quality": "空气质量 雾霾 污染 PM2.5",
    "weather_get_marine_conditions": "海况 海浪 海洋",
    "weather_get_weather_imagery": "气象影像 卫星云图 雷达图",
    "weather_get_lightning_activity": "闪电 雷击 雷电",
    "weather_get_river_conditions": "河流 水位 水文",
    "weather_get_wildfire_info": "山火 野火 森林火灾",
    "weather_get_aviation_weather": "航空气象",
    "weather_get_space_weather": "空间气象 地磁暴",
    "weather_get_agricultural_weather": "农业气象",
    "weather_get_climate_trend": "气候趋势",
    "weather_save_location": "保存地点 收藏位置",
    "weather_list_saved_locations": "收藏地点列表",
    "weather_get_saved_location": "查看已保存的地点",
    "weather_remove_saved_location": "删除已保存的地点",
}


def describe_tool(name: str, description: str) -> str:
    """为内置工具补充检索词。新接入的工具直接使用服务端说明。"""
    hint = _HINTS.get(name)
    return f"{hint} {description}" if hint else description


# 支持中英文工具描述。通用动作单独出现时不宜把全部查询类工具召回。
_GENERIC = frozenset(
    "get please help show find search list query tool tools mcp me 帮我 查询 搜索 工具 查看".split()
)
# 小型双语特征表供离线练习。训练过的向量模型可通过 embed 注入。
_CONCEPTS = (
    ("天气", "气温", "温度", "temperature"),
    ("预报", "下雨", "带伞", "forecast", "rain"),
    ("邮件", "邮箱", "收件箱", "mail", "email", "emails", "inbox"),
    ("文件", "文档", "file", "files", "document"),
    ("目录", "文件夹", "directory", "folder"),
    ("读取", "读一下", "读下", "打开", "阅读", "read", "open"),
    ("写入", "保存", "write", "save"),
    ("发送", "发邮件", "send"),
    ("日程", "日历", "calendar", "schedule"),
    ("网页", "上网", "联网", "web", "internet"),
)


def _vector(text: str, counts: Counter) -> dict[str, float]:
    """本地稀疏向量，每个词项和概念各占一维，按 L2 长度归一化。"""
    features = {term: math.log1p(n) for term, n in counts.items() if term not in _GENERIC}
    normalized = re.sub(r"[-_./]", " ", text.casefold())
    for aliases in _CONCEPTS:
        if any(
            (alias in counts if alias.isascii() and " " not in alias else alias in normalized)
            for alias in aliases
        ):
            features["@" + aliases[0]] = 1.5
    norm = math.hypot(*features.values()) or 1.0
    return {feature: weight / norm for feature, weight in features.items()}


def _ranks(rows: list[dict], key: str) -> dict[str, int]:
    """只给有证据的候选分配名次。相同分数共享同一名次。"""
    result = {}
    previous, rank = None, 0
    for position, row in enumerate(sorted(rows, key=lambda h: -h[key]), start=1):
        if row[key] <= 0:
            break
        if previous != row[key]:
            rank = position
            previous = row[key]
        result[row["name"]] = rank
    return result


def rank_tools(
    query: str, available: dict[str, str], top_k: int = 8, *, embed: Embed | None = None
) -> list[dict]:
    """对候选工具计算 BM25、向量相似度与 RRF 融合分。"""
    if not available or not query.strip() or top_k < 1:
        return []
    query = query[:4096]
    wanted = set(bm25_text(query, query=True).split()) - _GENERIC
    # 向量服务故障时全体切换为本地特征，不能在同一组里比较不同空间的分数。
    similarities = {}
    if embed:
        try:
            query_vec = list(embed(query))
            for name, text in available.items():
                vec = list(embed(text or name))
                if (
                    not query_vec
                    or len(vec) != len(query_vec)
                    or not math.isfinite(math.hypot(*query_vec, *vec))
                ):
                    raise ValueError("工具向量无效")
                similarities[name] = cosine(query_vec, vec)
        except Exception:
            logger.warning("connector_embedding_unavailable_using_local_vectors")
            similarities.clear()
    if not similarities:
        local_query = _vector(query, Counter(terms(query)))
    frequencies = {}
    df = Counter()
    for name, description in available.items():
        counts = Counter(terms(f"{name} {description}"))
        # weather 是这些工具的服务名，不能仅凭它把地点增删也选进天气查询。
        if name in _HINTS and name.startswith("weather_"):
            counts.subtract(["weather"])
            if not counts["weather"]:
                del counts["weather"]
        frequencies[name] = counts
        df.update(wanted.intersection(counts))

    n = len(frequencies)
    avg = sum(c.total() for c in frequencies.values()) / n or 1.0
    idf = {t: math.log1p((n - df[t] + 0.5) / (df[t] + 0.5)) for t in sorted(wanted)}
    rows = []
    for name, counts in frequencies.items():
        # BM25 的语料单位是一条工具说明，k1=1.2、b=0.75。
        length = 1.2 * (0.25 + 0.75 * counts.total() / avg)
        bm25 = sum(
            weight * counts[t] * 2.2 / (counts[t] + length)
            for t, weight in idf.items()
            if t in counts
        )
        if similarities:
            similarity = similarities[name]
        else:
            vector = _vector(f"{name} {available[name]}", counts)
            similarity = sum(value * vector.get(term, 0.0) for term, value in local_query.items())
        # 低相似度的纯向量近邻可为空，避免无关工具凭名次入选。
        if bm25 > 0 or similarity >= (0.58 if similarities else 0.18):
            rows.append({"name": name, "bm25": bm25, "cosine": similarity})

    lexical = _ranks(rows, "bm25")
    dense = _ranks(rows, "cosine")
    for row in rows:
        name = row["name"]
        row["keyword_rank"] = lexical.get(name)
        row["vector_rank"] = dense.get(name)
        row["score"] = sum(1 / (RRF_K + ranks[name]) for ranks in (lexical, dense) if name in ranks)
    ranked = sorted(rows, key=lambda r: (-r["score"], -r["bm25"], r["name"]))
    hits = ranked[:top_k]
    return hits


# 只有这些已绑定、已授权的入口可以在没有发现记录时直接使用。
DIRECT_TOOLS = frozenset(
    {
        WEB_SEARCH_TOOL,
        "search_web",
        "knowledge_search",
        "query_agent_library",
        "ask_knowledge_agent",
        "graph_search",
    }
)


def preview_tools(query: str, available: dict[str, str], top_k: int, *, embed: Embed | None = None):
    """预览连接器的常驻入口和一次显式发现，不能把预览当成首次模型请求。"""
    direct = [
        dict(
            name=n,
            bm25=0.0,
            cosine=0.0,
            score=0.0,
            keyword_rank=None,
            vector_rank=None,
            direct=True,
        )
        for n in available
        if n in DIRECT_TOOLS
    ]
    rest = {name: text for name, text in available.items() if name not in DIRECT_TOOLS}
    return _rank_discovery(query, rest, embed=embed)[: min(3, top_k)] + direct


def _rank_discovery(query, available, *, embed=None):
    hits = rank_tools(query, available, len(available), embed=embed)
    if query in available:
        exact = next((h for h in hits if h["name"] == query), None)
        hits = [exact or {"name": query}, *[h for h in hits if h["name"] != query]]
    return hits


def _name(tool) -> str | None:
    if isinstance(tool, dict):
        function = tool.get("function")
        return function.get("name") if isinstance(function, dict) else tool.get("name")
    return tool.name


_WEATHER_QUESTION = re.compile(
    r"天气|气温|下雨|下不下雨|降雨|降水|带伞|下雪|预报|几度|会冷|会热|[冷热晴阴]吗|"
    r"weather|forecast|\brain\b",
    re.IGNORECASE,
)
_SHORT_PLACE = re.compile(r"[\u4e00-\u9fffA-Za-z ·-]{1,18}[。！!？?]?")
_TOPIC_CHANGE = re.compile(
    r"算了|不用|别查|不查|取消|停止|换个|其他问题|邮件|文档|文件|日程|代码|为什么|怎么写|什么是"
)


def _weather_topic(questions: list[str]) -> str:
    """取最近的天气问题。允许连续补充或纠正地点，遇到明显换题就停止。"""
    for question in questions:
        text = question.strip()
        if re.search(r"空气质量|历史|过去|服务状态|weather_\w+|不查|别查|取消", text):
            break
        if _WEATHER_QUESTION.search(text):
            return text
        if not _SHORT_PLACE.fullmatch(text) or _TOPIC_CHANGE.search(text):
            break
    return ""


def _tool_prompt(request: ModelRequest, forecast: bool) -> SystemMessage:
    hint = (
        (
            "\n天气查询以本轮实际可用工具为准，不沿用历史中关于无法联网的判断。"
            "优先用用户本轮指定的地点，其次用默认天气城市，最后参考最近查过的城市并说明依据。若都没有，先问城市。用户补充或更正地点后，按最近一次明确的地点"
            "调用 weather_get_forecast 获取实际预报。明天的预报应查至少两天，按返回日期回答。"
            "中国城市优先用拼音或通用英文名作为 city_name，例如北京用 Beijing。"
            "不要猜用户位置，不要编造天气。"
        )
        if forecast
        else (
            "\n当前工具清单只展示常用入口和本轮已发现的能力。其他任务先用 search_tools "
            "搜索专用工具，再按实际清单调用。即使历史中用过，也要在本轮重新发现。"
            "天气预报等有专用工具的任务优先查找对应能力。"
        )
    )
    system = request.system_message
    if system is None:
        return SystemMessage(content=hint.strip())
    content = system.content
    return system.model_copy(
        update={
            "content": content + hint
            if isinstance(content, str)
            else [*content, {"type": "text", "text": hint}]
        }
    )


DISCOVER = "search_tools"
DISCOVERY_LIMIT = 3


def _has_result(messages, *, current_only=True):
    for message in reversed(messages):
        if current_only and isinstance(message, HumanMessage):
            break
        if isinstance(message, ToolMessage) and isinstance(message.artifact, dict):
            if message.artifact.get(RESULT_KEY):
                return True
    return False


def _discoveries(messages):
    # 只认本轮内部工具产生的结构化标记，绝不从网页正文或用户输入解析工具名。
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            break
        if isinstance(message, ToolMessage) and message.name == DISCOVER:
            yield message


def _discovery_count(messages, call_id):
    # 同一 AI 消息发起的并发调用共享同一份历史，按模型输出顺序分配剩余次数。
    count = sum(1 for _ in _discoveries(messages))
    if messages and isinstance(messages[-1], AIMessage):
        for call in messages[-1].tool_calls:
            if call["id"] == call_id:
                break
            if call["name"] == DISCOVER:
                count += 1
    return count


def schema_chars(tool) -> int:
    schema = tool if isinstance(tool, dict) else convert_to_openai_tool(tool)
    return len(json.dumps(schema, ensure_ascii=False, separators=(",", ":")))


class ToolSelectorMiddleware(AgentMiddleware):
    """每次模型调用独立选择工具。中间件实例可由多个会话并发复用。"""

    def __init__(
        self,
        available: dict[str, str],
        top_k: int = 8,
        *,
        allowed: Callable[[str | None, str], bool],
        prepare: Callable[[str | None], Awaitable[None]] | None = None,
        framework: bool = False,
        schema_budget: int = 16000,
        sizes: dict[str, int] | None = None,
    ):
        self.available = dict(available)
        self.top_k = top_k
        self.allowed = allowed
        self.prepare = prepare
        self.framework = framework
        self.schema_budget = schema_budget
        self.sizes = sizes or {}
        self.tools = [self._discovery_tool()]

    def _catalog(self, tools, user, messages):
        # 框架工具仅从本次运行时取得。托管 Agent 不得检索未绑定的框架工具。
        descriptions, sizes = {}, {}
        for item in tools:
            name = _name(item)
            if not name or name == DISCOVER:
                continue
            if name == "read_result":
                # 前一轮的引用不自动开放分页，但用户追问时可以重新发现。
                if not _has_result(messages) and _has_result(messages, current_only=False):
                    descriptions[name] = "续读历史工具结果，按页读取上次查询的详情"
                    sizes[name] = schema_chars(item)
                continue
            if name not in self.available and not self.framework:
                continue
            if not self.allowed(user, name):
                continue
            descriptions[name] = self.available.get(name, getattr(item, "description", ""))
            sizes[name] = self.sizes[name] if name in self.sizes else schema_chars(item)
        return descriptions, sizes

    def _selected(self, candidates, sizes, history):
        direct = [n for n in candidates if n in DIRECT_TOOLS]
        for event in history:
            if event.status == "success" and isinstance(event.artifact, dict):
                fresh = [n for n in event.artifact.get("selected", []) if n in candidates]
                if fresh:
                    # 紧张时先给显式发现的工具留位置，避免常驻工具占满预算。
                    return self._fit([*fresh, *direct], sizes, self.top_k)
        return self._fit(direct, sizes, self.top_k)

    def discover(self, query, catalog, sizes):
        direct = self._selected(catalog, sizes, [])
        available = {n: d for n, d in catalog.items() if n not in direct}
        hits = _rank_discovery(query, available)
        names = self._fit((h["name"] for h in hits), sizes, min(3, self.top_k))
        return [h for h in hits if h["name"] in names]

    def preview(self, query, catalog, sizes):
        direct = self._selected(catalog, sizes, [])
        matches = self.discover(query, catalog, sizes) if query else []
        fresh = [hit["name"] for hit in matches]
        after = self._fit([*fresh, *direct], sizes, self.top_k)
        helper = [DISCOVER] if catalog else []
        return {
            "initial": [*direct, *helper],
            "after": [*after, *helper],
            "initial_chars": sum(sizes[n] for n in direct),
            "after_chars": sum(sizes[n] for n in after),
            "deferred": [n for n in catalog if n not in direct and sizes[n] <= self.schema_budget],
            "oversize": [n for n in catalog if sizes[n] > self.schema_budget],
            "items": matches + [{"name": n, "direct": True} for n in direct],
        }

    def _discovery_tool(self):
        @tool
        async def search_tools(query: str, runtime: ToolRuntime[dict]) -> ToolMessage:
            """现有工具不足时用简短关键词查找所需能力。下一步可直接调用命中的工具。"""

            def reply(text, names=()):
                return ToolMessage(
                    name=DISCOVER,
                    content=text,
                    tool_call_id=runtime.tool_call_id,
                    artifact={"selected": list(names)},
                )

            count = _discovery_count(runtime.state["messages"], runtime.tool_call_id)
            if count >= DISCOVERY_LIMIT:
                return reply("本轮发现次数已用完，请基于已有结果回答。")
            query = query.strip()
            if not 1 <= len(query) <= 160:
                return reply("请用 1 至 160 个字符描述需要的能力。")
            user = current_user()
            catalog, sizes = self._catalog(runtime.tools, user, runtime.state["messages"])
            # 模型生成的查询可能带有业务信息，仅在本地检索。页面预览复用此方法。
            hits = await asyncio.to_thread(self.discover, query, catalog, sizes)
            names = [hit["name"] for hit in hits]
            if not names:
                return reply("未找到可加载的工具，请换一组关键词或说明能力限制。")
            summary = "\n".join(f"{n} — {catalog[n][:60]}" for n in names)
            return reply("已找到以下工具，下一步以实际可用清单为准。\n" + summary, names)

        return search_tools

    def _fit(self, names, sizes, limit):
        budget = self.schema_budget
        selected = []
        for name in dict.fromkeys(names):
            size = sizes[name]
            if size <= budget:
                budget -= size
                selected.append(name)
                if len(selected) >= limit:
                    break
        return selected

    async def awrap_model_call(self, request: ModelRequest, handler):
        user = current_user()
        if self.prepare:
            await self.prepare(user)
        candidates, sizes = self._catalog(request.tools, user, request.messages)
        history = list(_discoveries(request.messages))
        selected = self._selected(candidates, sizes, history)
        if candidates and len(history) < DISCOVERY_LIMIT:
            selected.append(DISCOVER)
        # 分页仅跟随本轮已生成的外存引用，由结果中间件再次检查权限。
        if _has_result(request.messages):
            selected.append("read_result")
        visible = [item for item in request.tools if _name(item) in selected]
        forecast = "weather_get_forecast" in selected and _weather_topic(
            list(
                islice(
                    (m.text for m in reversed(request.messages) if isinstance(m, HumanMessage)), 4
                )
            )
        )
        if forecast or DISCOVER in selected:
            request = request.override(system_message=_tool_prompt(request, bool(forecast)))
        return await handler(request.override(tools=visible))

    async def awrap_tool_call(self, request, handler):
        # 审批恢复和模型猜测工具名时，不依赖上一次发给模型的清单。
        name = request.tool_call["name"]
        if name == DISCOVER:
            return await handler(request)
        if self.prepare:
            await self.prepare(current_user())
        messages = request.state["messages"]
        candidates, sizes = self._catalog(request.runtime.tools, current_user(), messages)
        if name == "read_result" and _has_result(messages):
            return await handler(request)
        if name in self._selected(candidates, sizes, _discoveries(messages)):
            return await handler(request)
        return ToolMessage(
            content="工具当前不可用。请先使用 search_tools 查找本轮已授权的工具。",
            tool_call_id=request.tool_call["id"],
            name=name,
            status="error",
        )
