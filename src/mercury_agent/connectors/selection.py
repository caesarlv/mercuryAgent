"""只在已授权的工具中做混合检索。工具目录不需要连接 MCP 服务。"""

import asyncio
import logging
import math
import re
from collections import Counter
from collections.abc import Awaitable, Callable, Sequence
from itertools import islice

from langchain.agents.middleware import AgentMiddleware, ModelRequest
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from mercury_agent.knowledge.ranking import RRF_K, bm25_text, cosine, terms

from .context import current_user
from .feishu_catalog import GROUPS as FEISHU_GROUPS

Embed = Callable[[str], Sequence[float]]
logger = logging.getLogger(__name__)

# 连接器原始说明常常只有英文。补充中文检索词，不改变公开工具名或 MCP 参数。
_HINTS = {
    **{
        f"feishu_{name}": f"{label} {example}"
        for group in FEISHU_GROUPS.values()
        for name, (label, example) in group.items()
    },
    "feishu_cli_help": "飞书 消息 群聊 文档 电子表格 日程 日历 查询 知识库 帮助",
    "feishu_cli_execute": "飞书 消息 群聊 文档 电子表格 日程 日历 查询 知识库 执行",
    "volcengine_search_web_search": "搜索网页 联网搜索 网上查资料 新闻 网络资讯",
    "mind_map_generate_mindmap": "生成思维导图 绘制脑图 画导图",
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


# 问题中通常不包含 chat_id、sheet_id 等词。把前置查询也放进同一检索语境。
for _name, _terms in {
    "chat_search": "按名称找群 评审群的最新消息 群里聊天 搜群 先找到群聊 群名 群的消息",
    "message_history": "群里最近在聊什么 群里昨天说了啥 群的最新消息 聊天记录",
    "spreadsheet_info": "按 sheet_id 找子表 查看表格公式 图表 筛选条件 搜索单元格",
    "document_read": "打开 wiki/docx 链接 读正文",
}.items():
    _HINTS[f"feishu_{_name}"] += " " + _terms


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
    ("思维导图", "脑图", "mind map", "mindmap"),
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
    """对已完成授权过滤的工具计算 BM25、向量相似度与 RRF 融合分。"""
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
    # 只在已获授权的候选中配对，避免其他连接器挤掉查询后执行所需的第二个入口。
    pair = {"feishu_cli_help", "feishu_cli_execute"}
    hits = ranked[:top_k]
    if (
        top_k >= 2
        and pair.issubset(available)
        and len(pair.intersection(hit["name"] for hit in hits)) == 1
    ):
        other = next((hit for hit in ranked[top_k:] if hit["name"] in pair), None)
        if other is not None:
            # 最末名恰好是飞书入口时，保留它、让出倒数第二名。
            hits.pop(-2 if hits[-1]["name"] in pair else -1)
            hits.append(other)
    return hits


def preview_tools(
    query: str, available: dict[str, str], top_k: int, *, embed: Embed | None = None
) -> list[dict]:
    """预览同一轮会保留的工具。小目录中未命中的工具也会交给模型。"""
    hits = rank_tools(query, available, top_k, embed=embed)
    if len(available) <= top_k:
        unmatched = available.keys() - {hit["name"] for hit in hits}
        for name in sorted(unmatched):
            hits.append(
                {
                    "name": name,
                    "bm25": 0.0,
                    "cosine": 0.0,
                    "score": 0.0,
                    "keyword_rank": None,
                    "vector_rank": None,
                }
            )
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
_FOLLOWUP = re.compile(r"^(那|再|还有|换成|继续|what about|how about)|呢[？?]?$", re.IGNORECASE)
_SHORT_PLACE = re.compile(r"[\u4e00-\u9fffA-Za-z ·-]{1,18}[。！!？?]?")
_TOPIC_CHANGE = re.compile(
    r"算了|不用|别查|不查|取消|停止|换个|其他问题|邮件|文档|文件|飞书|日程|代码|为什么|怎么写|什么是"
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


def _forecast_prompt(request: ModelRequest) -> SystemMessage:
    """保留原始系统提示，只在本轮确实提供预报工具时补充使用说明。"""
    hint = (
        "\n天气查询以本轮实际可用工具为准，不沿用历史中关于无法联网的判断。"
        "优先用用户本轮指定的地点，其次用默认天气城市，最后参考最近查过的城市并说明依据。若都没有，先问城市。用户补充或更正地点后，按最近一次明确的地点"
        "调用 weather_get_forecast 获取实际预报。明天的预报应查至少两天，按返回日期回答。"
        "中国城市优先用拼音或通用英文名作为 city_name，例如北京用 Beijing。"
        "不要猜用户位置，不要编造天气。"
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


class ToolSelectorMiddleware(AgentMiddleware):
    """每次模型调用独立选择工具。中间件实例可由多个会话并发复用。"""

    def __init__(
        self,
        available: dict[str, str],
        top_k: int = 8,
        *,
        allowed: Callable[[str | None, str], bool],
        prepare: Callable[[str | None], Awaitable[None]] | None = None,
        embed: Embed | None = None,
    ):
        self.available = dict(available)
        self.top_k = top_k
        self.allowed = allowed
        self.prepare = prepare
        self.embed = embed

    async def awrap_model_call(self, request: ModelRequest, handler):
        user = current_user()
        if self.prepare:
            await self.prepare(user)
        names = [_name(t) for t in request.tools]
        # 先求交集再统计词频，不能让别人的工具影响当前排序。
        candidates = {
            name: self.available[name]
            for name in dict.fromkeys(names)
            if name in self.available and self.allowed(user, name)
        }
        # 只使用用户问题。连续追问最多回看 3 轮，禁止用外部文档或工具返回决定下一轮权限。
        history = (m.text for m in reversed(request.messages) if isinstance(m, HumanMessage))
        questions = list(islice(history, 4))
        query = questions[0] if questions else ""
        weather = _weather_topic(questions)
        selected = set(candidates)
        if len(candidates) > self.top_k:
            hits = await asyncio.to_thread(
                rank_tools, query, candidates, self.top_k, embed=self.embed
            )
            if not hits and len(questions) > 1 and len(query) <= 32:
                previous = weather or (questions[1] if _FOLLOWUP.search(query.strip()) else "")
                if previous and previous != query:
                    # 只借用上一问题的检索意图，不将用户补充的城市或上轮文本填入工具参数。
                    hits = await asyncio.to_thread(
                        rank_tools, previous, candidates, self.top_k, embed=self.embed
                    )
            selected = {hit["name"] for hit in hits}
            if (
                weather
                and "weather_get_forecast" in candidates
                and "weather_get_forecast" not in selected
                and (not selected or any(name.startswith("weather_") for name in selected))
            ):
                selected = {"weather_get_forecast", *[h["name"] for h in hits][: self.top_k - 1]}
        visible = [
            tool
            for name, tool in zip(names, request.tools, strict=True)
            if name not in self.available or name in selected
        ]
        if weather and "weather_get_forecast" in selected and not _TOPIC_CHANGE.search(query):
            request = request.override(system_message=_forecast_prompt(request))
        return await handler(request.override(tools=visible))

    async def awrap_tool_call(self, request, handler):
        # HITL 恢复时可以不经过模型，必须重新判断权限，不能复用上一轮的筛选结果。
        call = request.tool_call
        name = call["name"]
        if self.prepare and name in self.available:
            await self.prepare(current_user())
        if name in self.available and not self.allowed(current_user(), name):
            return ToolMessage(
                content="该连接器工具未获授权。",
                tool_call_id=call["id"],
                name=name,
                status="error",
            )
        return await handler(request)
