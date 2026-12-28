"""普通联网问答只引用本轮搜索得到的正文。站点、链接、日期由服务器填写。"""

import re
from datetime import date, timedelta
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .research import SearchRun, Source, _plain


class Reference(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    source_id: str = Field(pattern=r"^S[1-9]\d{0,2}$")
    passage: int = Field(ge=1)


class Finding(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    text: str = Field(min_length=2, max_length=450)
    citations: list[Reference] = Field(min_length=1, max_length=4)


class WebAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    items: list[object] = Field(max_length=8)
    gap: Literal["origin", "destination", "transfer", "service"] | None = None


_ROUTE_GAPS = {
    "origin": "还不能确定出发地点。你在哪个城市、哪条街道？也可以直接告诉我最近的地铁站名。",
    "destination": "还不能确定具体目的地。你要去哪个城市的哪一站或哪个地标？",
    "transfer": "现有资料不足以确认全程换乘。你打算从哪一站上车？",
    "service": "还没查到能确认当天载客运营的公告，暂时不能把这条线路当作可乘方案。",
}


def route_request(question: str) -> bool:
    return bool(
        re.search(r"地铁|公交|乘车|换乘|轨道交通|号线", question)
        and re.search(r"怎么|如何|换乘|路线|从.{1,50}到|到.{1,40}站", question)
    )


def destination_only(run: SearchRun, question: str) -> str:
    """从具体建筑去车站时，同名商家不能证明是该建筑。只在收尾阶段限制结论。"""
    match = re.search(
        r"(?:^|从|由)([^，。！？,?]{2,32}?(?:大楼|大厦|园区|广场|写字楼|产业园|总部))"
        r"(?:出发)?(?:到|去|前往)([^，。！？,?]{1,24}?站)(?=的|[，。！？,?\s]|怎么|如何|$)",
        question,
    )
    if not match:
        return ""
    origin, station = match.groups()
    origin = origin.removeprefix("从").removeprefix("由").strip()
    for src in run.sources.values():
        if src.passages and origin in "".join(src.passages.values()):
            return ""
    return station.strip()


def _link(source: Source) -> str:
    return f"[{_plain(source.title[:80])}]({source.url})"


def rank(source: Source) -> tuple[bool, bool]:
    host = urlsplit(source.url).hostname or ""
    official = host.endswith((".gov.cn", ".gov", ".edu.cn"))
    weather = ("." + host).endswith((".weather.com.cn", ".cma.cn", ".nmc.cn"))
    return (not source.text, not (official or weather))


def excerpts(source: Source, offset: int, end: int) -> dict[int, str]:
    """以当前来源为单位编号。只登记实际发给模型的段落，重复读取沿用编号。"""
    shown = {}
    ids = {text: key for key, text in source.passages.items()}
    end = min(len(source.text), end)
    while offset < end:
        stop = min(offset + 180, end)
        if stop < end:
            boundary = max(source.text.rfind(c, offset + 45, stop) for c in "。！？；.\n")
            if boundary >= 0:
                stop = boundary + 1
        text = source.text[offset:stop].strip()
        offset = stop
        if text:
            key = ids.setdefault(text, len(ids) + 1)
            source.passages[key] = shown[key] = text
    return shown


class EvidenceMismatch(ValueError):
    def __init__(self, reason: str, partial: str):
        super().__init__(reason)
        self.partial = partial


def _validate(run: SearchRun, raw: object) -> Finding:
    item = Finding.model_validate(raw)
    if re.search(r"https?://|www\.|\[S?\d+\]", item.text, re.I):
        raise ValueError("请只返回正文和结构化引文")
    numbers = set()
    for ref in item.citations:
        src = run.sources.get(ref.source_id)
        if not src or not src.text or (src.published and src.published > run.today):
            raise ValueError("请使用本轮有正文且日期有效的来源")
        passage = src.passages.get(ref.passage)
        if not passage or passage not in src.text:
            raise ValueError("仅能引用该来源已展示的正文段落编号")
        numbers.update(re.findall(r"\d+(?:\.\d+)?", passage))
    if missing := set(re.findall(r"\d+(?:\.\d+)?", item.text)) - numbers:
        # 只提示同来源里已展示的段号。换段仍须重新校验，不能自动拼接数字。
        hints = []
        for key in dict.fromkeys(ref.source_id for ref in item.citations):
            for n, text in run.sources[key].passages.items():
                found = missing.intersection(re.findall(r"\d+(?:\.\d+)?", text))
                if found:
                    hints.append(f"{key} 第{n}段含{'、'.join(sorted(found))[:40]}")
                if len(hints) == 4:
                    break
            if len(hints) == 4:
                break
        raise ValueError(
            f"数字{'、'.join(sorted(missing))[:50]}缺少本条引文支持，请补引段落或去掉无依据的数字"
            + ("。请核对语义后选用：" + "，".join(hints) if hints else "")
        )
    return item


def render(run: SearchRun, raw: str, *, route: bool = False, station: str = "") -> str:
    """按条核对。让模型有机会修正，同时保留可单独展示的结论。"""
    if not raw or len(raw) > 16000:
        raise ValueError("缺少有效的答复")
    answer = WebAnswer.model_validate_json(re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", raw))
    gap = _ROUTE_GAPS.get(answer.gap) if route and answer.gap else None
    if station:
        gap = _ROUTE_GAPS["origin"]
    if not answer.items:
        raise EvidenceMismatch(
            "未提供任何结论。请逐项检查正文，只回答能核实的部分。无依据时不要猜测", gap or ""
        )
    paragraphs, errors = [], []
    refs: dict[str, int] = {}
    for index, raw_item in enumerate(answer.items, 1):
        try:
            item = _validate(run, raw_item)
            if station and (
                station not in item.text
                or any(
                    station not in run.sources[ref.source_id].passages[ref.passage]
                    for ref in item.citations
                )
            ):
                raise ValueError("只保留目的站信息，结论和引用的段落都必须包含目的站全名")
        except ValidationError:
            errors.append(f"第{index}项格式有误，请按要求返回 text 和 citations")
            continue
        except ValueError as exc:
            errors.append(f"第{index}项{exc}")
            continue
        indices = dict.fromkeys(
            refs.setdefault(ref.source_id, len(refs) + 1) for ref in item.citations
        )
        paragraphs.append(_plain(item.text) + " " + "".join(f"[{n}]" for n in indices))
    links = []
    for key, n in refs.items():
        src = run.sources[key]
        date_label = f" · {src.published}" if src.published else ""
        links.append(f"- [{n}] {_link(src)}{date_label}")
    if gap:
        paragraphs.append(gap)
    elif errors and paragraphs:
        paragraphs.append("部分细节缺少可核对的正文依据，已略去。")
    result = "\n\n".join(paragraphs)
    if links:
        result += "\n\n**来源**\n" + "\n".join(links)
    if errors:
        raise EvidenceMismatch("。".join(errors[:2]), result)
    return result


def station_excerpt(run: SearchRun, station: str) -> str:
    """只摘录政府网站已读的完整原句，不由站名推断载客状态或换乘方案。"""
    if not station.endswith("站") or len(station) < 3:
        return ""
    sources = sorted(run.sources.values(), key=lambda s: s.published or date.min, reverse=True)
    for src in sources:
        if not (urlsplit(src.url).hostname or "").endswith(".gov.cn"):
            continue
        if src.published and src.published > run.today:
            continue
        for passage in src.passages.values():
            if station not in passage or passage not in src.text:
                continue
            for sentence in re.findall(r"[^。！？\n]+。", passage):
                if station not in sentence or len(sentence) > 120:
                    continue
                if not re.search(r"\d+号线", sentence) or re.search(r"https?://|www\.", sentence):
                    continue
                start = src.text.find(sentence)
                if start and src.text[:start].rstrip()[-1:] not in ("。", "！", "？"):
                    continue
                when = f" · {src.published}" if src.published else ""
                return (
                    f"关于目的站，官方原文写道“{_plain(sentence)}” [1]\n\n"
                    f"{_ROUTE_GAPS['origin']}\n\n**来源**\n- [1] {_link(src)}{when}"
                )
    return ""


def forecast_from_table(run: SearchRun, target: tuple[str, str] | None) -> str:
    """模型未能给出有效引文时，只提取本轮已读的官方逐日预报表。"""
    if not target:
        return ""
    city, day = target
    when = run.today + timedelta(days=("今天", "明天", "后天").index(day))
    # 中国天气网表格按最高温、最低温排列。日期和相对日必须同时匹配。
    row = re.compile(
        rf"(?<!\d)0?{when.day}日[（(]{day}[）)]\s*"
        r"([晴阴多云小中大暴雨雪雾霾雷阵转冰冻夹风沙尘扬浮强伴有到]+)\s*"
        r"(-?\d{1,2})℃?\s*/\s*(-?\d{1,2})℃"
    )
    for source in run.sources.values():
        if source.published != run.today or not source.passages:
            continue
        if urlsplit(source.url).hostname not in {"www.weather.com.cn", "m.weather.com.cn"}:
            continue
        if not source.title.lstrip("【").startswith((city + "天气", city + "市天气")):
            continue
        for passage in source.passages.values():
            match = row.search(passage)
            if not match or passage not in source.text:
                continue
            sky, high, low = match.groups()
            if -90 <= int(low) <= int(high) <= 60:
                return (
                    f"{city}{day}（{when.month}月{when.day}日）{sky}，气温 {low}～{high}℃。"
                    f"\n\n来源：{_link(source)}"
                )
    return ""


def incomplete(run: SearchRun, *, route: bool = False, station: str = "") -> str:
    sources = sorted(run.sources.values(), key=rank)
    if not sources:
        if "敏感检索词" in run.issues:
            return "检索词可能含有隐私信息，未发送。请只提供公开名称或关键词。"
        if "来源受限" in run.issues:
            return "检索到了网页，但链接未通过检查，未能核实答案。"
        if run.issues & {"检索超时", "模型调用超时", "工具调用超时", "查询超时"}:
            return "本次联网查询超时，未能核实答案，请稍后重试。"
        if not run.successes:
            return "本次联网检索未能完成，请稍后重试。"
        return "没有找到匹配的公开网页，请补充具体名称或地点。"
    if station:
        return _ROUTE_GAPS["origin"]
    if route and run.available():
        return "还不能确认全程怎么换乘。能补充出发地和目的地附近的车站，或所在城市和街道吗？"
    if not any(s.text for s in sources):
        reason = "仅获取到搜索摘要，未能核实正文。以下链接可供核对。"
    else:
        reason = "已找到相关资料，但未能核实完整答案。可先核对以下来源。"
    return reason + "\n\n" + "\n".join(f"- {_link(s)}" for s in sources[:4])
