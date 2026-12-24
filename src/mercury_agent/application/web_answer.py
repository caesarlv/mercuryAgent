"""普通联网问答只引用本轮搜索得到的正文。站点、链接、日期由服务器填写。"""

import re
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


def _link(source: Source) -> str:
    return f"[{_plain(source.title[:80])}]({source.url})"


def rank(source: Source) -> tuple[bool, bool]:
    host = urlsplit(source.url).hostname or ""
    return (not source.text, not host.endswith((".gov.cn", ".gov", ".edu.cn")))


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
        raise ValueError(
            f"数字{'、'.join(sorted(missing))[:50]}缺少本条引文支持，请补引段落或去掉无依据的数字"
        )
    return item


def render(run: SearchRun, raw: str) -> str:
    """按条核对。让模型有机会修正，同时保留可单独展示的结论。"""
    if not raw or len(raw) > 16000:
        raise ValueError("缺少有效的答复")
    answer = WebAnswer.model_validate_json(re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", raw))
    paragraphs, errors = [], []
    refs: dict[str, int] = {}
    for index, raw_item in enumerate(answer.items, 1):
        try:
            item = _validate(run, raw_item)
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
    if errors and paragraphs:
        paragraphs.append("部分细节缺少可核对的正文依据，已略去。")
    result = "\n\n".join(paragraphs) + "\n\n**来源**\n" + "\n".join(links) if paragraphs else ""
    if errors:
        raise EvidenceMismatch("。".join(errors[:2]), result)
    return result


def incomplete(run: SearchRun) -> str:
    sources = sorted(run.sources.values(), key=rank)
    if not sources:
        if "敏感检索词" in run.issues:
            return "检索词可能含有隐私信息，未发送。请只提供公开名称或关键词。"
        if "来源受限" in run.issues:
            return "检索到了网页，但链接未通过检查，未能核实答案。"
        if "检索超时" in run.issues or "模型调用超时" in run.issues:
            return "本次联网查询超时，未能核实答案，请稍后重试。"
        if not run.successes:
            return "本次联网检索未能完成，请稍后重试。"
        return "没有找到匹配的公开网页，请补充具体名称或地点。"
    if not any(s.text for s in sources):
        reason = "仅获取到搜索摘要，未能核实正文。以下链接可供核对。"
    else:
        reason = "已找到相关资料，但未能核实完整答案。可先核对以下来源。"
    return reason + "\n\n" + "\n".join(f"- {_link(s)}" for s in sources[:4])
