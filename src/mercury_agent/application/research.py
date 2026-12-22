"""前沿简报的当轮状态、证据校验和多端统一输出。"""

import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from time import monotonic
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field

from mercury_agent.application import practices
from mercury_agent.application.development import explain, selected_readings

BEIJING = ZoneInfo("Asia/Shanghai")
AGENT_NAME = "web-search-agent"
RESEARCH_TOOLS = frozenset({"search_frontier", "read_source", "save_insight"})
LIMITS = {"search_frontier": 8, "read_source": 10, "save_insight": 10, "read_file": 3}


class Insight(BaseModel):
    """摘录与编辑判断分栏。来源和日期由服务器填充。"""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    category: Literal["模型", "工具", "方法"]
    title: str = Field(min_length=2, max_length=70)
    subject: str = Field(default="", max_length=65, description="产品名与版本，模型必填")
    fact: str = Field(min_length=6, max_length=240, description="列表导语，具体情境和结果")
    story: str = Field(default="", max_length=360, description="正文，补上原文细节和因果")
    quote: str = Field(min_length=6, max_length=160)
    verdict: Literal["值得试", "按需用", "先观望"]
    benefit: str = Field(min_length=6, max_length=180)
    risk: str = Field(min_length=6, max_length=180)
    steps: list[str] = Field(min_length=2, max_length=4)
    prompt: str = Field(min_length=12, max_length=800)


@dataclass
class Source:
    title: str
    url: str
    text: str = ""
    published: date | None = None
    insight: Insight | None = None
    read_error: str = ""


@dataclass
class SearchRun:
    deadline: float = field(default_factory=lambda: monotonic() + 90)
    today: date = field(default_factory=lambda: datetime.now(BEIJING).date())
    days: int = 30
    recent_models: bool = False
    development: bool = False
    overview: bool = False
    retried_writing: bool = False
    release_target: int | None = None
    scanned_indexes: bool = False
    sources: dict[str, Source] = field(default_factory=dict)
    queries: set[tuple[str, str, int]] = field(default_factory=set)
    counts: dict[str, int] = field(default_factory=dict)
    issues: set[str] = field(default_factory=set)
    model_calls: int = 0
    successes: int = 0
    answer: str = ""
    cards: list[dict] = field(default_factory=list)

    @classmethod
    def from_input(cls, payload) -> "SearchRun":
        messages = payload.get("messages", []) if isinstance(payload, dict) else []
        question = getattr(messages[-1], "text", "") if messages else ""
        run = cls()
        match = re.search(r"(?:近|过去|最近)\s*(\d{1,3})\s*天", question)
        if match:
            run.days = max(1, int(match[1]))
        elif re.search("最近一周|近一周|过去一周", question):
            run.days = 7
        elif "本周" in question or "这周" in question:
            run.days = run.today.weekday() + 1
        elif "本月" in question:
            run.days = run.today.day
        elif "今天" in question:
            run.days = 1
        run.overview = practices.is_overview(question)
        run.development = not practices.mentions_companies(question) and bool(
            re.search(
                r"(?:开发|编程|研发|写代码|软件工程).{0,8}(?:范式|模式|工作流|方法|实践|玩法)",
                question,
            )
            and re.search(r"AI|人工智能|智能体|agent|大模型", question, re.I)
            and not re.search(r"仅限|只要|只看|不要背景|具体分析|仅关注", question)
        )
        run.recent_models = not (run.development or run.overview) and bool(
            re.search(r"模型|大模|\b(?:llms?|models?)\b", question, re.I)
            and re.search(
                r"新|近|刚|发布|上周|这周|过去|本月|本周|今天|recent|latest|new", question, re.I
            )
            and not re.search(r"工具和|工具、|方法论|提效方法|模型[、和及与]工具", question)
        )
        if run.recent_models:
            count = re.search(r"(\d{1,2})\s*(?:款|条|个(?!月|星期)|种|家)", question)
            if count:
                run.release_target = min(10, max(1, int(count[1])))
            elif not re.search(
                r"全部|所有|完整|尽可能|[一二三四五六七八九十两](款|条|个|种|家)", question
            ):
                run.release_target = 4
        return run

    @property
    def start(self) -> date:
        return self.today - timedelta(days=self.days - 1)

    def register(self, title: str, url: str) -> str:
        for key, source in self.sources.items():
            if source.url.rstrip("/") == url.rstrip("/"):
                return key
        key = f"S{len(self.sources) + 1}"
        self.sources[key] = Source(title, url)
        return key

    def reserve(self, name: str) -> bool:
        if self.counts.get(name, 0) >= LIMITS[name]:
            self.issues.add(f"{name} 已达到调用上限")
            return False
        self.counts[name] = self.counts.get(name, 0) + 1
        return True

    def available(self) -> list[str]:
        """已读、尚未提交，且符合当前日期要求的来源。"""
        return [
            key
            for key, source in self.sources.items()
            if source.text
            and not source.insight
            and (not source.published or source.published <= self.today)
            and (
                not (self.recent_models or self.development)
                or (source.published and source.published >= self.start)
            )
            and (not self.overview or not source.url.startswith("https://arxiv.org/"))
        ]

    def save(self, source_id: str, item: Insight) -> str:
        source = self.sources.get(source_id)
        if not source or not source.text:
            return "请先读取本轮来源正文。"
        if self.overview:
            if source.insight:
                return "该原文已收录，请选择其他团队的案例。"
            if item.category != "方法" or source.url.startswith("https://arxiv.org/"):
                return "请用公司团队的工程原文介绍具体实践，不能用论文替代团队案例。"
            if any(
                other.insight
                and other is not source
                and practices.company(other.url) == practices.company(source.url)
                for other in self.sources.values()
            ):
                return "这家已有一条实践，请覆盖另一家。"
        if self.development:
            if not source.published:
                return "原文没有可核实的发布日期，无法作为近期案例。"
            if source.published < self.start:
                return f"原文发布于 {source.published}，早于本次查新的起始日期 {self.start}。"
            if item.category != "方法":
                return "这篇内容没有说明开发工作流中人和助手各负责什么。"
            if re.search("同样预算|相同预算|等成本|同等成本", item.title) and not re.search(
                r"same (?:budget|cost)|equal (?:budget|cost)|等成本|同等预算", item.quote, re.I
            ):
                return "引文没有支持相同预算这一比较前提，请删除该限定。"
        if self.recent_models:
            if item.category != "模型" or not source.published or source.published < self.start:
                return "只接受时间窗内有确切发布日期的新模型或版本更新，请换一篇原文。"
            name = item.subject or re.split("[：:]", item.title)[0]
            if (not item.subject and not re.search("[：:]", item.title)) or len(item.title) < 10:
                return "标题需点明模型和一个具体变化，并填写 subject 全名和版本。"
            if name.strip() in {"大模型", "模型", "新模型", "最新模型", "新版本", "重大发布"}:
                return "标题必须点明具体的模型名和版本。"
            if len(item.fact) < 40 or item.title in item.fact:
                return "请用独立摘要交代谁能做什么、实际变化和条件，别复述标题。"
            for other in self.sources.values():
                if not other.insight or other is source:
                    continue
                previous = other.insight.subject or re.split("[：:]", other.insight.title)[0]
                if _model_key(name) == _model_key(previous):
                    return "该版本已收录，请换一个模型。"
        if re.search(r"重磅|炸裂|全面升级|遥遥领先|颠覆行业|史诗级|效率拉满", item.title):
            return "去掉宣传词，用一个有原文依据的具体事实写标题。"
        if item.story and (
            len(item.story) < 35 or item.fact in item.story or item.story in item.fact
        ):
            return "正文需补充导语之外的事实、原理或操作细节，不能重复摘要。"
        for passage in (item.title, item.fact, item.story):
            for value in re.findall(r"\d+(?:\.\d+)?[%％]", passage):
                numbers = re.findall(r"\d+(?:\.\d+)?%", item.quote.replace("％", "%"))
                if value.replace("％", "%") not in numbers:
                    return "跑分或百分比须能在引文中逐字核实，并在文中解释比较对象与条件。"
        if item.category == "模型" and not item.story:
            return "请在 story 写出正文细节，解释原理或对比，补充读者看完导语还想知道的事。"
        if item.quote not in source.text or len(item.quote.split()) > 25:
            return "引文必须是正文中连续的原句，英文至多 25 词。"
        if any(not step.strip() or len(step) > 180 for step in item.steps):
            return "每步需要具体动作，限 180 字。"
        if re.search(r"(?:https?://|www\.)", item.model_dump_json(), re.I):
            return "请删除外部链接，系统自动引用原文。"
        if "{{任务}}" not in item.prompt:
            return "请在可复制的提示词中保留 {{任务}} 作为任务占位符。"
        if source.published and source.published > self.today:
            return "该来源日期晚于今天，请换一个来源。"
        if any(
            s.insight and s is not source and s.insight.title.casefold() == item.title.casefold()
            for s in self.sources.values()
        ):
            return "已收录同题内容，请补充不同的实践方法。"
        if (
            self.release_target
            and not source.insight
            and sum(bool(s.insight) for s in self.sources.values()) >= self.release_target
        ):
            return "本轮已经达到目标条数，请结束。"
        source.insight = item
        if self.recent_models:
            return f"已保存 [{source_id}]。优先提交其他已读且相关的模型原文，覆盖充分后结束。"
        return f"已保存 [{source_id}]，继续补充其他有价值的选题或结束。"

    def empty_reason(self) -> str:
        read = [s for s in self.sources.values() if s.text]
        if read:
            prefix = f"读到了 {len(read)} 篇原文，"
            if not self.available() and (self.recent_models or self.development):
                return prefix + "没有一篇能确认是在指定时间内发布的。"
            if "模型调用超时" in self.issues or "已达到研究预算" in self.issues:
                return prefix + "但没能在时限内完成整理。"
            if self.counts.get("save_insight"):
                return prefix + "但提交的内容没有通过收录检查。"
            return prefix + "还没有足够证据回答这个问题。"
        if any(s.read_error for s in self.sources.values()):
            return "本轮尝试的原文不可读，无法确认正文内容。"
        if not self.successes:
            return "搜索服务未能返回有效结果，本次无法确认更新。"
        if not self.sources:
            return "在这个时间范围内没有找到匹配的发布页。"
        return "只找到搜索摘要，还没有读到可核对的原文。"

    def empty_report(self) -> str:
        lines = ["## 这次查找还没有形成结论", "", self.empty_reason(), ""]
        if any(s.text for s in self.sources.values()):
            lines.append("展开「查看过程」可以直接打开已读原文，或指定其中一篇继续追问。")
        else:
            lines.append("可以换一个项目名再查，或在查看过程中打开来源进行人工核对。")
        if "已达到研究预算" in self.issues:
            lines.extend(["", "已达到研究预算。"])
        return "\n".join(lines)

    def report(self, selection: str = "", *, preview: bool = False) -> str:
        order = dict.fromkeys([*re.findall(r"\[(S\d+)\]", selection), *self.sources])
        start = self.start
        self.cards = []
        for key in order:
            src = self.sources.get(key)
            if not src or not src.insight:
                continue
            stamp = src.published
            freshness = "日期待核" if not stamp else "背景资料" if stamp < start else "近期发布"
            self.cards.append(
                {
                    **src.insight.model_dump(),
                    "url": src.url,
                    "date": stamp.isoformat() if stamp else "",
                    "freshness": "工程案例" if self.overview and stamp else freshness,
                }
            )
        if self.recent_models:
            self.cards.sort(key=lambda c: c["date"], reverse=True)
        else:
            self.cards.sort(key=lambda c: c["freshness"] != "近期发布")
        if preview:
            return ""
        if self.overview:
            practices.supplement(self.cards, self.today)
            if not self.cards:
                return self.empty_report()
            return practices.comparison(
                [
                    {**c, **{k: _plain(c[k]) for k in ("title", "fact", "benefit", "risk")}}
                    for c in self.cards
                ]
            )
        if self.development:
            live = len(self.cards)
            seen = {c["url"].rstrip("/") for c in self.cards}
            for reading in selected_readings(start, self.today):
                if reading["url"].rstrip("/") not in seen and len(self.cards) < 3:
                    self.cards.append(reading)
            return explain(
                [
                    {**c, **{k: _plain(c[k]) for k in ("title", "fact", "benefit", "risk")}}
                    for c in self.cards
                ],
                live,
            )
        lines = [f"## Agent 前沿 · {start} 至 {self.today}"]
        if self.recent_models and self.cards:
            lines.append(f"核实了 {len(self.cards)} 条模型发布与更新，按发布日期排列。")
            lines.extend(f"- {c['date']}　{_plain(c['title'])}" for c in self.cards)
        if not self.cards:
            return self.empty_report()
        for c in self.cards:
            lines.extend(
                [
                    "",
                    f"### {_plain(c['title'])} · {c['verdict']}",
                    f"{c['category']} · {c['freshness']} {c['date']} · [查看原文]({c['url']})",
                    _plain(c["fact"]),
                    *(["", _plain(c["story"]), ""] if c["story"] else []),
                    f"**适合**　{_plain(c['benefit'])}",
                    f"**注意**　{_plain(c['risk'])}",
                    "**怎么用**",
                    *[f"{i}. {_plain(x)}" for i, x in enumerate(c["steps"], 1)],
                    "**复制给助手，把 {{任务}} 换成你的实际需求**",
                    "```text",
                    c["prompt"].replace("`", "｀"),
                    "```",
                    f"原文摘录　{_plain(c['quote'])}",
                ]
            )
        if self.issues and self.cards:
            lines.extend(["", "本轮覆盖有限，部分资料未能核实。"])
        return "\n".join(lines)


def _plain(text: str) -> str:
    return " ".join(text.split()).translate(str.maketrans("<>[]\\`*_", "＜＞［］＼｀＊＿"))


def _model_key(name: str) -> str:
    return re.sub(r"^(?:anthropic|openai|google)", "", re.sub(r"[^\w]", "", name.casefold()))
