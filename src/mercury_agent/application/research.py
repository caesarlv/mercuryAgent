"""管理单轮联网检索的来源、段落、调用预算和已核验的答复。"""

from dataclasses import dataclass, field
from datetime import date, datetime
from time import monotonic
from zoneinfo import ZoneInfo

from .run_policy import DEFAULT_POLICY, RunPolicy

BEIJING = ZoneInfo("Asia/Shanghai")
AGENT_NAME = "web-search-agent"
RESEARCH_TOOLS = frozenset({"search_web", "read_source"})
MAX_TOOL_CALLS = DEFAULT_POLICY.search_calls


@dataclass
class Source:
    title: str
    url: str
    text: str = ""
    published: date | None = None
    passages: dict[int, str] = field(default_factory=dict)


@dataclass
class SearchRun:
    deadline: float = field(default_factory=lambda: monotonic() + DEFAULT_POLICY.search_seconds)
    policy: RunPolicy = DEFAULT_POLICY
    today: date = field(default_factory=lambda: datetime.now(BEIJING).date())
    writing_feedback: str = ""
    sources: dict[str, Source] = field(default_factory=dict)
    queries: set[tuple[str, int]] = field(default_factory=set)
    counts: dict[str, int] = field(default_factory=dict)
    issues: set[str] = field(default_factory=set)
    model_calls: int = 0
    successes: int = 0
    answer: str = ""

    @classmethod
    def start(cls, policy: RunPolicy):
        return cls(deadline=monotonic() + policy.search_seconds, policy=policy)

    def remaining(self) -> float:
        # uvloop 的 loop.time() 和 time.monotonic() 在 macOS 上可能有不同的时间原点。
        # 跨时钟只传剩余秒数，所有模型和工具共享同一轮预算。
        return max(0.0, self.deadline - monotonic())

    def register(self, title: str, url: str) -> str:
        for key, source in self.sources.items():
            if source.url.rstrip("/") == url.rstrip("/"):
                return key
        key = f"S{len(self.sources) + 1}"
        self.sources[key] = Source(title, url)
        return key

    def tools_left(self) -> int:
        return self.policy.search_calls - sum(self.counts.values())

    def reserve(self, name: str) -> bool:
        if self.tools_left() <= 0:
            self.issues.add("已达到工具调用总上限")
            return False
        self.counts[name] = self.counts.get(name, 0) + 1
        return True

    def available(self) -> bool:
        """仅当有可阅读的正文时，才允许继续读取和引用来源。"""
        return any(
            source.text and (not source.published or source.published <= self.today)
            for source in self.sources.values()
        )


def _plain(text: str) -> str:
    return " ".join(text.split()).translate(str.maketrans("<>[]\\`*_", "＜＞［］＼｀＊＿"))
