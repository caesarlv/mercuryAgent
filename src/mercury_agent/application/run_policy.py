"""工作区运行参数与逐 Agent 覆盖。每次执行读取不可变快照。"""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import RLock

from pydantic import BaseModel, ConfigDict, Field

from mercury_agent.core.errors import AgentEditConflict


class PolicyFields(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)


class ToolBudget(PolicyFields):
    tool_calls: int = Field(
        9,
        ge=1,
        le=32,
        title="工具收尾阈值",
        description="达到该次数后，下一轮根据已有资料回答。并行调用按批次结束后判断。",
    )


class GraphBudget(PolicyFields):
    graph_steps: int = Field(
        128,
        ge=32,
        le=512,
        title="工作流步数上限",
        description="计入工具、模型和中间件节点，达到上限会终止执行。",
    )


class PageBudget(PolicyFields):
    page_chars: int = Field(
        5840,
        ge=128,
        le=32000,
        title="单页读取字符上限",
        description="读取工具详情时，每页最多返回的正文字符数。",
    )


class SearchBudget(PolicyFields):
    search_calls: int = Field(
        8,
        ge=1,
        le=32,
        title="检索与阅读总额度",
        description="搜索、读原文和翻页共用。证据足够时可提前回答。",
    )
    search_seconds: int = Field(
        90,
        ge=20,
        le=300,
        title="整次查询时限（秒）",
        description="检索、阅读、生成和引用校验共用的总时间。",
    )
    final_seconds: int = Field(
        12,
        ge=0,
        le=15,
        title="收尾预留时间（秒）",
        description="剩余时间达到此值后，不再开始新一轮检索。",
    )


class KnowledgeBudget(PolicyFields):
    rag_rounds: int = Field(
        3, ge=1, le=8, title="证据复核轮数", description="智能问答检索、补查和复核证据的最多轮数。"
    )
    rag_searches: int = Field(
        5, ge=1, le=16, title="知识库检索次数", description="智能问答单次任务最多执行的检索问题数。"
    )
    rag_calls: int = Field(
        5,
        ge=2,
        le=20,
        title="知识库模型调用上限",
        description="智能问答中用于生成与复核的模型调用预算。",
    )
    rag_seconds: int = Field(
        75,
        ge=10,
        le=300,
        title="智能问答时限（秒）",
        description="知识库智能问答一次执行的总时限。",
    )


class RunPolicy(KnowledgeBudget, SearchBudget, PageBudget, GraphBudget, ToolBudget):
    """运行参数的类型、表单元数据和校验共用组件的字段定义。"""


DEFAULT_POLICY = RunPolicy()


class SavedPolicies(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    revision: int = Field(0, ge=0)
    workspace: dict[str, int] = Field(default_factory=dict)
    agents: dict[str, dict[str, int]] = Field(default_factory=dict)


class RunPolicies:
    def __init__(self, path: Path, page_limit: int, page_default: int):
        self.path = path
        self.lock = RLock()
        self.schemas: dict[str, tuple[str, ...]] = {}
        self.page_limit = min(page_limit, 32000)
        self.defaults = RunPolicy(page_chars=min(self.page_limit, page_default))
        self.state = (
            SavedPolicies.model_validate_json(path.read_bytes())
            if path.exists()
            else SavedPolicies()
        )

    def register(self, agent: str, components) -> None:
        with self.lock:
            self.schemas[agent] = tuple(
                dict.fromkeys(k for component in components for k in component.model_fields)
            )

    def effective(self, agent: str) -> RunPolicy:
        with self.lock:
            return RunPolicy.model_validate(
                self.defaults.model_dump()
                | self.state.workspace
                | self.state.agents.get(agent.split("/", 1)[0], {})
                | self.state.agents.get(agent, {})
            )

    def view(self, agent: str | None) -> dict:
        with self.lock:
            keys = self.schemas.get(agent, ()) if agent is not None else RunPolicy.model_fields
            inherited = self.defaults.model_dump()
            if agent:
                inherited.update(self.state.workspace)
                if "/" in agent:
                    inherited.update(self.state.agents.get(agent.split("/", 1)[0], {}))
            values = self.state.agents.get(agent, {}) if agent else self.state.workspace
            props = RunPolicy.model_json_schema()["properties"]
            return {
                "revision": self.state.revision,
                "fields": {
                    k: props[k] | ({"maximum": self.page_limit} if k == "page_chars" else {})
                    for k in keys
                },
                "inherited": {k: inherited[k] for k in keys},
                "overrides": {k: values[k] for k in keys if k in values},
            }

    def save(self, agent: str | None, revision: int, values: dict[str, int]):
        with self.lock:
            if self.state.revision != revision:
                raise AgentEditConflict()
            keys = self.schemas.get(agent, ()) if agent is not None else RunPolicy.model_fields
            if values.keys() - set(keys):
                raise ValueError("包含不适用于此运行时的参数")
            if values.get("page_chars", 0) > self.page_limit:
                raise ValueError("单页大小超出当前服务的工具上下文预算")
            RunPolicy.model_validate(values)
            state = self.state.model_copy(deep=True)
            if agent and values:
                state.agents[agent] = dict(values)
            elif agent:
                state.agents.pop(agent, None)
            else:
                state.workspace = dict(values)
            state.revision += 1
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=self.path.parent, delete=False) as f:
                try:
                    f.write(state.model_dump_json().encode())
                    f.flush()
                    os.fsync(f.fileno())
                    os.replace(f.name, self.path)
                finally:
                    Path(f.name).unlink(missing_ok=True)
            self.state = state
            return self.view(agent)
