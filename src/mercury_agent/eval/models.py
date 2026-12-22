"""黄金测试集的条目模型与加载校验。"""

import json
from pathlib import Path

from pydantic import BaseModel, Field, field_validator

from mercury_agent.agent_definitions import DEFAULT_AGENT_NAME


class GoldenCase(BaseModel):
    """一条黄金测试集条目；陷阱题不允许携带期望要点。"""

    id: str = Field(min_length=1, max_length=64)
    question: str = Field(min_length=1, max_length=2000)
    agent_name: str = Field(default=DEFAULT_AGENT_NAME, min_length=1, max_length=63)
    expected_points: list[str] = Field(default_factory=list)
    trap: bool = False
    tags: list[str] = Field(default_factory=list)

    @field_validator("expected_points")
    @classmethod
    def _trap_has_no_points(cls, value: list[str], info) -> list[str]:
        if info.data.get("trap") and value:
            raise ValueError("陷阱题（trap=true）不允许携带 expected_points")
        return value


def load_golden_set(path: Path) -> list[GoldenCase]:
    """逐行加载并校验黄金集；id 重复或格式非法时直接报错退出。"""
    if not path.is_file():
        raise FileNotFoundError(f"黄金集文件不存在: {path}")

    cases: list[GoldenCase] = []
    seen_ids: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                case = GoldenCase.model_validate(json.loads(line))
            except Exception as exc:
                raise ValueError(f"黄金集第 {line_number} 行非法: {exc}") from exc
            if case.id in seen_ids:
                raise ValueError(f"黄金集 id 重复: {case.id}")
            seen_ids.add(case.id)
            cases.append(case)
    if not cases:
        raise ValueError(f"黄金集为空: {path}")
    return cases


def describe_distribution(cases: list[GoldenCase]) -> dict[str, int]:
    """按 tag 统计分布，用于 --list 输出。"""
    distribution: dict[str, int] = {}
    for case in cases:
        for tag in case.tags:
            distribution[tag] = distribution.get(tag, 0) + 1
    return dict(sorted(distribution.items()))
