"""Skill 的静态元数据：描述 Skill 的身份和本地来源。"""

from pydantic import BaseModel, ConfigDict, Field


class SkillDefinition(BaseModel):
    """一个由本地 TOML 登记、内容保存在 SKILL.md 的 Skill。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
    version: str = Field(min_length=1, max_length=32)
    description: str = Field(min_length=1, max_length=1024)
    source: str = Field(min_length=1)
