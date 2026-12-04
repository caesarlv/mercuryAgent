"""从本地 Skill 定义加载元数据、校验来源并解析 Agent 的 Skill 清单。"""

import tomllib
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

from mercury_agent.skill_definitions.models import SkillDefinition


class SkillDefinitionLoadError(RuntimeError):
    """Skill 定义重复、来源无效、内容缺失或 Agent 引用不存在时抛出。"""


class SkillMetadata(BaseModel):
    """可供日志和开发者检查的 Skill 元数据，不包含 Skill 正文。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    version: str
    description: str
    source: str


class RegisteredSkill(BaseModel):
    """Registry 中的 Skill 元数据及其 DeepAgents 虚拟来源。"""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid", frozen=True)

    metadata: SkillMetadata
    source_path: Path
    deepagents_source: str


class SkillRegistry:
    """按稳定名称登记本地 Skill，并按 Agent 清单解析可发现的来源。"""

    def __init__(self, *, skills_root: Path) -> None:
        self._skills_root = skills_root.resolve()
        self._skills: dict[str, RegisteredSkill] = {}
        self._definition_files: dict[str, Path] = {}
        self._source_files: dict[Path, str] = {}

    @classmethod
    def load(cls, definitions_dir: Path, *, skills_root: Path) -> "SkillRegistry":
        """读取目录中的 TOML 元数据，并检查每个来源的 SKILL.md。"""
        if not definitions_dir.is_dir():
            raise SkillDefinitionLoadError(f"Skill 定义目录不存在: {definitions_dir}")

        definition_files = sorted(definitions_dir.glob("*.toml"))
        if not definition_files:
            raise SkillDefinitionLoadError(
                f"Skill 定义目录中没有 TOML 文件: {definitions_dir}"
            )

        registry = cls(skills_root=skills_root)
        for definition_file in definition_files:
            registry._load_definition(definition_file)
        return registry

    def resolve_sources(
        self,
        names: Sequence[str],
        *,
        agent_name: str,
    ) -> list[str]:
        """按 Agent 声明的名称顺序，返回 DeepAgents 可扫描的虚拟目录。"""
        sources: list[str] = []
        selected_names: set[str] = set()
        for name in names:
            if name in selected_names:
                raise SkillDefinitionLoadError(
                    f"Agent {agent_name!r} 重复声明 Skill {name!r}。"
                )
            registered = self._skills.get(name)
            if registered is None:
                available = ", ".join(sorted(self._skills)) or "（没有已登记的 Skill）"
                raise SkillDefinitionLoadError(
                    f"Agent {agent_name!r} 引用了未登记的 Skill {name!r}；"
                    f"已登记 Skill：{available}。"
                )
            sources.append(registered.deepagents_source)
            selected_names.add(name)
        return sources

    def describe(self) -> tuple[SkillMetadata, ...]:
        """返回排序后的目录信息，不包含 SKILL.md 正文。"""
        return tuple(self._skills[name].metadata for name in sorted(self._skills))

    def register_external(
        self,
        *,
        name: str,
        version: str,
        source: str,
        source_path: Path,
    ) -> None:
        """登记已下载到受控缓存目录的远端 Skill。"""
        skill_file = source_path.resolve() / "SKILL.md"
        if not skill_file.is_file():
            raise SkillDefinitionLoadError(f"远端 Skill 缓存缺少 SKILL.md: {skill_file}")
        frontmatter = _read_frontmatter(skill_file)
        if frontmatter.get("name") != name:
            raise SkillDefinitionLoadError(
                f"Skill 名称不一致：对象名 {name!r}，frontmatter 为 {frontmatter.get('name')!r}。"
            )
        description = frontmatter.get("description")
        if not isinstance(description, str) or not description.strip():
            raise SkillDefinitionLoadError(f"Skill {name!r} 必须提供 description。")
        if name in self._skills:
            raise SkillDefinitionLoadError(f"Skill 名称重复：{name!r}。")
        metadata = SkillMetadata(
            name=name,
            version=version,
            description=description.strip(),
            source=source,
        )
        self._skills[name] = RegisteredSkill(
            metadata=metadata,
            source_path=skill_file,
            deepagents_source=f"/skills/{name}/",
        )

    def remove_external(self, name: str) -> None:
        """移除由管理接口登记的 Skill，静态 TOML Skill 不允许被覆盖。"""
        registered = self._skills.get(name)
        if registered is None:
            return
        if registered.metadata.source != "tos":
            raise SkillDefinitionLoadError(f"Skill 名称 {name!r} 已被本地定义占用。")
        self._skills.pop(name, None)

    def _load_definition(self, definition_file: Path) -> None:
        try:
            raw_definition = tomllib.loads(definition_file.read_text(encoding="utf-8"))
            name = raw_definition.get("name")
            source = raw_definition.get("source")
            if not isinstance(name, str) or not isinstance(source, str):
                raise SkillDefinitionLoadError(
                    f"Skill 定义必须提供字符串字段 name 和 source: {definition_file}"
                )

            skill_file, relative_source = self._resolve_source(
                source,
                name=name,
                definition_file=definition_file,
            )
            frontmatter = _read_frontmatter(skill_file)
            if frontmatter.get("name") != name:
                raise SkillDefinitionLoadError(
                    f"Skill 名称不一致: {definition_file} 声明 {name!r}，"
                    f"但 {skill_file} 的 frontmatter 声明 {frontmatter.get('name')!r}。"
                )

            definition = SkillDefinition.model_validate(
                {**raw_definition, "description": frontmatter.get("description")}
            )
        except SkillDefinitionLoadError:
            raise
        except (OSError, tomllib.TOMLDecodeError, ValidationError) as exc:
            raise SkillDefinitionLoadError(
                f"Skill 定义无效: {definition_file}: {exc}"
            ) from exc

        if definition.name in self._skills:
            raise SkillDefinitionLoadError(
                f"Skill 名称重复 {definition.name!r}: "
                f"{self._definition_files[definition.name]} 和 {definition_file}"
            )
        if skill_file in self._source_files:
            raise SkillDefinitionLoadError(
                f"Skill 来源重复 {skill_file}: "
                f"{self._source_files[skill_file]!r} 和 {definition.name!r}。"
            )

        metadata = SkillMetadata(
            name=definition.name,
            version=definition.version,
            description=definition.description,
            source=definition.source,
        )
        self._skills[definition.name] = RegisteredSkill(
            metadata=metadata,
            source_path=skill_file,
            deepagents_source=f"/skills/{relative_source}/",
        )
        self._definition_files[definition.name] = definition_file
        self._source_files[skill_file] = definition.name

    def _resolve_source(
        self,
        source: str,
        *,
        name: str,
        definition_file: Path,
    ) -> tuple[Path, str]:
        relative_path = PurePosixPath(source)
        if relative_path.is_absolute() or any(
            part in {".", ".."} for part in relative_path.parts
        ):
            raise SkillDefinitionLoadError(
                f"Skill {name!r} 的 source 必须是 skills/ 下的相对目录，"
                f"不能包含绝对路径或 '..': {source!r} ({definition_file})。"
            )

        source_path = (self._skills_root / Path(*relative_path.parts)).resolve()
        if not source_path.is_relative_to(self._skills_root):
            raise SkillDefinitionLoadError(
                f"Skill {name!r} 的来源越出了 skills/ 目录: {source_path}。"
            )
        if source_path.name != name:
            raise SkillDefinitionLoadError(
                f"Skill {name!r} 的来源目录名必须同名，当前目录为 {source_path.name!r}: "
                f"{source_path}。"
            )

        skill_file = source_path / "SKILL.md"
        if not skill_file.is_file():
            raise SkillDefinitionLoadError(
                f"Skill {name!r} 的来源没有 SKILL.md: {skill_file}。"
            )
        resolved_skill_file = skill_file.resolve()
        if not resolved_skill_file.is_relative_to(self._skills_root):
            raise SkillDefinitionLoadError(
                f"Skill {name!r} 的 SKILL.md 符号链接越出了 skills/ 目录: "
                f"{resolved_skill_file}。"
            )
        return resolved_skill_file, relative_path.as_posix()


def _read_frontmatter(skill_file: Path) -> dict[str, Any]:
    """读取 SKILL.md 开头的 YAML 元数据，用于与定义清单核对。"""
    try:
        lines = skill_file.read_text(encoding="utf-8").replace("\r\n", "\n").splitlines()
    except OSError as exc:
        raise SkillDefinitionLoadError(f"无法读取 Skill 文件 {skill_file}: {exc}") from exc

    if not lines or lines[0].strip() != "---":
        raise SkillDefinitionLoadError(
            f"Skill 文件必须以 YAML frontmatter 开始（---）: {skill_file}。"
        )
    closing_index = next(
        (index for index, line in enumerate(lines[1:], start=1) if line.strip() == "---"),
        None,
    )
    if closing_index is None:
        raise SkillDefinitionLoadError(
            f"Skill 文件缺少 YAML frontmatter 结束标记（---）: {skill_file}。"
        )

    try:
        frontmatter = yaml.safe_load("\n".join(lines[1:closing_index]))
    except yaml.YAMLError as exc:
        raise SkillDefinitionLoadError(
            f"Skill 文件 frontmatter 不是有效 YAML: {skill_file}: {exc}"
        ) from exc
    if not isinstance(frontmatter, dict):
        raise SkillDefinitionLoadError(
            f"Skill 文件 frontmatter 必须是 YAML 键值对象: {skill_file}。"
        )
    return frontmatter
