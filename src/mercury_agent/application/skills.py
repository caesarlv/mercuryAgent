"""Skill 上传、下载、绑定和缓存用例。"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path

from mercury_agent.agent_definitions.loader import AgentDefinitionLoadError
from mercury_agent.agent_definitions.models import AgentDefinition
from mercury_agent.application.local_data import LocalDataService
from mercury_agent.application.services import AgentService
from mercury_agent.core.errors import (
    ResourceNotFoundError,
    SkillValidationError,
)
from mercury_agent.infra.tos import TosSkillStorage
from mercury_agent.skill_definitions.registry import (
    SkillDefinitionLoadError,
    SkillRegistry,
    _read_frontmatter,
)

_SKILL_NAME = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_MAX_SKILL_BYTES = 64 * 1024


class SkillManagementService:
    """把 TOS 对象、SQLite 元数据、Skill Registry 和 Agent Runtime 串起来。"""

    def __init__(
        self,
        *,
        records: LocalDataService,
        storage: TosSkillStorage,
        registry: SkillRegistry,
        cache_root: Path,
        agents: AgentService,
        tenant: str = "",
    ) -> None:
        self._records = records
        self._storage = storage
        self._registry = registry
        self._cache_root = cache_root
        self._agents = agents
        self.upload_lock = asyncio.Lock()
        self.prefix = f"tenants/{tenant}/" if tenant else ""

    @staticmethod
    def validate_document(name: str, content: bytes) -> tuple[str, str]:
        if len(name) > 63 or not _SKILL_NAME.fullmatch(name):
            raise SkillValidationError("skill_name_invalid")
        if not content or len(content) > _MAX_SKILL_BYTES:
            raise SkillValidationError("skill_file_size_invalid")
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise SkillValidationError("skill_file_must_be_utf8") from exc
        from tempfile import NamedTemporaryFile

        try:
            with NamedTemporaryFile("w", encoding="utf-8", suffix=".md") as temporary:
                temporary.write(text)
                temporary.flush()
                frontmatter = _read_frontmatter(Path(temporary.name))
        except Exception as exc:
            if isinstance(exc, SkillValidationError):
                raise
            raise SkillValidationError("skill_frontmatter_invalid") from exc
        if frontmatter.get("name") != name:
            raise SkillValidationError("skill_frontmatter_name_mismatch")
        description = frontmatter.get("description")
        if not isinstance(description, str) or not description.strip():
            raise SkillValidationError("skill_description_required")
        return text, description.strip()

    def require_visible(self, names, user_id=None):
        """托管内容必须来自当前可见 Agent。阻止靠猜测名称挂载不可见的托管文件。"""
        if not names:
            return
        managed = {s.name for s in self._registry.describe() if s.source == "tos"}
        requested = set(names) & managed
        if not requested:
            return
        for agent in self._agents.describe_agents(user_id):
            requested.difference_update(agent.skill_names)
            for child in agent.private_agents:
                requested.difference_update(child.skill_names)
        if requested:
            raise SkillValidationError("agent_skill_binding_invalid", "该技能不可用。")

    async def list(self) -> list[dict[str, object]]:
        skills = []
        binding_map = {
            d.name: set(d.skill_names).union(*(child.skill_names for child in d.private_agents))
            for d in self._agents.describe_agents()
        }
        for item in self._registry.describe():
            if item.source == "tos" and not any(
                item.name in names for names in binding_map.values()
            ):
                continue
            skills.append(
                {
                    **item.model_dump(),
                    "managed": item.source == "tos",
                    "bound_agents": [
                        agent for agent, names in binding_map.items() if item.name in names
                    ],
                }
            )
        return skills

    async def upload(self, *, name: str, version: str, content: bytes) -> dict[str, object]:
        text, description = self.validate_document(name, content)
        if not version.strip() or len(version.strip()) > 32:
            raise SkillValidationError("skill_version_invalid")
        current = {item.name: item for item in self._registry.describe()}.get(name)
        if current and current.source != "tos":
            raise SkillValidationError("skill_name_conflicts_with_local_definition")

        object_key = self.prefix + f"skills/{name}/SKILL.md"
        await self._storage.upload(object_key, content)
        skill_directory = self._cache_root / name
        skill_directory.mkdir(parents=True, exist_ok=True)
        temporary_file = skill_directory / ".SKILL.md.uploading"
        await asyncio.to_thread(temporary_file.write_text, text, encoding="utf-8")
        await asyncio.to_thread(temporary_file.replace, skill_directory / "SKILL.md")
        row = await self._records.upsert_managed_skill(
            name=name,
            version=version.strip(),
            description=description,
            object_key=object_key,
        )

        self._registry.remove_external(name)
        self._registry.register_external(
            name=name,
            version=row["version"],
            source="tos",
            source_path=skill_directory,
        )
        self._agents.refresh_agent_skill(name)
        return {
            "name": name,
            "version": row["version"],
            "description": description,
            "source": "tos",
            "object_key": object_key,
        }

    async def download(self, name: str) -> tuple[str, bytes]:
        row = await self._records.get_managed_skill(name)
        content = await self._storage.download(row["object_key"])
        return f"{name}-SKILL.md", content

    async def bind(
        self, agent_name: str, skill_names: list[str], *, expected_revision: int
    ) -> AgentDefinition:
        try:
            self._registry.resolve_sources(skill_names, agent_name=agent_name)
            return self._agents.reconfigure_agent_skills(
                agent_name, skill_names, expected_revision=expected_revision
            )
        except (SkillDefinitionLoadError, AgentDefinitionLoadError) as exc:
            raise SkillValidationError("agent_skill_binding_invalid", str(exc)) from exc


async def prepare_managed_skills(
    *,
    records: LocalDataService,
    storage: TosSkillStorage,
    cache_root: Path,
    registry: SkillRegistry,
) -> None:
    """从 TOS 更新本地只读缓存，再把数据库中的远端 Skill 登记到 Registry。"""
    for row in await records.list_managed_skills():
        directory = cache_root / row["name"]
        skill_file = directory / "SKILL.md"
        if storage.configured:
            try:
                content = await storage.download(row["object_key"])
                directory.mkdir(parents=True, exist_ok=True)
                temp_file = directory / ".SKILL.md.downloading"
                await asyncio.to_thread(temp_file.write_bytes, content)
                await asyncio.to_thread(temp_file.replace, skill_file)
            except Exception:
                if not skill_file.is_file():
                    raise
        if not skill_file.is_file():
            raise ResourceNotFoundError("managed_skill_cache_missing")
        registry.register_external(
            name=row["name"],
            version=row["version"],
            source="tos",
            source_path=directory,
        )
