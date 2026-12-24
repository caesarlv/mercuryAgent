"""把一个 Agent 绑定的 SKILL.md 映射为只读的 DeepAgents 虚拟目录。"""

from collections.abc import Sequence
from pathlib import Path, PurePosixPath

from deepagents.backends import StateBackend
from deepagents.backends.protocol import (
    DeleteResult,
    EditResult,
    FileUploadResponse,
    WriteResult,
)
from deepagents.backends.utils import create_file_data

from mercury_agent.agent_definitions.loader import AgentDefinitionLoadError


class SkillFiles(StateBackend):
    """复用 StateBackend 的目录、读取、搜索逻辑，数据源仅为运行时的只读快照。"""

    def __init__(self, skills_root: Path, sources: Sequence[str]) -> None:
        super().__init__()
        root = skills_root.resolve()
        self._files = {}
        parents = set()
        for source in sources:
            # Registry 给的是目录名，例如 /skills/feishu-cli/。CompositeBackend
            # 先去掉 /skills 前缀，故目录中的文件在本后端的键为 /feishu-cli/SKILL.md。
            directory = PurePosixPath(source)
            if directory.parent == directory or not directory.is_relative_to("/skills"):
                raise AgentDefinitionLoadError(f"Skill 目录无效：{source}")
            relative = directory.relative_to("/skills")
            if not relative.parts or ".." in relative.parts:
                raise AgentDefinitionLoadError(f"Skill 目录无效：{source}")
            path = root / relative / "SKILL.md"
            if path.resolve() != path or not path.is_file():
                raise AgentDefinitionLoadError(f"Skill 文件缺失或包含符号链接：{source}SKILL.md")
            self._files[f"/{relative}/SKILL.md"] = create_file_data(
                path.read_text(encoding="utf-8")
            )
            # DeepAgents 对每个来源扫描下一级目录，不能直接传入 SKILL.md 所在目录。
            parents.add(f"{directory.parent}/")
        self.sources = sorted(parents)

    def _read_files(self) -> dict:
        # 与普通工作区隔离。即使同名文件出现在对话 checkpoint，也不会被当作 Skill。
        return self._files

    def write(self, file_path, content):
        return WriteResult(error="Skill 文件只读")

    def edit(self, file_path, old_string, new_string, replace_all=False):
        return EditResult(error="Skill 文件只读")

    def delete(self, file_path):
        return DeleteResult(error="Skill 文件只读")

    def upload_files(self, files):
        return [FileUploadResponse(path=path, error="permission_denied") for path, _ in files]
