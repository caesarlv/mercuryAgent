"""从本地 TOML 文件发现并校验 Agent 定义。"""

import tomllib
from pathlib import Path

from pydantic import ValidationError

from mercury_agent.agent_definitions.models import DEFAULT_AGENT_NAME, AgentDefinition


class AgentDefinitionLoadError(RuntimeError):
    """本地 Agent 定义缺失、格式错误或名称冲突。"""


def load_agent_definitions(directory: Path) -> dict[str, AgentDefinition]:
    """加载目录下的 TOML 定义，返回按 Agent 名称索引的映射。"""
    if not directory.is_dir():
        raise AgentDefinitionLoadError(f"Agent 定义目录不存在: {directory}")

    definition_files = sorted(directory.glob("*.toml"))
    if not definition_files:
        raise AgentDefinitionLoadError(f"Agent 定义目录中没有 TOML 文件: {directory}")

    definitions: dict[str, AgentDefinition] = {}
    files_by_name: dict[str, Path] = {}
    for definition_file in definition_files:
        try:
            raw_definition = tomllib.loads(definition_file.read_text(encoding="utf-8"))
            definition = AgentDefinition.model_validate(raw_definition)
        except (OSError, tomllib.TOMLDecodeError, ValidationError) as exc:
            raise AgentDefinitionLoadError(
                f"Agent 定义无效: {definition_file}: {exc}"
            ) from exc

        if definition.name in definitions:
            raise AgentDefinitionLoadError(
                f"Agent 名称重复 {definition.name!r}: "
                f"{files_by_name[definition.name]} 和 {definition_file}"
            )
        definitions[definition.name] = definition
        files_by_name[definition.name] = definition_file

    if DEFAULT_AGENT_NAME not in definitions:
        raise AgentDefinitionLoadError(
            f"Agent 定义中必须包含默认 Agent {DEFAULT_AGENT_NAME!r}: {directory}"
        )

    return definitions
