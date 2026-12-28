"""从本地 TOML 文件发现并校验 Agent 定义。"""

import json
import os
import tomllib
from pathlib import Path
from tempfile import NamedTemporaryFile

from pydantic import ValidationError

from mercury_agent.agent_definitions.models import DEFAULT_AGENT_NAME, AgentDefinition


class AgentDefinitionLoadError(RuntimeError):
    """本地 Agent 定义缺失、格式错误或名称冲突。"""


def _read_definition(path: Path) -> AgentDefinition:
    definition = AgentDefinition.model_validate(tomllib.loads(path.read_text("utf-8")))
    if definition.name in {"knowledge-agent", "web-search-agent"}:
        definition = definition.model_copy(update={"memory_mode": "off"})
    # 旧 TOML 没有子级审批字段。读取时按原规则生成快照，保存后不再跟随父级。
    # 显式的空列表表示子级无需审批，不能被旧规则覆盖。
    children = []
    for child in definition.private_agents:
        if "approval_required_tools" not in child.model_fields_set:
            approvals = [n for n in child.tool_names if n in definition.approval_required_tools]
            child = child.model_copy(update={"approval_required_tools": approvals})
        children.append(child)
    return definition.model_copy(update={"private_agents": children})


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
            definition = _read_definition(definition_file)
        except (OSError, tomllib.TOMLDecodeError, ValidationError) as exc:
            raise AgentDefinitionLoadError(f"Agent 定义无效: {definition_file}: {exc}") from exc

        if definition.name in definitions:
            raise AgentDefinitionLoadError(
                f"Agent 名称重复 {definition.name!r}: "
                f"{files_by_name[definition.name]} 和 {definition_file}"
            )
        override = directory / "overrides" / f"{definition.name}.toml"
        if override.exists():
            try:
                saved = _read_definition(override)
            except (OSError, ValueError) as exc:
                raise AgentDefinitionLoadError(f"无法加载已编辑的配置: {override}") from exc
            if saved.name != definition.name or saved.runtime_type != definition.runtime_type:
                raise AgentDefinitionLoadError(f"Agent 编辑配置与原定义不匹配: {override}")
            # 旧版覆盖文件没有创建人。覆盖配置不允许转移原声明的所有权。
            if definition.owner_id is not None:
                if saved.owner_id not in (None, definition.owner_id):
                    raise AgentDefinitionLoadError(f"Agent 编辑配置与原创建人不匹配: {override}")
                saved = saved.model_copy(update={"owner_id": definition.owner_id})
            # 历史内置模板被修改后会变成 managed，仍以初始 TOML 的共享属性为准。
            if definition.owner_id is None and saved.owner_id is None:
                saved = saved.model_copy(
                    update={"shared": definition.shared or not definition.managed}
                )
            definition = saved
        definitions[definition.name] = definition
        files_by_name[definition.name] = definition_file

    if DEFAULT_AGENT_NAME not in definitions and "web-search-agent" not in definitions:
        raise AgentDefinitionLoadError(
            f"Agent 定义中必须包含 web-search-agent 或 {DEFAULT_AGENT_NAME!r}: {directory}"
        )

    return definitions


def publish_definition(directory: Path, definition: AgentDefinition) -> None:
    """完整写好并验证 TOML，再原子发布。重名时保留原定义。"""
    fields = definition.model_dump(exclude_none=True)
    delegate = fields.pop("knowledge_delegate", None)
    children = fields.pop("private_agents")
    lines = [f"{key} = {json.dumps(value, ensure_ascii=False)}" for key, value in fields.items()]
    if delegate:
        lines.append("[knowledge_delegate]")
        lines.extend(
            f"{key} = {json.dumps(value, ensure_ascii=False)}" for key, value in delegate.items()
        )
    for child in children:
        lines.append("[[private_agents]]")
        lines.extend(f"{k} = {json.dumps(v, ensure_ascii=False)}" for k, v in child.items())
    content = "\n".join(lines) + "\n"
    AgentDefinition.model_validate(tomllib.loads(content))
    if definition.edit_revision:
        directory = directory / "overrides"
        directory.mkdir(exist_ok=True)
    target = directory / f"{definition.name}.toml"
    with NamedTemporaryFile(dir=directory, mode="w", encoding="utf-8", delete=False) as staged:
        try:
            staged.write(content)
            staged.flush()
            os.fsync(staged.fileno())
            if definition.edit_revision:
                os.replace(staged.name, target)
            else:
                os.link(staged.name, target)
        finally:
            Path(staged.name).unlink(missing_ok=True)
