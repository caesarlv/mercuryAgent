"""真实 DeepAgents 图的 Skill 发现、隔离和同线程刷新，模型仅记录收到的消息。"""

from pathlib import Path

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver

from mercury_agent.agent_definitions import AgentDefinition
from mercury_agent.agent_definitions.loader import AgentDefinitionLoadError
from mercury_agent.infra.middleware.skill_files import SkillFiles
from mercury_agent.infra.runtime_factories import DeepAgentsRuntimeFactory


def _create_skill(root: Path, name: str, description: str) -> Path:
    folder = root / name
    folder.mkdir(exist_ok=True)
    path = folder / "SKILL.md"
    path.write_text(
        f"---\nname: {name}\ndescription: {description}\n---\n\n正文：{name}", encoding="utf-8"
    )
    return path


def test_virtual_files_are_read_only_and_never_return_unbound_siblings(tmp_path):
    source = _create_skill(tmp_path, "guide-a", "第一份手册")
    _create_skill(tmp_path, "guide-b", "另一份手册")
    files = SkillFiles(tmp_path, ["/skills/guide-a/"])
    assert files.sources == ["/skills/"]
    assert [entry["path"] for entry in files.ls("/").entries] == ["/guide-a/"]
    assert [entry["path"] for entry in files.glob("*.md").matches] == ["/guide-a/SKILL.md"]
    assert not files.grep("另一份手册").matches
    allowed, blocked = "/guide-a/SKILL.md", "/guide-b/SKILL.md"
    assert files.read(blocked).error and files.read("/guide-a/../guide-b/SKILL.md").error
    assert files.write(allowed, "覆盖").error
    assert files.edit(allowed, "guide-a", "guide-b").error
    assert files.delete("/guide-a/").error
    assert files.upload_files([(allowed, b"modified")])[0].error
    first, second = files.download_files([allowed, blocked])
    assert first.content == source.read_bytes() and second.error
    assert not SkillFiles(tmp_path, []).ls("/").entries


def test_skill_mount_does_not_follow_symlinks(tmp_path):
    _create_skill(tmp_path, "guide-a", "手册")
    (tmp_path / "guide-b").symlink_to(tmp_path / "guide-a", target_is_directory=True)
    for source in ("/skills/guide-b/", "/skills/../guide-a/", "/outside/guide-a/"):
        with pytest.raises(AgentDefinitionLoadError):
            SkillFiles(tmp_path, [source])


async def test_only_bound_metadata_in_prompt_after_runtime_refresh_in_same_thread(tmp_path):
    _create_skill(tmp_path, "guide-a", "第一份手册")
    _create_skill(tmp_path, "guide-b", "第二份手册")
    prompts = []
    denied = []

    class Model(BaseChatModel):
        @property
        def _llm_type(self):
            return "offline"

        def bind_tools(self, tools, **kwargs):
            assert [t.name for t in tools] == ["read_file"]
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            prompts.append(next(m.text for m in messages if isinstance(m, SystemMessage)))
            if len(prompts) == 1:
                # 即使模型猜到其他 Skill 的名称，工具也要在读取前拒绝。
                answer = AIMessage(
                    "",
                    tool_calls=[
                        {
                            "id": "unbound",
                            "name": "read_file",
                            "args": {"file_path": "/skills/guide-b/SKILL.md"},
                        }
                    ],
                )
            else:
                if isinstance(messages[-1], ToolMessage):
                    denied.append(messages[-1])
                answer = AIMessage("已完成")
            return ChatResult(generations=[ChatGeneration(message=answer)])

    checkpoint = InMemorySaver()
    config = {"configurable": {"thread_id": "existing"}}
    for name in ("guide-a", "guide-b"):
        definition = AgentDefinition(
            name="demo",
            version="1",
            model="offline",
            runtime_type="deepagents",
            managed=True,
            system_prompt="原始系统提示",
            tool_names=[],
            skill_names=[name],
        )
        runtime = DeepAgentsRuntimeFactory().create(
            definition=definition,
            model=Model(),
            tools=[],
            skill_sources=[f"/skills/{name}/"],
            approval_required_tools=[],
            checkpointer=checkpoint,
            skills_root=tmp_path,
        )
        await runtime.ainvoke(
            {"messages": [HumanMessage("读手册")]},
            config=config,
            context={"memory_context": "仅本轮记忆"},
        )
        state = await runtime.aget_state(config)
        assert [m["name"] for m in state.values["skills_metadata"]] == [name]
        assert "原始系统提示" in prompts[-1] and "仅本轮记忆" in prompts[-1]
        assert f"/skills/{name}/SKILL.md" in prompts[-1]
        assert "正文：" not in prompts[-1]
    assert len(denied) == 1 and denied[0].status == "error"
    assert "未获授权" in denied[0].text
    assert "第一份手册" in prompts[0] and "第二份手册" not in prompts[0]
    assert "第二份手册" in prompts[-1] and "第一份手册" not in prompts[-1]
