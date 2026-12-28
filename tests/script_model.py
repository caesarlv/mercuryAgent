"""离线测试共用的脚本模型与工具调用构造。"""

from uuid import uuid4

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult


def call(name, **args):
    return AIMessage(
        content="不应对外输出的草稿",
        tool_calls=[{"name": name, "args": args, "id": str(uuid4()), "type": "tool_call"}],
    )


class ScriptModel(BaseChatModel):
    steps: list[AIMessage]
    seen: list[str] = []
    system_prompts: list[str] = []
    tools_seen: list[set[str]] = []

    @property
    def _llm_type(self):
        return "script"

    def bind_tools(self, tools, **kwargs):
        self.tools_seen.append({tool.name for tool in tools})
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(messages[-1].text)
        self.system_prompts.append(messages[0].text)
        return ChatResult(generations=[ChatGeneration(message=self.steps.pop(0))])
