"""检查两种运行时实际提交给模型的提示和工具反馈，不把模拟答案当成模型行为验证。"""

import json

import pytest
from langchain_core.messages import AIMessage
from test_memory_evolution import U, make_state
from test_memory_tools import call, chat, graph


@pytest.mark.parametrize("engine", ["deepagents", "react"])
@pytest.mark.parametrize("stream", [False, True])
async def test_recall_and_empty_search_do_not_solicit_writes(tmp_path, engine, stream):
    state = await make_state(tmp_path)
    await state.db.set_profile(U, {"工作": "我和小周负责同一项目"}, source="manual")
    steps = [
        AIMessage("了解。"),
        call("memory_search", query="不存在的代号"),
        AIMessage("可能在做星河项目。"),
    ]
    with graph(state, steps, engine) as (client, model):
        first = chat(client, "小周正在做星河项目")
        second = chat(client, "我最近在做什么？", first["thread_id"], stream)
        for history in model.history[-2:]:
            prompt = history[0]
            assert "我和小周负责同一项目" in prompt
            assert "不主动询问是否保存" in prompt
            assert "不邀请补录资料" in prompt
            assert "可查询和新增" in prompt
            assert "可查询、新增、更新和删除" not in prompt
        feedback = json.loads(model.seen[-1])
        assert feedback["results"] == []
        assert "memory_add" not in feedback["hint"]
        assert "保存" not in feedback["hint"]
        assert "不代表用户从未说过" in feedback["hint"]
        assert not second.get("approval") and not second.get("memory_event")


@pytest.mark.parametrize("mode", ["read", "write", "read_write", "off"])
async def test_no_recall_keeps_conversation_policy_and_respects_mode(tmp_path, mode):
    state = await make_state(tmp_path)
    with graph(state, [AIMessage("你好")], mode=mode) as (client, model):
        chat(client, "你好")
        prompt = model.history[0][0]
        assert "<user_memories>" not in prompt
        assert "不主动询问是否保存" in prompt
        # 完全禁用记忆且没有其他工具时，模型无需调用 bind_tools。
        available = set().union(*model.tools_seen)
        assert ("memory_add" in prompt) == ("memory_add" in available)
        assert ("memory_search" in prompt) == ("memory_search" in available)
