"""使用真实 Mem0 2.2 的装配路径，隔离方舟、OpenAI 兼容服务和 Milvus 网络调用。"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from mercury_agent.core.config import Settings
from mercury_agent.infra.memory import create_mem0_client


@pytest.mark.parametrize("model", ["deepseek-v4-pro", "deepseek-v4-flash", "example-model"])
def test_mem0_extraction_and_embedding_roles(monkeypatch, tmp_path, model):
    monkeypatch.setenv("MEM0_DIR", str(tmp_path))
    monkeypatch.setenv("MEM0_TELEMETRY", "false")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    from mem0.configs.prompts import ADDITIVE_EXTRACTION_PROMPT
    from mem0.vector_stores import milvus
    from openai.resources.chat.completions import Completions

    fields = [{"name": "text", "params": {"enable_analyzer": "true"}}, {"name": "sparse"}]
    rpc = Mock()
    rpc.has_collection.return_value = True
    rpc.describe_collection.return_value = {"fields": fields}
    rpc.run_analyzer.return_value = [["用户", "喜欢", "苹果"]]
    rpc.search.return_value = [[]]
    monkeypatch.setattr(milvus, "MilvusClient", Mock(return_value=rpc))
    monkeypatch.setattr("mem0.utils.spacy_models.get_nlp_lemma", lambda: None)
    monkeypatch.setattr("mem0.utils.spacy_models.get_nlp_full", lambda: None)
    ark = Mock()
    embed = ark.return_value.multimodal_embeddings.create
    embed.return_value = {"data": {"embedding": [0.1, 0.9]}}
    monkeypatch.setattr("volcenginesdkarkruntime.Ark", ark)
    # SDK 的原生输出可含归属、关联和多个主题。只有安全的用户事实能进入向量化。
    output = """{"memory":[
        {"id":"0","text":"用户喜欢苹果","attributed_to":"user","linked_memory_ids":[]},
        {"id":"1","text":"助手推荐了梨","attributed_to":"assistant"},
        {"id":"2","text":"用户的密码是示例","attributed_to":"user"}
    ]}"""
    reply = SimpleNamespace(message=SimpleNamespace(content=output))
    chat = Mock(return_value=SimpleNamespace(choices=[reply]))
    monkeypatch.setattr(Completions, "create", chat)
    settings = Settings(
        _env_file=None,
        memory_runtime_dir=str(tmp_path),
        memory_history_db_path=str(tmp_path / "test.db"),
        memory_milvus_uri="http://example.invalid:19530",
        memory_llm_model=model,
        memory_extraction_timeout_seconds=17,
        memory_recall_timeout=2,
        openai_base_url="https://example.invalid/v1",
        openai_api_key="fake",
        ark_api_key="fake",
        memory_embedding_dimensions=2,
    )
    with create_mem0_client(settings) as sdk:
        assert sdk.vector_store.chinese_bm25
        assert sdk.llm.llm.client.max_retries == 0 and sdk.llm.llm.client.timeout == 17
        assert ark.call_args.kwargs["max_retries"] == 0
        (fact,) = sdk.add("我喜欢苹果", user_id="test-user", infer=True)["results"]
        assert fact["memory"] == "用户喜欢苹果"
        chat.assert_called_once()
        system, user = chat.call_args.kwargs["messages"]
        assert system == {"role": "system", "content": ADDITIVE_EXTRACTION_PROMPT}
        assert user["role"] == "user" and "我喜欢苹果" in user["content"]
        assert "## Custom Instructions" not in user["content"]
        assert chat.call_args.kwargs["model"] == model
        extra = chat.call_args.kwargs.get("extra_body")
        assert extra == (None if model == "example-model" else {"thinking": {"type": "disabled"}})
        (written,) = rpc.insert.call_args.kwargs["data"]
        assert written["text"] == "用户 喜欢 苹果"
        assert written["metadata"]["data"] == fact["memory"]
        rpc.get.return_value = [written]
        sdk.update(fact["id"], text="用户喜欢梨")
        sdk.search("喜欢什么", filters={"user_id": "test-user"})
        sdk.add("用户想学法语", infer=False, user_id="test-user")
        chat.assert_called_once()

    # 原生推理先查近邻，再批量写入。更新与手动添加也要使用文档指令。
    requests = [call.kwargs for call in embed.call_args_list]
    assert [r["timeout"] for r in requests] == [2, 30, 30, 2, 30]
    assert ["检索相关" in r["instructions"] for r in requests] == [True, False, False, True, False]
    assert [r["input"][0]["text"] for r in requests[1:]] == [
        "用户喜欢苹果",
        "用户喜欢梨",
        "喜欢什么",
        "用户想学法语",
    ]
