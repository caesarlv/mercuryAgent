"""本机隔离冒烟测试。运行 .venv/bin/python eval/memory/check_mem0_milvus.py。

只使用临时 Milvus 集合、临时 SQLite、虚构对话和固定的模型输出。
验证上下文传递、去重、中文 BM25 及删除。此脚本不评价模型的语义理解能力。
"""

import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

URI = "http://127.0.0.1:19530"


def build(root, name):
    from langchain_core.embeddings import Embeddings
    from langchain_core.language_models.fake_chat_models import FakeListChatModel
    from mem0 import Memory

    class RecordingModel(FakeListChatModel):
        prompts: list[str] = []

        def _call(self, messages, **kwargs):
            self.prompts.append(messages[-1].content)
            return super()._call(messages, **kwargs)

    class EqualEmbeddings(Embeddings):
        # 所有余弦相似度相同、L2 距离相同，排序差异只能来自 BM25。
        def embed_query(self, text):
            return [1.0, 0.0, 0.0, 0.0]

        def embed_documents(self, texts):
            return [self.embed_query(text) for text in texts]

    model = RecordingModel(
        responses=[
            '{"memory":[{"text":"用户喜欢吃苹果"}]}',
            '{"memory":[{"text":"用户喜欢吃梨"},{"text":"用户喜欢吃梨"}]}',
        ]
    )
    return Memory.from_config(
        {
            "llm": {"provider": "langchain", "config": {"model": model}},
            "embedder": {"provider": "langchain", "config": {"model": EqualEmbeddings()}},
            "vector_store": {
                "provider": "milvus",
                "config": {"url": URI, "collection_name": name, "embedding_model_dims": 4},
            },
            "history_db_path": str(root / "history.db"),
        }
    )


def wait_for_ids(memory, filters, expected):
    """等到 SDK 默认一致性级别也能看见写入或删除的结果。"""
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        records = memory.get_all(filters=filters)["results"]
        if {record["id"] for record in records} == expected:
            return
        time.sleep(0.2)
    raise TimeoutError("等待本机 Milvus 写入或删除可见超时")


def verify(memory):
    from mercury_agent.infra.memory_milvus import configure_memory_store

    if not configure_memory_store(memory):
        raise RuntimeError("临时集合未启用中文全文检索")
    owner = {"user_id": "example-a", "run_id": "thread-1"}
    (apple,) = memory.add("我喜欢吃苹果", infer=True, **owner)["results"]
    (pear,) = memory.add("还有梨", infer=True, **owner)["results"]
    prompt = memory.llm.langchain_model.prompts[1]
    assert "我喜欢吃苹果" in prompt.partition("## Last k Messages")[2].split("##")[0]
    assert "还有梨" in prompt.partition("## New Messages")[2].split("##")[0]
    print("第二轮提取提示中同时存在前文和新句，重复提取的梨仅新增一次。")

    other = {"user_id": "example-b", "run_id": "thread-1"}
    (foreign,) = memory.add("用户喜欢吃苹果", infer=False, **other)["results"]
    wait_for_ids(memory, owner, {apple["id"], pear["id"]})
    wait_for_ids(memory, other, {foreign["id"]})
    assert memory.get(apple["id"])["memory"] == "用户喜欢吃苹果"
    assert memory.get(apple["id"])["metadata"]["mercury_bm25"] == "zh-v1"
    query = "我喜欢吃苹果吗"
    hits = memory.vector_store.keyword_search(query, filters=owner)
    assert hits and [h.id for h in hits] == [apple["id"], pear["id"]]
    assert hits[0].score > hits[1].score > 0
    results = memory.search(query, filters=owner, explain=True)["results"]
    assert [r["id"] for r in results] == [apple["id"], pear["id"]]
    scores = [r["score_details"] for r in results]
    assert scores[0]["semantic_score"] == scores[1]["semantic_score"]
    assert scores[0]["bm25_score"] > scores[1]["bm25_score"] > 0
    assert results[0]["score"] > results[1]["score"]
    print(f"中文 BM25 原始分 苹果 {hits[0].score:.4f}、梨 {hits[1].score:.4f}。")
    print("稠密分相同，Mem0 融合后苹果排在首位，未出现其他账号的记录。")

    memory.delete(apple["id"])
    wait_for_ids(memory, owner, {pear["id"]})
    remaining = memory.search(query, filters=owner)["results"]
    assert [r["id"] for r in remaining] == [pear["id"]]
    assert {h["event"] for h in memory.history(apple["id"])} == {"ADD", "DELETE"}
    assert memory.get(foreign["id"])["user_id"] == other["user_id"]
    print("删除后仅召回梨，历史仍有新增和删除两项操作，另一账号未受影响。")


def run(root):
    # 在导入 SDK 前指定所有本地文件目录，避免加载项目 .env 或启用外部日志。
    os.environ.update(
        MEM0_DIR=str(root),
        MEM0_TELEMETRY="false",
        PYTHON_DOTENV_DISABLED="1",
        LANGCHAIN_TRACING_V2="false",
        LANGSMITH_TRACING="false",
    )
    from pymilvus import MilvusClient

    client = MilvusClient(uri=URI, timeout=5)
    name = "mercury_smoke_" + uuid4().hex
    names = (name, name + "_entities")
    try:
        if any(client.has_collection(n) for n in names):
            raise RuntimeError("临时名称冲突，停止测试")
        try:
            # 避免可选的 spaCy 组件下载模型，确保仅访问本机 Milvus。
            with (
                patch("mem0.utils.spacy_models.get_nlp_lemma", return_value=None),
                patch("mem0.utils.spacy_models.get_nlp_full", return_value=None),
                build(root, name) as memory,
            ):
                verify(memory)
        finally:
            for n in names:
                if client.has_collection(n):
                    client.drop_collection(n)
                    assert not client.has_collection(n)
            print("已清理本次随机命名的测试集合。")
    finally:
        client.close()


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        run(Path(directory))
