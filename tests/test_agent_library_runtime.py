"""通过两个已发布 Agent 验证专属库问答、共享委派及编辑后的隔离边界。"""

import asyncio
import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from test_knowledge_agent_api import CHAT, QUERY, STREAM, stream_events
from test_web_search import ScriptModel, call

from mercury_agent.application.local_data import LocalDataService
from mercury_agent.application.memory import MemoryService
from mercury_agent.core.config import Settings
from mercury_agent.infra import runtime
from mercury_agent.knowledge.config import Identity
from mercury_agent.knowledge.service import KnowledgeService
from mercury_agent.knowledge.vectors import KnowledgeVectors
from mercury_agent.main import create_app


class MemoryProbeModel(ScriptModel):
    prompts: list[str] = []

    def _generate(self, messages, *args, **kwargs):
        self.prompts.append(messages[0].text)
        return super()._generate(messages, *args, **kwargs)


def test_agent_library_chat_stream_and_disable(tmp_path, monkeypatch):
    definitions = tmp_path / "definitions"
    shutil.copytree(Path(__file__).resolve().parents[1] / "agent_definitions", definitions)
    settings = Settings(
        _env_file=None,
        openai_api_key="offline",
        agent_definitions_dir=str(definitions),
    )
    records = LocalDataService(tmp_path / "records.sqlite3")
    asyncio.run(records.initialize())
    actor = Identity("local-user")
    model = MemoryProbeModel(steps=[])
    monkeypatch.setattr(runtime, "_create_chat_model", lambda *args: model)

    async def review(messages):
        payload = json.loads(messages[-1].content)
        if "draft" in payload:
            result = {"action": "supported"}
        else:
            text = payload["sources"][0]["text"]
            claim = {"text": text, "citations": [{"source": 1, "quote": text}]}
            result = {"action": "answer", "claims": [claim]}
        return AIMessage(content=json.dumps(result, ensure_ascii=False))

    kb = KnowledgeService(
        tmp_path / "knowledge.sqlite3",
        Mock(spec=KnowledgeVectors, fingerprint="offline"),
        SimpleNamespace(ainvoke=review),
    )
    kb.db.initialize()
    sdk = Mock()
    sdk.search.return_value = {
        "results": [{"memory": "偏好短答案", "user_id": "local-user", "score": 0.8}]
    }
    memory = MemoryService(sdk, user_id="local-user", app_id="test")

    def client():
        services = runtime.build_application_services(
            settings,
            InMemorySaver(),
            knowledge=kb,
            records=records,
            memory_service=memory,
        )
        return TestClient(create_app(settings, services_override=services))

    path = "/api/v1/agents"
    shared = kb.db.create_base(actor, "共享备案")["id"]
    common = dict(
        model="offline",
        version="1.0.0",
        runtime_type="deepagents",
        system_prompt="核对资料",
        tool_names=[],
        skill_names=[],
        private_knowledge=True,
    )
    delegate = dict(kb_id=shared, description="查询共享规定")
    with client() as c:
        a = c.post(path, json={**common, "name": "sales", "knowledge_delegate": delegate})
        b = c.post(path, json={**common, "name": "support"})
        assert a.status_code == b.status_code == 201, [a.text, b.text]
        sales, support = (kb.db.agent_library(actor, name) for name in ["sales", "support"])
        for library, number in [(sales, "三"), (support, "七"), (shared, "九")]:
            doc = f"月槐备案需要{number}份清单。"
            job = kb.upload(actor, library, f"{number}份.txt", doc.encode())
            assert kb.indexer._claim() == job["id"]
            kb.indexer._process(job["id"])

    with client() as c:
        sales_chat = {"agent_name": "sales", "message": QUERY}
        support_chat = {"agent_name": "support", "message": QUERY}
        for endpoint in [CHAT, STREAM]:
            assert c.post(endpoint, json={**sales_chat, "kb_id": support}).status_code == 422
            assert c.post(endpoint, json={"message": QUERY, "kb_id": sales}).status_code == 403
            assert (
                c.post(
                    endpoint, json=sales_chat, headers={"sec-fetch-site": "cross-site"}
                ).status_code
                == 403
            )
        assert not model.tools_seen
        assert not c.get("/api/v1/conversations").json()["conversations"]
        model.steps.extend(
            [
                call("query_agent_library", question=QUERY),
                call("ask_knowledge_agent", question=QUERY),
                AIMessage(content="核对完毕。"),
            ]
        )
        turn = c.post(CHAT, json=sales_chat).json()
        assert model.tools_seen[0] == {"query_agent_library", "ask_knowledge_agent"}
        assert all(s in turn["answer"] for s in ["三份.txt", "九份.txt", "需要三份", "需要九份"])
        assert "七份" not in turn["answer"]

        model.steps.extend(
            [call("query_agent_library", question=QUERY), AIMessage(content="完成。")]
        )
        events = stream_events(c.post(STREAM, json=support_chat))
        assert model.tools_seen[-1] == {"query_agent_library"}
        assert [e["data"]["tool_name"] for e in events if e["type"] == "tool_started"] == [
            "query_agent_library"
        ]
        assert events[-1]["type"] == "turn_finished"
        answer = events[-1]["data"]["answer"]
        assert "需要七份" in answer and "七份.txt" in answer and "三份" not in answer
        assert "偏好短答案" in model.prompts[-1]
        sdk.search.assert_called()
        sdk.add.assert_not_called()
        assert any(e["type"] == "memory_retrieved" for e in events)

        original = a.json()
        edit = {
            k: original[k]
            for k in (
                "model",
                "system_prompt",
                "tool_names",
                "approval_required_tools",
                "skill_names",
                "private_agents",
                "knowledge_delegate",
            )
        }
        saved = c.put(
            f"{path}/sales", json={**edit, "original": original, "private_knowledge": False}
        )
        assert saved.status_code == 200, saved.text
        model.steps.append(AIMessage(content="已停用专属库。"))
        after = c.post(CHAT, json={**sales_chat, "thread_id": turn["thread_id"]})
        assert after.status_code == 200, after.text
        assert model.tools_seen[-1] == {"ask_knowledge_agent"}
        assert "三份" not in after.json()["answer"]
