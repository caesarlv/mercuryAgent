"""用临时 SQLite 验证弱偏好建议的证据、隔离、撤回与拒绝。"""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from mercury_agent.application import memory_suggestions as suggestions
from mercury_agent.application.local_data import LocalDataService
from mercury_agent.application.memory_store import MemoryStore, candidates
from mercury_agent.application.memory_worker import MemoryWorker, SessionFact
from mercury_agent.core.errors import ResourceConflictError

USER, AGENT = "local-user", "agent-common"
TOPIC, TEXT = "编程讲解", "讲解 Python 时对照 Java"


@pytest.fixture
async def store(tmp_path):
    records = LocalDataService(tmp_path / "temporary.sqlite3")
    await records.initialize()
    return MemoryStore(records)


async def signal(
    store, thread, *, user=USER, scope="user", target="", topic=TOPIC, text=TEXT, single=False
):
    msg = str(uuid4())
    await store.records.get_or_create_for_chat(
        user_id=user,
        conversation_id=thread,
        agent_name=AGENT,
        message=text,
        message_id=msg,
        session_review=not single,
    )
    await store.records.save_assistant_message(
        user_id=user, conversation_id=thread, content="已完成"
    )
    with store.records._connection() as db:
        seq = db.execute("SELECT seq FROM memory_inputs WHERE message_id=?", (msg,)).fetchone()[0]
        return suggestions.propose(
            db,
            {"thread": thread, "agent": AGENT, "user_id": user},
            {"scope": scope, "target": target, "single": single},
            SessionFact(
                topic=topic,
                text=text,
                action="suggest",
                evidence=text,
                anchor=text[:2],
                confidence=0.9,
                importance=0.5,
            ),
            [[msg, 0, len(text), seq]],
        )


def pending(db):
    return db.execute(
        "SELECT * FROM memory_cards WHERE source='suggestion' AND state='pending'"
    ).fetchall()


async def test_three_independent_sessions_required_and_no_automatic_activation(store):
    for name in ("one", "one", "one", "two"):
        assert not await signal(store, name)
    assert await signal(store, "three", text=TEXT + "。")
    assert not await signal(store, "four")
    with store.records._connection() as db:
        [card] = pending(db)
        assert card["kind"] == "preference" and card["topic"] == TOPIC
        assert suggestions.valid(db, card)
        assert not candidates(db, USER, AGENT)
        assert not db.execute("SELECT 1 FROM user_profile").fetchone()
        assert db.execute("SELECT count(*) FROM memory_sources").fetchone()[0] == 3
    await store.review(USER, card["id"], "approve")
    with store.records._connection() as db:
        assert [c["id"] for c in candidates(db, USER, AGENT)] == [card["id"]]
        assert not db.execute("SELECT 1 FROM user_profile").fetchone()


async def test_rejection_survives_removing_the_card_and_clear_resets(store):
    for i in range(3):
        await signal(store, str(i))
    with store.records._connection() as db:
        [card] = pending(db)
    await store.review(USER, card["id"], "reject")
    assert not await signal(store, "four")
    await store.review(USER, card["id"], "delete")
    for i in range(4):
        assert not await signal(store, str(i))
    await store.run(suggestions.clear, USER, write=True)
    assert not await signal(store, "new")
    with store.records._connection() as db:
        assert not pending(db)
        assert db.execute("SELECT count(*) FROM memory_suggestion_signals").fetchone()[0] == 1


@pytest.mark.parametrize("stage", ["before", "after"])
@pytest.mark.parametrize("case", ["deleted", "old", "rejected", "manual"])
async def test_recheck_original_evidence(store, case, stage):
    for i in range(2 if stage == "before" else 3):
        await signal(store, str(i))
    with store.records._connection() as db:
        if case == "deleted":
            db.execute("DELETE FROM conversations WHERE id='0'")
        elif case == "old":
            db.execute(
                "UPDATE conversation_messages SET created_at='2000' WHERE conversation_id='0'"
            )
        elif case == "rejected":
            db.execute(
                """INSERT INTO memory_exclusions
                   SELECT message_id,0,2,'declined' FROM memory_inputs WHERE thread='0'"""
            )
    if case == "manual":
        await store.records.set_profile(USER, {TOPIC: "只用 Python 讲解"}, source="manual")
    if stage == "before":
        assert not await signal(store, "2")
    else:
        with store.records._connection() as db:
            [card] = pending(db)
            assert not suggestions.valid(db, card)
        with pytest.raises(ResourceConflictError, match="stale_review"):
            await store.review(USER, card["id"], "approve")


async def test_signals_remain_scoped_and_require_consistent_intent(store):
    other = (await store.records.create_user(username="other", display_name="其他"))["id"]
    assert not await signal(store, "one")
    assert not await signal(store, "two")
    assert not await signal(store, "other", user=other)
    assert not await signal(store, "write-only", single=True)
    assert not await signal(store, "different-topic", topic="别的主题")
    assert not await signal(store, "contradiction", text="讲解 Python 时只用 Python")
    assert not await signal(store, "three")
    await store.bind(USER, AGENT, "甲", "project")
    for name in ("p1", "p2"):
        assert not await signal(store, name, scope="project", target="甲")
    await store.bind(USER, AGENT, "乙", "project")
    assert not await signal(store, "p3", scope="project", target="乙")
    assert not await signal(store, "p4", scope="project", target="甲")
    await store.bind(USER, AGENT, "甲", "project")
    assert await signal(store, "p5", scope="project", target="甲")
    for i in range(4):
        assert not await signal(store, str(i), scope="project", target="甲", topic="instructions")
    with store.records._connection() as db:
        [card] = pending(db)
        assert card["target"] == "甲" and suggestions.valid(db, card)


async def test_worker_suggests_without_writing_personal_facts_or_index(store):
    store.records.track_memory_sessions = True
    message = "请对照 Java 讲解 Python"
    fact = SessionFact(
        topic=TOPIC,
        text=TEXT,
        action="suggest",
        evidence=message,
        anchor="Java",
        confidence=0.9,
        importance=0.6,
    )
    response = SimpleNamespace(content=json.dumps({"facts": [fact.model_dump()]}))
    model = Mock(ainvoke=AsyncMock(return_value=response))
    worker = MemoryWorker(SimpleNamespace(store=store), model, 3600, per_turn=False)
    for _ in range(3):
        thread = await store.records.get_or_create_for_chat(
            user_id=USER, agent_name=AGENT, conversation_id=None, message=message
        )
        await store.records.save_assistant_message(
            user_id=USER, conversation_id=thread, content="好的"
        )
    assert len(await worker.schedule_sessions(user=USER, agent=AGENT)) == 3
    while await worker.process_one():
        pass
    assert model.ainvoke.await_count == 3
    with store.records._connection() as db:
        [card] = pending(db)
        assert suggestions.valid(db, card)
        assert db.execute("SELECT count(*) FROM memory_cards").fetchone()[0] == 1
        assert not db.execute("SELECT 1 FROM memory_index_jobs").fetchone()
        assert not db.execute("SELECT 1 FROM user_profile").fetchone()
