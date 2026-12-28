"""用临时 SQLite 账本覆盖个人图谱的变更、版本隔离和宕机恢复。"""

import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from mercury_agent.application import memory_graph_queue as queue
from mercury_agent.application.local_data import LocalDataService, _now
from mercury_agent.application.memory_store import MemoryStore, put
from mercury_agent.application.profile import note_key

USER = "local-user"
AGENT = "agent-common"
NOTE = note_key("个人笔记")


@pytest.fixture
def records(tmp_path):
    data = LocalDataService(tmp_path / "graph.sqlite3")
    data.memory_graph_enabled = True
    data._initialize()
    with data._connection() as db:
        db.execute("INSERT INTO users VALUES ('two','two','用户二',?,?)", (_now(), _now()))
    return data


@pytest.fixture
def db(records):
    with records._connection() as conn:
        yield conn


def fact(db, uid="one", *, user=USER, **options):
    put(
        db,
        user,
        uid=uid,
        **(
            {
                "scope": "user",
                "target": "",
                "kind": "fact",
                "topic": "个人事实",
                "content": f"张三负责工单项目 {uid}",
                "agent": AGENT,
            }
            | options
        ),
    )


def note(db, value="同事小陈负责设计", *, user=USER, field=NOTE):
    LocalDataService.write_profile(db, user, {field: value}, source="manual", thread="")


def entries(db, *, user=USER, agent=AGENT, project="", thread=""):
    return queue.visible(db, user, agent, project, thread=thread)


def test_atomic_queue_no_history_backfill_or_unrelated_sources(records):
    with pytest.raises(RuntimeError), records._connection() as db:
        fact(db)
        note(db)
        assert len(entries(db)) == 2
        raise RuntimeError
    with records._connection() as db:
        assert queue.claim(db) is None
        queue.set_enabled(db, False)
        fact(db, "old")
        note(db)
        queue.set_enabled(db, True)
        note(db)
        db.execute("UPDATE memory_cards SET hits=hits+1")
        note(db, "请简洁回答", field="instructions")
        note(db, "北京", field="常住城市")
        LocalDataService.write_preferences(db, USER, city="北京")
        fact(db, "weather", kind="preference", topic="weather_city")
        fact(db, "tools", kind="procedure")
        fact(db, "pending", state="pending")
        fact(db, "expired", expires_at="2024-01-01T00:00:00.000+00:00")
        assert not entries(db) and queue.claim(db) is None
        MemoryStore.review_card(db, USER, "pending", "approve")
        fact(db, "preference", kind="preference", topic=NOTE)
        assert {row["kind"] for row in entries(db)} == {"fact", "preference"}
        assert db.execute("SELECT count(*) FROM memory_graph_jobs").fetchone()[0] == 2


def test_card_edit_retract_restore_and_reuse_never_resurrect_old_graph(db):
    fact(db)
    old = queue.claim(db)
    row = queue.current(db, old)
    assert row["content"] == "张三负责工单项目 one" and old["agent"] == AGENT
    assert queue.finish(db, old, entity_count=2, relation_count=1)
    assert not queue.finish(db, old, error="不能覆盖已提交结果")
    ready = entries(db)[0]
    assert (ready["status"], ready["entity_count"], ready["relation_count"]) == ("ready", 2, 1)
    assert queue.claim(db) is None

    fact(db, "two", previous_id="one")
    delete = queue.claim(db)
    assert delete["op"] == "delete" and delete["memory_id"] == old["memory_id"]
    assert queue.finish(db, delete)
    second = queue.claim(db)
    assert queue.current(db, second)["content"].endswith("two")
    MemoryStore.review_card(db, USER, "two", "invalidate")
    assert not entries(db) and queue.current(db, second) is None
    db.execute("UPDATE memory_cards SET state='active' WHERE id='two'")
    restored = entries(db)[0]
    assert queue.cancel(db, second) is False
    MemoryStore.review_card(db, USER, "two", "delete")
    fact(db, "two", user="two")
    assert not entries(db)
    new = entries(db, user="two")[0]
    ids = {x["memory_id"] for x in (old, second, restored, new)}
    assert len(ids) == 4 and all(len(key) == 32 and int(key, 16) for key in ids)


def test_edit_note_while_running_and_late_success_after_cleanup(db):
    note(db)
    old = queue.claim(db)
    source = queue.current(db, old)
    assert source["scope"] == "user" and source["kind"] == "preference"
    assert not source["agent"] and not source["target"]
    note(db)
    assert queue.current(db, old) and queue.claim(db) is None
    note(db, "同事小陈负责产品")
    assert queue.current(db, old) is None
    tombstone = queue.claim(db)
    assert tombstone["op"] == "delete" and tombstone["memory_id"] == old["memory_id"]
    assert queue.finish(db, tombstone)
    # 模拟撤销信号已先送达 Neo4j，旧写入却晚于删除才完成。
    assert not queue.finish(db, old, entity_count=8)
    again = queue.claim(db)
    assert again["op"] == "delete" and again["memory_id"] == old["memory_id"]
    assert queue.finish(db, again)
    fresh = queue.claim(db)
    assert fresh["memory_id"] != old["memory_id"]
    assert queue.current(db, fresh)["content"] == "同事小陈负责产品"
    assert queue.finish(db, fresh)
    note(db, "")
    assert not entries(db)
    assert queue.claim(db)["memory_id"] == fresh["memory_id"]


def test_scope_and_conversation_binding_checked_at_read_time(db):
    note(db)
    note(db, "另一用户的笔记", user="two")
    fact(db, "another", user="two")
    fact(db, "user")
    fact(db, "agent", scope="agent", target=AGENT)
    fact(db, "different", scope="agent", target="other")
    for project in ("current", "past", "hidden"):
        fact(db, project, scope="project", target=project)
    db.execute("INSERT INTO memory_bindings VALUES (?,?,'current','user')", (USER, AGENT))
    db.execute(
        "INSERT INTO conversations VALUES ('thread',?,'标题',?,?,?)",
        (USER, AGENT, _now(), _now()),
    )
    db.execute("INSERT INTO memory_threads VALUES ('thread','past','project')")

    def contents(**kwargs):
        return {row["content"].split(" ")[-1] for row in entries(db, **kwargs)}

    general = {"同事小陈负责设计", "user", "agent"}
    assert contents(project="") == general
    assert contents(project="current") == general | {"current"}
    assert contents(project="past") == contents(project="hidden") == general
    assert contents(project="past", thread="thread") == general | {"past"}
    assert contents(project="current", thread="thread") == general
    assert contents(agent="other", project="current") == {"同事小陈负责设计", "user", "different"}
    assert contents(user="two", project="past", thread="thread") == {"另一用户的笔记", "another"}


def test_pause_new_work_preserves_deletion_and_consumer_recovery(db):
    fact(db, "first")
    fact(db, "second")
    running = queue.claim(db)
    queue.recover(db)
    newer = queue.claim(db)
    assert newer["memory_id"] == running["memory_id"] and newer["token"] != running["token"]
    assert not queue.finish(db, running) and not queue.cancel(db, running)
    assert queue.current(db, newer)
    assert queue.cancel(db, newer)
    queue.set_enabled(db, False)
    note(db)
    removal = queue.claim(db)
    assert removal["op"] == "delete" and not queue.cancel(db, removal)
    assert queue.finish(db, removal)
    assert queue.claim(db) is None
    queue.set_enabled(db, True)
    active = queue.claim(db)
    assert queue.current(db, active)["content"].endswith("second")
    assert queue.finish(db, active)
    queue.set_enabled(db, False)
    db.execute("UPDATE memory_cards SET content='关闭期间修改' WHERE id='second'")
    assert not entries(db)
    assert queue.claim(db)["memory_id"] == active["memory_id"]


def test_expiry_without_a_write_hides_sources_before_cleanup(db):
    # 不依赖 sleep，先登记一条未来失效的来源，随后模拟时钟已经越过截止时间。
    clock = 1
    db.create_function("julianday", 1, lambda date: clock if date == "now" else 2)
    fact(db, expires_at="2099-01-01T00:00:00.000+00:00")
    running = queue.claim(db)
    assert queue.current(db, running)
    assert queue.expire(db) == 0
    clock = 3
    assert not entries(db) and queue.current(db, running) is None
    assert queue.expire(db) == 1 and queue.expire(db) == 0
    assert not queue.finish(db, running)
    assert queue.claim(db)["op"] == "delete"


def test_retry_limits_sanitized_errors_and_user_boundary(db):
    fact(db)
    for attempt in range(1, 4):
        before = time.time()
        job = queue.claim(db)
        assert job["attempts"] == attempt
        assert queue.finish(db, job, error="不能记录任何原文")
        assert queue.claim(db) is None
        row = db.execute("SELECT * FROM memory_graph_jobs").fetchone()
        assert "原文" not in str(dict(row)) and "张三" not in str(dict(row))
        assert row["status"] == ("queued" if attempt < 3 else "failed")
        assert row["due"] >= before + 5 * 2 ** (attempt - 1)
        db.execute("UPDATE memory_graph_jobs SET due=0")
    key = job["memory_id"]
    assert queue.claim(db) is None and not queue.retry(db, "two", key)
    assert queue.retry(db, USER, key) and not queue.retry(db, USER, key)
    resumed = queue.claim(db)
    assert resumed["attempts"] == 1 and queue.finish(db, resumed)
    assert not queue.retry(db, USER, key)


@pytest.mark.parametrize("delete_account", [False, True])
async def test_clear_and_delete_user_leave_retryable_content_free_tombstones(
    records, delete_account
):
    with records._connection() as db:
        note(db)
        fact(db)
        owned = {row["memory_id"] for row in entries(db)}
        assert len(owned) == 2
        if delete_account:
            db.execute("DELETE FROM users WHERE id=?", (USER,))
    if not delete_account:
        await records.clear_translation(USER)
    with records._connection() as db:
        assert not entries(db)
        tombstones = [dict(row) for row in db.execute("SELECT * FROM memory_graph_jobs")]
        assert {row["memory_id"] for row in tombstones} == owned
        assert all(not row["source_id"] and not row["source"] for row in tombstones)
        assert "张三" not in str(tombstones) and "小陈" not in str(tombstones)
        for _ in range(6):
            job = queue.claim(db)
            assert job["op"] == "delete" and job["user_id"] == USER
            assert queue.finish(db, job, error="删除服务暂不可用")
            db.execute("UPDATE memory_graph_jobs SET due=0")
        for _ in range(2):
            job = queue.claim(db)
            owned.remove(job["memory_id"])
            assert queue.finish(db, job) and not queue.finish(db, job)
        assert not owned and queue.claim(db) is None
        assert db.execute("SELECT count(*) FROM memory_graph_jobs").fetchone()[0] == 0


def test_two_consumers_do_not_claim_same_version(records):
    with records._connection() as db:
        fact(db)
    barrier = Barrier(2)

    def consume():
        with records._connection() as db:
            barrier.wait(timeout=5)
            db.execute("BEGIN IMMEDIATE")
            return queue.claim(db)

    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks = [pool.submit(consume) for _ in range(2)]
        assert sum(bool(f.result()) for f in tasks) == 1
