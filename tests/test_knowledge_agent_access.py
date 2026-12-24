"""验证问答授权与用户权限独立，同一变更原子更新代次和审计。"""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import pytest

from mercury_agent.agent_definitions.models import KNOWLEDGE_AGENT
from mercury_agent.knowledge.config import Identity, Problem
from mercury_agent.knowledge.database import Database, require_agent_access
from mercury_agent.knowledge.service import KnowledgeService

OWNER = Identity("owner")


@pytest.fixture
def library(tmp_path):
    db = Database(tmp_path / "access.sqlite3")
    db.initialize()
    base = db.create_base(OWNER, "项目手册", semantic=False)
    assert base["agent_enabled"] is True
    return db, base["id"]


def test_legacy_library_needs_no_agent_rows_and_only_allows_knowledge_agent(library):
    db, kb = library
    with db.connect(write=True) as conn:
        conn.execute("DROP TABLE agent_access")
    db.initialize()
    db.initialize()
    assert db.set_agent_access(OWNER, kb, KNOWLEDGE_AGENT, True) == {"agent_enabled": True}
    with db.scope(OWNER, kb) as conn:
        assert not conn.execute("SELECT 1 FROM agent_access").fetchall()
        require_agent_access(conn, kb, KNOWLEDGE_AGENT)
    assert db.bases(OWNER)[0]["generation"] == 0
    with db.scope(OWNER, kb, manage=True) as conn:
        # 遗留或误写的同名记录不能绕过内置 Agent 白名单。
        conn.execute("INSERT INTO agent_access VALUES (?,'other-agent',1)", (kb,))
    for name in ["other-agent", "Knowledge-Agent", "knowledge-agent ", ""]:
        with db.scope(OWNER, kb) as conn, pytest.raises(Problem) as denied:
            require_agent_access(conn, kb, name)
        assert (denied.value.status, denied.value.code) == (403, "agent_forbidden")
        with pytest.raises(Problem) as rejected:
            db.set_agent_access(OWNER, kb, name, True)
        assert (rejected.value.status, rejected.value.code) == (403, "agent_forbidden")


def test_revocation_is_per_base_persistent_and_cascades_on_delete(library):
    db, kb = library
    other = db.create_base(OWNER, "其他", semantic=False)["id"]
    assert db.set_agent_access(OWNER, kb, KNOWLEDGE_AGENT, False) == {"agent_enabled": False}
    db = Database(db.path)
    db.initialize()
    assert {row["id"]: row["agent_enabled"] for row in db.bases(OWNER)} == {kb: False, other: True}
    with db.scope(OWNER, kb) as conn, pytest.raises(Problem) as denied:
        require_agent_access(conn, kb, KNOWLEDGE_AGENT)
    assert (denied.value.status, denied.value.code) == (403, "agent_forbidden")
    with db.scope(OWNER, other) as conn:
        require_agent_access(conn, other, KNOWLEDGE_AGENT)
    db.set_agent_access(OWNER, other, KNOWLEDGE_AGENT, False)
    db.delete_base(OWNER, kb, "项目手册")
    with db.connect() as conn:
        assert [tuple(row) for row in conn.execute("SELECT kb_id,enabled FROM agent_access")] == [
            (other, 0)
        ]
        assert not conn.execute("PRAGMA foreign_key_check").fetchall()
    assert db.create_base(OWNER, "项目手册", semantic=False)["agent_enabled"] is True


def test_only_library_managers_may_change_authorization(library):
    db, kb = library
    with pytest.raises(Problem) as outsider:
        db.set_agent_access(Identity("other", role="admin"), kb, KNOWLEDGE_AGENT, False)
    assert outsider.value.status == 404
    with pytest.raises(Problem) as viewer:
        db.set_agent_access(Identity(OWNER.user_id, role="viewer"), kb, KNOWLEDGE_AGENT, False)
    assert viewer.value.status == 403
    with db.connect(write=True) as conn:
        conn.execute("UPDATE bases SET owner='manager' WHERE id=?", (kb,))
        conn.execute("INSERT INTO members VALUES (?,?,'write')", (kb, OWNER.user_id))
    assert db.bases(OWNER)[0]["can_write"] and not db.bases(OWNER)[0]["can_manage"]
    with pytest.raises(Problem) as writer:
        db.set_agent_access(OWNER, kb, KNOWLEDGE_AGENT, False)
    assert writer.value.status == 403
    assert db.bases(OWNER)[0]["agent_enabled"] is True


def test_concurrent_idempotent_changes_advance_generation_and_audit_once(library):
    db, kb = library
    barrier = Barrier(2)

    def revoke(_):
        barrier.wait(timeout=5)
        return db.set_agent_access(OWNER, kb, KNOWLEDGE_AGENT, False)

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(revoke, range(2))) == [{"agent_enabled": False}] * 2
    assert db.bases(OWNER)[0]["generation"] == 1
    assert db.set_agent_access(OWNER, kb, KNOWLEDGE_AGENT, True) == {"agent_enabled": True}
    assert db.bases(OWNER)[0]["generation"] == 2
    with db.scope(OWNER, kb) as conn:
        require_agent_access(conn, kb, KNOWLEDGE_AGENT)
        events = conn.execute(
            """SELECT actor,action,target FROM audit WHERE kb_id=?
               AND action LIKE 'agent_%' ORDER BY id""",
            (kb,),
        )
        assert [tuple(r) for r in events] == [
            (OWNER.user_id, "agent_disabled", KNOWLEDGE_AGENT),
            (OWNER.user_id, "agent_enabled", KNOWLEDGE_AGENT),
        ]


def test_invalid_flag_or_audit_error_never_partially_revokes_access(library):
    db, kb = library
    with pytest.raises(Problem) as invalid:
        db.set_agent_access(OWNER, kb, KNOWLEDGE_AGENT, "false")
    assert invalid.value.status == 422
    with db.connect(write=True) as conn:
        conn.execute("""CREATE TRIGGER break_audit BEFORE INSERT ON audit
            BEGIN SELECT RAISE(ABORT,'unavailable'); END""")
    with pytest.raises(sqlite3.IntegrityError):
        db.set_agent_access(OWNER, kb, KNOWLEDGE_AGENT, False)
    base = db.bases(OWNER)[0]
    assert base["agent_enabled"] is True and base["generation"] == 0


def test_disabled_agent_does_not_restrict_manual_indexing_or_search(library):
    db, kb = library
    db.set_agent_access(OWNER, kb, KNOWLEDGE_AGENT, False)
    svc = KnowledgeService(db.path, SimpleNamespace(fingerprint="local"), None)
    job = svc.upload(OWNER, kb, "清单.md", "核验材料保存三天。".encode())
    assert svc.indexer._claim() == job["id"]
    svc.indexer._process(job["id"])
    reply = svc.search(OWNER, kb, "核验材料", mode="lexical")
    assert [hit["version_id"] for hit in reply["hits"]] == [job["id"]]
    base = db.bases(OWNER)[0]
    assert base["document_count"] == base["chunk_count"] == 1
    assert base["agent_enabled"] is False and base["can_manage"]
