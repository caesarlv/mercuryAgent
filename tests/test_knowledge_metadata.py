"""文档适用范围的输入、授权、并发与迁移测试。所有资料均存在临时 SQLite 中。"""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from mercury_agent.knowledge import documents, metadata
from mercury_agent.knowledge.config import Identity, Problem
from mercury_agent.knowledge.database import Database
from mercury_agent.knowledge.indexer import Indexer
from mercury_agent.knowledge.metadata import Metadata

OWNER = Identity("owner")
DEFAULT = {"dimensions": {}, "valid_from": None, "valid_to": None, "revision": 0}


def publish(db, kb, text):
    with db.scope(OWNER, kb, write=True) as conn:
        task = documents.enqueue(conn, OWNER, kb, "订购规则.md", text.encode(), "local")
    worker = Indexer(db, SimpleNamespace())
    assert worker._claim() == task["id"]
    worker._process(task["id"])
    return task


@pytest.fixture
def library(tmp_path):
    db = Database(tmp_path / "meta.db")
    db.initialize()
    kb = db.create_base(OWNER, "临时测试", semantic=False)["id"]
    task = publish(db, kb, "第一版资料")
    return db, kb, task["doc_id"]


def snapshot(db, kb):
    with db.scope(OWNER, kb) as conn:
        generation = conn.execute("SELECT generation FROM bases WHERE id=?", (kb,)).fetchone()[0]
        events = conn.execute(
            "SELECT actor,target FROM audit WHERE kb_id=? AND action='metadata_updated'", (kb,)
        ).fetchall()
        return generation, metadata.catalog(conn, kb), [tuple(row) for row in events]


def test_metadata_upgrade_configure_reset_and_optimistic_lock(library):
    db, kb, doc = library
    # 升级已存在的库，只补表，不为未配置的旧资料新增限制。
    initial, _, _ = snapshot(db, kb)
    with db.connect(write=True) as conn:
        conn.execute("DROP TABLE document_metadata")
    db.initialize()
    assert metadata.read(db, OWNER, kb, doc) == DEFAULT
    assert snapshot(db, kb) == (initial, {}, [])
    body = Metadata(
        dimensions={" 适用对象 ": ["甲", " 乙 "], "工区": ["É"], "渠道": ["经销", "直营"]},
        valid_from="2028-02-29",
        valid_to="2028-02-29",
    )
    saved = metadata.update(db, OWNER, kb, doc, body)
    assert saved["dimensions"]["适用对象"] == ["甲", "乙"]
    assert saved["revision"] == 1 and body.revision == 0
    db.initialize()
    assert metadata.read(db, OWNER, kb, doc) == saved
    assert metadata.update(db, OWNER, kb, doc, Metadata(**saved)) == saved
    assert snapshot(db, kb) == (initial + 1, {doc: saved}, [(OWNER.user_id, doc)])
    reset = metadata.update(db, OWNER, kb, doc, Metadata(revision=1))
    assert reset == {**DEFAULT, "revision": 2}
    assert metadata.read(db, OWNER, kb, doc) == reset
    with pytest.raises(Problem) as stale:
        metadata.update(db, OWNER, kb, doc, body)
    assert (stale.value.status, stale.value.code) == (409, "metadata_changed")
    assert snapshot(db, kb) == (initial + 2, {}, [(OWNER.user_id, doc)] * 2)


def test_scope_survives_version_changes_but_not_document_removal(library):
    db, kb, doc = library
    first = documents.list_documents(db, OWNER, kb)[0]["active_version_id"]
    saved = metadata.update(db, OWNER, kb, doc, Metadata(valid_to="2027-01-01"))
    assert publish(db, kb, "第二版资料")["doc_id"] == doc
    assert snapshot(db, kb)[1] == {doc: saved}
    documents.activate(db, OWNER, kb, first)
    assert metadata.read(db, OWNER, kb, doc) == saved
    documents.remove(db, OWNER, kb, doc)
    with db.connect() as conn:
        assert not conn.execute("SELECT 1 FROM document_metadata").fetchone()
    with pytest.raises(Problem) as missing:
        metadata.read(db, OWNER, kb, doc)
    assert missing.value.status == 404
    replacement = publish(db, kb, "按原名重传")
    assert metadata.read(db, OWNER, kb, replacement["doc_id"]) == DEFAULT


def test_metadata_authorization_uses_both_base_and_document(library):
    db, kb, doc = library
    other = db.create_base(OWNER, "另一资料库", semantic=False)["id"]
    publish(db, other, "同名但没有设置")
    value = Metadata(valid_from="2026-01-01")
    saved = metadata.update(db, OWNER, kb, doc, value)
    assert snapshot(db, other)[1] == {}
    for who, base in ((Identity("outsider", role="admin"), kb), (OWNER, other)):
        with pytest.raises(Problem) as missing:
            metadata.read(db, who, base, doc)
        assert missing.value.status == 404
        with pytest.raises(Problem) as missing:
            metadata.update(db, who, base, doc, value)
        assert missing.value.status == 404
    viewer = Identity(OWNER.user_id, role="viewer")
    assert metadata.read(db, viewer, kb, doc) == saved
    with pytest.raises(Problem) as denied:
        metadata.update(db, viewer, kb, doc, Metadata(revision=1))
    assert denied.value.status == 403
    assert metadata.read(db, OWNER, kb, doc) == saved


def test_concurrent_writes_conflict_and_audit_failure_rolls_back(library, monkeypatch):
    db, kb, doc = library
    barrier = Barrier(2)
    before = snapshot(db, kb)[0]

    def save(value):
        barrier.wait(timeout=3)
        try:
            metadata.update(db, OWNER, kb, doc, Metadata(dimensions={"地区": [value]}))
            return 200
        except Problem as exc:
            return exc.status

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(save, ("甲", "乙"))) == [200, 409]
    current = snapshot(db, kb)
    assert current[0] == before + 1 and current[2] == [(OWNER.user_id, doc)]

    def fail(*args):
        raise sqlite3.IntegrityError

    monkeypatch.setattr(metadata, "audit", fail)
    with pytest.raises(sqlite3.IntegrityError):
        metadata.update(db, OWNER, kb, doc, Metadata(revision=1))
    assert snapshot(db, kb) == current


@pytest.mark.parametrize(
    "invalid",
    [
        {"valid_from": "2026-02-29"},
        {"valid_to": "2026-7-1"},
        {"valid_to": "20260715"},
        {"valid_from": "2026-02-02", "valid_to": "2026-02-01"},
        {"revision": -1},
        {"revision": True},
        {"revision": "0"},
        {"revision": 2**63},
        {"unexpected": None},
        {"dimensions": {"地区": "甲"}},
        {"dimensions": {"地区": []}},
        {"dimensions": {"地区": [False]}},
        {"dimensions": {"地区": ["甲", " 甲 "]}},
        {"dimensions": {"Café": ["X"], "Cafe\u0301": ["Y"]}},
        {"dimensions": {"地区": ["\u202e隐藏"]}},
        {"dimensions": {"地区": ["<b>"]}},
        {"dimensions": {"__proto__": ["x"]}},
        {"dimensions": {"  ": ["x"]}},
        {"dimensions": {"地区": ["a\nb"]}},
        {"dimensions": {"名" * 41: ["x"]}},
        {"dimensions": {"地区": ["值" * 81]}},
        {"dimensions": {str(i): ["x"] for i in range(17)}},
        {"dimensions": {"地区": list(map(str, range(33)))}},
        {"dimensions": {str(i): list(map(str, range(32))) for i in range(5)}},
    ],
)
def test_metadata_rejects_out_of_bounds_and_ambiguous_values(invalid):
    with pytest.raises(ValidationError):
        Metadata(**invalid)
