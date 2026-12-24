"""库字段定义、文档标注及抽取建议必须在同一授权边界下保持一致。"""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from mercury_agent.knowledge import documents, field_schema, metadata
from mercury_agent.knowledge.config import Identity, Problem
from mercury_agent.knowledge.database import Database
from mercury_agent.knowledge.field_schema import FieldDefinition, FieldSchema
from mercury_agent.knowledge.indexer import Indexer

OWNER = Identity("owner")
ENV = {"name": "运行环境", "values": ["测试", "生产"], "aliases": {"生产": ["线上", "prod"]}}
DEFAULT = {"revision": 0, "fields": [], "observed": {}}


@pytest.fixture
def library(tmp_path):
    db = Database(tmp_path / "fields.sqlite3")
    db.initialize()
    return db, db.create_base(OWNER, "技术文档", semantic=False)["id"]


def add(db, kb, name="上线手册.md", text="上线前提", *, publish=True):
    with db.scope(OWNER, kb, write=True) as conn:
        task = documents.enqueue(conn, OWNER, kb, name, text.encode(), "local")
    if publish:
        worker = Indexer(db, SimpleNamespace())
        assert worker._claim() == task["id"]
        worker._process(task["id"])
    return task


def state(db, kb):
    with db.scope(OWNER, kb) as conn:
        generation = conn.execute("SELECT generation FROM bases WHERE id=?", (kb,)).fetchone()[0]
        audit = conn.execute(
            """SELECT actor,action,target FROM audit WHERE kb_id=? AND
              action='field_schema_updated' ORDER BY id""",
            (kb,),
        ).fetchall()
        return generation, field_schema.load(conn, kb).revision, [tuple(r) for r in audit]


def test_vocabulary_normalizes_width_case_and_whitespace_but_preserves_canonical_form():
    schema = FieldSchema(
        fields=[
            {**ENV, "name": " 运行环境　", "aliases": {" 生产 ": ["　线上", "ＰＲＯＤ"]}},
            {"name": "集群", "values": ["prod"]},
            {"name": "Python", "kind": "version", "values": ["3.9", "3.10", "3.10.1"]},
            {"name": "阈值", "kind": "number", "values": ["-1.25", "0", "0.1", "10"]},
        ]
    )
    env = schema.fields[0]
    assert env.model_dump() == {
        "name": "运行环境",
        "kind": "enum",
        "description": "",
        "values": ["测试", "生产"],
        "aliases": {"生产": ["线上", "ＰＲＯＤ"]},
    }
    assert env.vocabulary() == {"测试": "测试", "生产": "生产", "线上": "生产", "prod": "生产"}
    assert schema.fields[1].vocabulary()["prod"] == "prod"
    assert FieldSchema.model_validate_json(schema.model_dump_json()) == schema


@pytest.mark.parametrize(
    "change",
    [
        {"name": " "},
        {"name": "__proto__"},
        {"name": "ＰＲＯＴＯＴＹＰＥ"},
        {"name": "Constructor"},
        {"name": "名" * 41},
        {"name": "名\n称"},
        {"description": "名" * 241},
        {"description": "<style>"},
        {"kind": "date"},
        {"values": []},
        {"values": ["    "]},
        {"values": ["值" * 81]},
        {"values": [1]},
        {"values": [str(i) for i in range(33)]},
        {"values": ["P", "ｐ"]},
        {"aliases": {"生产": ["测试"]}},
        {"aliases": {"生产": ["Prod", "ＰＲＯＤ"]}},
        {"aliases": {"生产": ["a"], "测试": ["A"]}},
        {"aliases": {"生产": ["a"], " 生产 ": ["b"]}},
        {"aliases": {"未知": ["Prod"]}},
        {"aliases": {"生产": ["a" * 81]}},
        {"aliases": {"生产": [str(i) for i in range(9)]}},
        {"aliases": {"生产": ["\n"]}},
        {"unknown": True},
    ],
)
def test_field_validation(change):
    with pytest.raises(ValidationError):
        FieldDefinition.model_validate({"name": "环境", "values": ["测试", "生产"], **change})


@pytest.mark.parametrize(
    "kind,values",
    [
        ("version", ["3..4"]),
        ("version", ["01.1"]),
        ("version", ["3.10.0rc1"]),
        ("version", ["1.2.3.4.5.6.7.8.9"]),
        ("version", ["３.１"]),
        ("number", ["-0.0"]),
        ("number", ["03"]),
        ("number", ["1.0", "1"]),
        ("number", ["NaN"]),
        ("number", ["1e5"]),
        ("number", [".25"]),
        ("number", ["+2"]),
    ],
)
def test_invalid_typed_values(kind, values):
    with pytest.raises(ValidationError):
        FieldDefinition(name="数值", kind=kind, values=values)


def test_library_wide_name_count_and_size_limits():
    for invalid in [
        {"revision": True},
        {"revision": -1},
        {"revision": 2**53},
        {"fields": [{**ENV, "name": "ß"}, {**ENV, "name": "SS"}]},
        {"fields": [{**ENV, "name": str(i)} for i in range(17)]},
        {"fields": [{"name": str(i), "values": list(map(str, range(32)))} for i in range(5)]},
        {
            "fields": [
                {"name": str(i), "values": ["汉" * 75 + str(j) for j in range(32)]}
                for i in range(4)
            ]
        },
        {"observed": {}},
    ]:
        with pytest.raises(ValidationError):
            FieldSchema.model_validate(invalid)


def test_existing_library_import_observations_prevent_breaking_changes_and_preserve_legacy(library):
    db, kb = library
    first = add(db, kb)["doc_id"]
    pending = add(db, kb, "待发布.md", publish=False)["doc_id"]
    other = db.create_base(OWNER, "其他库", semantic=False)["id"]
    another = add(db, other, publish=False)["doc_id"]
    metadata.update(db, OWNER, kb, first, metadata.Metadata(dimensions={"运行环境": ["测试"]}))
    metadata.update(
        db, OWNER, kb, pending, metadata.Metadata(dimensions={"运行环境": ["生产", "测试"]})
    )
    metadata.update(db, OWNER, other, another, metadata.Metadata(dimensions={"保密": ["甲"]}))
    before = state(db, kb)
    with db.connect(write=True) as conn:
        conn.execute("DROP TABLE field_schemas")
    db.initialize()
    observed = {"运行环境": sorted(["测试", "生产"])}
    assert field_schema.read(db, OWNER, kb) == {**DEFAULT, "observed": observed}
    assert state(db, kb) == before
    schema = FieldSchema(fields=[ENV])
    saved = field_schema.update(db, OWNER, kb, schema)
    assert saved == {**schema.model_dump(), "observed": observed, "revision": 1}
    db.initialize()
    assert field_schema.read(db, OWNER, kb) == saved
    assert field_schema.read(db, OWNER, other) == {**DEFAULT, "observed": {"保密": ["甲"]}}
    assert field_schema.update(db, OWNER, kb, FieldSchema(fields=[ENV], revision=1)) == saved
    assert state(db, kb) == (before[0] + 1, 1, [("owner", "field_schema_updated", "1")])
    for changes, key in [
        ({"name": "环境", "values": ["测试", "生产"]}, "运行环境"),
        ({"name": "运行环境", "values": ["测试"]}, "生产"),
    ]:
        with pytest.raises(Problem) as exc:
            field_schema.update(db, OWNER, kb, FieldSchema(revision=1, fields=[changes]))
        assert exc.value.status == 409 and exc.value.code == "field_schema_in_use"
        assert key in exc.value.message
    cleared = field_schema.update(db, OWNER, kb, FieldSchema(revision=1))
    assert cleared == {"fields": [], "revision": 2, "observed": observed}
    with pytest.raises(Problem) as exc:
        field_schema.update(db, OWNER, kb, schema)
    assert exc.value.code == "field_schema_changed"
    assert metadata.read(db, OWNER, kb, first)["dimensions"] == {"运行环境": ["测试"]}
    metadata.update(
        db, OWNER, kb, first, metadata.Metadata(revision=1, dimensions={"自定义": ["新"]})
    )


def test_schema_constrains_metadata_to_explicit_values(library):
    db, kb = library
    doc = add(db, kb)["doc_id"]
    field_schema.update(db, OWNER, kb, FieldSchema(fields=[ENV]))
    before = state(db, kb)
    for invalid in [{"未知": ["测试"]}, {"运行环境": ["开发"]}, {"运行环境": ["prod"]}]:
        with pytest.raises(Problem) as exc:
            metadata.update(db, OWNER, kb, doc, metadata.Metadata(dimensions=invalid))
        assert (exc.value.status, exc.value.code) == (422, "invalid_metadata")
    assert state(db, kb) == before
    assert metadata.read(db, OWNER, kb, doc)["revision"] == 0
    saved = metadata.update(
        db, OWNER, kb, doc, metadata.Metadata(dimensions={"运行环境": ["生产"]})
    )
    assert saved["revision"] == 1
    assert field_schema.read(db, OWNER, kb)["observed"] == {"运行环境": ["生产"]}
    metadata.update(db, OWNER, kb, doc, metadata.Metadata(revision=1))
    assert field_schema.read(db, OWNER, kb)["observed"] == {}


def test_extraction_confirmation_guards_both_schema_and_active_version(library):
    db, kb = library
    original = add(db, kb)
    doc = original["doc_id"]
    other = add(db, kb, "另一本.md")
    field_schema.update(db, OWNER, kb, FieldSchema(fields=[ENV]))

    class Suggestion(metadata.Metadata):
        schema_revision: int
        version_id: str

    def accept(schema_rev, job):
        return metadata.update(
            db,
            OWNER,
            kb,
            doc,
            Suggestion(
                dimensions={"运行环境": ["测试"]}, schema_revision=schema_rev, version_id=job
            ),
            schema_revision=schema_rev,
            version_id=job,
        )

    newer = add(db, kb, text="已更新")
    for rev, version in [(0, newer["id"]), (1, other["id"]), (1, original["id"])]:
        with pytest.raises(Problem) as exc:
            accept(rev, version)
        assert (exc.value.status, exc.value.code) == (409, "stale_suggestion")
    assert metadata.read(db, OWNER, kb, doc)["revision"] == 0
    assert accept(1, newer["id"]) == metadata.read(db, OWNER, kb, doc)
    assert field_schema.read(db, OWNER, kb)["observed"] == {"运行环境": ["测试"]}


def test_knowledge_ownership_and_cascade_delete(library):
    db, kb = library
    body = FieldSchema(fields=[ENV])
    for access in [
        lambda: field_schema.read(db, Identity("outsider", role="admin"), kb),
        lambda: field_schema.update(db, Identity("outsider", role="admin"), kb, body),
    ]:
        with pytest.raises(Problem) as exc:
            access()
        assert exc.value.status == 404
    viewer = Identity(OWNER.user_id, role="viewer")
    assert field_schema.read(db, viewer, kb) == DEFAULT
    with pytest.raises(Problem) as exc:
        field_schema.update(db, viewer, kb, body)
    assert exc.value.status == 403
    field_schema.update(db, OWNER, kb, body)
    db.delete_base(OWNER, kb, "技术文档")
    with db.connect() as conn:
        assert conn.execute("SELECT count(*) FROM field_schemas").fetchone()[0] == 0


def test_writes_are_atomic_and_stale_writers_rejected(library, monkeypatch):
    db, kb = library
    barrier = Barrier(2)

    def save(name):
        barrier.wait(timeout=5)
        try:
            field_schema.update(db, OWNER, kb, FieldSchema(fields=[{**ENV, "name": name}]))
            return 200
        except Problem as exc:
            return exc.status

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(save, ("甲", "乙"))) == [200, 409]
    before = state(db, kb)
    assert before[1] == 1 and len(before[2]) == 1

    def fail(*args):
        raise sqlite3.IntegrityError()

    monkeypatch.setattr(field_schema, "audit", fail)
    with pytest.raises(sqlite3.IntegrityError):
        field_schema.update(db, OWNER, kb, FieldSchema(revision=1))
    assert state(db, kb) == before
    assert field_schema.read(db, OWNER, kb)["fields"]


def test_concurrent_first_schema_and_legacy_write_cannot_commit_incompatible_states(library):
    db, kb = library
    doc = add(db, kb)["doc_id"]
    barrier = Barrier(2)

    def operation(schema):
        barrier.wait(timeout=5)
        try:
            if schema:
                field_schema.update(db, OWNER, kb, FieldSchema(fields=[ENV]))
            else:
                metadata.update(db, OWNER, kb, doc, metadata.Metadata(dimensions={"标签": ["甲"]}))
            return "ok"
        except Problem as exc:
            return exc.code

    with ThreadPoolExecutor(max_workers=2) as pool:
        status = list(pool.map(operation, [True, False]))
    assert status in [["ok", "invalid_metadata"], ["field_schema_in_use", "ok"]]
    with db.scope(OWNER, kb) as conn:
        fields = field_schema.load(conn, kb)
    dimensions = metadata.read(db, OWNER, kb, doc)["dimensions"]
    assert not fields.conflict(dimensions)


def test_editor_can_label_document_but_cannot_change_library_vocabulary(library):
    db, kb = library
    doc = add(db, kb)["doc_id"]
    field_schema.update(db, OWNER, kb, FieldSchema(fields=[ENV]))
    with db.scope(OWNER, kb, manage=True) as conn:
        conn.execute("UPDATE bases SET owner='manager' WHERE id=?", (kb,))
        conn.execute("INSERT INTO members VALUES (?, ?, 'write')", (kb, OWNER.user_id))
    assert field_schema.read(db, OWNER, kb)["revision"] == 1
    metadata.update(db, OWNER, kb, doc, metadata.Metadata(dimensions={"运行环境": ["生产"]}))
    with pytest.raises(Problem) as exc:
        field_schema.update(db, OWNER, kb, FieldSchema(revision=1))
    assert exc.value.status == 403
    assert field_schema.read(db, OWNER, kb)["observed"] == {"运行环境": ["生产"]}
