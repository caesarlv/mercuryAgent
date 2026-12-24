"""章节标注按已完成索引的版本保存，路径来自实际切片，继承和筛选交给查询侧。"""

import json
import sqlite3
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator

from . import documents, field_schema, metadata
from .config import Identity, Problem
from .database import Database, audit

type Dimensions = dict[str, list[str]]
type Scopes = dict[str, Dimensions]
Revision = Annotated[int, Field(ge=0, le=2**53 - 1)]


class SectionScope(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    section: str = Field(min_length=1)
    dimensions: dict[field_schema.Name, field_schema.Values] = Field(max_length=16)

    @field_validator("dimensions")
    @classmethod
    def normalize(cls, dimensions: Dimensions) -> Dimensions:
        return metadata.Metadata.normalize(dimensions)


class SectionEdit(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    revision: Revision
    schema_revision: Revision
    sections: list[SectionScope]


def catalog(conn: sqlite3.Connection, kb: str) -> dict[str, Scopes]:
    """在调用方的授权快照中，只取当前生效的已就绪版本及其显式标注。"""
    rows = conn.execute(
        """SELECT d.id,s.section,s.dimensions FROM documents d
           JOIN versions v ON v.document_id=d.id AND v.version=d.active_version
           JOIN section_scopes s ON s.job_id=v.job_id
           WHERE d.kb_id=? AND v.status='ready'""",
        (kb,),
    )
    result = {}
    for doc, path, dimensions in rows:
        result.setdefault(doc, {})[path] = json.loads(dimensions)
    return result


def _paths(conn: sqlite3.Connection, job: str) -> dict[str, int]:
    # 按文档顺序列出真实路径。没有直接正文的父标题也可标注，计数包含全部后代。
    counts = {}
    for section, count in conn.execute(
        """SELECT section,count(*) FROM chunks WHERE job_id=? AND section!=''
           GROUP BY section ORDER BY min(position)""",
        (job,),
    ):
        parts = section.split(" > ")
        for depth in range(1, len(parts) + 1):
            path = " > ".join(parts[:depth])
            if path.strip():
                counts[path] = counts.get(path, 0) + count
    return counts


def _snapshot(conn: sqlite3.Connection, kb: str, job: str) -> tuple[int, Scopes]:
    if documents.version(conn, kb, job)["status"] != "ready":
        raise Problem(409, "document_not_ready", "请等待该版本完成索引后再设置章节范围。")
    row = conn.execute(
        "SELECT revision FROM section_scope_revisions WHERE job_id=?", (job,)
    ).fetchone()
    if not row:
        return 0, {}
    stored = conn.execute("SELECT section,dimensions FROM section_scopes WHERE job_id=?", (job,))
    return row[0], {path: json.loads(raw) for path, raw in stored}


def _result(revision: int, schema_revision: int, counts: dict[str, int], scopes: Scopes) -> dict:
    return {
        "revision": revision,
        "schema_revision": schema_revision,
        "sections": [
            {"section": path, "dimensions": scopes.get(path, {}), "chunk_count": count}
            for path, count in counts.items()
        ],
    }


def read(db: Database, actor: Identity, kb: str, job: str) -> dict:
    with db.scope(actor, kb) as conn:
        revision, scopes = _snapshot(conn, kb, job)
        schema = field_schema.load(conn, kb)
        return _result(revision, schema.revision, _paths(conn, job), scopes)


def update(db: Database, actor: Identity, kb: str, job: str, body: SectionEdit) -> dict:
    with db.scope(actor, kb, write=True) as conn:
        revision, current = _snapshot(conn, kb, job)
        schema = field_schema.load(conn, kb)
        if schema.revision != body.schema_revision:
            raise Problem(409, "field_schema_changed", "字段定义已更新，请重新读取后再保存。")
        if not schema.fields:
            raise Problem(409, "schema_required", "请先为知识库配置字段定义。")
        if revision != body.revision:
            raise Problem(409, "section_scopes_changed", "章节范围已更新，请重新读取后再保存。")
        counts = _paths(conn, job)
        if len({item.section for item in body.sections}) != len(body.sections):
            raise Problem(422, "duplicate_section", "同一章节路径不能提交多次。")
        scopes = {}
        for item in body.sections:
            if item.section not in counts:
                raise Problem(422, "invalid_section", "请使用该版本的完整章节路径。")
            if reason := schema.conflict(item.dimensions):
                raise Problem(422, "invalid_metadata", reason)
            if item.dimensions:
                scopes[item.section] = item.dimensions
        if scopes != current:
            revision += 1
            conn.execute(
                """INSERT INTO section_scope_revisions(job_id,revision) VALUES (?,?)
                   ON CONFLICT(job_id) DO UPDATE SET revision=excluded.revision""",
                (job, revision),
            )
            conn.execute("DELETE FROM section_scopes WHERE job_id=?", (job,))
            conn.executemany(
                "INSERT INTO section_scopes(job_id,section,dimensions) VALUES (?,?,?)",
                (
                    (job, path, json.dumps(dims, ensure_ascii=False, separators=(",", ":")))
                    for path, dims in scopes.items()
                ),
            )
            conn.execute("UPDATE bases SET generation=generation+1 WHERE id=?", (kb,))
            audit(conn, actor, kb, "section_scopes_updated", job)
        return _result(revision, schema.revision, counts, scopes)
