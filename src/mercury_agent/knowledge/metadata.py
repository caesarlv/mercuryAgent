"""逻辑文档的可选适用范围。日期按自然日比较，首尾两天均有效。"""

import json
import sqlite3
from datetime import date
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from . import field_schema, graph_groups
from .config import Identity, Problem
from .database import Database, audit, missing

_Day = Annotated[str, Field(pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")]


class Metadata(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    dimensions: dict[field_schema.Name, field_schema.Values] = Field(
        default_factory=dict, max_length=16
    )
    valid_from: _Day | None = None
    valid_to: _Day | None = None
    revision: int = Field(default=0, ge=0, le=2**53 - 1)

    @field_validator("dimensions")
    @classmethod
    def normalize(cls, dimensions: dict[str, list[str]]) -> dict[str, list[str]]:
        if sum(map(len, dimensions.values())) > 128:
            raise ValueError("一份文档的维度值总数不能超过 128。")
        result = {}
        # 在构造规范化后的字典之前检查重名，避免两个不同输入静默覆盖。
        for key, values in dimensions.items():
            name = field_schema.clean_name(key)
            if name in result:
                raise ValueError("请避免使用保留名称或重复的维度名。")
            normalized = [field_schema.clean_label(v) for v in values]
            if len(set(normalized)) != len(normalized):
                raise ValueError("同一维度的取值不能重复。")
            result[name] = normalized
        return result

    @field_validator("valid_from", "valid_to")
    @classmethod
    def calendar_day(cls, value: str | None) -> str | None:
        if value is not None:
            try:
                date.fromisoformat(value)
            except ValueError as exc:
                raise ValueError("日期必须为有效的 YYYY-MM-DD 自然日。") from exc
        return value

    @model_validator(mode="after")
    def bounds(self) -> Self:
        if self.valid_from and self.valid_to and self.valid_from > self.valid_to:
            raise ValueError("失效日期不能早于生效日期。")
        return self


def _decode(row: sqlite3.Row) -> dict:
    return {
        "dimensions": json.loads(row["dimensions"]) if row["revision"] else {},
        "valid_from": row["valid_from"],
        "valid_to": row["valid_to"],
        "revision": row["revision"] or 0,
    }


def _read(conn: sqlite3.Connection, kb: str, doc_id: str) -> dict:
    row = conn.execute(
        """SELECT m.dimensions,m.valid_from,m.valid_to,m.revision FROM documents d
           LEFT JOIN document_metadata m ON m.doc_id=d.id WHERE d.kb_id=? AND d.id=?""",
        (kb, doc_id),
    ).fetchone()
    if row is None:
        raise missing()
    return _decode(row)


def read(db: Database, actor: Identity, kb: str, doc_id: str) -> dict:
    with db.scope(actor, kb) as conn:
        return _read(conn, kb, doc_id)


def catalog(conn: sqlite3.Connection, kb: str) -> dict[str, dict]:
    """在调用方已授权的 db.scope 快照内读取，仅返回实际设有条件的文档。"""
    rows = conn.execute(
        """SELECT m.doc_id,m.dimensions,m.valid_from,m.valid_to,m.revision
           FROM documents d JOIN document_metadata m ON m.doc_id=d.id
           WHERE d.kb_id=? AND
             (m.dimensions!='{}' OR m.valid_from IS NOT NULL OR m.valid_to IS NOT NULL)""",
        (kb,),
    )
    return {row["doc_id"]: _decode(row) for row in rows}


def update(
    db: Database,
    actor: Identity,
    kb: str,
    doc_id: str,
    body: Metadata,
    *,
    schema_revision: int | None = None,
    version_id: str | None = None,
    graph_enabled: bool = False,
) -> dict:
    # BEGIN IMMEDIATE 在读取 revision 前拿写锁。并发编辑、清空和删除都在此处串行。
    with db.scope(actor, kb, write=True) as conn:
        current = _read(conn, kb, doc_id)
        schema = field_schema.load(conn, kb)
        if schema_revision is not None and schema_revision != schema.revision:
            raise Problem(409, "stale_suggestion", "字段定义已更新，请重新抽取。")
        if (
            version_id is not None
            and not conn.execute(
                """SELECT 1 FROM documents d JOIN versions v
               ON v.document_id=d.id AND v.version=d.active_version
               WHERE d.kb_id=? AND d.id=? AND v.job_id=? AND v.status='ready'""",
                (kb, doc_id, version_id),
            ).fetchone()
        ):
            raise Problem(409, "stale_suggestion", "文档生效版本已变化，请重新抽取。")
        if current["revision"] != body.revision:
            raise Problem(409, "metadata_changed", "文档适用范围已更新，请重新读取后再保存。")
        if reason := schema.conflict(body.dimensions):
            raise Problem(422, "invalid_metadata", reason)
        item = body.model_dump(include=set(Metadata.model_fields))
        if item == current:
            return current
        item["revision"] += 1
        conn.execute(
            """INSERT INTO document_metadata(doc_id,dimensions,valid_from,valid_to,revision)
               VALUES (?,?,?,?,?) ON CONFLICT(doc_id) DO UPDATE SET
                 dimensions=excluded.dimensions,valid_from=excluded.valid_from,
                 valid_to=excluded.valid_to,revision=excluded.revision""",
            (
                doc_id,
                json.dumps(item["dimensions"], ensure_ascii=False, separators=(",", ":")),
                body.valid_from,
                body.valid_to,
                item["revision"],
            ),
        )
        conn.execute("UPDATE bases SET generation=generation+1 WHERE id=?", (kb,))
        graph_groups.retire_groups(conn, kb, (doc_id,))
        if graph_enabled:
            graph_groups.queue_current(conn, kb, doc_id)
        audit(conn, actor, kb, "metadata_updated", doc_id)
        return item
