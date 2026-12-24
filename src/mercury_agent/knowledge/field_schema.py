"""每个知识库单独维护查询词表。在同一写事务内检查字段定义和已标注的文档。"""

import json
import re
import sqlite3
import unicodedata
from decimal import Decimal
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .config import Identity, Problem
from .database import Database, audit

Name = Annotated[str, Field(min_length=1, max_length=40)]
Value = Annotated[str, Field(min_length=1, max_length=80)]
Values = Annotated[list[Value], Field(min_length=1, max_length=32)]
_Aliases = Annotated[list[Value], Field(max_length=8)]
_VERSION = re.compile(r"(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){0,7}")
_NUMBER = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?")
_RESERVED = {"__proto__", "prototype", "constructor"}


def normalize(text: str) -> str:
    """匹配时合并兼容字符与大小写，写入文档时仍保留管理员指定的标准拼写。"""
    return unicodedata.normalize("NFKC", text).strip().casefold()


def clean_label(text: str) -> str:
    text = unicodedata.normalize("NFC", text.strip(" 　"))
    if not text or not text.isprintable() or "<" in text or ">" in text:
        raise ValueError("维度名和值不能为空，不能包含控制字符或尖括号。")
    return text


def clean_name(text: str) -> str:
    name = clean_label(text)
    if normalize(name) in _RESERVED:
        raise ValueError("请避免使用保留名称。")
    return name


class FieldDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    name: Name
    description: str = Field(default="", max_length=240)
    kind: Literal["enum", "version", "number"] = "enum"
    values: Values
    aliases: dict[Value, _Aliases] = Field(default_factory=dict, max_length=32)
    # 旧库没有这两个键，默认值不占用现有定义的容量预算。
    required: bool = Field(default=False, exclude_if=lambda value: not value)
    catalog_only: bool = Field(default=False, exclude_if=lambda value: not value)

    def vocabulary(self) -> dict[str, str]:
        """字段内的标准值及别名共享同一命名空间，跨字段同名由查询阶段消歧。"""
        result = {}
        for value in self.values:
            for term in (value, *self.aliases.get(value, ())):
                key = normalize(term)
                if key in result:
                    raise ValueError(f"字段「{self.name}」的值或别名「{term}」重复。")
                result[key] = value
        return result

    @model_validator(mode="after")
    def check_field(self) -> Self:
        self.name = clean_name(self.name)
        self.description = self.description.strip(" 　")
        if self.description:
            self.description = clean_label(self.description)
        self.values = [clean_label(value) for value in self.values]
        if self.kind == "version":
            if not all(_VERSION.fullmatch(value) for value in self.values):
                raise ValueError("版本号须由 1 至 8 段无前导零的整数构成。")
        if self.kind == "number":
            if not all(_NUMBER.fullmatch(value) for value in self.values):
                raise ValueError("请使用无前导零的十进制整数或小数。")
            numbers = [Decimal(value) for value in self.values]
            if any(n.is_signed() and n.is_zero() for n in numbers):
                raise ValueError("数值不能为负零。")
            if len(set(numbers)) != len(numbers):
                raise ValueError("同一字段不能有数值相等的选项。")
        aliases = {}
        for key, terms in self.aliases.items():
            value = clean_name(key)
            if value not in self.values or value in aliases:
                raise ValueError("别名的键必须是唯一且已定义的标准值。")
            aliases[value] = [clean_label(term) for term in terms]
        self.aliases = aliases
        self.vocabulary()
        return self


class FieldSchema(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    revision: int = Field(default=0, ge=0, le=2**53 - 1)
    fields: list[FieldDefinition] = Field(default_factory=list, max_length=16)

    @model_validator(mode="after")
    def check_schema(self) -> Self:
        if len({normalize(field.name) for field in self.fields}) != len(self.fields):
            raise ValueError("同一知识库不能包含重复的字段名。")
        if sum(len(field.values) for field in self.fields) > 128:
            raise ValueError("一套字段定义最多包含 128 个标准值。")
        if len(self.encode_fields().encode()) > 16 * 1024:
            raise ValueError("字段定义超过 16 KiB，请精简描述或别名。")
        return self

    def encode_fields(self) -> str:
        items = [field.model_dump() for field in self.fields]
        return json.dumps(items, ensure_ascii=False, separators=(",", ":"))

    def conflict(self, dimensions: dict[str, list[str]]) -> str:
        """空表沿用自由维度。已配置的库只允许文档保存标准值，别名供查询与抽取使用。"""
        if not self.fields:
            return ""
        allowed = {field.name: set(field.values) for field in self.fields}
        for name, values in dimensions.items():
            if name not in allowed:
                return f"缺少字段「{name}」。"
            for value in values:
                if value not in allowed[name]:
                    return f"字段「{name}」未定义标准值「{value}」。"
        return ""


def load(conn: sqlite3.Connection, kb: str) -> FieldSchema:
    """调用方必须先用 db.scope 授权，保证定义与库代次来自同一个快照。"""
    row = conn.execute("SELECT revision,fields FROM field_schemas WHERE kb_id=?", (kb,)).fetchone()
    if row is None:
        return FieldSchema()
    return FieldSchema(revision=row["revision"], fields=json.loads(row["fields"]))


def _observed(conn: sqlite3.Connection, kb: str) -> dict[str, list[str]]:
    # 包含尚未发布的文档及历史版本的章节，避免发布或回滚时出现失效配置。
    rows = conn.execute(
        """WITH labels AS (
              SELECT m.dimensions FROM documents d JOIN document_metadata m ON m.doc_id=d.id
              WHERE d.kb_id=:kb
              UNION ALL
              SELECT s.dimensions FROM documents d JOIN versions v ON v.document_id=d.id
              JOIN section_scopes s ON s.job_id=v.job_id WHERE d.kb_id=:kb
           )
           SELECT DISTINCT field.key,choice.value FROM labels
           JOIN json_each(labels.dimensions) field JOIN json_each(field.value) choice
           ORDER BY field.key,choice.value""",
        {"kb": kb},
    )
    result = {}
    for key, value in rows:
        result.setdefault(key, []).append(value)
    return result


def read(db: Database, actor: Identity, kb: str) -> dict:
    with db.scope(actor, kb) as conn:
        return {**load(conn, kb).model_dump(), "observed": _observed(conn, kb)}


def update(
    db: Database,
    actor: Identity,
    kb: str,
    body: FieldSchema,
    *,
    expected_generation: int | None = None,
) -> dict:
    with db.scope(actor, kb, manage=True) as conn:
        current = load(conn, kb)
        if current.revision != body.revision:
            raise Problem(409, "field_schema_changed", "字段定义已更新，请重新读取后再保存。")
        if (
            expected_generation is not None
            and conn.execute("SELECT generation FROM bases WHERE id=?", (kb,)).fetchone()[0]
            != expected_generation
        ):
            raise Problem(409, "index_changed", "资料发生了变化，请重新发现并核对字段。")
        if (
            not body.fields
            and conn.execute(
                """SELECT 1 FROM documents d JOIN versions v ON v.document_id=d.id
               JOIN section_scopes s ON s.job_id=v.job_id WHERE d.kb_id=? LIMIT 1""",
                (kb,),
            ).fetchone()
        ):
            raise Problem(
                409, "field_schema_in_use", "请先清除所有版本的章节标注，再删除字段定义。"
            )
        observed = _observed(conn, kb)
        if reason := body.conflict(observed):
            raise Problem(409, "field_schema_in_use", f"已有文档或章节使用了该配置。{reason}")
        if current.fields != body.fields:
            current = body.model_copy(update={"revision": current.revision + 1})
            conn.execute(
                """INSERT INTO field_schemas(kb_id,fields,revision) VALUES (?,?,?)
                   ON CONFLICT(kb_id) DO UPDATE SET
                   fields=excluded.fields,revision=excluded.revision""",
                (kb, current.encode_fields(), current.revision),
            )
            conn.execute("UPDATE bases SET generation=generation+1 WHERE id=?", (kb,))
            audit(conn, actor, kb, "field_schema_updated", str(current.revision))
        return {**current.model_dump(), "observed": observed}
