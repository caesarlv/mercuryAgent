"""先按生效日期和已知条件定范围，再用命中的文档判断是否需要追问。"""

import json
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field, model_validator

from . import field_schema, metadata, sections
from .config import Identity, Problem
from .database import Database, require_agent_access
from .self_query import EXCEPT, NEGATED, Compiled, Predicate, compile_question

_MAX_DIMENSIONS = 16
_DAY = re.compile(
    r"(截至|截止到|生效日[为是：:]?|按)\s*(\d{4})[-年/](\d{1,2})[-月/](\d{1,2})(?!\d)日?"
)
_POLICY_DATE = re.compile(
    r"\s*(?:当天|当日|时)?的?\s*(?:生效|有效|适用|版本|口径|政策|条款|制度|规则|标准|"
    r"规定|手册|文件|为准|为基准|[，,]?\s*查)"
)
_JOIN = re.compile(r"\s*(?:、|和|与|或|以及|或者|及)\s*")


class QueryScope(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    dimensions: dict[str, str] = Field(default_factory=dict, max_length=_MAX_DIMENSIONS)
    as_of: str | None = None
    filters: list[Predicate] = Field(default_factory=list, max_length=32)

    @model_validator(mode="after")
    def normalize(self):
        clean = metadata.Metadata(
            dimensions={k: [v] for k, v in self.dimensions.items()}, valid_from=self.as_of
        )
        self.dimensions = {k: v[0] for k, v in clean.dimensions.items()}
        return self

    @classmethod
    def resume(cls, pending: dict, current: "QueryScope | None") -> "QueryScope":
        """客户端每轮可重复发送固定条件。保留上轮从问题中补齐的其他字段和范围。"""
        previous = cls.model_validate(pending["scope"])
        if not current:
            return previous
        supplied = set(current.dimensions) | {term.field for term in current.filters}
        dimensions = {k: v for k, v in previous.dimensions.items() if k not in supplied}
        filters = [term for term in previous.filters if term.field not in supplied]
        try:
            return cls(
                dimensions={**dimensions, **current.dimensions},
                filters=[*filters, *current.filters],
                as_of=current.as_of or previous.as_of,
            )
        except ValueError as exc:
            raise Problem(422, "invalid_scope", "合并后的条件过多，请重新提出完整问题。") from exc


def _as_of(question: str) -> str | None:
    # 订单日期、申请时间等事件由业务条款判断，不能自动充当文档有效日期。
    for found in _DAY.finditer(question):
        if found[1] == "按" and not _POLICY_DATE.match(question[found.end() :]):
            continue
        try:
            return date(*map(int, found.groups()[1:])).isoformat()
        except ValueError as exc:
            raise Problem(422, "invalid_day", "请指定有效的查询日期。") from exc
    return None


def _matched(question: str, values: set[str], *, excluded: set[str] | None = None) -> set[str]:
    """仅去掉同一段文字中被长名完全覆盖的短名，独立出现的两个对象都保留。"""
    spans = []
    for value in values:
        if len(value) < 2 and question != value:
            continue
        pattern = re.escape(value)
        if value.isascii():
            pattern = rf"(?<![\w-]){pattern}(?![\w-])"
        for m in re.finditer(pattern, question, flags=re.ASCII):
            spans.append((m.start(), m.end(), value))
    groups: list[tuple[int, int, set[str]]] = []
    covered = 0
    for start, end, value in sorted(spans, key=lambda item: (item[0], -item[1])):
        if end <= covered:
            continue
        # 「排除甲、乙」和「甲与乙以外」均不能选中列表的另一项。
        if groups and _JOIN.fullmatch(question[covered:start]):
            start, _, items = groups.pop()
            items.add(value)
        else:
            items = {value}
        groups.append((start, end, items))
        covered = end
    matches = set()
    for start, end, items in groups:
        if NEGATED.search(question[:start]) or EXCEPT.match(question[end:]):
            if excluded is not None:
                excluded.update(items)
            continue
        matches.update(items)
    return matches


@dataclass
class Branch:
    rule: dict
    chunks: set[str] = field(default_factory=set)


def _branches(conn, kb: str, rules: dict[str, dict]) -> dict[str, dict[str, Branch]]:
    """只读被标注版本的路径和主键。同一路径的所有切片共享一次继承计算。"""
    paths = sections.catalog(conn, kb)
    if not paths:
        return {}
    result = {}
    for doc, path, chunk in conn.execute(
        """SELECT d.id,c.section,c.chunk_id FROM documents d JOIN versions v
           ON v.document_id=d.id AND v.version=d.active_version
           JOIN chunks c ON c.job_id=v.job_id WHERE d.kb_id=? AND v.status='ready'
           AND d.id IN (SELECT value FROM json_each(?))""",
        (kb, json.dumps(list(paths))),
    ):
        groups = result.setdefault(doc, {})
        if path not in groups:
            base = rules.get(doc, {})
            dimensions = dict(base.get("dimensions", {}))
            inherited = {}
            parts = path.split(" > ")
            for i in range(1, len(parts) + 1):
                prefix = " > ".join(parts[:i])
                for key, values in paths[doc].get(prefix, {}).items():
                    dimensions[key] = values
                    inherited[key] = prefix
            rule = {**base, "dimensions": dimensions}
            if inherited:
                rule["section_fields"] = inherited
            groups[path] = Branch(rule)
        groups[path].chunks.add(chunk)
    return result


@dataclass
class Plan:
    generation: int
    semantic: bool
    scope: QueryScope
    rules: dict[str, dict]
    allowed: frozenset[str] | None
    ambiguous: str = ""
    compiled: Compiled | None = None
    total: int = 0
    branches: dict[str, dict[str, Branch]] = field(default_factory=dict)
    excluded_chunks: frozenset[str] = frozenset()
    incomplete: set[str] = field(default_factory=set)

    def _rule(self, row: dict) -> dict:
        doc = row["doc_id"]
        branch = self.branches.get(doc, {}).get(row.get("section", ""))
        return branch.rule if branch else self.rules.get(doc, {})

    def active_fields(self) -> set[str]:
        active = set()
        for doc in self.allowed or ():
            if doc in self.branches:
                for branch in self.branches[doc].values():
                    if not branch.chunks.issubset(self.excluded_chunks):
                        active.update(branch.rule["dimensions"])
            else:
                active.update(self.rules.get(doc, {}).get("dimensions", {}))
        return active

    def _filter(self, expr: Compiled) -> None:
        required = {d.name for d in expr.schema.fields if d.required}
        excluded = set()
        allowed = set()

        def matches(dimensions: dict) -> bool:
            return required.issubset(dimensions) and all(
                key not in expr.options or not expr.options[key].isdisjoint(choices)
                for key, choices in dimensions.items()
            )

        for doc in self.allowed or ():
            if doc not in self.branches:
                values = self.rules.get(doc, {}).get("dimensions", {})
                if matches(values):
                    allowed.add(doc)
                elif not required.issubset(values):
                    self.incomplete.add(doc)
                continue
            # 章节可覆盖整份文档的任一业务字段，不能先按整份文档删掉候选。
            rejected = set()
            complete = False
            for branch in self.branches[doc].values():
                values = branch.rule["dimensions"]
                complete |= required.issubset(values)
                if matches(values):
                    allowed.add(doc)
                else:
                    rejected.update(branch.chunks)
            if doc in allowed:
                excluded.update(rejected)
            elif not complete:
                self.incomplete.add(doc)
        self.allowed = frozenset(allowed)
        self.excluded_chunks = frozenset(excluded)

    def narrow(self) -> None:
        """把一个字段的所有约束求交，再检查文档的某一个值能否同时满足它们。"""
        expr = self.compiled
        if expr is None:
            return
        self.ambiguous = expr.ambiguous
        self.scope.dimensions = {}
        self.scope.filters = []
        for clause in expr.clauses:
            # 追问时保留已确认的独立条件，丢弃有冲突的字段，允许下一句重新指定。
            if clause["field"] in expr.conflicts:
                continue
            if clause["op"] == "eq":
                self.scope.dimensions[clause["field"]] = clause["values"][0]
            else:
                self.scope.filters.append(
                    Predicate.model_validate({k: clause[k] for k in ("field", "op", "values")})
                )
        if len(self.scope.filters) > 32:
            raise Problem(422, "invalid_scope", "比较和多选条件合计最多支持 32 项。")
        if self.ambiguous or any(not values for values in expr.options.values()):
            self.allowed = frozenset()
        elif self.allowed is not None:
            self._filter(expr)

    def details(self) -> dict:
        if self.compiled is None:
            return {}
        return {
            "query_plan": {
                "schema_revision": self.compiled.schema.revision,
                "filters": self.compiled.clauses,
                "total_documents": self.total,
                "eligible_documents": len(self.allowed) if self.allowed is not None else self.total,
                "required_fields": [d.name for d in self.compiled.schema.fields if d.required],
                "incomplete_documents": len(self.incomplete),
                "excluded_chunks": len(self.excluded_chunks),
            }
        }

    def retrieval_text(self, question: str) -> str:
        if not self.compiled:
            return question
        active = {name for rule in self.rules.values() for name in rule["dimensions"]}
        for groups in self.branches.values():
            for branch in groups.values():
                active.update(branch.rule["dimensions"])
        return self.compiled.search_text(question, active)

    def clarification(self, hits: list[dict]) -> str:
        if self.ambiguous:
            return self.ambiguous
        # 只对相关文档中声明过的维度追问，不要求用户填全库表单。
        catalog = (
            {d.name for d in self.compiled.schema.fields if d.catalog_only}
            if self.compiled
            else set()
        )
        for row in hits:
            for name in self._rule(row).get("dimensions", {}):
                if name in catalog:
                    continue
                if name not in self.scope.dimensions and not (
                    self.compiled and name in self.compiled.options
                ):
                    choices = sorted(
                        {
                            v
                            for hit in hits
                            for v in self._rule(hit).get("dimensions", {}).get(name, [])
                        }
                    )
                    hint = "、".join(choices[:5])[:160]
                    return f"请确认本次查询的{name}（{hint}）。"
        return ""

    def annotate(self, hits: list[dict]) -> None:
        for hit in hits:
            if rule := self._rule(hit):
                hit["applicability"] = rule


def plan(
    db: Database,
    actor: Identity,
    kb: str,
    question: str,
    scope: QueryScope | None = None,
    *,
    agent: bool = True,
    answer: bool = False,
    expected_revision: int | None = None,
) -> Plan:
    with db.scope(actor, kb) as conn:
        if agent:
            require_agent_access(conn, kb, actor.agent_name)
        gen, semantic = conn.execute(
            "SELECT generation,semantic FROM bases WHERE id=?", (kb,)
        ).fetchone()
        schema = field_schema.load(conn, kb)
        if expected_revision is not None and expected_revision != schema.revision:
            raise Problem(409, "field_schema_changed", "字段定义已变化，请重新提出完整问题。")
        configured = metadata.catalog(conn, kb)
        docs = (
            {
                row[0]
                for row in conn.execute(
                    "SELECT id FROM documents WHERE kb_id=? AND active_version IS NOT NULL", (kb,)
                )
            }
            if configured or schema.fields
            else set()
        )
        rules = {d: rule for d, rule in configured.items() if d in docs}
        branches = _branches(conn, kb, rules) if schema.fields else {}
    selected = scope.model_copy(deep=True) if scope else QueryScope()
    if schema.fields:
        predicates = [
            Predicate(field=k, op="eq", values=[v]) for k, v in selected.dimensions.items()
        ]
        compiled = compile_question(
            schema, question, [*predicates, *selected.filters], answer=answer
        )
        ambiguous = compiled.ambiguous
    else:
        if selected.filters:
            raise Problem(422, "invalid_scope", "请先为当前库配置元数据模型。")
        compiled = None
        ambiguous = _legacy_match(selected, rules, question)
    if any(rule["valid_from"] or rule["valid_to"] for rule in rules.values()):
        selected.as_of = (
            selected.as_of
            or _as_of(question)
            or datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat()
        )
    eligible = set() if ambiguous else set(docs)
    for doc, rule in rules.items():
        if (
            rule["valid_from"]
            and selected.as_of < rule["valid_from"]
            or rule["valid_to"]
            and selected.as_of > rule["valid_to"]
            or compiled is None
            and any(
                k in selected.dimensions and selected.dimensions[k] not in vs
                for k, vs in rule["dimensions"].items()
            )
        ):
            eligible.discard(doc)
    result = Plan(
        gen,
        bool(semantic),
        selected,
        rules,
        frozenset(eligible) if rules or compiled else None,
        ambiguous,
        compiled,
        len(docs),
        branches,
    )
    result.narrow()
    return result


def _legacy_match(selected: QueryScope, rules: dict[str, dict], question: str) -> str:
    """尚未建模的老库沿用已标注值的精确匹配。"""
    vocabulary: dict[str, set[str]] = {}
    for rule in rules.values():
        for key, choices in rule["dimensions"].items():
            vocabulary.setdefault(key, set()).update(choices)
    for key, value in selected.dimensions.items():
        if key not in vocabulary or value not in vocabulary[key]:
            raise Problem(422, "invalid_scope", "指定的条件未在当前库中定义，请核对维度和值。")
    ambiguous = ""
    for key, values in vocabulary.items():
        excluded: set[str] = set()
        found = _matched(question, values, excluded=excluded)
        if excluded and (not found or excluded & found or selected.dimensions.get(key) in excluded):
            selected.dimensions.pop(key, None)
            ambiguous = f"请确认本次要查询的{key}。"
        elif len(found) > 1 or (
            found and key in selected.dimensions and selected.dimensions[key] not in found
        ):
            ambiguous = f"本次出现了不同的{key}，请确认要查询哪一个？"
        elif found:
            selected.dimensions[key] = next(iter(found))
    # 每份文档各自合法，不代表跨文档推断出的维度并集也合法。不可静默丢弃条件。
    if len(selected.dimensions) > _MAX_DIMENSIONS:
        raise Problem(422, "invalid_scope", f"查询条件最多支持 {_MAX_DIMENSIONS} 个维度。")
    return ambiguous
