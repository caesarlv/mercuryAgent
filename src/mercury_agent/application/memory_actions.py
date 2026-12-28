"""一轮对话的记忆权限、变更预览和提交。模型只能提供业务内容和可见版本号。"""

import hashlib
import json
import re
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass

from mercury_agent.application import memory_decisions
from mercury_agent.application.memory_policy import safe_text
from mercury_agent.application.memory_ranking import match_scores
from mercury_agent.application.memory_store import MemoryStore, binding, candidates, put, target_for
from mercury_agent.application.profile import INSTRUCTIONS, NOTE, note_key, valid_field
from mercury_agent.connectors.context import current_user
from mercury_agent.connectors.weather import known_cities
from mercury_agent.core.errors import MemoryUnavailableError, ResourceConflictError

CITY = "weather_city"
LABELS = {INSTRUCTIONS: "个人指令", CITY: "默认天气城市"}


class MemoryActionError(Exception):
    """只包含允许回传给模型的错误说明。"""


@dataclass(frozen=True)
class Entry:
    kind: str
    key: str
    content: str
    version: str
    scope: str = "user"
    target: str = ""
    card_id: str = ""

    def public(self, user):
        # 版本随内容和所属范围变化。摘要用于并发校验，权限仍须由服务端查询决定。
        raw = json.dumps([user, asdict(self)], sort_keys=True)
        return {
            "memory_id": hashlib.sha256(raw.encode()).hexdigest()[:24],
            "title": "" if self.key.startswith(NOTE) else LABELS.get(self.key, self.key),
            "scope": self.scope,
            "kind": self.kind,
            "content": self.content,
        }


@dataclass(frozen=True)
class Change:
    action: str
    entry: Entry
    after: str
    needs_review: bool = True
    unchanged: bool = False

    def preview(self, user, call_id):
        info = self.entry.public(user)
        return {
            "type": "memory_change",
            "name": "memory_" + self.action,
            "tool_call_id": call_id,
            "action": self.action,
            "version": info["memory_id"],
            "scope": self.entry.scope,
            "target": self.entry.target,
            "title": info["title"],
            "before": self.entry.content,
            "after": self.after,
        }


@dataclass
class MemoryTurn:
    """通过 Runtime context 传递，不能把数据库对象、账号或授权函数交给模型。"""

    store: MemoryStore
    user: str
    agent: str
    thread: str
    message: str
    mode: Callable[[], str]
    review: dict | None = None
    event: dict | None = None
    matches: Callable[[str], Awaitable[tuple[dict, list]]] | None = None
    graph_search: Callable[["MemoryTurn", str], Awaitable[dict]] | None = None

    def receipt_on_error(self):
        """最终模型调用失败时仍可报告已经提交的结果，其他错误照常上报。"""
        if not self.event:
            return None
        data = self.event["data"]
        if data["status"] == "saved":
            result = {"add": "已新增记忆", "update": "已更新记忆", "delete": "已删除记忆"}[
                data["action"]
            ]
        else:
            result = {
                "failed": "记忆操作未完成，请核对记忆页",
                "rejected": "已取消记忆操作",
                "unchanged": "内容相同，记忆未变",
            }[data["status"]]
        return result + "。模型未能完成后续回复。"

    def check_conversation(self, db):
        if not db.execute(
            "SELECT 1 FROM conversations WHERE id=? AND user_id=? AND agent_name=?",
            (self.thread, self.user, self.agent),
        ).fetchone():
            raise MemoryActionError("当前会话不可用。")

    def guard(self, *, read=False, write=False):
        mode = self.mode()
        if (
            current_user() != self.user
            or (read and mode not in ("read", "read_write"))
            or (write and mode not in ("write", "read_write"))
        ):
            raise MemoryActionError("本次对话无此记忆操作权限。")

    def entries(self, db):
        for row in db.execute("SELECT * FROM user_profile WHERE user_id=?", (self.user,)):
            key = row["field"]
            if valid_field(key, row["value"]):
                yield Entry("profile", key, row["value"], row["updated_at"])
        city = db.execute(
            "SELECT weather_city,updated_at FROM memory_preferences WHERE user_id=?", (self.user,)
        ).fetchone()
        if city and safe_text(city[0]):
            yield Entry("profile", CITY, city[0], city[1])
        for row in candidates(db, self.user, self.agent, self.thread):
            if (
                row["kind"] in ("fact", "preference")
                and safe_text(row["content"])
                and safe_text(row["topic"])
            ):
                yield Entry(
                    row["kind"],
                    row["topic"],
                    row["content"],
                    row["created"],
                    row["scope"],
                    row["target"],
                    row["id"],
                )

    async def search(self, query):
        self.guard(read=True)
        scores = {}
        if self.matches and safe_text(query):
            try:
                scores, _ = await self.matches(query)
            except MemoryUnavailableError:
                pass
        # 检索期间可能撤权或修改条目，复核当前权限后再读可编辑版本。
        self.guard(read=True)

        def find(db):
            self.check_conversation(db)
            rows = sorted(self.entries(db), key=lambda row: row.version, reverse=True)
            items = [row.public(self.user) for row in rows]
            weights = match_scores(
                query,
                [row.card_id if row.kind == "fact" else None for row in rows],
                [i["title"] + " " + i["content"] for i in items],
                scores,
            )
            ranked = sorted(zip(weights, items, strict=True), key=lambda pair: -pair[0])
            return [item for score, item in ranked if score or not query.strip()][:10]

        return await self.store.run(find)

    def prepare(
        self,
        db,
        action,
        *,
        content="",
        memory_id="",
        scope="default",
        field="note",
        evidence="",
        append=False,
    ):
        """首次预览和提交共用校验。确认期间不能持有 SQLite 锁。"""
        self.guard(read=action != "add", write=True)
        content = content.strip()
        self.check_conversation(db)
        if action != "delete" and (
            not safe_text(content) or not safe_text(self.message) or "\x00" in content
        ):
            raise MemoryActionError("内容为空、含敏感信息或用户要求不记录，未保存。")
        rows = list(self.entries(db))
        if action == "add":
            project, default = binding(db, self.user, self.agent, self.thread)
            scope = default if scope == "default" else scope
            try:
                target = target_for(scope, self.agent, project)
            except ResourceConflictError:
                raise MemoryActionError("当前对话未绑定此范围，未保存。") from None
            if field != "note" and scope != "user":
                raise MemoryActionError("个人指令和默认天气城市仅支持账号范围。")
            key = note_key(content) if field == "note" else field
            kind = "profile" if scope == "user" else "preference"
            entry = Entry(kind, key, "", "", scope, target)
            for old in rows:
                if (old.scope, old.target, old.kind) != (scope, target, kind):
                    continue
                if old.key == key or (
                    key.startswith(NOTE) and old.key.startswith(NOTE) and old.content == content
                ):
                    if old.content == content:
                        return Change(action, entry, content, unchanged=True)
                    raise MemoryActionError("已有该条目，未覆盖。如需修改，请在记忆管理页调整。")
            # 原文与保存指示必须分别取自本轮输入。整理、引用前文及变更默认范围都需确认。
            quote = evidence.strip()
            direct = (
                field == "note"
                and scope == default
                and content in self.message
                and bool(
                    re.search(
                        r"记住|记下|记一下|记好|存下|存一下|记录下|保存|长期保留|remember",
                        quote,
                        re.I,
                    )
                )
                and not re.search(
                    "不要|别|不用|无需|不必|取消|忘记|假设|举例|例如|如果|不想|不需要", self.message
                )
                and quote in self.message.replace(content, "")
            )
        else:
            entry = next((r for r in rows if r.public(self.user)["memory_id"] == memory_id), None)
            if not entry:
                raise MemoryActionError("条目已变化或不可用，未修改。请重新查询。")
            direct = False
            if append:
                if content == entry.content or content in entry.content.splitlines():
                    return Change(action, entry, entry.content, unchanged=True)
                content = entry.content + "\n" + content
        if entry.kind == "profile" and entry.key == CITY and content:
            if content not in known_cities(content):
                raise MemoryActionError("请提供单个有效的天气城市。")
        elif entry.kind == "profile":
            if not valid_field(entry.key, content):
                raise MemoryActionError("个人记忆限 500 字，个人指令限 800 字，请分条保存。")
        elif len(content) > 550 or (content and not safe_text(content)):
            raise MemoryActionError("记忆内容不合规或超过 550 字。")
        return Change(action, entry, content, not direct, content == entry.content)

    def commit(self, db, action, args, expected):
        ctx = memory_decisions.current.get()
        if (
            ctx
            and not db.execute(
                "SELECT 1 FROM memory_inputs WHERE message_id=? AND user_id=? AND thread=?",
                (ctx.message_id, self.user, self.thread),
            ).fetchone()
        ):
            raise MemoryActionError("原消息已清除，请重新发起操作。")
        change = self.prepare(db, action, **args)
        if not expected.needs_review:
            memory_decisions.mask_current(db, self, change.after)
        if change.unchanged:
            return False
        if change != expected:
            raise MemoryActionError("预览后记忆或范围发生变化，未修改。")
        memory_decisions.resolve(db, self)
        row, text = change.entry, change.after
        if row.key == CITY and row.kind == "profile":
            self.store.records.write_preferences(db, self.user, city=text, source="chat")
        elif row.kind == "profile":
            self.store.records.write_profile(
                db,
                self.user,
                {row.key: text},
                thread=self.thread,
                source="chat",
                default_on_demand=True,
                create_only=action == "add",
            )
        elif not text:
            self.store.review_card(db, self.user, row.card_id, "delete")
        else:
            # 自动提取的事实经本人确认修改后转为显式记忆，旧索引随旧版本失效。
            key = row.key
            if row.kind == "fact":
                # 事实主题可重复。转成独立笔记，避免把同主题的其他人当成被修改对象。
                key = note_key(text)
                if db.execute(
                    """SELECT 1 FROM memory_cards WHERE user_id=? AND scope=? AND target=?
                    AND kind='preference' AND topic=? AND state='active'""",
                    (self.user, row.scope, row.target, key),
                ).fetchone():
                    raise MemoryActionError("已有相同的显式记忆，请先核对。")
                memory_decisions.withdraw_fact(
                    db, self.user, row.scope, row.target, row.key, row.content, row.card_id
                )
                db.execute("UPDATE memory_cards SET state='superseded' WHERE id=?", (row.card_id,))
            put(
                db,
                self.user,
                scope=row.scope,
                target=row.target,
                kind="preference",
                topic=key,
                content=text,
                agent=self.agent,
                thread=self.thread,
                source="chat",
            )
        return True

    def record(self, action, status):
        changed = status == "saved"
        self.event = {
            "type": {"saved": "memory_saved", "failed": "memory_save_failed"}.get(
                status, "memory_unchanged"
            ),
            "data": {
                "source": "explicit",
                "count": int(changed),
                "action": action,
                "status": status,
            },
        }
