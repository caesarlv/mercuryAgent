"""一轮完成后先登记任务，单进程后台提取个人事实并整理工具经验。"""

import asyncio
import json
import logging
import time
from datetime import UTC, datetime, timedelta
from typing import Literal
from uuid import uuid4
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field

from mercury_agent.application import memory_decisions as decisions
from mercury_agent.application import memory_index, memory_native, memory_suggestions
from mercury_agent.application import memory_session as session
from mercury_agent.application.local_data import _now
from mercury_agent.application.memory_policy import MAX_CAPTURE_CHARS, allow_capture, safe_text
from mercury_agent.application.memory_store import (
    binding,
    normalized,
    put,
    target_for,
    tool_subject,
)

logger = logging.getLogger(__name__)
trace = logging.getLogger("mercury_agent.memory_jobs")


class SessionFact(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    topic: str = Field(min_length=1, max_length=40)
    text: str = Field(min_length=2, max_length=300)
    evidence: str = Field(min_length=2, max_length=500)
    anchor: str = Field(default="", max_length=300)
    period: Literal["week", "month"] | None = None
    days: int | None = Field(default=None, ge=1, le=365)
    confidence: float = Field(ge=0, le=1)
    importance: float = Field(ge=0, le=1)
    # 旧模型的 upsert 没有目标时只能新增，不能按主题猜测要覆盖谁。
    action: Literal["add", "update", "upsert", "retract", "suggest"] = "add"
    target_ref: str | None = None
    turn: int = Field(default=1, ge=1, strict=True)
    context_turn: int | None = Field(default=None, ge=1, strict=True)
    context_evidence: str | None = Field(default=None, min_length=2, max_length=500)


class SessionExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    facts: list[SessionFact] = Field(max_length=96)
    overflow: bool = False


def _parse(raw: str) -> SessionExtraction:
    """部分兼容接口会把 JSON 包在 Markdown 代码块里。"""
    body = raw.strip()
    if body.startswith("```") and body.endswith("```"):
        body = body[3:-3].strip().removeprefix("json").strip()
    return SessionExtraction.model_validate_json(body)


async def _request_facts(model, snapshot, timeout, job_id, *, full=False):
    """每次请求单独计时，包含单条消息溢出后再次请求的情况。"""
    prompt = session.PROMPT
    if full:
        prompt += "\n本次仅一条新消息，取消四条上限，完整列出所有事实。"
    started = time.monotonic()
    trace.info(
        "model_start job=%s turns=%d context=%d chars=%d known=%d full=%s timeout_s=%s",
        job_id,
        len(snapshot["turns"]),
        sum(t["context_only"] for t in snapshot["turns"]),
        sum(len(t["text"]) for t in snapshot["turns"]),
        len(snapshot["known"]),
        full,
        timeout,
    )
    async with asyncio.timeout(timeout):
        answer = await model.ainvoke(
            [("system", prompt), ("human", json.dumps(snapshot, ensure_ascii=False))]
        )
    usage = getattr(answer, "usage_metadata", None) or {}
    trace.info(
        "model_response job=%s elapsed_ms=%d input_tokens=%s output_tokens=%s",
        job_id,
        round((time.monotonic() - started) * 1000),
        usage.get("input_tokens"),
        usage.get("output_tokens"),
    )
    result = _parse(answer.content)
    trace.info(
        "model_parsed job=%s candidates=%d overflow=%s", job_id, len(result.facts), result.overflow
    )
    return result


async def _propose(model, snapshot, timeout, job_id):
    """正常批次一次结构化调用。输入太长或模型明确说还有遗漏时，按轮次拆分。"""
    turns = snapshot["turns"]
    new = [i for i, row in enumerate(turns) if not row["context_only"]]
    if not new:
        return []
    if len(new) == 1 or sum(len(t["text"]) for t in turns) <= 12000:
        result = await _request_facts(model, snapshot, timeout, job_id)
        if not result.overflow:
            return [fact for fact in result.facts if fact.turn in {turns[i]["turn"] for i in new}]
        if len(new) == 1:
            # 单条长消息无法按轮次继续拆分。要求模型完整返回各项，仍溢出就报错而非静默漏记。
            full = await _request_facts(model, snapshot, timeout, job_id, full=True)
            if full.overflow:
                raise ValueError("单条提取结果过长")
            return [f for f in full.facts if f.turn == turns[new[0]]["turn"]]
    split = new[len(new) // 2]
    context = [dict(t, context_only=True) for t in turns[max(0, split - 2) : split]]
    left = await _propose(model, dict(snapshot, turns=turns[:split]), timeout, job_id)
    right = await _propose(model, dict(snapshot, turns=context + turns[split:]), timeout, job_id)
    return left + right


def _evidence(fact, turns, refs):
    """把模型的局部编号与逐字引用转换为可信的来源范围。"""
    if (fact.context_turn is None) != (fact.context_evidence is None):
        return []
    pairs = [(fact.turn, fact.evidence)]
    if fact.context_turn is not None:
        if fact.context_turn >= fact.turn:
            return []
        pairs.insert(0, (fact.context_turn, fact.context_evidence))
    sources = []
    for index, quote in pairs:
        if index > len(turns):
            return []
        text = turns[index - 1]["text"]
        start = text.find(quote)
        if start < 0 or not safe_text(quote):
            return []
        msg, seq, _ = refs[index - 1]
        sources.append([msg, start, start + len(quote), seq])
    # 关键原词由模型选择。只核对它同时出现在引文与事实里，不从字词推断主题。
    if (
        len(fact.anchor) < 2
        or fact.anchor not in fact.text
        or not any(fact.anchor in q for _, q in pairs)
    ):
        return []
    return sources


async def extract_session(model, snapshot, payload, timeout=90, job_id="-"):
    turns = snapshot["turns"]
    # 限制递归拆批的总耗时，避免一个超长会话一直占用唯一的消费者。
    async with asyncio.timeout(3 * timeout):
        proposed = await _propose(model, snapshot, timeout, job_id)
    known = {item["ref"]: item for item in snapshot["known"]}
    accepted = {}
    for fact in sorted(proposed, key=lambda f: f.turn):
        sources = _evidence(fact, turns, payload["refs"])
        if (
            not sources
            or fact.confidence < 0.75
            or not any("一" <= char <= "鿿" for char in fact.text)
            or not safe_text(fact.text)
            or not safe_text(fact.topic)
        ):
            continue
        if fact.target_ref is not None:
            target = known.get(fact.target_ref)
            if (
                fact.action not in ("update", "retract", "upsert")
                or not target
                or target["topic"] != fact.topic
            ):
                continue
            # 拆批后重复更正同一个旧版本，只提交最后一项。
            key = ("version", fact.target_ref)
        elif fact.action in ("update", "retract"):
            continue
        elif fact.action == "suggest":
            key = ("suggest", fact.topic)
        else:
            # 不同发言中重复提及同一内容，由提交阶段合并证据。
            key = ("fact", fact.turn, fact.text, fact.days, fact.period)
        accepted[key] = (fact, sources)
    payload["sources"] = [v[1] for v in accepted.values()]
    payload["rejected"] = len(proposed) - len(accepted)
    return [v[0] for v in accepted.values()]


def _expires_at(fact, spoken):
    """以发言时刻为准。自然周从周一开始，月末和跨年按北京时间截断。"""
    start = datetime.fromisoformat(spoken)
    local = start.astimezone(ZoneInfo("Asia/Shanghai"))
    day = local.replace(hour=0, minute=0, second=0, microsecond=0)
    if fact.period == "week":
        end = day + timedelta(days=7 - day.weekday())
    elif fact.period == "month":
        end = (day.replace(day=1) + timedelta(days=32)).replace(day=1)
    elif fact.days:
        end = start + timedelta(days=fact.days)
    else:
        return None
    return end.astimezone(UTC).isoformat(timespec="milliseconds")


def record_tools(db, user, agent, thread, tools):
    # 只允许确实出现过的工具名及成功状态进入经验。无任何参数和返回值。
    tools = [(name, ok) for name, ok in tools if not (name or "").startswith("memory_")]
    trace = [
        (name, ok)
        for name, ok in tools
        if name and len(name) <= 64 and all(c.isalnum() or c in "_.-" for c in name)
    ][:6]
    if trace and len(trace) == len(tools) and all(safe_text(t[0]) for t in trace):
        sequence = " → ".join(name for name, _ in trace)
        if all(ok for _, ok in trace):
            evidence = "success"
        else:
            evidence = "failed"
        put(
            db,
            user,
            scope="agent",
            target=agent,
            agent=agent,
            thread=thread,
            kind="episode",
            content=tool_subject(sequence)
            + ("工具均完成 " if evidence == "success" else "有工具失败 ")
            + sequence,
            topic=sequence,
            source="trace",
            days=30,
            evidence=evidence,
            importance=0.35,
        )


def plan(db, user, agent, thread, text, tools, *, native=False):
    """裸 SDK 没有可信的消息对，只整理本次输入。先检查已有发言的写入授权。"""
    if not allow_capture(text):
        return None
    row = db.execute(
        """SELECT m.id,m.role,m.content,m.metadata_json FROM conversation_messages m
           JOIN conversations c ON c.id=m.conversation_id AND c.user_id=m.user_id
           WHERE m.user_id=? AND c.agent_name=? AND c.id=? ORDER BY m.rowid DESC LIMIT 1""",
        (user, agent, thread),
    ).fetchone()
    if row and row["role"] == "user" and row["content"].strip() == text.strip():
        flags = json.loads(row["metadata_json"])
        if flags.get("memory_excluded") or flags.get("capture_excluded"):
            return None
        text = decisions.mask(db, row["id"], row["content"])
        if not allow_capture(text):
            return None
    record_tools(db, user, agent, thread, tools)
    if len(text) > MAX_CAPTURE_CHARS:
        return None
    project, scope = binding(db, user, agent, thread)
    payload = dict(
        scope=scope,
        target=target_for(scope, agent, project),
        message=text,
        native=native,
        seq=decisions.tick(db, user),
    )
    uid = str(uuid4())
    db.execute(
        """INSERT INTO memory_jobs(id,user_id,agent,thread,payload,status,attempts,due,created)
        VALUES(?,?,?,?,?,'queued',0,?,?)""",
        (uid, user, agent, thread, json.dumps(payload, ensure_ascii=False), time.time(), _now()),
    )
    return uid


def claim(db):
    row = db.execute(
        """SELECT * FROM memory_jobs j WHERE status='queued' AND due<=?
     AND NOT EXISTS(SELECT 1 FROM memory_jobs older WHERE older.user_id=j.user_id
      AND older.status IN ('queued','running') AND older.rowid<j.rowid)
     ORDER BY rowid LIMIT 1""",
        (time.time(),),
    ).fetchone()
    if not row:
        return None
    db.execute(
        "UPDATE memory_jobs SET status='running',attempts=attempts+1 WHERE id=?", (row["id"],)
    )
    return dict(row)


def finish(db, job, payload, facts):
    """复核用户决定，事实、证据、索引任务及处理进度同事务提交。"""
    if not db.execute(
        "SELECT 1 FROM memory_jobs WHERE id=? AND status='running'", (job["id"],)
    ).fetchone():
        return
    user, agent, thread = job["user_id"], job["agent"], job["thread"]
    scope, target = payload["scope"], payload["target"]
    owner = (user, scope, target)
    batch = job["id"].startswith((session.SESSION_PREFIX, session.SINGLE_PREFIX))
    stats = dict(
        turns=payload.get("size", 1),
        added=0,
        updated=0,
        merged=0,
        retracted=0,
        skipped=payload.get("rejected", 0),
        reason=payload.get("reason", ""),
    )
    current = binding(db, user, agent, thread)
    if batch and not session.intact(db, job, payload):
        facts = []
        stats["reason"] = "来源已撤销"
    elif (batch and not session.scope_intact(db, job, payload)) or (
        current[1],
        target_for(current[1], agent, current[0]),
    ) != (scope, target):
        facts = []
        stats["reason"] = "范围已变更"
    if stats["reason"] in {"写入授权已变更", "范围已变更", "来源已撤销"}:
        db.execute("DELETE FROM memory_session_turns WHERE job_id=?", (job["id"],))
        memory_native.invalidate(db, job)
    profile = db.execute("SELECT field,value FROM user_profile WHERE user_id=?", (user,)).fetchall()
    protected = {r[0] for r in profile}
    manual = {normalized(r[1]) for r in profile}
    for row in db.execute(
        """SELECT topic,content FROM memory_cards WHERE user_id=?
            AND scope=? AND target=? AND kind='preference' AND state='active'
            AND (expires IS NULL OR expires>?)""",
        (*owner, _now()),
    ):
        protected.add(row[0])
        manual.add(normalized(row[1]))
    if "native_token" in payload:
        if facts:
            memory_native.publish(db, job, payload, facts, stats, manual, protected)
            if stats["skipped"]:
                # 未获准发布的旧事实不能通过 SDK 的上下文提供给下一轮模型。
                memory_native.invalidate(db, job)
        facts = []
    for index, fact in enumerate(facts):
        uid = f"{job['id']}-{index}"
        sources = payload["sources"][index] if batch else []
        times = payload["times"][index]
        seq = sources[-1][-1] if sources else payload.get("seq", 0)
        stats["skipped"] += 1
        if not decisions.verified(db, user, thread, sources) or decisions.blocked(
            db, owner, fact.topic, fact.text, seq
        ):
            stats["reason"] = "用户决定或来源已变化"
            continue
        if fact.topic in protected or normalized(fact.text) in manual:
            stats["reason"] = "已有手动设置"
            continue
        expires_at = _expires_at(fact, times)
        if expires_at and expires_at <= _now():
            stats["reason"] = "已过期"
            continue
        active = db.execute(
            """SELECT id,topic,content,created,expires FROM memory_cards WHERE user_id=?
            AND scope=? AND target=? AND kind='fact' AND state='active'
            AND (expires IS NULL OR expires>?)""",
            (*owner, _now()),
        ).fetchall()
        known = payload.get("known_ids", {}).get(fact.target_ref)
        previous = next((r for r in active if r["id"] == known), None)
        # 旧版本在模型处理期间可能已被编辑、删除或过期。不得把落空的更正改成新增。
        if fact.target_ref is not None and (not previous or previous["topic"] != fact.topic):
            stats["reason"] = "原版本已失效"
            continue
        same_topic = [r for r in active if r["topic"] == fact.topic]
        if previous and len(same_topic) > 1:
            # 引用编号也可能选错。同题多条时，原话中的关键字还要能唯一定位旧条目。
            matches = [r["id"] for r in same_topic if fact.anchor in r["content"]]
            if matches != [known]:
                stats["reason"] = "同主题下无法唯一确定修改对象"
                continue
        if previous and (
            previous["created"] > times
            or (
                seq
                and db.execute(
                    "SELECT 1 FROM memory_sources WHERE card_id=? AND seq>?", (previous["id"], seq)
                ).fetchone()
            )
            or payload.get("single")
            or not batch
        ):
            stats["reason"] = "旧任务或条目已有新版本"
            continue
        if not previous and any(
            r["created"] > times and (fact.action == "upsert" or fact.anchor in r["content"])
            for r in same_topic
        ):
            stats["reason"] = "旧任务或条目已有新版本"
            continue
        if fact.action == "suggest":
            proposed = memory_suggestions.propose(db, job, payload, fact, sources)
            stats["suggested"] = stats.get("suggested", 0) + int(proposed)
            stats["skipped"] -= int(proposed)
            stats["reason"] = "已生成待确认建议" if proposed else "偏好尚未确认或已处理"
            continue
        if fact.action == "retract":
            if not previous or previous["id"] != known:
                continue
            decisions.exclude_sources(db, known)
            db.execute("UPDATE memory_cards SET state='invalid' WHERE id=?", (known,))
            db.execute(
                "INSERT OR REPLACE INTO memory_guards VALUES (?,?,?,?,?,0)",
                (*owner, decisions.signature(previous["content"]), seq),
            )
            stats["retracted"] += 1
        else:
            duplicate = next(
                (
                    row
                    for row in active
                    if normalized(row["content"]) == normalized(fact.text)
                    and row["expires"] == expires_at
                ),
                None,
            )
            if duplicate:
                if previous and previous["id"] != duplicate["id"]:
                    # 更正后的内容与另一条事实一致，合并到现有版本，旧值不能继续生效。
                    decisions.exclude_sources(db, known, keep=sources)
                    db.execute("UPDATE memory_cards SET state='superseded' WHERE id=?", (known,))
                    stats["updated"] += 1
                decisions.remember(db, duplicate["id"], uid, sources)
                stats["merged"] += 1
                stats["skipped"] -= 1
                continue
            evidence = fact.evidence
            if batch:
                evidence = f"第{fact.turn}轮「{fact.evidence}」"
                if fact.context_turn:
                    evidence = f"第{fact.context_turn}轮「{fact.context_evidence}」 → " + evidence
            if previous:
                # 新版若仍引用了旧版的某个分句，不应把仍有效的证据一并遮住。
                decisions.exclude_sources(db, previous["id"], keep=sources)
            actual = put(
                db,
                user,
                scope=scope,
                target=target,
                agent=agent,
                thread=thread,
                kind="fact",
                topic=fact.topic,
                content=fact.text,
                source="session" if batch else "extraction",
                expires_at=expires_at,
                importance=fact.importance,
                confidence=fact.confidence,
                uid=uid,
                created=times,
                evidence=evidence,
                previous_id=known,
            )
            decisions.remember(db, actual, uid, sources)
            memory_index.enqueue(db, user, actual)
            stats["updated" if previous else "added"] += 1
        stats["skipped"] -= 1
    count = stats["added"] + stats["updated"] + stats["retracted"]
    if not count and not stats["reason"]:
        if stats["merged"]:
            stats["reason"] = "重复内容已合并"
        elif payload.get("rejected"):
            stats["reason"] = "候选未通过证据或写入条件校验"
        else:
            stats["reason"] = "模型未提取到可保存的事实"
    db.execute(
        "INSERT OR REPLACE INTO memory_job_stats VALUES (?,?)",
        (job["id"], json.dumps(stats, ensure_ascii=False)),
    )
    db.execute(
        "UPDATE memory_jobs SET status='done',payload='',error=NULL,count=? WHERE id=?",
        (count, job["id"]),
    )
    if "native_token" not in payload:
        session.keep_context(db, job, payload)
    return stats


class MemoryWorker:
    def __init__(
        self,
        memory,
        model,
        interval,
        *,
        idle_seconds=600,
        max_turns=24,
        extraction_timeout=90,
        can_write=None,
        auto_capture=True,
        per_turn=True,
        enabled=lambda: True,
    ):
        self.enabled = enabled
        self.memory = memory
        self.store = memory.store
        self.model = model
        self.interval = interval
        self.idle_seconds = idle_seconds
        self.max_turns = max_turns
        self.extraction_timeout = extraction_timeout
        self.can_write = can_write
        self.wake = asyncio.Event()
        self.index_wake = asyncio.Event()
        self.auto_capture = auto_capture
        self.per_turn = per_turn
        self.stopping = False
        self.tasks = []

    async def start(self):
        def recover(db):
            memory_index.recover(db)
            if not self.auto_capture:
                # 仅撤销未完成登记，保留历史任务状态和用户保存的记忆。
                db.execute("""DELETE FROM memory_session_turns WHERE job_id IS NULL OR job_id IN (
                    SELECT id FROM memory_jobs WHERE status IN ('queued','running'))""")
                db.execute(
                    """INSERT OR REPLACE INTO memory_job_stats
                    SELECT id,? FROM memory_jobs WHERE status IN ('queued','running')""",
                    (json.dumps({"reason": "自动整理已关闭"}, ensure_ascii=False),),
                )
                db.execute("""UPDATE memory_jobs SET status='done',payload='',count=0,error=NULL
                    WHERE status IN ('queued','running')""")
            else:
                db.execute("UPDATE memory_jobs SET status='queued',due=0 WHERE status='running'")
                if self.per_turn:
                    # 上次用 batch 跑时已登记、尚未成批的任务，沿用原提取协议完成。
                    # 仅消费已登记的消息对，不扫描旧的会话或补录聊天。
                    while session.schedule(db, 0, self.max_turns, drain=True):
                        pass

        await self.store.run(recover, write=True)
        trace.info(
            "worker_started model=%s auto=%s mode=%s idle_s=%d max_turns=%d timeout_s=%s",
            getattr(self.model, "model_name", "unknown"),
            self.auto_capture,
            "mem0" if self.per_turn else "batch",
            self.idle_seconds,
            self.max_turns,
            self.extraction_timeout,
        )
        self.stopping = False
        self.store.records.track_memory_sessions = self.auto_capture
        self.store.records.memory_per_turn = self.per_turn
        self.store.records.memory_wake = self.wake.set if self.auto_capture else None
        self.tasks = [
            asyncio.create_task(self.loop()),
            asyncio.create_task(self.index_loop()),
            asyncio.create_task(self.dream_loop()),
        ]
        if self.auto_capture and not self.per_turn:
            self.tasks.append(asyncio.create_task(self.session_loop()))

    async def stop(self):
        self.store.records.track_memory_sessions = False
        self.store.records.memory_per_turn = False
        self.store.records.memory_wake = None
        self.stopping = True
        self.wake.set()
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)

    async def enqueue(self, user, agent, thread, text, tools):
        if not self.auto_capture:
            return None
        # HTTP 的回复和消息登记在同一事务里完成。裸 SDK 调用没有消息对，保留其单轮入口。
        if (ctx := decisions.current.get()) is not None:
            ctx.tools = list(tools)
            return None
        uid = await self.store.run(
            plan, user, agent, thread, text, tools, native=self.per_turn, write=True
        )
        if uid:
            self.wake.set()
        return uid

    async def schedule_sessions(self, *, user=None, agent=None, thread=None):
        if not self.auto_capture or self.per_turn:
            return []
        jobs = await self.store.run(
            session.schedule,
            self.idle_seconds,
            self.max_turns,
            user=user,
            agent=agent,
            thread=thread,
            write=True,
        )
        if jobs:
            trace.info(
                "jobs_queued trigger=%s jobs=%s", "manual" if user else "timer", ",".join(jobs)
            )
            self.wake.set()
        return jobs

    async def session_loop(self):
        """空闲判断独立于六小时清理，服务重启仍能接着处理已登记的消息。"""
        while not self.stopping:
            if not self.enabled():
                await asyncio.sleep(5)
                continue
            try:
                await self.schedule_sessions()
            except Exception:
                logger.exception("memory_session_schedule_failed")
            await asyncio.sleep(min(5, self.idle_seconds or 1))

    def allowed(self, job):
        if not self.auto_capture and not job["id"].startswith("index:"):
            return False
        review = job["id"].startswith(session.SESSION_PREFIX)
        if review and not (self.per_turn or self.idle_seconds):
            return False
        return self.can_write is None or self.can_write(job["user_id"], job["agent"], review=review)

    async def retryable_jobs(self, user, agent, ids):
        if not ids:
            return set()
        return await self.store.run(session.retry_jobs, user, agent, ids, self.allowed)

    async def retry_job(self, user, agent, uid):
        def submit(db):
            return session.retry_jobs(db, user, agent, [uid], self.allowed, submit=True)

        if await self.store.run(submit, write=True):
            trace.info("job_requeued job=%s", uid)
            self.wake.set()
            return True
        return False

    async def _prepare(self, job, payload):
        batch = job["id"].startswith((session.SESSION_PREFIX, session.SINGLE_PREFIX))
        # 旧版多轮任务及已冻结的候选仍按原有协议完成。新任务只走一次原生推断。
        if (
            payload.get("native", self.per_turn)
            and payload.get("size", 1) == 1
            and "facts" not in payload
        ):
            return await memory_native.prepare(self, job, payload)
        if "facts" in payload:
            if "times" not in payload or (batch and "sources" not in payload):
                payload["reason"] = "来源已撤销"
                return []
            return SessionExtraction.model_validate({"facts": payload["facts"]}).facts
        if batch:
            job["stage"] = "snapshot"
            start = time.monotonic()
            trace.info("snapshot_start job=%s", job["id"])
            async with asyncio.timeout(40):
                snapshot = await session.related_snapshot(self, job, payload)
            trace.info(
                "snapshot_done job=%s elapsed_ms=%d available=%s",
                job["id"],
                round((time.monotonic() - start) * 1000),
                bool(snapshot),
            )
            if snapshot and not self.allowed(job):
                payload["reason"] = "写入授权已变更"
                return []
        else:
            # 无消息对时不能跨轮引用、撤销旧版本或生成跨会话建议。
            snapshot = {
                "turns": [
                    dict(turn=1, text=payload["message"], at=job["created"], context_only=False)
                ],
                "known": [],
            }
            payload.update(refs=[[None, payload["seq"], job["created"]]], known_ids={})
        job["stage"] = "extract"
        facts = (
            await extract_session(self.model, snapshot, payload, self.extraction_timeout, job["id"])
            if snapshot
            else []
        )
        if not batch:
            facts = [f for f in facts if f.action in ("add", "upsert")]
        payload["times"] = [payload["refs"][f.turn - 1][2] for f in facts]
        trace.info(
            "evidence_checked job=%s accepted=%d skipped=%d",
            job["id"],
            len(facts),
            payload.get("rejected", 0),
        )
        job["stage"] = "freeze"
        payload["facts"] = [fact.model_dump() for fact in facts]

        def freeze(db):
            db.execute(
                """UPDATE memory_jobs SET payload=? WHERE id=? AND status='running'""",
                (json.dumps(payload, ensure_ascii=False), job["id"]),
            )

        await self.store.run(freeze, write=True)
        return facts

    async def process_one(self):
        if self.per_turn and getattr(self.memory._client, "connecting", False) is True:
            return False
        job = await self.store.run(claim, write=True)
        if not job:
            return False
        started = time.monotonic()
        job["stage"] = "prepare"
        payload = {}
        try:
            trace.info("job_start job=%s attempt=%d", job["id"], job["attempts"] + 1)
            payload = json.loads(job["payload"])
            facts = await self._prepare(job, payload) if self.allowed(job) else []

            job["stage"] = "commit"

            def commit(db):
                valid = self.allowed(job)
                if not valid:
                    payload["reason"] = "写入授权已变更"
                return finish(db, job, payload, facts if valid else [])

            stats = await self.store.run(commit, write=True)
            trace.info(
                "job_done job=%s elapsed_ms=%d added=%d updated=%d merged=%d skipped=%d",
                job["id"],
                round((time.monotonic() - started) * 1000),
                *((stats or {}).get(k, 0) for k in ("added", "updated", "merged", "skipped")),
            )
            self.index_wake.set()
        except Exception as exc:
            error = type(exc).__name__
            retry = job["attempts"] < 2
            elapsed_ms = round((time.monotonic() - started) * 1000)
            stage = job["stage"]
            label = {
                "prepare": "准备任务",
                "snapshot": "读取原始对话和相关记忆",
                "extract": "模型提取记忆",
                "freeze": "保存整理候选",
                "commit": "提交记忆",
            }[stage]
            timed_out = isinstance(exc, TimeoutError) or error == "APITimeoutError"
            stats = {
                "stage": stage,
                "elapsed_ms": elapsed_ms,
                "batch_size": payload.get("size", 1),
                "native": payload.get("native", self.per_turn),
                "reason": label + ("超时" if timed_out else "失败"),
            }

            def fail(db):
                updated = db.execute(
                    """UPDATE memory_jobs SET status=?,due=?,error=?,
                  payload=CASE WHEN ? THEN payload ELSE '' END WHERE id=? AND status='running'""",
                    (
                        "queued" if retry else "failed",
                        time.time() + 5 * 2 ** job["attempts"],
                        error,
                        retry,
                        job["id"],
                    ),
                )

                if updated.rowcount:
                    db.execute(
                        "INSERT OR REPLACE INTO memory_job_stats VALUES (?,?)",
                        (job["id"], json.dumps(stats, ensure_ascii=False)),
                    )

            await self.store.run(fail, write=True)
            # 默认控制台日志不展示 extra，显式记录可定位的信息，绝不打印原话、响应和凭据。
            trace.warning(
                "memory_job_failed job=%s stage=%s attempt=%d elapsed_ms=%d error=%s "
                "cause=%s http=%s retry_s=%s",
                job["id"],
                stage,
                job["attempts"] + 1,
                elapsed_ms,
                error,
                type(exc.__cause__).__name__ if exc.__cause__ else "-",
                getattr(exc, "status_code", None),
                5 * 2 ** job["attempts"] if retry else None,
            )
        return True

    async def loop(self):
        while not self.stopping:
            if not self.enabled():
                await asyncio.sleep(5)
                continue
            self.wake.clear()
            try:
                if await self.process_one():
                    continue
                await asyncio.wait_for(self.wake.wait(), timeout=5)
            except TimeoutError:
                continue
            except Exception:
                logger.error("memory_queue_unavailable")
                await asyncio.sleep(5)

    async def index_loop(self):
        """独立执行索引同步，不让网络退避占住抽取队列。"""
        while not self.stopping:
            if not self.enabled():
                await asyncio.sleep(5)
                continue
            self.index_wake.clear()
            try:
                if await memory_index.process_one(self):
                    continue
                await asyncio.wait_for(self.index_wake.wait(), timeout=5)
            except TimeoutError:
                pass
            except Exception:
                logger.exception("memory_index_queue_unavailable")
                await asyncio.sleep(5)

    async def clean_index(self, user):
        await memory_index.clean_index(self, user)

    async def dream_loop(self):
        while not self.stopping:
            if not self.enabled():
                await asyncio.sleep(5)
                continue
            try:
                users = await self.store.run(
                    lambda db: [
                        r[0]
                        for r in db.execute(
                            """SELECT user_id FROM memory_cards
                            UNION SELECT user_id FROM memory_jobs
                            UNION SELECT user_id FROM memory_runs"""
                        )
                    ]
                )
                for user in users:
                    try:
                        await self.store.dream(user)
                        await self.clean_index(user)
                    except Exception:
                        logger.warning("memory_dream_user_unavailable")
            except Exception:
                logger.error("memory_dream_unavailable")
            await asyncio.sleep(self.interval)
