"""Mem0 应用服务：负责用户范围内的检索、提取、维护和删除。"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping
from contextlib import asynccontextmanager
from copy import copy
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

from mercury_agent.application import memory_decisions
from mercury_agent.application.memory_policy import (
    WEATHER,
    default_city,
    format_context,
    match_score,
    safe_text,
    select_memories,
    should_extract,
    weather_hint,
)
from mercury_agent.application.memory_ranking import match_scores, pack, rank
from mercury_agent.application.memory_store import MemoryStore, candidates
from mercury_agent.application.profile import INSTRUCTIONS, profile_items
from mercury_agent.connectors.weather import known_cities
from mercury_agent.core.errors import MemoryNotFoundError, MemoryUnavailableError

if TYPE_CHECKING:
    from mercury_agent.application.local_data import LocalDataService
    from mercury_agent.infra.local_milvus import LocalMilvus

logger = logging.getLogger(__name__)


def memory_time(iso: str | None = None) -> dict[str, int]:
    """由同一时刻生成 Unix 毫秒与北京时间自然日，避免午夜和重试跨日产生偏差。"""
    instant = datetime.fromisoformat(iso) if iso else datetime.now(UTC)
    if instant.tzinfo is None:
        instant = instant.replace(tzinfo=UTC)
    local = instant.astimezone(ZoneInfo("Asia/Shanghai"))
    return {
        "timestamp_ms": int(instant.timestamp() * 1000),
        "datekey": int(local.strftime("%Y%m%d")),
    }


@dataclass(frozen=True)
class Recall:
    items: list[dict]
    context: str
    status: str = "ok"

    def event(self) -> dict:
        # 过程会随会话持久化，只给出来源和数量，不复制记忆原文。
        sources = [
            r["source"]
            if r.get("source")
            in (
                "recent_weather",
                "profile",
                "explicit",
                "preference",
                "fact",
                "episode",
                "procedure",
            )
            else "semantic"
            for r in self.items
        ]
        return {"count": len(sources), "origins": sources, "status": self.status}


class MemoryService:
    """把 Mem0 的同步 SDK 隔离在应用层，请求作用域对象共享 SDK，不在单例上切换账号。"""

    def __init__(
        self,
        client: Any,
        *,
        user_id: str,
        app_id: str,
        search_top_k: int = 5,
        local_milvus: LocalMilvus | None = None,
        records: LocalDataService | None = None,
        min_score: float = 0.45,
        recall_timeout: float = 3.0,
        catalog: Any = None,
    ) -> None:
        self.local_milvus = local_milvus
        self._client = client
        self._catalog = catalog
        self.user_id = user_id
        self.app_id = app_id
        self._search_top_k = search_top_k

        self.records = records
        self.store = MemoryStore(records) if records else None
        self.worker = None
        self.graph = None
        self.min_score = min_score
        self.timeout = recall_timeout
        self._locks: dict[str, asyncio.Lock] = {}

    def for_user(self, user_id: str) -> MemoryService:
        if not user_id.strip() or user_id.strip() != user_id or user_id == "*":
            raise MemoryNotFoundError
        service = copy(self)
        service.user_id = user_id
        return service

    @asynccontextmanager
    async def _writing(self):
        # 同一用户的自动整理、手动更正和删除按次序执行。
        lock = self._locks.setdefault(self.user_id, asyncio.Lock())
        async with lock:
            yield

    async def matches(self, query: str, *, limit=30, background=False) -> tuple[dict, list]:
        """给所有检索入口一套候选。受管索引只返回版本 ID 和分数，绝不使用其远端正文。"""
        if not safe_text(query):
            return {}, []
        filters = {"user_id": self.user_id}
        if self.worker or background:
            filters["app_id"] = self.app_id
        try:
            async with asyncio.timeout(min(1.0, self.timeout) if background else self.timeout):
                response = await self._call(
                    self._client.search,
                    query[:1000],
                    filters=filters,
                    top_k=limit,
                    threshold=self.min_score,
                    explain=True,
                    optional=background,
                )
        except TimeoutError as exc:
            raise MemoryUnavailableError from exc

        scores, independent = {}, []
        for item in self._owned_results(response, include_index=True)[:limit]:
            if not _index_item(item):
                independent.append(item)
                continue
            meta = item.get("metadata") or {}
            if meta.get("app_id") != self.app_id or item.get("role") == "assistant":
                continue
            if meta.get("source") == "inferred":
                key = item.get("id")
            elif meta.get("source") == "ledger":
                key = meta.get("ledger_id")
            else:
                continue
            score = match_score(item, self.min_score)
            if isinstance(key, str) and key and score is not None:
                scores[key] = max(score, scores.get(key, 0))
        return scores, independent

    async def recall(self, query: str, *, agent_name: str, thread_id: str = "") -> Recall:
        """先等远端检索，再读取最新可见版本。超时或故障时仅使用本地结果。"""
        if not safe_text(query):
            return Recall([], "", "skipped")
        status, hint = "ok", None
        scores, legacy = {}, []
        try:
            weather = WEATHER.search(query)
            if weather and self.records:
                if known_cities(query):
                    status = "explicit"
                else:
                    hint = await weather_hint(self.records, self.user_id, agent_name)
            if not hint and status != "explicit":
                if weather:
                    query += " 用户常住城市、默认天气地点"
                scores, items = await self.matches(
                    query, limit=self._search_top_k * (5 if self.worker else 2)
                )
                legacy = select_memories(
                    await self._localize(items),
                    user=self.user_id,
                    threshold=self.min_score,
                    limit=self._search_top_k * 2,
                )
        except Exception as exc:
            logger.warning("memory_recall_unavailable", extra={"error_type": type(exc).__name__})
            status = "unavailable"

        try:
            fields = await self.records.profile_fields(self.user_id) if self.records else {}
            cards = (
                await self.store.run(candidates, self.user_id, agent_name, thread_id)
                if self.store
                else []
            )
            # 项目或 Agent 指定的同名规则优先，保留未冲突的账号偏好。
            overrides = {
                c["topic"] for c in cards if c["kind"] == "preference" and c["scope"] != "user"
            }
            fields = {k: v for k, v in fields.items() if k not in overrides}
            selected = (
                ([hint] if hint else [])
                + profile_items(fields, query)
                + rank(query, cards, scores, legacy, fields, self._search_top_k)
            )
            packed = pack(selected)
            return Recall(packed, format_context(packed), status)
        except Exception as exc:
            logger.warning("memory_snapshot_unavailable", extra={"error_type": type(exc).__name__})
            return Recall([], "", "unavailable")

    async def _localize(self, items: list[dict]) -> list[dict]:
        if self.records and items:
            return await self.records.localized_memories(self.user_id, items)
        return items

    async def retrieve_for_turn(
        self, query: str, *, user_id: str | None = None, agent_name: str = ""
    ) -> tuple[list[dict[str, Any]], str]:
        result = await self.for_user(user_id or self.user_id).recall(query, agent_name=agent_name)
        return result.items, result.context

    async def remember_turn(
        self,
        *,
        user_message: str,
        agent_name: str,
        thread_id: str,
        user_id: str | None = None,
        tools=(),
    ) -> list[dict[str, Any]]:
        """正常启动时后台处理，未装配 Worker 的独立 SDK 示例仍可同步调用。"""
        if self.worker:
            uid = await self.worker.enqueue(
                user_id or self.user_id, agent_name, thread_id, user_message, tools
            )
            return [{"job_id": uid}] if uid else []
        # HTTP 的写入授权和证据依赖消息配对。Worker 未装配时禁止旁路写入 Mem0。
        if memory_decisions.current.get() is not None:
            return []
        from mercury_agent.application.memory_native import PROMPT

        service = self.for_user(user_id or self.user_id)
        text = user_message.strip()
        if not safe_text(text):
            return []
        async with service._writing():
            if service.records and (city := default_city(text)):
                await service.records.change_memory_preferences(
                    service.user_id, city=city, source="chat"
                )
                return [{"source": "profile", "event": "UPDATE"}]
            if not should_extract(text):
                return []
            response = await service._call(
                self._client.add,
                [{"role": "user", "content": text}],
                user_id=service.user_id,
                agent_id=agent_name,
                run_id=f"standalone:{self.app_id}:{thread_id}",
                infer=True,
                prompt=PROMPT,
                metadata={
                    "app_id": self.app_id,
                    "agent_name": agent_name,
                    "thread_id": thread_id,
                    "source": "agent_turn",
                    **memory_time(),
                },
            )
        return [item for item in _results(response) if item.get("event") not in ("NONE", "NOOP")]

    async def add(self, text: str) -> list[dict[str, Any]]:
        """用户主动添加时按原文写入，不经过二次事实提取。"""
        async with self._writing():
            response = await self._call(
                self._client.add,
                text,
                infer=False,
                user_id=self.user_id,
                metadata={"app_id": self.app_id, "source": "manual", **memory_time()},
            )
        return _results(response)

    async def search(self, query: str, *, top_k: int | None = None) -> list[dict[str, Any]]:
        """HTTP 通用入口没有指定助手，只返回账号范围的事实和独立记忆。"""
        limit = top_k or self._search_top_k
        page = await self.personal(page=1, page_size=limit, query=query, include_profile=False)
        return page["results"]

    def _owned_results(self, response, *, include_index=False):
        return [
            item
            for item in _results(response)
            if _owned(item, self.user_id, self.app_id) and (include_index or not _index_item(item))
        ]

    async def _catalog_items(self):
        # Mem0 的 get_all 不保证按时间返回。先取得本账号记录，再做全局排序和分页。
        def load():
            if self._catalog:
                return self._catalog(self.user_id)
            return self._client.get_all(filters={"user_id": self.user_id}, top_k=4096)

        return self._owned_results(await self._call(load))

    async def personal(
        self,
        *,
        page: int,
        page_size: int,
        query: str = "",
        agent: str = "",
        include_profile: bool = True,
    ) -> dict:
        """页面使用同一份时间线。只合并读结果，编辑时仍按来源访问各自的存储。"""
        # 网络请求结束后再读本地可见版本，避免管理页展示等待期间已删除的卡片。
        scores, records, partial = {}, [], False
        try:
            if query:
                scores, independent = await self.matches(query, limit=max(30, page_size * 3))
                records = select_memories(
                    await self._localize(independent),
                    user=self.user_id,
                    threshold=self.min_score,
                    limit=max(20, page_size),
                )
            else:
                records = await self._catalog_items()
        except MemoryUnavailableError:
            if not self.store:
                raise
            partial = True

        fields = (
            await self.records.profile_fields(self.user_id)
            if self.records and include_profile
            else {}
        )
        notes = []
        for key, entry in fields.items():
            if key == INSTRUCTIONS:
                continue
            title = "" if key.startswith("note:") else key
            text = (title + "：" if title else "") + entry["value"]
            if query and query.casefold() not in text.casefold():
                continue
            notes.append(
                dict(
                    id=key,
                    memory=text,
                    updated_at=entry["updated_at"],
                    entry=entry,
                    origin="profile",
                )
            )
        # 助手只能决定可见的范围，不从客户端接收项目或目标账号。
        if self.store:
            cards = await self.store.run(candidates, self.user_id, agent if agent else "", "")
            cards = [
                card
                for card in cards
                if card["kind"] in ("fact", "preference") and (agent or card["scope"] == "user")
            ]
            weights = (
                match_scores(
                    query,
                    [c["id"] if c["kind"] == "fact" else None for c in cards],
                    [c["topic"] + " " + c["content"] for c in cards],
                    scores,
                )
                if query
                else [0.0] * len(cards)
            )
            for card, score in zip(cards, weights, strict=True):
                if query and not score and query.casefold() not in card["content"].casefold():
                    continue
                notes.append(
                    dict(
                        id=card["id"],
                        memory=card["content"],
                        updated_at=card["created"],
                        origin="card",
                        kind=card["kind"],
                        source=card["source"],
                        evidence=card["evidence"]
                        if card["source"] in ("session", "extraction")
                        else "",
                        scope=card["scope"],
                        target=card["target"],
                        expires=card["expires"],
                        **({"score": score} if query else {}),
                    )
                )
        # 来源由服务端确定，向量记录中的同名字段不能改变编辑目标。
        items = notes + [dict(item, origin="semantic") for item in records]
        if query:
            items.sort(key=lambda r: r.get("score") or 0.0, reverse=True)
        else:
            items.sort(key=memory_order, reverse=True)
        start = (page - 1) * page_size
        visible = items[start : start + page_size]
        if not query:
            localized = iter(
                await self._localize([v for v in visible if v["origin"] == "semantic"])
            )
            visible = [next(localized) if v["origin"] == "semantic" else v for v in visible]
        # 历史数据只在输出时换算，不迁移 SQLite 或 Milvus。
        for row in visible:
            meta = row.get("metadata") or {}
            if (
                row["origin"] == "semantic"
                and isinstance(meta.get("timestamp_ms"), int)
                and isinstance(meta.get("datekey"), int)
            ):
                row.update(timestamp_ms=meta["timestamp_ms"], datekey=meta["datekey"])
            elif stamp := row.get("updated_at") or row.get("created_at"):
                try:
                    row.update(memory_time(stamp))
                except (ValueError, TypeError, OverflowError):
                    pass
        return dict(
            results=visible, next=start + page_size < len(items), previous=page > 1, partial=partial
        )

    async def list(self, *, page: int = 1, page_size: int = 50) -> dict[str, Any]:
        items = await self._catalog_items()
        items.sort(key=memory_order, reverse=True)
        offset = (page - 1) * page_size
        current_page = await self._localize(items[offset : offset + page_size])
        has_next = len(items) > offset + page_size
        return {
            "count": len(current_page),
            "results": current_page,
            "next": str(page + 1) if has_next else None,
            "previous": str(page - 1) if page > 1 else None,
        }

    async def get(self, memory_id: str) -> dict[str, Any]:
        item = await self._owned_memory(memory_id)
        return (await self._localize([item]))[0]

    async def update(
        self,
        memory_id: str,
        *,
        text: str | None,
        metadata: dict[str, Any] | None,
    ) -> dict[str, Any]:
        changes: dict[str, Any] = {}
        if text is not None:
            changes["text"] = text
        changes["metadata"] = {**(metadata or {}), **memory_time()}
        async with self._writing():
            await self._owned_memory(memory_id)
            result = await self._call(self._client.update, memory_id, **changes)
            if self.records and text is not None:
                await self.records.clear_translation(self.user_id, memory_id)
            return _as_dict(result)

    async def delete(self, memory_id: str) -> dict[str, Any]:
        async with self._writing():
            await self._owned_memory(memory_id)
            result = await self._call(self._client.delete, memory_id)
            if self.records:
                await self.records.clear_translation(self.user_id, memory_id)
            return _as_dict(result)

    async def delete_all(self) -> dict[str, Any]:
        """删除当前本地用户所有记忆；Mem0 会拒绝无范围的全库清理。"""
        async with self._writing():
            result = await self._call(self._client.delete_all, user_id=self.user_id)
            if self.records:
                await self.records.clear_translation(self.user_id)
                await self.records.change_memory_preferences(
                    self.user_id, city="", forget_recent=True
                )
            return _as_dict(result)

    async def history(self, memory_id: str) -> list[dict[str, Any]]:
        await self._owned_memory(memory_id)
        response = await self._call(self._client.history, memory_id)
        if isinstance(response, list):
            return [_as_dict(item) for item in response]
        return _results(response)

    async def summary(self) -> dict[str, Any]:
        # 直接汇总向量库会混入未提交的内容。复用账号范围的可见条目。
        page = await self.personal(page=1, page_size=50, include_profile=False)
        entries = [
            {**row, "user_id": self.user_id} if row["origin"] == "card" else row
            for row in page["results"]
        ]
        selected = select_memories(entries, user=self.user_id, threshold=0, limit=50)
        return {"summary": format_context(selected), "has_more": bool(page["next"])}

    async def close(self) -> None:
        if self.worker:
            await self.worker.stop()
        close = getattr(self._client, "close", None)
        if close is not None:
            await asyncio.to_thread(close)

    async def _owned_memory(self, memory_id: str) -> dict[str, Any]:
        item = _as_dict(await self._call(self._client.get, memory_id))
        if not _owned(item, self.user_id, self.app_id) or _index_item(item):
            raise MemoryNotFoundError
        return item

    async def _call(self, method: Any, *args: Any, optional: bool = False, **kwargs: Any) -> Any:
        try:
            if self.local_milvus:
                return await self.local_milvus.call(method, *args, optional=optional, **kwargs)
            return await asyncio.to_thread(method, *args, **kwargs)
        except (MemoryNotFoundError, MemoryUnavailableError):
            raise
        except Exception as exc:
            logger.warning("memory_operation_failed", extra={"error_type": type(exc).__name__})
            raise MemoryUnavailableError from exc


def _owned(item, user, app_id):
    metadata = item.get("metadata")
    return item.get("user_id") == user and (
        metadata is None
        or (isinstance(metadata, Mapping) and metadata.get("app_id", app_id) == app_id)
    )


def _index_item(item):
    """即使原生条目还没提交 SQLite 或缺少部分元数据，也不能退回独立记忆路径。"""
    meta = item.get("metadata") or {}
    run = item.get("run_id") or meta.get("run_id") or ""
    return (
        run == "ledger-v3"
        or str(run).startswith("mercury:")
        or meta.get("source") in ("ledger", "inferred")
        or "ledger_id" in meta
    )


def memory_order(item: dict) -> tuple:
    def parse(value):
        try:
            dt = datetime.fromisoformat(value)
            return dt.astimezone(UTC) if dt.tzinfo else dt.replace(tzinfo=UTC)
        except (TypeError, ValueError, OverflowError):
            return None

    created = parse(item.get("created_at")) or datetime.min.replace(tzinfo=UTC)
    return parse(item.get("updated_at")) or created, created, str(item.get("id", ""))


def _results(response: Any) -> list[dict[str, Any]]:
    if isinstance(response, Mapping):
        items = response.get("results", [])
    elif isinstance(response, list):
        items = response
    else:
        items = []
    if not isinstance(items, list):
        return []
    return [_as_dict(item) for item in items if isinstance(item, Mapping)]


def _as_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if hasattr(value, "model_dump"):
        return value.model_dump()
    return {"result": value} if value is not None else {}
