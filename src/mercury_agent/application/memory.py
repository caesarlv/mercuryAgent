"""Mem0 应用服务：负责用户范围内的检索、提取、维护和删除。"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from mercury_agent.core.errors import MemoryNotFoundError, MemoryUnavailableError

if TYPE_CHECKING:
    from mercury_agent.infra.local_milvus import LocalMilvus

logger = logging.getLogger(__name__)


class MemoryService:
    """把 Mem0 的同步 SDK 隔离在应用层，并固定本地单用户数据边界。"""

    def __init__(
        self,
        client: Any,
        *,
        user_id: str,
        app_id: str,
        search_top_k: int = 5,
        local_milvus: LocalMilvus | None = None,
    ) -> None:
        self.local_milvus = local_milvus
        self._client = client
        self.user_id = user_id
        self.app_id = app_id
        self._search_top_k = search_top_k

    async def retrieve_for_turn(
        self, query: str, *, user_id: str | None = None
    ) -> tuple[list[dict[str, Any]], str]:
        """语义检索本用户的长期记忆；故障时降级为空上下文。"""
        memory_user_id = user_id or self.user_id
        try:
            response = await self._call(
                self._client.search,
                query,
                filters={"user_id": memory_user_id},
                top_k=self._search_top_k,
                optional=True,
            )
            memories = _results(response)
            context = "\n".join(
                f"- {item.get('memory', item.get('text', ''))}"
                for item in memories
                if item.get("memory") or item.get("text")
            )
            return memories, context
        except MemoryUnavailableError:
            return [], ""

    async def remember_turn(
        self,
        *,
        user_message: str,
        assistant_message: str,
        agent_name: str,
        thread_id: str,
        user_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """让 Mem0 从已完成的问答中提取并合并可长期复用的信息。"""
        response = await self._call(
            self._client.add,
            [
                {"role": "user", "content": user_message},
                {"role": "assistant", "content": assistant_message},
            ],
            optional=True,
            user_id=user_id or self.user_id,
            metadata={
                "app_id": self.app_id,
                "agent_name": agent_name,
                "thread_id": thread_id,
                "source": "agent_turn",
            },
        )
        return _results(response)

    async def add(self, text: str) -> list[dict[str, Any]]:
        """显式保存用户指定的记忆，仍交给 Mem0 做事实提取。"""
        response = await self._call(
            self._client.add,
            text,
            user_id=self.user_id,
            metadata={"app_id": self.app_id, "source": "manual"},
        )
        return _results(response)

    async def search(self, query: str, *, top_k: int | None = None) -> list[dict[str, Any]]:
        response = await self._call(
            self._client.search,
            query,
            filters={"user_id": self.user_id},
            top_k=top_k or self._search_top_k,
        )
        return _results(response)

    async def list(self, *, page: int = 1, page_size: int = 50) -> dict[str, Any]:
        limit = page * page_size
        response = await self._call(
            self._client.get_all,
            filters={"user_id": self.user_id},
            top_k=limit,
        )
        items = _results(response)
        offset = (page - 1) * page_size
        current_page = items[offset : offset + page_size]
        has_next = len(items) >= limit
        return {
            "count": len(current_page),
            "results": current_page,
            "next": str(page + 1) if has_next else None,
            "previous": str(page - 1) if page > 1 else None,
        }

    async def get(self, memory_id: str) -> dict[str, Any]:
        item = await self._owned_memory(memory_id)
        return item

    async def update(
        self,
        memory_id: str,
        *,
        text: str | None,
        metadata: dict[str, Any] | None,
    ) -> dict[str, Any]:
        await self._owned_memory(memory_id)
        changes: dict[str, Any] = {}
        if text is not None:
            changes["text"] = text
        if metadata is not None:
            changes["metadata"] = metadata
        return _as_dict(await self._call(self._client.update, memory_id, **changes))

    async def delete(self, memory_id: str) -> dict[str, Any]:
        await self._owned_memory(memory_id)
        return _as_dict(await self._call(self._client.delete, memory_id))

    async def delete_all(self) -> dict[str, Any]:
        """删除当前本地用户所有记忆；Mem0 会拒绝无范围的全库清理。"""
        return _as_dict(await self._call(self._client.delete_all, user_id=self.user_id))

    async def history(self, memory_id: str) -> list[dict[str, Any]]:
        await self._owned_memory(memory_id)
        response = await self._call(self._client.history, memory_id)
        if isinstance(response, list):
            return [_as_dict(item) for item in response]
        return _results(response)

    async def summary(self) -> dict[str, Any]:
        method = getattr(self._client, "get_summary", None)
        if method is None:
            raise MemoryUnavailableError
        return _as_dict(await self._call(method, filters={"user_id": self.user_id}))

    async def close(self) -> None:
        close = getattr(self._client, "close", None)
        if close is not None:
            await asyncio.to_thread(close)

    async def _owned_memory(self, memory_id: str) -> dict[str, Any]:
        item = _as_dict(await self._call(self._client.get, memory_id))
        owner = item.get("user_id")
        if owner != self.user_id:
            raise MemoryNotFoundError
        return item

    async def _call(
        self, method: Any, *args: Any, optional: bool = False, **kwargs: Any
    ) -> Any:
        try:
            if self.local_milvus:
                return await self.local_milvus.call(method, *args, optional=optional, **kwargs)
            return await asyncio.to_thread(method, *args, **kwargs)
        except (MemoryNotFoundError, MemoryUnavailableError):
            raise
        except Exception as exc:
            logger.exception("memory_operation_failed", extra={"user_id": self.user_id})
            raise MemoryUnavailableError from exc


def _results(response: Any) -> list[dict[str, Any]]:
    if isinstance(response, Mapping):
        items = response.get("results", [])
    elif isinstance(response, list):
        items = response
    else:
        items = []
    return [_as_dict(item) for item in items if isinstance(item, Mapping)]


def _as_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if hasattr(value, "model_dump"):
        return value.model_dump()
    return {"result": value} if value is not None else {}
