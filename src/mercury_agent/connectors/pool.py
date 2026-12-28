"""按用户和授权版本复用单个 MCP 服务。由 FastAPI 的单个事件循环持有。"""

import asyncio
from collections.abc import Callable
from contextlib import AsyncExitStack
from contextvars import Context
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool
from langgraph.errors import GraphBubbleUp

type _Key = tuple[str, str, str]


class ConnectorError(RuntimeError):
    """错误码可供 API 或日志使用，不携带 SDK 异常、凭据、子进程命令和用户参数。"""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


def _adapter(config: dict):
    # 连 SDK 也等第一次使用时再导入。单服务器模式保留上游工具原名。
    from langchain.mcp import MCPAdapter

    target = next(iter(config["mcpServers"].values()))
    if target.get("public_only"):
        from .remote_http import public_transport

        return MCPAdapter(public_transport(target))
    return MCPAdapter(config)


@dataclass(slots=True, repr=False)
class _Session:
    owner: asyncio.Task[None] = field(init=False)
    adapter: Any = None
    ready: asyncio.Event = field(default_factory=asyncio.Event)
    stop: asyncio.Event = field(default_factory=asyncio.Event)
    discovery: asyncio.Lock = field(default_factory=asyncio.Lock)
    tools: dict[str, BaseTool] | None = None
    calls: set[asyncio.Task] = field(default_factory=set)
    idle_timer: asyncio.TimerHandle | None = None
    retiring: bool = False
    error: str | None = None


class ConnectionManager:
    """每个 (服务, 用户, 版本) 最多持有一个客户端；不自动重试有副作用的工具。"""

    def __init__(
        self,
        *,
        idle_seconds: float = 300,
        max_connections: int = 16,
        connect_timeout: float = 30,
        call_timeout: float = 60,
        adapter_factory: Callable[[dict], Any] = _adapter,
    ) -> None:
        if max_connections < 1 or min(connect_timeout, call_timeout) <= 0 or idle_seconds < 0:
            raise ValueError("连接数和超时必须为正，空闲时间不能为负")
        self._factory = adapter_factory
        self._idle = idle_seconds
        self._limit = max_connections
        self._connect_timeout = connect_timeout
        self._call_timeout = call_timeout
        self._sessions: dict[_Key, _Session] = {}
        self._waiting: dict[asyncio.Future[None], _Key] = {}
        self._closed = False
        self._metrics = dict(opened=0, failures=0, timeouts=0, evicted=0)

    def stats(self) -> dict[str, int]:
        """只提供汇总数据，不暴露用户和连接配置。"""
        busy = sum(bool(s.calls) for s in self._sessions.values())
        active = len(self._sessions)
        return {
            **self._metrics,
            "active": active,
            "busy": busy,
            "idle": active - busy,
            "max_connections": self._limit,
        }

    async def _own(self, key: _Key, config: dict, session: _Session) -> None:
        # 让同一个协程进入和离开适配器上下文。不能让首个 HTTP 请求拥有共享连接。
        try:
            async with AsyncExitStack() as stack:
                adapter = self._factory({"mcpServers": {key[0]: config}})
                # FastMCP 的 stdio 默认 keep_alive，退出上下文后还要关闭底层传输。
                close = getattr(getattr(adapter, "client", None), "close", None)
                if close is not None:
                    stack.push_async_callback(close)
                async with asyncio.timeout(self._connect_timeout):
                    session.adapter = await stack.enter_async_context(adapter)
                self._metrics["opened"] += 1
                session.ready.set()
                await session.stop.wait()
        except TimeoutError:
            session.error = "timeout"
            self._metrics["timeouts"] += 1
        except Exception:
            session.error = config.get("connection_error", "disconnected")
            self._metrics["failures"] += 1
        finally:
            session.ready.set()

    def _retire(self, session: _Session, *, cancel: bool = False) -> None:
        """先停止接单。普通淘汰等待在途调用结束，撤权或关机还会取消在途任务。"""
        if session.idle_timer:
            session.idle_timer.cancel()
            session.idle_timer = None
        if cancel:
            for call in session.calls:
                call.cancel()
        if not session.retiring:
            session.retiring = True
            if not session.ready.is_set():
                session.owner.cancel()
        if not session.calls:
            session.stop.set()

    def _evict(self, session: _Session) -> None:
        self._metrics["evicted"] += 1
        self._retire(session)

    async def _acquire(self, key: _Key, config: dict) -> _Session:
        # 所有状态变更均在单一事件循环中同步完成。只在等待被淘汰的连接退出时让出控制。
        while not self._closed:
            existing = self._sessions.get(key)
            if existing and not existing.retiring:
                if existing.idle_timer:
                    existing.idle_timer.cancel()
                    existing.idle_timer = None
                return existing
            if not existing and len(self._sessions) < self._limit:
                session = self._sessions[key] = _Session()
                # 长寿命任务不要一直持有首次调用者的请求和 LangGraph 上下文。
                session.owner = asyncio.create_task(
                    self._own(key, config, session), context=Context()
                )
                session.owner.add_done_callback(
                    lambda _: self._sessions.pop(key, None), context=Context()
                )
                return session
            if existing:
                closing = existing
            else:
                closing = next((s for s in self._sessions.values() if s.retiring), None)
            if closing is None:
                # 定时器最先到期的连接空闲时间最长。没有空闲连接时快速拒绝。
                idle = [s for s in self._sessions.values() if s.idle_timer]
                if not idle:
                    raise ConnectorError("busy")
                closing = min(idle, key=lambda s: s.idle_timer.when())
                self._evict(closing)
            # 等别的连接退出时，当前用户也可能被撤权，不能再复用旧凭据创建连接。
            revoked = asyncio.get_running_loop().create_future()
            self._waiting[revoked] = key
            try:
                done, _ = await asyncio.wait(
                    {closing.owner, revoked},
                    timeout=self._connect_timeout,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if revoked.cancelled():
                    raise ConnectorError("disconnected")
                if not done:
                    self._metrics["timeouts"] += 1
                    raise ConnectorError("timeout")
            finally:
                del self._waiting[revoked]
        raise ConnectorError("closed")

    async def _dispatch(
        self, session: _Session, name: str | None, arguments: dict
    ) -> ToolMessage | list[BaseTool]:
        previous = session.tools
        await session.ready.wait()
        if session.error:
            raise ConnectorError(session.error)

        async with asyncio.timeout(self._call_timeout):
            # 首次调用和显式发现才拉清单。并发首查共享同一份结果。
            async with session.discovery:
                if session.tools is None or (name is None and previous is session.tools):
                    tools = await session.adapter.list_tools(cache_mode="refresh")
                    session.tools = {tool.name: tool for tool in tools}
                    if len(session.tools) != len(tools):
                        raise ValueError("服务内工具名重复")
            if name is None:
                return list(session.tools.values())
            tool = session.tools.get(name)
            if not tool:
                raise ConnectorError("unknown_tool")
            # 使用完整 ToolCall 才能保留结构化结果和错误状态；事件由外层代理统一上报。
            return await tool.ainvoke(
                {"type": "tool_call", "name": name, "args": arguments, "id": uuid4().hex},
                config={"callbacks": []},
            )

    async def _request(self, key: _Key, config: dict, name: str | None, arguments: dict) -> Any:
        session = await self._acquire(key, config)
        call = asyncio.create_task(self._dispatch(session, name, arguments))
        session.calls.add(call)
        try:
            return await call
        except asyncio.CancelledError:
            if asyncio.current_task().cancelling():
                raise
            # 显式撤销授权只取消内部任务，不取消调用方的整个 HTTP 请求。
            self._retire(session)
            raise ConnectorError(config.get("connection_error", "disconnected")) from None
        except (ConnectorError, GraphBubbleUp):
            raise
        except TimeoutError:
            self._metrics["timeouts"] += 1
            self._retire(session)
            raise ConnectorError("timeout") from None
        except Exception:
            self._metrics["failures"] += 1
            self._retire(session)
            raise ConnectorError(config.get("connection_error", "disconnected")) from None
        finally:
            session.calls.discard(call)
            if not session.calls:
                if session.retiring or not session.ready.is_set():
                    self._retire(session)
                elif not session.owner.done():
                    session.idle_timer = asyncio.get_running_loop().call_later(
                        self._idle, self._evict, session, context=Context()
                    )

    async def list_tools(
        self, server: str, user_id: str, revision: str, config: dict
    ) -> list[BaseTool]:
        """显式发现上游工具，供工具目录同步元数据。执行时应重新按用户租用连接。"""
        return await self._request((server, user_id, revision), config, None, {})

    async def invoke(
        self,
        server: str,
        user_id: str,
        revision: str,
        config: dict,
        tool_name: str,
        arguments: dict,
    ) -> ToolMessage:
        """调用原名工具。授权或凭据变化时，调用者必须传入新的 revision。"""
        return await self._request((server, user_id, revision), config, tool_name, arguments)

    async def _shutdown(self, sessions: list[_Session]) -> None:
        for session in sessions:
            self._retire(session, cancel=True)
        if sessions:
            await asyncio.wait({s.owner for s in sessions})

    async def invalidate(self, server: str, user_id: str | None = None) -> None:
        """撤销当前用户的全部旧连接，或者下线服务的所有连接。"""
        for revoked, (srv, uid, _) in self._waiting.items():
            if srv == server and (user_id is None or user_id == uid):
                revoked.cancel()
        await self._shutdown(
            [
                s
                for (srv, uid, _), s in self._sessions.items()
                if srv == server and (user_id is None or user_id == uid)
            ]
        )

    async def close(self) -> None:
        self._closed = True
        for revoked in self._waiting:
            revoked.cancel()
        await self._shutdown(list(self._sessions.values()))
