"""用可控的假服务覆盖并发时序；真实 stdio 用例仅启动本机 Python，不发网络请求。"""

import asyncio
import sys
from types import SimpleNamespace

import pytest
from langchain_core.messages import ToolMessage
from langchain_core.tools import StructuredTool
from pydantic import SecretStr

from mercury_agent.connectors.pool import ConnectionManager, ConnectorError
from mercury_agent.infra.mcp import mcp_server_config


class Server:
    """模拟单个上游，记录谁拥有会话、被调用几次、是否关闭。"""

    def __init__(self):
        self.opens = self.exits = self.closed = self.discoveries = self.executions = 0
        self.connecting = asyncio.Event()
        self.connected = asyncio.Event()
        self.running = asyncio.Event()
        self.finish = asyncio.Event()
        self.closing = asyncio.Event()
        self.release = asyncio.Event()
        self.connected.set()
        self.finish.set()
        self.release.set()
        self.fail = False

    def adapter(self, config):
        assert len(config["mcpServers"]) == 1
        name = next(iter(config["mcpServers"]))
        server = self

        async def echo(text: str):
            server.running.set()
            server.executions += 1
            await server.finish.wait()
            if server.fail:
                raise RuntimeError("私密参数不可写入日志")
            return text, {"structured_content": {"name": name}}

        class Adapter:
            async def close(self):
                server.closing.set()
                await server.release.wait()
                server.closed += 1

            def __init__(self):
                self.client = SimpleNamespace(close=self.close)

            async def __aenter__(self):
                server.opens += 1
                self.owner = asyncio.current_task()
                server.connecting.set()
                await server.connected.wait()
                return self

            async def __aexit__(self, *exc):
                assert asyncio.current_task() is self.owner
                server.exits += 1

            async def list_tools(self, *, cache_mode):
                assert cache_mode == "refresh"
                server.discoveries += 1
                await asyncio.sleep(0)
                return [
                    StructuredTool.from_function(
                        name="echo",
                        description="回显",
                        coroutine=echo,
                        response_format="content_and_artifact",
                    )
                ]

        return Adapter()


def invoke(pool, user="u1", revision="1", server="weather"):
    return pool.invoke(server, user, revision, {}, "echo", {"text": user})


def test_builtin_http_services_never_spawn_commands_or_forward_search_key(tmp_path):
    servers = mcp_server_config(tmp_path)["mcpServers"]
    assert set(servers) == {"weather", "local_filesystem"}
    assert servers["local_filesystem"]["args"][-1] == str(tmp_path)
    servers = mcp_server_config(
        tmp_path,
        SecretStr("provider"),
        token=SecretStr("x" * 40),
        base_url="https://mcp.example.org/v1/",
    )["mcpServers"]
    for name in ("weather", "volcengine_search"):
        assert servers[name] == {
            "url": f"https://mcp.example.org/v1/{name}",
            "transport": "streamable-http",
            "headers": {"Authorization": "Bearer " + "x" * 40},
        }


@pytest.mark.parametrize("base", ["http://public.example", "https://a:b@host", "https://host/?q=a"])
def test_invalid_mcp_service_url(base):
    from mercury_agent.connectors.config import ConnectorSettings

    with pytest.raises(ValueError):
        ConnectorSettings(mcp_http_base_url=base)


async def test_same_principal_reuses_connection_and_preserves_artifact():
    server = Server()
    pool = ConnectionManager(adapter_factory=server.adapter)
    assert pool.stats()["active"] == server.opens == 0
    results = await asyncio.gather(*(invoke(pool) for _ in range(12)))
    assert server.opens == server.discoveries == 1
    assert server.executions == 12
    assert len({msg.tool_call_id for msg in results}) == 12
    for msg in results:
        assert isinstance(msg, ToolMessage)
        assert msg.content == "u1"
        assert msg.artifact == {"structured_content": {"name": "weather"}}
    tools = await pool.list_tools("weather", "u1", "1", {})
    assert [t.name for t in tools] == ["echo"]
    assert server.discoveries == 2
    assert "u1" not in str(pool.stats())
    await pool.close()
    await pool.close()
    assert server.exits == server.closed == 1
    assert pool.stats()["active"] == 0
    with pytest.raises(ConnectorError, match="closed"):
        await invoke(pool)


async def test_connections_are_per_user_server_and_authorization_revision():
    server = Server()
    pool = ConnectionManager(adapter_factory=server.adapter)
    await invoke(pool)
    await invoke(pool, user="u2")
    await invoke(pool, server="drive")
    await invoke(pool, revision="2")
    assert pool.stats()["active"] == 4
    await pool.invalidate("weather", "u1")
    assert server.closed == 2
    await pool.invalidate("weather")
    assert server.closed == 3
    await pool.close()
    assert server.closed == 4


async def test_idle_eviction_never_kills_long_running_call():
    server = Server()
    server.finish.clear()
    pool = ConnectionManager(adapter_factory=server.adapter, max_connections=1, idle_seconds=0.02)
    task = asyncio.create_task(invoke(pool))
    await asyncio.wait_for(server.running.wait(), 1)
    await asyncio.sleep(0.05)
    assert pool.stats()["busy"] == 1
    assert server.closed == 0
    with pytest.raises(ConnectorError, match="busy"):
        await invoke(pool, user="u2")
    server.finish.set()
    await task
    assert pool.stats()["idle"] == 1
    await invoke(pool, user="u2")
    assert server.closed == 1
    async with asyncio.timeout(1):
        while pool.stats()["active"]:
            await asyncio.sleep(0.01)
    assert server.closed == 2
    assert pool.stats()["evicted"] == 2
    await pool.close()


async def test_cancel_one_waiter_does_not_abort_shared_connection():
    server = Server()
    server.connected.clear()
    pool = ConnectionManager(adapter_factory=server.adapter)
    first = asyncio.create_task(invoke(pool))
    await asyncio.wait_for(server.connecting.wait(), 1)
    second = asyncio.create_task(invoke(pool))
    await asyncio.sleep(0)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    server.connected.set()
    assert (await second).content == "u1"
    assert server.opens == 1
    await pool.close()
    assert server.closed == 1


async def test_connect_timeout_or_shutdown_releases_transport():
    server = Server()
    server.connected.clear()
    pool = ConnectionManager(adapter_factory=server.adapter, connect_timeout=0.02)
    with pytest.raises(ConnectorError, match="timeout"):
        await invoke(pool)
    assert server.closed == pool.stats()["timeouts"] == 1
    server.connecting.clear()
    task = asyncio.create_task(invoke(pool))
    await asyncio.wait_for(server.connecting.wait(), 1)
    await asyncio.wait_for(pool.close(), 1)
    with pytest.raises(ConnectorError, match="disconnected"):
        await task
    assert server.closed == 2


async def test_call_timeout_drops_connection_and_never_replays():
    server = Server()
    server.finish.clear()
    pool = ConnectionManager(adapter_factory=server.adapter, call_timeout=0.05)
    with pytest.raises(ConnectorError, match="timeout"):
        await invoke(pool)
    assert server.executions == 1
    server.finish.set()
    assert (await invoke(pool)).content == "u1"
    assert server.opens == server.executions == 2
    server.fail = True
    with pytest.raises(ConnectorError, match="^disconnected$"):
        await invoke(pool)
    assert server.executions == 3
    assert "私密参数" not in repr(pool.stats())
    server.fail = False
    with pytest.raises(ConnectorError, match="unknown_tool"):
        await pool.invoke("weather", "u1", "1", {}, "missing", {})
    assert server.opens == 3
    await pool.close()
    assert server.exits == server.closed == 3


async def test_revocation_cancels_current_call_and_releases_transport():
    server = Server()
    server.finish.clear()
    pool = ConnectionManager(adapter_factory=server.adapter)
    task = asyncio.create_task(invoke(pool))
    await asyncio.wait_for(server.running.wait(), 1)
    await asyncio.wait_for(pool.invalidate("weather", "u1"), 1)
    with pytest.raises(ConnectorError, match="disconnected"):
        await task
    assert server.exits == 1
    assert pool.stats()["active"] == 0
    await pool.close()


async def test_revocation_while_waiting_for_capacity_prevents_reconnect():
    server = Server()
    pool = ConnectionManager(adapter_factory=server.adapter, max_connections=1)
    await invoke(pool)
    server.release.clear()
    pending = asyncio.create_task(invoke(pool, user="u2"))
    try:
        await asyncio.wait_for(server.closing.wait(), 1)
        await pool.invalidate("weather", "u2")
        with pytest.raises(ConnectorError, match="disconnected"):
            await asyncio.wait_for(pending, 1)
    finally:
        server.release.set()
        await pool.close()
    assert server.opens == server.executions == 1


async def test_local_stdio_mcp_preserves_native_name_and_structured_result(tmp_path):
    script = tmp_path / "server.py"
    script.write_text(
        """from fastmcp import FastMCP
server = FastMCP("local")
@server.tool()
def echo(n: int) -> dict:
    return {"n": n}

server.run(transport="stdio")
""",
        encoding="utf-8",
    )
    pool = ConnectionManager()
    args = ("local", "u1", "1", {"command": sys.executable, "args": [str(script)]})
    try:
        tools = await pool.list_tools(*args)
        assert [t.name for t in tools] == ["echo"]
        assert tools[0].tool_call_schema["properties"]["n"]["type"] == "integer"
        msg = await pool.invoke(*args, "echo", {"n": 38})
        assert msg.status == "success"
        assert msg.artifact["structured_content"] == {"n": 38}
        assert pool.stats()["opened"] == 1
    finally:
        await pool.close()
    assert pool.stats()["active"] == 0


async def test_remote_mcp_preserves_headers_and_tool_schema():
    """替换最底层的网络传输，整条 MCP 协议链都在进程内运行。"""
    import httpx2
    from fastmcp import FastMCP
    from fastmcp.server.dependencies import get_http_headers
    from langchain.mcp import MCPAdapter

    server = FastMCP("remote")

    @server.tool()
    def echo(n: int) -> dict:
        headers = get_http_headers(include_all=True)
        return {"authenticated": headers.get("authorization") == "Bearer example", "n": n}

    app = server.http_app(path="/mcp", json_response=True, stateless_http=True)

    def adapter(config):
        target = MCPAdapter(config)
        target.client.transport.transport.httpx_client_factory = lambda **options: (
            httpx2.AsyncClient(transport=httpx2.ASGITransport(app), **options)
        )
        return target

    config = {
        "url": "https://example.invalid/mcp",
        "headers": {"Authorization": "Bearer example"},
        "transport": "streamable-http",
    }
    args = ("remote", "u1", "1", config)
    pool = ConnectionManager(adapter_factory=adapter)
    async with app.router.lifespan_context(app):
        try:
            tools = await pool.list_tools(*args)
            assert [t.name for t in tools] == ["echo"]
            assert tools[0].tool_call_schema["required"] == ["n"]
            msg = await pool.invoke(*args, "echo", {"n": 13})
            assert msg.artifact["structured_content"] == {"authenticated": True, "n": 13}
        finally:
            await pool.close()
