"""用独立进程和临时目录验证 HTTP MCP。不读开发配置，不调用外部天气或搜索 API。"""

import asyncio
import shutil
import subprocess
from pathlib import Path

import httpx
import pytest

from mercury_agent.connectors.pool import ConnectionManager

ROOT = Path(__file__).parents[1]
MCP = ROOT / "deploy/mcp"
NODE = shutil.which("node")


@pytest.mark.skipif(not NODE or not (MCP / "node_modules").exists(), reason="需要安装 MCP 依赖")
async def test_http_mcp_auth_and_location_isolation(tmp_path, unused_tcp_port):
    gateway = tmp_path / "deploy/mcp"
    gateway.mkdir(parents=True)
    shutil.copy(MCP / "server.mjs", gateway)
    (gateway / "node_modules").symlink_to(MCP / "node_modules", target_is_directory=True)
    catalog = Path("src/mercury_agent/connectors/builtins/volcengine_search.json")
    (tmp_path / catalog).parent.mkdir(parents=True)
    shutil.copy(ROOT / catalog, tmp_path / catalog)
    base = f"http://127.0.0.1:{unused_tcp_port}"
    token = "x" * 40
    (tmp_path / ".env").write_text(
        f"MCP_HTTP_BASE_URL={base}\nMCP_HTTP_TOKEN={token}\nVOLCENGINE_SEARCH_API_KEY=offline\n"
    )
    process = subprocess.Popen([NODE, str(gateway / "server.mjs")], cwd=tmp_path)
    pool = ConnectionManager()
    config = {
        "url": base + "/weather",
        "transport": "streamable-http",
        "headers": {"Authorization": f"Bearer {token}"},
    }

    async def weather(tenant, user, tool="list_saved_locations", **args):
        headers = {
            **config["headers"],
            "X-Mercury-Workspace": tenant,
            "X-Mercury-User": user * 64,
        }
        msg = await pool.invoke("weather", user, tenant, {**config, "headers": headers}, tool, args)
        assert msg.status == "success"
        return str(msg.content)

    try:
        async with httpx.AsyncClient(base_url=base, trust_env=False) as client:
            async with asyncio.timeout(10):
                while True:
                    assert process.poll() is None
                    try:
                        (await client.get("/health")).raise_for_status()
                        break
                    except httpx.ConnectError:
                        await asyncio.sleep(0.1)
            assert (await client.post("/weather")).status_code == 401
            headers = {**config["headers"], "X-Mercury-User": "a" * 64}
            for tenant in ["../other", "", "north/../south"]:
                headers["X-Mercury-Workspace"] = tenant
                assert (await client.post("/weather", headers=headers)).status_code == 403
            headers.update({"X-Mercury-Workspace": "north", "Origin": "https://example.org"})
            assert (await client.post("/weather", headers=headers)).status_code == 403
        search = {**config, "url": base + "/volcengine_search"}
        tools = await pool.list_tools("volcengine_search", "a", "north", search)
        assert [tool.name for tool in tools] == ["web_search"]
        await weather(
            "north",
            "a",
            "save_location",
            alias="onlynorth",
            latitude=30,
            longitude=120,
            name="Sample",
        )
        assert "onlynorth" in await weather("north", "a")
        assert "onlynorth" not in await weather("north", "b")
        assert "onlynorth" not in await weather("south", "a")
    finally:
        await pool.close()
        process.terminate()
        process.wait(timeout=5)
