"""管理本机 mercury 专属的 Milvus，其他数据库不提供启停入口。"""

import asyncio
import subprocess
from pathlib import Path
from typing import Any

import httpx

from mercury_agent.core.config import PROJECT_ROOT
from mercury_agent.core.errors import MemoryUnavailableError


def uses_project_endpoint(uri: str) -> bool:
    return uri.rstrip("/") in {"http://127.0.0.1:19530", "http://localhost:19530"}


def is_local_milvus(uri: str) -> bool:
    return uses_project_endpoint(uri) and (Path.home() / ".colima/mercury/colima.yaml").is_file()


def start_local_milvus() -> None:
    script = PROJECT_ROOT / "deploy/milvus.sh"
    subprocess.run(["/bin/bash", str(script)], check=True, timeout=300)


def stop_local_milvus() -> str:
    script = PROJECT_ROOT / "deploy/stop-milvus.sh"
    result = subprocess.run(
        ["/bin/bash", str(script)], check=True, timeout=120, stdout=subprocess.PIPE, text=True
    )
    return result.stdout.strip().split("\n")[-1]


class LocalMilvus:
    """每个应用持有一个控制器。停库前检查 Mem0 是否还有读写任务。"""

    def __init__(self) -> None:
        self._transition = ""
        self._pending: set[asyncio.Task[Any]] = set()

    async def status(self) -> str:
        if self._transition:
            return self._transition
        try:
            async with httpx.AsyncClient(trust_env=False, timeout=1) as client:
                response = await client.get("http://127.0.0.1:9091/healthz")
            ready = response.is_success and response.text.strip() == "OK"
        except httpx.HTTPError:
            ready = False
        return self._transition or ("running" if ready else "stopped")

    async def call(self, method: Any, *args: Any, optional: bool = False, **kwargs: Any) -> Any:
        # Finder 也能关库。先探活，避免停库后每轮对话都等待 gRPC 重试。
        if await self.status() != "running":
            if optional:
                return []
            raise MemoryUnavailableError
        task = asyncio.create_task(asyncio.to_thread(method, *args, **kwargs))
        self._pending.add(task)
        task.add_done_callback(self._pending.discard)
        # 取消 HTTP 请求不会取消同步 SDK 的工作线程。
        return await asyncio.shield(task)

    async def change(self, *, start: bool) -> str:
        if self._transition or self._pending:
            return "busy"
        self._transition = "starting" if start else "stopping"
        try:
            if start:
                await asyncio.to_thread(start_local_milvus)
                return "running"
            return await asyncio.to_thread(stop_local_milvus)
        finally:
            self._transition = ""
