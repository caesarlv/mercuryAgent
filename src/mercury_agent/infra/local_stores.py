"""在根应用首次连接数据库之前准备 Mac 上的 Mercury 专属服务。"""

import asyncio
import os
import subprocess
import sys

from mercury_agent.core.config import PROJECT_ROOT, Settings
from mercury_agent.infra.local_milvus import start_local_milvus, uses_project_endpoint


async def prepare_local_stores(settings: Settings) -> None:
    if settings.app_env != "dev" or settings.workspace_id:
        return
    await asyncio.to_thread(_start, settings)


def _start(settings: Settings) -> None:
    loopback = {"127.0.0.1", "localhost"}
    # 关闭个人记忆后，知识库仍可能使用 Milvus。
    milvus = uses_project_endpoint(settings.memory_milvus_uri) and (
        settings.memory_enabled or bool(settings.ark_api_key)
    )
    neo4j = settings.graph_enabled and settings.neo4j_uri.rstrip("/") in {
        f"{scheme}://{host}:7687" for scheme in ("bolt", "neo4j") for host in loopback
    }
    if not (milvus or neo4j):
        return
    if sys.platform != "darwin":
        raise RuntimeError("dev 自动启动依赖 macOS 和 Colima。外部管理的数据库请设 APP_ENV=prod。")
    if milvus:
        start_local_milvus()
    if neo4j:
        subprocess.run(
            ["/bin/bash", str(PROJECT_ROOT / "deploy/neo4j.sh")],
            env={**os.environ, "NEO4J_PASSWORD": settings.neo4j_password.get_secret_value()},
            check=True,
            timeout=900,
        )
