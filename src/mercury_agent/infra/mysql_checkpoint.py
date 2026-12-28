"""每个工作区在自己的 MySQL 库中保存 LangGraph 状态、子图和待处理写入。"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

import asyncmy
from langgraph.checkpoint.mysql.asyncmy import AsyncMySaver

if TYPE_CHECKING:
    from mercury_agent.infra.sql_store import MySQLDatabase


async def _ensure_thread_keys(pool: asyncmy.Pool) -> None:
    """只对未适配的表扩列，避免占用第三方 saver 的迁移版本号。"""
    # checkpoint_key 合并用户、Agent、上下文版本和会话，最长正常键超过 300 字符。
    # 上游默认仅有 150 字符。复合主键另有两列 VARCHAR(150)、16 字节和 INT，
    # 扩为 440 后最长 2980 字节，符合默认 InnoDB 的 3072 字节索引限制。
    tables = ("checkpoints", "checkpoint_blobs", "checkpoint_writes")
    async with pool.acquire() as connection, connection.cursor() as cursor:
        await cursor.execute(
            """SELECT TABLE_NAME, CHARACTER_MAXIMUM_LENGTH, COLLATION_NAME
               FROM information_schema.COLUMNS
               WHERE TABLE_SCHEMA = DATABASE() AND COLUMN_NAME = 'thread_id'
                 AND TABLE_NAME IN (%s, %s, %s)""",
            tables,
        )
        columns = {name: (length, collation) for name, length, collation in await cursor.fetchall()}
        for table in tables:
            length, collation = columns[table]
            # 大小写、口音和尾部空格都属于用户/会话标识的一部分。
            if length < 440 or collation != "utf8mb4_0900_bin":
                await cursor.execute(
                    f"ALTER TABLE {table} MODIFY COLUMN thread_id VARCHAR({max(length, 440)}) "
                    "CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_bin NOT NULL"
                )


@asynccontextmanager
async def mysql_checkpointer(database: MySQLDatabase) -> AsyncIterator[AsyncMySaver]:
    """初始化后再对外服务。连接断开时由池重建，退出时关闭该工作区的池。"""
    # 上游 saver 用一把锁串行访问数据库。每个工作区一个连接即可。
    # 分开传递连接参数，密码含 @、/ 或 % 也不会被 URL 解析器更改。
    async with asyncmy.create_pool(
        host=database.host,
        port=database.port,
        user=database.user,
        password=database.password,
        database=database.name,
        # 本机容器首次认证或数据库重启后，caching_sha2_password 要求完整握手。
        allow_public_key_retrieval=database.host in {"127.0.0.1", "::1", "localhost"},
        binary_prefix=True,
        charset="utf8mb4",
        autocommit=True,
        connect_timeout=10,
        minsize=1,
        maxsize=1,
        pool_recycle=300,
    ) as pool:
        saver = AsyncMySaver(pool)
        await saver.setup()
        await _ensure_thread_keys(pool)
        yield saver
