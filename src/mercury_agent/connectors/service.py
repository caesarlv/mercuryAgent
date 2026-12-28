"""连接器入口。Agent 持有轻量代理，调用时才拿当前用户的连接和凭据。"""

import asyncio
import hashlib
import json
import logging
import sqlite3
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from typing import Self

from jsonschema import Draft202012Validator
from langchain_core.tools import BaseTool, StructuredTool, ToolException
from referencing import Registry

from mercury_agent.application.research import AGENT_NAME
from mercury_agent.core.request_context import request_id_context
from mercury_agent.infra.sql_store import MySQLDatabase

from .budget import ToolResultBudget
from .config import ConnectorSettings
from .context import active_member, authentication_enabled, current_user
from .credentials import CredentialError, CredentialVault
from .pool import ConnectionManager, ConnectorError
from .registry import Catalog, ConnectorRegistry, ToolSpec, now, parse, snapshot
from .results import ResultStore
from .selection import ToolSelectorMiddleware, describe_tool, preview_tools, schema_chars
from .weather import weather_arguments

logger = logging.getLogger(__name__)


class ConnectorToolTimeout(ToolException):
    """向嵌套工具保留超时类型，直接调用仍用 LangChain 的工具错误展示。"""


class ConnectorService:
    def __init__(
        self,
        settings: ConnectorSettings,
        path: Path | MySQLDatabase,
        local: dict[str, dict],
        *,
        pool: ConnectionManager | None = None,
        embed=None,
        records=None,
        enabled: Callable[[], bool] = lambda: True,
    ):
        self.enabled = enabled
        self.records = records
        self.settings = settings
        self.local = local
        self.remotes = settings.connector_remotes
        self.oauth_configs = {s: r.oauth for s, r in self.remotes.items() if r.oauth}
        sources = {
            s: json.dumps([c["transport"], c["url"]])
            if "url" in c
            else json.dumps([c["command"], c.get("args", [])])
            for s, c in local.items()
        }
        sources.update(
            {
                s: json.dumps([r.url, r.oauth.binding if r.oauth else "bearer"])
                for s, r in self.remotes.items()
            }
        )
        self.registry = ConnectorRegistry(path, sources)
        self.results = ResultStore(
            self.registry.data_dir,
            settings.tool_result_ttl_seconds,
            settings.tool_result_quota_mb * 1024 * 1024,
        )
        self._cleanup_task: asyncio.Task | None = None
        key = settings.connector_vault_key
        self.vault = CredentialVault(path, key.get_secret_value() if key else None)
        self.pool = pool or ConnectionManager(
            idle_seconds=settings.connector_idle_seconds,
            max_connections=settings.connector_max_connections,
            connect_timeout=settings.connector_connect_timeout,
            call_timeout=settings.connector_call_timeout,
        )
        self.embed = lru_cache(maxsize=512)(embed) if settings.connector_use_ark and embed else None
        self.on_change: Callable[[str], None] | None = None
        self._worker: asyncio.Task | None = None
        self._syncing: set[str] = set()
        self._authorized: set[tuple[str, str]] = set()

    def _restore_grants(self) -> set[tuple[str, str]]:
        if not self.remotes:
            return set()
        members = set(self.settings.connector_access_keys)
        if self.records is not None:
            members.update(self.records.registered_ids())
        return {
            (server, user)
            for server, user in self.vault.bindings()
            if server in self.remotes and user in members
        }

    async def __aenter__(self) -> Self:
        self._authorized = await asyncio.to_thread(self._restore_grants)
        self._cleanup_task = asyncio.create_task(self._cleanup(), name="tool-results")
        if self.settings.connector_sync_seconds and self.settings.connector_sync_servers:
            self._worker = asyncio.create_task(self._periodic(), name="connector-catalog")
        return self

    async def __aexit__(self, *_):
        if self._cleanup_task:
            self._cleanup_task.cancel()
            with suppress(asyncio.CancelledError):
                await self._cleanup_task
        if self._worker:
            self._worker.cancel()
            with suppress(asyncio.CancelledError):
                await self._worker
        await self.pool.close()

    async def _cleanup(self):
        while True:
            try:
                await asyncio.to_thread(self.results.cleanup)
            except OSError:
                logger.warning("tool_result_cleanup_failed")
            await asyncio.sleep(min(300, self.results.ttl))

    async def _periodic(self):
        # 先等待一个周期，冷启动不触发任何服务，不代用户访问远程资源。
        while True:
            await asyncio.sleep(self.settings.connector_sync_seconds)
            for server in dict.fromkeys(self.settings.connector_sync_servers):
                if not self.enabled():
                    break
                if server not in self.local:
                    continue
                try:
                    await self.sync(server, "local-user")
                except Exception:
                    logger.warning("connector_sync_failed server=%s", server)

    async def _active(self, user: str) -> bool:
        # 长任务和后台刷新可能在账号或工作区停用之前就已开始。
        if not self.enabled():
            return False
        if self.records is None or not authentication_enabled(self.settings):
            return True
        return await asyncio.to_thread(active_member, self.settings, self.records, user)

    def authorized(self, server: str, user: str) -> bool:
        """本地 MCP 随 Agent 配置可用，个人连接仍须有本人的有效凭据。"""
        if not user or not self.enabled():
            return False
        return server in self.local or (server, user) in self._authorized

    def require_server(self, server: str):
        if server not in self.registry.catalogs:
            raise CredentialError(404, "unknown_connector", "连接器未配置。")

    def allowed(self, user: str | None, name: str) -> bool:
        spec = self.registry.tools.get(name)
        if not user or not spec or not self.authorized(spec.server, user):
            return False
        return True

    async def invalidate(self, server: str, user: str):
        self._authorized.discard((server, user))
        if server in self.remotes and self.vault.has(server, user):
            self._authorized.add((server, user))
        await self.pool.invalidate(server, user)

    async def remove_user(self, user: str):
        self.registry.remove_user(user)
        self.vault.revoke_user(user)
        for server in self.registry.catalogs:
            await self.invalidate(server, user)

    def _local_config(self, server: str, user: str) -> dict:
        """服务账号使用 HTTP，用户身份只来自服务端认证上下文。"""
        config = self.local[server]
        principal = hashlib.sha256(user.encode()).hexdigest()
        if "url" in config:
            if "Authorization" not in config.get("headers", {}):
                raise ConnectorError("service_unconfigured")
            if server == "weather":
                return {
                    **config,
                    "headers": {
                        **config["headers"],
                        "X-Mercury-Workspace": getattr(self.settings, "workspace_id", "")
                        or "_default",
                        "X-Mercury-User": principal,
                    },
                }
            return config
        if server != "local_filesystem" or user == "local-user":
            return config
        directory = self.registry.data_dir / "connector-users" / principal / server
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        return {**config, "args": [*config["args"][:-1], str(directory.resolve())]}

    async def _connection(self, server: str, user: str) -> tuple[str, dict]:
        self.require_server(server)
        if server in self.local:
            return self.registry.ids[server], self._local_config(server, user)
        remote = self.remotes[server]
        try:
            token, revision = await self.vault.get(server, user, remote.oauth, audience=remote.url)
        except CredentialError as exc:
            if exc.code == "authorization_required" and not self.vault.has(server, user):
                self._authorized.discard((server, user))
            raise
        return revision, {
            "url": remote.url,
            "transport": "streamable-http",
            "headers": {"Authorization": f"Bearer {token}"},
        }

    async def sync(self, server: str, user: str) -> Catalog:
        """显式刷新单个目录。发现或重新装配失败时，保留上一次成功的版本。"""
        self.require_server(server)
        # 定时刷新仅访问内置服务，没有对应的登录成员。
        interactive = current_user() is not None
        if not self.enabled() or (interactive and not await self._active(user)):
            raise CredentialError(403, "connector_forbidden", "工作区或账号已停用。")
        if server in self._syncing:
            raise CredentialError(409, "sync_in_progress", "该连接器正在同步。")
        self._syncing.add(server)
        old = self.registry.catalogs[server]
        try:
            revision, config = await self._connection(server, user)
            tools = await self.pool.list_tools(server, user, revision, config)
            if not self.authorized(server, user) or (interactive and not await self._active(user)):
                raise CredentialError(403, "authorization_required", "个人凭据已解绑。")
            catalog = Catalog(parse(server, snapshot(tools)), self.registry.source, now())
            self.registry.save(server, catalog)
            if self.on_change and catalog.tools != old.tools:
                self.on_change(server)
            return catalog
        except CredentialError:
            raise
        except Exception as exc:
            code = exc.code if isinstance(exc, ConnectorError) else "catalog_incompatible"
            self.registry.save(server, replace(old, last_error=code))
            raise CredentialError(
                502, code, "工具同步失败，请检查连接、工具名称和已绑定的 Agent。已保留原目录。"
            ) from None
        finally:
            self._syncing.discard(server)

    def _descriptions(self, names: Sequence[str]) -> dict[str, str]:
        tools = self.registry.tools
        return {
            name: describe_tool(name, tools[name].description) for name in names if name in tools
        }

    def middleware(
        self, tools: Sequence[BaseTool], agent: str, support=(), *, framework=False
    ) -> list:
        bound = {t.name: t for t in tools}
        candidates = self._descriptions(list(bound))
        native = bound.keys() - candidates.keys()
        # 联网问答已有独立的分阶段工具约束，其余业务工具共用发现机制。
        if agent != AGENT_NAME:
            candidates.update({name: bound[name].description for name in sorted(native)})
            if "read_file" in support:
                candidates["read_file"] = "读取已授权的技能说明 SKILL.md"

        def permitted(user, name):
            if not user or not self.enabled():
                return False
            if name in bound:
                return name in native or self.allowed(user, name)
            return name in support or framework

        layers = []
        if agent != AGENT_NAME and (candidates or framework):
            layers.append(
                ToolSelectorMiddleware(
                    candidates,
                    self.settings.connector_top_k,
                    allowed=permitted,
                    framework=framework,
                    schema_budget=self.settings.tool_schema_chars,
                    sizes={name: schema_chars(bound[name]) for name in candidates if name in bound},
                )
            )
        layers.append(ToolResultBudget(self.results, agent, permitted, self.settings, self._active))
        return layers

    async def preview(self, user: str, names: Sequence[str], query: str) -> list[dict]:
        candidates = self._descriptions([n for n in names if self.allowed(user, n)])
        return await asyncio.to_thread(
            preview_tools, query, candidates, self.settings.connector_top_k, embed=self.embed
        )

    def proxy(self, spec: ToolSpec) -> BaseTool:
        """闭包只捕获元数据。模型参数不能覆盖用户、服务地址、命令或凭据。"""

        async def call(**arguments):
            return await self._invoke(spec, arguments)

        return StructuredTool(
            name=spec.name,
            description=spec.description,
            args_schema=spec.parameters,
            coroutine=call,
            response_format="content_and_artifact",
            handle_tool_error=True,
        )

    async def _invoke(self, spec: ToolSpec, arguments: dict):
        user = current_user()
        started, status = perf_counter(), "failed"
        audit_tool = spec.name
        try:
            if not user or not await self._active(user):
                raise ConnectorError("unauthorized")
            if not self.allowed(user, spec.name):
                raise ConnectorError("unauthorized")
            # StructuredTool 接受字典 schema 时不会校验参数。空引用仓库禁止远程拉取 $ref。
            try:
                valid = Draft202012Validator(spec.parameters, registry=Registry()).is_valid(
                    arguments
                )
            except Exception:
                raise ConnectorError("invalid_schema") from None
            if not valid:
                raise ConnectorError("invalid_arguments")
            if spec.server == "weather":
                arguments = weather_arguments(spec.upstream, arguments)
            revision, config = await self._connection(spec.server, user)
            if self.registry.tools.get(spec.name) != spec:
                raise ConnectorError("catalog_changed")
            result = await self.pool.invoke(
                spec.server, user, revision, config, spec.upstream, arguments
            )
            if not self.allowed(user, spec.name) or not await self._active(user):
                raise ConnectorError("unauthorized")
            if result.status == "error":
                if spec.server == "weather" and ("city_name" in arguments or "query" in arguments):
                    status = "tool_error"
                    raise ToolException(
                        "天气查询失败。请用准确地名拼音或已核实的经纬度重试，仍失败请说明原因，不要编造天气。"
                    )
                raise ConnectorError("tool_error")
            status = "completed"
            return result.content, result.artifact
        except asyncio.CancelledError:
            status = "cancelled"
            raise
        except (CredentialError, ConnectorError) as exc:
            status = exc.code
            error_type = ConnectorToolTimeout if status == "timeout" else ToolException
            raise error_type(f"连接器 {spec.server} 调用失败（{status}）。") from None
        finally:
            elapsed = round((perf_counter() - started) * 1000)
            try:
                await asyncio.to_thread(
                    self.registry.record,
                    request_id_context.get(),
                    user or "",
                    spec.server,
                    audit_tool,
                    status,
                    elapsed,
                )
            except sqlite3.Error:
                logger.warning("connector_audit_unavailable server=%s", spec.server)
