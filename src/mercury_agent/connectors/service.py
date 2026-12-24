"""连接器入口。Agent 持有轻量代理，调用时才拿当前用户的连接和凭据。"""

import asyncio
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

from mercury_agent.core.request_context import request_id_context

from .config import ConnectorSettings
from .context import current_user
from .credentials import CredentialError, CredentialVault
from .feishu import OWNER, FeishuBinding
from .feishu_cli import FeishuCLI
from .feishu_gateway import resolve_command
from .feishu_hitl import ENTRIES, FeishuConsent
from .feishu_tools import TOOLS as FEISHU_ACTIONS
from .pool import ConnectionManager, ConnectorError
from .registry import Catalog, ConnectorRegistry, ToolSpec, now, parse, snapshot
from .selection import ToolSelectorMiddleware, describe_tool, preview_tools
from .weather import WEATHER_QUERIES, weather_arguments

logger = logging.getLogger(__name__)


class ConnectorService:
    def __init__(
        self,
        settings: ConnectorSettings,
        path: Path,
        local: dict[str, dict],
        *,
        pool: ConnectionManager | None = None,
        embed=None,
    ):
        self.settings = settings
        self.local = local
        self.remotes = settings.connector_remotes
        self.oauth_configs = {s: r.oauth for s, r in self.remotes.items() if r.oauth}
        sources = {s: json.dumps([c["command"], c.get("args", [])]) for s, c in local.items()}
        sources.update(
            {
                s: json.dumps([r.url, r.oauth.binding if r.oauth else "bearer"])
                for s, r in self.remotes.items()
            }
        )
        if "feishu" in sources:
            raise ValueError("feishu 是内置 CLI 连接器的保留名称")
        sources["feishu"] = json.dumps(["cli", settings.feishu_cli_path])
        self.registry = ConnectorRegistry(path, sources)
        # 旧 Agent 的逐项审批仍按原工具名触发，仅解析已有声明，不发布到新工具目录。
        self.legacy_feishu = {
            f"feishu_{action}": ToolSpec("feishu", action, info["description"], info["parameters"])
            for action, info in FEISHU_ACTIONS.items()
        }
        self.feishu = FeishuBinding(
            self.registry,
            FeishuCLI(settings.feishu_cli_path, timeout=min(25, settings.connector_call_timeout)),
        )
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
        self._authorized: set[tuple[str, str]] = {
            (server, user)
            for server in self.remotes
            for user in settings.connector_access_keys
            if self.granted(server, user) and self.vault.has(server, user)
        }

    async def __aenter__(self) -> Self:
        if self.settings.connector_sync_seconds and self.settings.connector_sync_servers:
            self._worker = asyncio.create_task(self._periodic(), name="connector-catalog")
        return self

    async def __aexit__(self, *_):
        if self._worker:
            self._worker.cancel()
            with suppress(asyncio.CancelledError):
                await self._worker
        await self.feishu.clear()
        await self.pool.close()

    async def _periodic(self):
        # 先等待一个周期，冷启动不触发任何服务，不代用户访问远程资源。
        while True:
            await asyncio.sleep(self.settings.connector_sync_seconds)
            for server in dict.fromkeys(self.settings.connector_sync_servers):
                if server not in self.local or not self.granted(server, "local-user"):
                    continue
                try:
                    await self.sync(server, "local-user")
                except Exception:
                    logger.warning("connector_sync_failed server=%s", server)

    def granted(self, server: str, user: str) -> bool:
        if server == "feishu" and user != OWNER:
            return False
        default = server in self.local and user == "local-user"
        return self.registry.grants.get((server, user), default)

    def authorized(self, server: str, user: str) -> bool:
        if server == "feishu":
            return self.granted(server, user) and self.feishu.state == "ready"
        return self.granted(server, user) and (
            server in self.local or (server, user) in self._authorized
        )

    def require_server(self, server: str):
        if server not in self.registry.catalogs:
            raise CredentialError(404, "unknown_connector", "连接器未配置。")

    def require_grant(self, server: str, user: str):
        self.require_server(server)
        if not self.granted(server, user):
            raise CredentialError(403, "connector_forbidden", "当前用户没有该连接器的使用权。")

    def allowed(self, user: str | None, name: str) -> bool:
        spec = self.registry.tools.get(name) or self.legacy_feishu.get(name)
        if not user or not spec or not self.authorized(spec.server, user):
            return False
        if spec.server == "feishu":
            return self.feishu.allowed(user, spec.upstream)
        if (spec.server, user) in self.registry.read_only:
            return spec.server == "weather" and spec.upstream in WEATHER_QUERIES
        return True

    async def invalidate(self, server: str, user: str):
        self._authorized.discard((server, user))
        if server in self.remotes and self.vault.has(server, user):
            self._authorized.add((server, user))
        await self.pool.invalidate(server, user)

    async def set_grant(
        self,
        server: str,
        user: str,
        enabled: bool,
        *,
        read_only: bool = False,
        actions: list[str] | None = None,
    ):
        self.require_server(server)
        if read_only and server != "weather":
            raise CredentialError(422, "invalid_scope", "仅天气连接器支持单独设置只读范围。")
        if server == "feishu":
            await self.feishu.set_grant(user, enabled, actions)
            return
        if actions is not None:
            raise CredentialError(422, "invalid_scope", "仅飞书可配置操作清单。")
        if enabled and not self.granted(server, user) and server in self.remotes:
            # 服务地址或 OAuth 配置变更后，不继承从前授权给同名服务的令牌。
            self.vault.revoke(server, user)
        self.registry.grant(server, user, enabled, read_only=enabled and read_only)
        if enabled and read_only:
            await self.invalidate(server, user)
        if not enabled:
            self.vault.revoke(server, user)
            await self.invalidate(server, user)

    async def remove_user(self, user: str):
        if user == OWNER and self.granted("feishu", user):
            await self.feishu.set_grant(user, False)
        self.registry.remove_user(user)
        self.vault.revoke_user(user)
        for server in self.registry.catalogs:
            await self.invalidate(server, user)

    async def _connection(self, server: str, user: str) -> tuple[str, dict]:
        self.require_grant(server, user)
        if server in self.local:
            return self.registry.ids[server], self.local[server]
        remote = self.remotes[server]
        try:
            token, revision = await self.vault.get(server, user, remote.oauth, audience=remote.url)
        except CredentialError as exc:
            if exc.code == "authorization_required" and not self.vault.has(server, user):
                self._authorized.discard((server, user))
            raise
        self.require_grant(server, user)
        return revision, {
            "url": remote.url,
            "transport": "streamable-http",
            "headers": {"Authorization": f"Bearer {token}"},
        }

    async def sync(self, server: str, user: str) -> Catalog:
        """显式刷新单个目录。发现或重新装配失败时，保留上一次成功的版本。"""
        self.require_grant(server, user)
        if server == "feishu":
            await self.feishu.refresh(user, force=True)
            catalog = replace(self.registry.catalogs[server], last_sync=now(), last_error=None)
            self.registry.save(server, catalog)
            return catalog
        if server in self._syncing:
            raise CredentialError(409, "sync_in_progress", "该连接器正在同步。")
        self._syncing.add(server)
        old = self.registry.catalogs[server]
        try:
            revision, config = await self._connection(server, user)
            tools = await self.pool.list_tools(server, user, revision, config)
            self.require_grant(server, user)
            catalog = Catalog(parse(server, snapshot(tools)), "sqlite", now())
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
        tools = self.registry.tools | self.legacy_feishu
        return {
            name: describe_tool(name, tools[name].description) for name in names if name in tools
        }

    def middleware(self, tools: Sequence[BaseTool]) -> list:
        candidates = self._descriptions([tool.name for tool in tools])
        if not candidates:
            return []
        # 只向具备本人管理权的用户开放申请入口，实际代理仍严格检查已获授权的操作。
        entries = (
            (ENTRIES | self.legacy_feishu.keys()).intersection(candidates)
            if OWNER in self.settings.connector_admins
            else set()
        )

        def visible(user, name):
            return (user == OWNER and name in entries) or self.allowed(user, name)

        middleware = [
            ToolSelectorMiddleware(
                candidates,
                self.settings.connector_top_k,
                allowed=visible,
                embed=self.embed,
                prepare=self.feishu.refresh
                if any(n.startswith("feishu_") for n in candidates)
                else None,
            )
        ]
        if entries:
            middleware.append(FeishuConsent(self.feishu, entries))
        return middleware

    async def preview(self, user: str, names: Sequence[str], query: str) -> list[dict]:
        if any(n.startswith("feishu_") for n in names):
            await self.feishu.refresh(user)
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
            if spec.server == "feishu":
                await self.feishu.refresh(user)
            if not user or not self.allowed(user, spec.name):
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
            if spec.server == "feishu":
                action = spec.upstream
                if action == "cli_execute":
                    action, arguments = resolve_command(**arguments)
                    # 只记经过命令表解析的动作标识，不记录用户输入或查询结果。
                    audit_tool = f"feishu_{action}"
                output = await self.feishu.invoke(user, action, arguments)
                status = "completed"
                return output, None
            if spec.server == "weather":
                arguments = weather_arguments(
                    spec.upstream,
                    arguments,
                    read_only=(spec.server, user) in self.registry.read_only,
                )
            revision, config = await self._connection(spec.server, user)
            if self.registry.tools.get(spec.name) != spec:
                raise ConnectorError("catalog_changed")
            result = await self.pool.invoke(
                spec.server, user, revision, config, spec.upstream, arguments
            )
            if not self.allowed(user, spec.name):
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
            raise ToolException(f"连接器 {spec.server} 调用失败（{status}）。") from None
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
