"""连接器入口。Agent 持有轻量代理，调用时才拿当前用户的连接和凭据。"""

import asyncio
import hashlib
import json
import logging
import re
import secrets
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
from pydantic import SecretStr
from referencing import Registry

from mercury_agent.core.request_context import request_id_context
from mercury_agent.infra.sql_store import MySQLDatabase

from .budget import ToolResultBudget
from .config import BUILTINS, ConnectorSettings, WorkspaceEndpoint
from .context import active_member, authentication_enabled, current_user
from .context_summary import ContextCompactor
from .credentials import CredentialError, CredentialVault
from .pool import ConnectionManager, ConnectorError
from .registry import Catalog, ConnectorRegistry, ToolSpec, now, parse, snapshot
from .results import ResultStore
from .selection import (
    DIRECT_TOOLS,
    ToolSelectorMiddleware,
    describe_tool,
    preview_tools,
    schema_chars,
)
from .weather import weather_arguments

logger = logging.getLogger(__name__)
_AUTH_ERRORS = {
    "amap_key_invalid": "高德拒绝了该 Key。请使用应用下的「Web 服务」Key，勿填安全密钥。",
    "remote_auth_failed": "服务拒绝了凭据，请核对认证方式和访问权限。",
}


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
        summary_model=None,
    ):
        self.enabled = enabled
        self.records = records
        self.settings = settings
        self.summary_model = summary_model
        self._summary_compactor = None
        self.workspace = getattr(settings, "workspace_id", "")
        self.local = local
        self.remotes = settings.connector_remotes.copy()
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
        self.remotes.update(self.registry.endpoints)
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
        endpoint = self.registry.endpoints.get(server)
        return (
            server in self.local
            or (endpoint is not None and not endpoint.bearer)
            or (server, user) in self._authorized
        )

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
        if isinstance(remote, WorkspaceEndpoint) and remote.application:
            key, revision = await asyncio.to_thread(
                self.vault.app_key, server, self.workspace, remote.url, remote.application
            )
            return revision, self._public_config(remote, key)
        if isinstance(remote, WorkspaceEndpoint) and not remote.bearer:
            return self.registry.ids[server], self._public_config(remote, None)
        try:
            token, revision = await self.vault.get(server, user, remote.oauth, audience=remote.url)
        except CredentialError as exc:
            if exc.code == "authorization_required" and not self.vault.has(server, user):
                self._authorized.discard((server, user))
            raise
        if isinstance(remote, WorkspaceEndpoint):
            return revision, self._public_config(remote, token)
        return revision, {
            "url": remote.url,
            "transport": "streamable-http",
            "headers": {"Authorization": f"Bearer {token}"},
        }

    @staticmethod
    def _public_config(endpoint: WorkspaceEndpoint, token: str | None) -> dict:
        headers = {}
        if token and (endpoint.bearer or endpoint.application == "bearer"):
            headers["Authorization"] = f"Bearer {token}"
        elif token and endpoint.application == "x-api-key":
            headers["X-API-Key"] = token
        return {
            "transport": "streamable-http",
            "url": endpoint.url,
            "public_only": True,
            "headers": headers,
            "app_key": SecretStr(token) if endpoint.application == "query" and token else None,
        }

    async def register_endpoint(
        self, server: str, user: str, endpoint: WorkspaceEndpoint, token: str | None
    ) -> Catalog:
        registry = self.registry
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,30}", server):
            raise CredentialError(
                422, "invalid_name", "服务标识请使用小写字母开头的英文、数字或下划线。"
            )
        if (
            server in BUILTINS
            or server in registry.ids
            or server in self._syncing
            or server == "constructor"
        ):
            raise CredentialError(409, "duplicate_server", "该服务标识已被使用，请更换。")
        if len(registry.endpoints) >= 32:
            raise CredentialError(409, "endpoint_limit", "工作区最多可接入 32 个远程服务。")
        if endpoint.amap and endpoint.application != "query":
            raise CredentialError(
                422,
                "amap_key_required",
                "高德地图需要应用级 Web 服务 Key，请在「应用 Key」中填写。",
            )
        if endpoint.application or endpoint.bearer:
            if not self.vault.enabled:
                raise CredentialError(409, "vault_disabled", "请先配置连接器凭据加密密钥。")
            if endpoint.application:
                self._validate_app_key(token)
            else:
                self.vault.validate_token(token or "")
        elif token is not None:
            raise CredentialError(422, "unexpected_token", "公开服务无需填写令牌。")
        self._syncing.add(server)
        try:
            async with asyncio.timeout(25):
                tools = await self.pool.list_tools(
                    server, user, secrets.token_hex(16), self._public_config(endpoint, token)
                )
            if not await self._active(user):
                raise CredentialError(403, "connector_forbidden", "工作区或账号已停用。")
            catalog = self._catalog(server, tools, workspace=True)
            self._publish_endpoint(server, endpoint, catalog, user, token)
            return catalog
        except CredentialError:
            raise
        except TimeoutError:
            raise CredentialError(504, "timeout", "连接超时，请检查 MCP 地址后重试。") from None
        except Exception as exc:
            code = exc.code if isinstance(exc, ConnectorError) else "catalog_incompatible"
            message = {
                **_AUTH_ERRORS,
                "empty_catalog": "服务没有返回任何工具，请检查访问权限。",
                "invalid_schema": "工具名称或参数定义不兼容。",
                "duplicate_tool": "工具名称冲突，请换一个服务标识。",
                "catalog_incompatible": "工具目录无法载入，请检查工具定义或名称冲突。",
                "catalog_limit": "工具目录过大，请精简后再接入。",
            }.get(code, "无法读取工具目录。请核对公网 HTTPS 地址、令牌和 Streamable HTTP 支持。")
            raise CredentialError(502, code, message) from None
        finally:
            try:
                await self.pool.invalidate(server, user)
            finally:
                self._syncing.discard(server)

    def _validate_app_key(self, key: str | None):
        if not key or not re.fullmatch(r"[a-zA-Z0-9._~+/-]{1,4096}=*", key):
            raise CredentialError(
                422, "invalid_app_key", "请只填写应用 Key，不含网址或 key= 前缀。"
            )
        if any(
            secrets.compare_digest(key, k.get_secret_value())
            for k in self.settings.connector_access_keys.values()
        ):
            raise CredentialError(422, "invalid_app_key", "请勿使用本站访问密钥。")

    async def rotate_app_key(self, server: str, user: str, key: str):
        endpoint = self.registry.endpoints.get(server)
        if not endpoint or not endpoint.application:
            raise CredentialError(404, "unknown_app", "该服务未使用应用 Key。")
        if server in self._syncing:
            raise CredentialError(409, "sync_in_progress", "服务正在同步，请稍后重试。")
        self._validate_app_key(key)
        self._syncing.add(server)
        probe = "probe:" + secrets.token_hex(16)
        replaced = False
        try:
            async with asyncio.timeout(25):
                tools = await self.pool.list_tools(
                    server, probe, secrets.token_hex(16), self._public_config(endpoint, key)
                )
            if not await self._active(user):
                raise CredentialError(403, "connector_forbidden", "工作区或账号已停用。")
            catalog = self._catalog(server, tools, workspace=True)
            if not {t.name for t in self.registry.catalogs[server].tools} <= {
                t.name for t in catalog.tools
            }:
                raise CredentialError(
                    409, "missing_tools", "新 Key 缺少现有工具的访问权限，已保留原 Key。"
                )
            with self.registry.db() as db:
                self.vault.save_app_key(
                    db, server, self.workspace, endpoint.url, endpoint.application, key
                )
            replaced = True
        except CredentialError:
            raise
        except Exception as exc:
            code = exc.code if isinstance(exc, ConnectorError) else "key_check_failed"
            raise CredentialError(
                502, code, _AUTH_ERRORS.get(code, "未能验证新 Key。") + " 已保留原 Key。"
            ) from None
        finally:
            try:
                await self.pool.invalidate(server, None if replaced else probe)
            finally:
                self._syncing.discard(server)

    def _catalog(self, server, tools, *, workspace=False):
        if not workspace:
            return Catalog(parse(server, snapshot(tools)), self.registry.source, now())
        if len(tools) > 512:
            raise ConnectorError("catalog_limit")
        data = snapshot(tools)
        if len(json.dumps(data)) > 2_000_000:
            raise ConnectorError("catalog_limit")
        specs = parse(server, data)
        reserved = DIRECT_TOOLS | {
            "search_tools",
            "read_result",
            "memory_add",
            "memory_search",
            "read_file",
            "delegate_private_agent",
        }
        if any(t.name in reserved for t in specs):
            raise ConnectorError("duplicate_tool")
        return Catalog(specs, self.registry.source, now())

    def _publish_endpoint(self, server, endpoint, catalog, user, token):
        """在单进程事件循环内同步发布。任一步失败都恢复原目录，不留下半注册服务。"""
        r = self.registry
        old = r.catalogs, r.tools
        catalogs = dict(r.catalogs)
        if endpoint:
            catalogs[server] = catalog
        else:
            catalogs.pop(server)
        tools = r.index(catalogs)
        refreshed = False
        try:
            with r.db() as db:
                db.execute("BEGIN IMMEDIATE")
                if endpoint:
                    db.execute(
                        "INSERT INTO connector_endpoints VALUES (?,?,?)",
                        (server, endpoint.url, int(endpoint.bearer)),
                    )
                    r.write_catalog(db, server, r.endpoint_id(endpoint), catalog)
                    if endpoint.application:
                        self.vault.save_app_key(
                            db, server, self.workspace, endpoint.url, endpoint.application, token
                        )
                    elif token:
                        self.vault.bind(db, server, user, token, endpoint.url)
                else:
                    for table in (
                        "connector_endpoints",
                        "connector_app_keys",
                        "connector_catalog",
                        "connector_credentials",
                        "connector_grants",
                        "connector_oauth_states",
                    ):
                        db.execute(f"DELETE FROM {table} WHERE server=?", (server,))
                r.catalogs, r.tools = catalogs, tools
                if self.on_change:
                    self.on_change(server)
                    refreshed = True
        except Exception:
            r.catalogs, r.tools = old
            if refreshed:
                self.on_change(server)
            raise
        if endpoint:
            r.endpoints[server] = self.remotes[server] = endpoint
            r.ids[server] = r.endpoint_id(endpoint)
            if endpoint.bearer:
                self._authorized.add((server, user))
        else:
            del r.endpoints[server], self.remotes[server], r.ids[server]
            self._authorized = {pair for pair in self._authorized if pair[0] != server}

    async def remove_endpoint(self, server: str):
        if server not in self.registry.endpoints:
            raise CredentialError(404, "unknown_endpoint", "只能移除本工作区接入的 MCP。")
        if server in self._syncing:
            raise CredentialError(409, "sync_in_progress", "服务正在同步，请稍后重试。")
        self._syncing.add(server)
        try:
            self._publish_endpoint(server, None, None, None, None)
            await self.pool.invalidate(server)
        finally:
            self._syncing.discard(server)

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
            catalog = self._catalog(server, tools, workspace=server in self.registry.endpoints)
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
                502,
                code,
                _AUTH_ERRORS.get(code, "工具同步失败，请检查连接、工具名称和已绑定的 Agent。")
                + "已保留原目录。",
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
        if candidates or framework:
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
        layers.append(
            ToolResultBudget(
                self.results,
                agent,
                permitted,
                self.settings,
                self._active,
                compactor=self._compactor(),
            )
        )
        return layers

    def _compactor(self):
        """未配置摘要模型或功能关闭时返回 None，中间件退化为原有的整轮丢弃。"""
        if not (self.settings.context_summary_enabled and self.summary_model):
            return None
        if self._summary_compactor is None:
            self._summary_compactor = ContextCompactor(
                self.summary_model,
                settings=self.settings,
                summary_chars=self.settings.context_summary_chars,
                timeout=self.settings.context_summary_timeout_seconds,
            )
        return self._summary_compactor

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
