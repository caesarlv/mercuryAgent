"""Persistent tenant inventory, separate from each tenant's business data."""

from __future__ import annotations

import asyncio
import logging
from contextlib import contextmanager

from mercury_agent.connectors.credentials import CredentialError
from mercury_agent.infra.sql_store import MySQLDatabase, connect, database_for

logger = logging.getLogger(__name__)


class WorkspaceDirectory:
    def __init__(self, settings, children, factory):
        self.settings = settings
        self.database = database_for(settings)
        self.children = children
        self.factory = factory
        self.lock = asyncio.Lock()
        self.stack = None

    @contextmanager
    def _connection(self):
        db = connect(self.database)
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def _load(self):
        self.settings.runtime_root.mkdir(parents=True, exist_ok=True)
        with self._connection() as db:
            db.execute(
                """CREATE TABLE IF NOT EXISTS tenant_directory (
                       id VARCHAR(40) PRIMARY KEY, name VARCHAR(128) NOT NULL,
                       enabled INTEGER NOT NULL, registration_open INTEGER NOT NULL,
                       managed INTEGER NOT NULL
                )"""
            )
            for child in self.children:
                cfg = child.state.connector_settings
                db.execute(
                    """INSERT OR IGNORE INTO tenant_directory
                       (id,name,enabled,registration_open,managed) VALUES(?,?,1,1,0)""",
                    (cfg.workspace_id, cfg.workspace_name),
                )
            return [dict(row) for row in db.execute("SELECT * FROM tenant_directory ORDER BY id")]

    async def start(self, stack):
        self.stack = stack
        rows = await asyncio.to_thread(self._load)
        known = {c.state.connector_settings.workspace_id: c for c in self.children}
        for row in rows:
            child = known.get(row["id"])
            if child is None:
                if not row["managed"]:
                    # Removing an environment-provisioned tenant must not revive its old data.
                    continue
                child = self._new_child(row["id"], row["name"])
                self.children.append(child)
            self._apply(child, row)
        for child in self.children:
            await stack.enter_async_context(child.router.lifespan_context(child))

    def _new_child(self, tenant_id, name):
        from mercury_agent.tenancy import Tenant, tenant_settings

        tenant = Tenant(id=tenant_id, name=name, keys={}, admins=())
        return self.factory(tenant_settings(self.settings, tenant))

    def _apply(self, child, state):
        child.state.directory = self
        child.state.enabled = bool(state["enabled"])
        child.state.registration_open = bool(state["registration_open"])
        cfg = child.state.connector_settings
        child.state.connector_settings = cfg.model_copy(update={"workspace_name": state["name"]})
        if connectors := getattr(child.state, "connectors", None):
            connectors.settings = child.state.connector_settings

    def get(self, tenant_id):
        for child in self.children:
            if child.state.connector_settings.workspace_id == tenant_id:
                return child
        raise CredentialError(404, "tenant_not_found", "工作区不存在。")

    @staticmethod
    def describe(child):
        cfg = child.state.connector_settings
        return dict(
            id=cfg.workspace_id,
            name=cfg.workspace_name,
            enabled=child.state.enabled,
            registration_open=child.state.registration_open,
        )

    def _prepare(self, child):
        cfg = child.state.connector_settings
        target = database_for(cfg)
        with self._connection() as db:
            if db.execute(
                "SELECT 1 FROM tenant_directory WHERE id=?", (cfg.workspace_id,)
            ).fetchone():
                raise CredentialError(409, "tenant_exists", "工作区标识已占用。")
            # Only validated slug identifiers reach this point. No attaching to pre-existing data.
            if cfg.runtime_root.exists():
                raise CredentialError(409, "tenant_exists", "工作区目录已存在，请换一个标识。")
            if isinstance(target, MySQLDatabase):
                if db.execute(
                    "SELECT 1 FROM information_schema.schemata WHERE schema_name=?", (target.name,)
                ).fetchone():
                    raise CredentialError(409, "tenant_exists", "工作区数据库已存在。")
                db.execute(
                    f"CREATE DATABASE `{target.name}` CHARSET utf8mb4 COLLATE utf8mb4_0900_bin"
                )

    def _persist(self, info, *, create):
        with self._connection() as db:
            db.execute(
                """INSERT INTO tenant_directory(name,enabled,registration_open,id,managed)
                   VALUES (?,?,?,?,1)"""
                if create
                else """UPDATE tenant_directory SET name=?, enabled=?, registration_open=?
                        WHERE id=?""",
                (info["name"], int(info["enabled"]), int(info["registration_open"]), info["id"]),
            )

    async def create(self, tenant_id, name, registration_open):
        if any(c.state.connector_settings.workspace_id == tenant_id for c in self.children):
            raise CredentialError(409, "tenant_exists", "工作区标识已占用。")
        child = self._new_child(tenant_id, name)
        info = dict(id=tenant_id, name=name, enabled=True, registration_open=registration_open)
        self._apply(child, info)
        try:
            await asyncio.to_thread(self._prepare, child)
            # Do not publish a workspace until the services and its database are ready.
            await self.stack.enter_async_context(child.router.lifespan_context(child))
            await asyncio.to_thread(self._persist, info, create=True)
        except CredentialError:
            raise
        except Exception as exc:
            logger.error("tenant_create_failed tenant=%s type=%s", tenant_id, type(exc).__name__)
            raise CredentialError(
                503, "tenant_setup", "工作区初始化失败，请检查数据库授权与服务状态。"
            ) from None
        self.children.append(child)
        return info

    async def update(self, child, changes):
        info = {**self.describe(child), **changes}
        if not info["enabled"] and child.state.enabled:
            await asyncio.to_thread(child.state.services.records.accounts.suspend_workspace)
        await asyncio.to_thread(self._persist, info, create=False)
        self._apply(child, info)
        return info
