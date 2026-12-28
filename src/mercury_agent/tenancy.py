"""一个受信任的租户清单，每个租户独占 FastAPI 应用状态和持久化目录。"""

from contextlib import AsyncExitStack, asynccontextmanager
from hashlib import sha256
from pathlib import Path
from secrets import compare_digest
from typing import Annotated

from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field, SecretStr, StringConstraints, model_validator
from starlette.datastructures import Headers, QueryParams
from starlette.responses import JSONResponse

from mercury_agent.agent_definitions import DEFAULT_AGENT_NAME
from mercury_agent.core.config import PROJECT_ROOT, Settings

Slug = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9-]{0,39}$")]


Member = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")]


class Tenant(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    id: Slug
    name: str = Field(min_length=1, max_length=64)
    keys: dict[Member, SecretStr]
    admins: tuple[Member, ...]

    @model_validator(mode="after")
    def validate_members(self):
        if len({member.lower() for member in self.keys}) != len(self.keys):
            raise ValueError("同一租户的成员 ID 不能仅大小写不同")
        if (self.keys and not self.admins) or not set(self.admins) <= self.keys.keys():
            raise ValueError("租户必须有已登记的管理员")
        return self


def tenant_settings(settings: Settings, tenant: Tenant) -> Settings:
    root = settings.runtime_root / "tenants" / tenant.id
    uri = settings.memory_milvus_uri
    if not uri.startswith(("https://", "http://")):
        uri = str(root / "milvus.db")
    child = Settings(
        _env_file=None,
        **{
            **settings.model_dump(),
            "tenants": [],
            "workspace_id": tenant.id,
            "workspace_name": tenant.name,
            "connector_access_keys": tenant.keys,
            "connector_admins": tenant.admins,
            "data_dir": str(root),
            "sqlite_db_path": str(root / "app.sqlite3"),
            "agent_definitions_dir": str(root / "agents"),
            "mcp_filesystem_root": str(root / "workspace"),
            "memory_runtime_dir": str(root / "mem0"),
            "memory_history_db_path": str(root / "history.db"),
            "memory_milvus_uri": uri,
            "memory_app_id": f"mercury-{tenant.id}",
        },
    )
    if child.connector_access_keys != tenant.keys or set(child.connector_admins) != set(
        tenant.admins
    ):
        raise ValueError("租户成员不能和进程级账号配置混用")
    return child


def seed(settings: Settings):
    """只复制明确公开的内置模板，绝不复制本地账号或 overrides。"""
    target = Path(settings.agent_definitions_dir)
    target.mkdir(parents=True, exist_ok=True)
    path = target / f"{DEFAULT_AGENT_NAME}.toml"
    if not path.exists():
        path.write_bytes((PROJECT_ROOT / "agent_definitions" / path.name).read_bytes())


class TenantDispatch:
    """认证后再分发到子应用，SSE 和后台任务全程持有同一个服务容器。"""

    def __init__(self, app, children):
        self.app, self.children = app, children

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not scope["path"].startswith("/api/"):
            return await self.app(scope, receive, send)
        headers = Headers(scope=scope)
        callback = scope["path"] == "/api/v1/connectors/oauth/callback"
        if callback:
            state = QueryParams(scope["query_string"]).get("state", "")
            digest = sha256(state.encode()).hexdigest()
        scheme, _, token = headers.get("authorization", "").partition(" ")
        for child in self.children:
            if not getattr(child.state, "enabled", True):
                continue
            settings = child.state.connector_settings
            if callback:
                valid = child.state.connectors.vault.owns_state(digest)
            elif identity := scope.get("mercury_identity"):
                valid = identity[0] == settings.workspace_id
            else:
                valid = scheme.lower() == "bearer" and any(
                    compare_digest(token.encode(), key.get_secret_value().encode())
                    for key in settings.connector_access_keys.values()
                )
            if valid:
                if headers.get("x-tenant-id", settings.workspace_id) != settings.workspace_id:
                    break
                return await child(dict(scope), receive, send)
        return await JSONResponse(
            {"error": {"code": "unauthorized", "message": "访问密钥无效或租户不匹配。"}}, 401
        )(scope, receive, send)


def configure(app: FastAPI, settings: Settings, factory):
    tenants = [Tenant.model_validate(t) for t in settings.tenants]
    ids = [t.id for t in tenants]
    keys = [key.get_secret_value() for t in tenants for key in t.keys.values()]
    if any(len(values) != len(set(values)) for values in (ids, keys)):
        raise ValueError("租户标识和登录密钥 不得重复")
    from mercury_agent.application.workspaces import WorkspaceDirectory

    children = [factory(tenant_settings(settings, t)) for t in tenants]
    directory = WorkspaceDirectory(settings, children, factory)
    app.state.directory = directory

    @asynccontextmanager
    async def lifespan(parent):
        from mercury_agent.infra.local_stores import prepare_local_stores
        from mercury_agent.infra.memory_log import start_memory_log, stop_memory_log
        from mercury_agent.knowledge import graph_log

        async with AsyncExitStack() as stack:
            # 进程日志由运维统一管理，不能把其他租户的日志分发到各租户目录。
            logs = settings.runtime_root / "logs"
            if settings.memory_enabled:
                stack.callback(stop_memory_log, start_memory_log(logs))
            if settings.graph_enabled:
                stack.callback(graph_log.stop, graph_log.start(logs))
            await prepare_local_stores(settings)
            await directory.start(stack)
            parent.state.services = True
            try:
                yield
            finally:
                parent.state.services = None

    app.state.require_api_key = True
    app.router.lifespan_context = lifespan
    app.add_middleware(TenantDispatch, children=children)
    return children
