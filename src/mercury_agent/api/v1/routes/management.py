"""Platform operations never impersonate other tenants' users or read their business records."""

from __future__ import annotations

import asyncio
import logging
from contextlib import nullcontext
from typing import Annotated, Literal

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict, StringConstraints

from mercury_agent.connectors.context import current_user
from mercury_agent.connectors.credentials import CredentialError

router = APIRouter(prefix="/management", tags=["租户与成员管理"])
logger = logging.getLogger(__name__)
Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)]
Slug = Annotated[str, StringConstraints(pattern="^[a-z][a-z0-9-]{0,39}$")]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class NewTenant(StrictModel):
    id: Slug
    name: Name
    registration_open: bool = True


class EditTenant(StrictModel):
    name: Name | None = None
    enabled: bool | None = None
    registration_open: bool | None = None


class EditMember(StrictModel):
    role: Literal["user", "admin"] | None = None
    enabled: bool | None = None
    review: Literal["approve", "reject", "reopen"] | None = None


def _deny():
    raise CredentialError(403, "admin_required", "当前账号无权执行此操作。")


def _access(request: Request, target=None, *, platform=False):
    role = getattr(request.state, "role", "user")
    current = request.app.state.connector_settings.workspace_id or "default"
    if role != "super_admin" and (role != "admin" or platform or target not in {None, current}):
        _deny()
    directory = getattr(request.app.state, "directory", None)
    if directory is None:
        # A standalone workspace still needs an approver, but has no tenant controls.
        if platform or target not in {None, current}:
            _deny()
        return None, current, "admin"
    return directory, current, role


def _changes(body):
    changes = body.model_dump(exclude_unset=True)
    if not changes or None in changes.values():
        raise CredentialError(422, "invalid_operation", "请选择要修改的内容。")
    return changes


def _audit(current, target, action, user=None):
    logger.info(
        "workspace_management actor=%s/%s target=%s operation=%s member=%s",
        current,
        current_user(),
        target,
        action,
        user,
    )


@router.get("")
async def overview(request: Request):
    directory, current, role = _access(request)
    children = list(directory.children) if role == "super_admin" else [request.app]
    tenants = []
    for child in children:
        info = (
            directory.describe(child)
            if directory
            else dict(id=current, name="默认工作区", enabled=True, registration_open=True)
        )
        info["pending_count"] = await asyncio.to_thread(
            child.state.services.records.accounts.pending_count
        )
        tenants.append(info)
    return dict(role=role, tenant=current, tenants=tenants)


@router.post("/tenants", status_code=201)
async def create_tenant(request: Request, body: NewTenant):
    directory, current, _ = _access(request, platform=True)
    async with directory.lock:
        result = await directory.create(body.id, body.name, body.registration_open)
        _audit(current, body.id, "create")
        return result


@router.patch("/tenants/{tenant}")
async def edit_tenant(request: Request, tenant: str, body: EditTenant):
    directory, current, _ = _access(request, tenant, platform=True)
    changes = _changes(body)
    if tenant == current and changes.get("enabled") is False:
        raise CredentialError(409, "protected", "不能停用自己所在的工作区。")
    async with directory.lock:
        result = await directory.update(directory.get(tenant), changes)
        _audit(current, tenant, ",".join(changes))
        return result


@router.get("/tenants/{tenant}/members")
async def members(request: Request, tenant: str):
    directory, _, _ = _access(request, tenant)
    child = directory.get(tenant) if directory else request.app
    accounts = child.state.services.records.accounts
    keys = child.state.connector_settings.connector_access_keys
    return dict(members=await asyncio.to_thread(accounts.members, keys))


@router.patch("/tenants/{tenant}/members/{user_id}")
async def edit_member(request: Request, tenant: str, user_id: str, body: EditMember):
    changes = _changes(body)
    directory, current, _ = _access(request, tenant, platform="role" in changes)
    if len(changes) != 1:
        raise CredentialError(422, "invalid_operation", "每次只能更改一项。")
    actor = current_user()
    if not actor or (current == tenant and user_id == actor):
        _deny()
    async with directory.lock if directory else nullcontext():
        child = directory.get(tenant) if directory else request.app
        keys = child.state.connector_settings.connector_access_keys
        accounts = child.state.services.records.accounts
        await asyncio.to_thread(
            accounts.update_member, user_id, keys, changes, reviewer=(current, actor)
        )
        _audit(current, tenant, str(changes), user_id)
        return {"status": "ok"}
