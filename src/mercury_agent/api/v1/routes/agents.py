"""列出服务启动时已装配的 Agent。"""

from contextlib import nullcontext

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from mercury_agent.agent_definitions import DEFAULT_AGENT_NAME
from mercury_agent.agent_definitions.loader import AgentDefinitionLoadError
from mercury_agent.agent_definitions.models import (
    KNOWLEDGE_AGENT,
    AgentCreateRequest,
    AgentDefinition,
)
from mercury_agent.api.dependencies import ApplicationServicesDep
from mercury_agent.api.identity import selected_actor
from mercury_agent.api.v1.schemas import AgentCatalogResponse, AgentDefinitionView, AgentEditRequest
from mercury_agent.application.research import RESEARCH_TOOLS
from mercury_agent.core.errors import AgentEditConflict
from mercury_agent.knowledge.config import Identity
from mercury_agent.knowledge.database import require_agent_access
from mercury_agent.skill_definitions.registry import SkillDefinitionLoadError

router = APIRouter(prefix="/agents", tags=["agents"])


@router.get("", response_model=AgentCatalogResponse, summary="列出可用 Agent")
async def list_agents(
    services: ApplicationServicesDep, user_id: str | None = None
) -> AgentCatalogResponse:
    """供 H5 对话页读取 Agent 选择列表。"""
    user_id = selected_actor(user_id)
    if services.records:
        await services.records.get_user(user_id)
    names = list(services.agent.list_agents(user_id))
    return AgentCatalogResponse(
        agents=names,
        can_manage_shared=services.agent.can_manage_shared(user_id),
        memory_available=services.memory is not None,
        default_agent=DEFAULT_AGENT_NAME if DEFAULT_AGENT_NAME in names else "web-search-agent",
        definitions=[
            AgentDefinitionView.model_validate(definition.model_dump())
            for definition in services.agent.describe_agents(user_id)
        ],
    )


@router.post("", response_model=AgentDefinitionView, status_code=201, summary="创建并发布 Agent")
async def create_agent(
    body: AgentCreateRequest,
    request: Request,
    services: ApplicationServicesDep,
    user_id: str | None = None,
) -> AgentDefinitionView:
    if request.headers.get("sec-fetch-site") == "cross-site":
        raise HTTPException(403, "请从本机工作台发布 Agent")
    user_id = selected_actor(user_id)
    if services.records:
        await services.records.get_user(user_id)
    try:
        services.agent.require_new_name(body.name)
    except AgentEditConflict as exc:
        raise HTTPException(409, "该 Agent 标识已使用") from exc
    if body.runtime_type not in {"deepagents", "react"} or body.name in {
        "knowledge-agent",
        "web-search-agent",
        "python-coach",
        "writing-coach",
    }:
        raise HTTPException(422, "请选择有效运行时和新的 Agent 名称")
    definition = AgentDefinition(
        **body.model_dump(exclude={"managed", "edit_revision", "context_revision"}),
        managed=True,
        owner_id=user_id,
    )
    _validate(definition, services, user_id)
    try:
        library = await _library_change(definition, services, user_id)
        with library:
            services.agent.publish(definition, user_id=user_id)
    except (AgentEditConflict, FileExistsError) as exc:
        raise HTTPException(409, "该 Agent 名称已使用") from exc
    except (AgentDefinitionLoadError, SkillDefinitionLoadError, ValueError) as exc:
        raise HTTPException(422, str(exc)) from exc
    return AgentDefinitionView.model_validate(definition.model_dump())


async def _library_change(
    definition: AgentDefinition,
    services: ApplicationServicesDep,
    user_id: str,
    *,
    previously_enabled: bool = False,
):
    if not (definition.private_knowledge or previously_enabled):
        return nullcontext()
    if services.knowledge is None or services.records is None:
        raise HTTPException(503, "专属知识库尚未就绪")
    await services.records.get_user(user_id)
    return services.knowledge.db.configure_agent_library(
        Identity(user_id),
        definition.name,
        definition.private_knowledge,
        display_name=definition.display_name,
    )


def _validate(body: AgentDefinition, services: ApplicationServicesDep, user_id: str) -> None:
    if not body.model.strip() or not body.system_prompt.strip():
        raise HTTPException(422, "请填写模型和系统提示")
    selectable = (
        {t.name for t in services.tool_registry.describe()} if services.tool_registry else set()
    )
    if services.skills:
        services.skills.require_visible(
            [
                *body.skill_names,
                *(name for child in body.private_agents for name in child.skill_names),
            ],
            user_id,
        )
    child_selectable = selectable - RESEARCH_TOOLS
    if body.name == "web-search-agent":
        selectable |= RESEARCH_TOOLS
    else:
        selectable -= RESEARCH_TOOLS
    if not set(body.tool_names) <= selectable or not set(body.approval_required_tools) <= set(
        body.tool_names
    ):
        raise HTTPException(422, "工具或审批配置无效")
    for names in [body.tool_names, body.approval_required_tools, body.skill_names]:
        if len(set(names)) != len(names):
            raise HTTPException(422, "配置中存在重复名称")
    if len({child.name for child in body.private_agents}) != len(body.private_agents):
        raise HTTPException(422, "同一父 Agent 内的子 Agent 名称须唯一")
    for child in body.private_agents:
        allowed = child_selectable.copy()
        invalid = sorted(set(child.tool_names) - allowed)
        if invalid:
            raise HTTPException(422, f"子 Agent「{child.name}」不可选的工具：{', '.join(invalid)}")
    if body.knowledge_base_ids:
        if not services.knowledge or not services.records:
            raise HTTPException(503, "知识库尚未就绪")
        for kb in body.knowledge_base_ids:
            db = services.knowledge.db
            with db.scope(Identity(user_id), kb, manage=not bool(db.tenant)) as conn:
                require_agent_access(conn, kb, KNOWLEDGE_AGENT)
                if (
                    body.retrieval_mode == "dense"
                    and not conn.execute("SELECT semantic FROM bases WHERE id=?", (kb,)).fetchone()[
                        0
                    ]
                ):
                    raise HTTPException(422, "所选知识库包含纯关键词库，请改用混合或全文检索")
    if body.knowledge_delegate:
        if not services.knowledge or not services.records:
            raise HTTPException(503, "知识库问答未就绪")
        with services.knowledge.db.scope(
            Identity(user_id), body.knowledge_delegate.kb_id, manage=True
        ) as conn:
            require_agent_access(conn, body.knowledge_delegate.kb_id, KNOWLEDGE_AGENT)


def require_binding_manager(
    original: AgentDefinition, services: ApplicationServicesDep, user_id: str
):
    if not (original.knowledge_delegate or original.private_knowledge):
        return
    if services.knowledge is None:
        raise HTTPException(503, "知识库管理服务未就绪")
    db = services.knowledge.db
    actor = Identity(user_id)
    if original.knowledge_delegate:
        db.require_bound_library_manager(actor, original.knowledge_delegate.kb_id)
    if original.private_knowledge:
        with db.scope(actor, db.agent_library(actor, original.name), manage=True):
            pass


@router.put("/{name}", response_model=AgentDefinitionView, summary="更新 Agent 配置")
async def update_agent(
    name: str,
    edit: AgentEditRequest,
    request: Request,
    services: ApplicationServicesDep,
    user_id: str | None = None,
) -> AgentDefinitionView:
    if request.headers.get("sec-fetch-site") == "cross-site":
        raise HTTPException(403, "请从本机工作台保存配置")
    user_id = selected_actor(user_id)
    if services.records:
        await services.records.get_user(user_id)
    current = services.agent.editable_definition(name, user_id=user_id)
    view = AgentDefinitionView.model_validate(current.model_dump())
    original = edit.original
    original = original.model_copy(
        update={
            key: getattr(current, key)
            for key in (
                "display_name",
                "private_knowledge",
                "owner_id",
                "memory_mode",
                "knowledge_base_ids",
                "retrieval_mode",
            )
            if key not in original.model_fields_set
        }
    )
    if view != original:
        raise HTTPException(409, "配置已变更，请刷新并核对最新配置")
    changes = edit.model_dump(exclude={"original"})
    for optional in (
        "display_name",
        "private_agents",
        "private_knowledge",
        "memory_mode",
        "knowledge_base_ids",
        "retrieval_mode",
    ):
        if optional not in edit.model_fields_set:
            changes.pop(optional)
    updated = AgentDefinition.model_validate(current.model_dump() | changes)
    require_binding_manager(current, services, user_id)
    if name in {KNOWLEDGE_AGENT, "web-search-agent"}:
        fixed = [
            "memory_mode",
            "tool_names",
            "approval_required_tools",
            "knowledge_delegate",
            "knowledge_base_ids",
            "retrieval_mode",
            "private_agents",
            "private_knowledge",
        ]
        if name == KNOWLEDGE_AGENT:
            fixed += ["model", "skill_names"]
        if any(getattr(current, key) != getattr(updated, key) for key in fixed):
            raise HTTPException(422, "此配置项由专用运行时管理")
    elif (
        updated.tool_names != current.tool_names
        or updated.knowledge_base_ids
        or updated.knowledge_delegate
        or updated.private_agents
        or updated.private_knowledge
    ):
        updated = updated.model_copy(update={"managed": True})
    _validate(updated, services, user_id)
    try:
        library = await _library_change(
            updated, services, user_id, previously_enabled=current.private_knowledge
        )
        if current != services.agent.definition(name, user_id=user_id):
            raise HTTPException(409, "配置已变更，请刷新并核对最新配置")
        with library:
            if updated != current:
                services.agent.update_definition(updated, user_id=user_id)
    except (AgentDefinitionLoadError, SkillDefinitionLoadError, ValueError) as exc:
        raise HTTPException(422, str(exc)) from exc
    return AgentDefinitionView.model_validate(
        services.agent.definition(name, user_id=user_id).model_dump()
    )


class RunSettingsUpdate(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    revision: int = Field(ge=0)
    overrides: dict[str, int]


def _run_settings_target(services, user_id, agent, child, *, write):
    actor = selected_actor(user_id)
    if services.run_policies is None:
        raise HTTPException(503, "运行配置尚未就绪")
    if not agent:
        if child:
            raise HTTPException(422, "请选择子 Agent 所属的父 Agent")
        if write and not services.agent.can_manage_shared(actor):
            raise HTTPException(403, "仅管理员可修改工作区默认值")
        return None, services.agent.can_manage_shared(actor)
    definition = (
        services.agent.editable_definition(agent, user_id=actor)
        if write
        else services.agent.definition(agent, user_id=actor)
    )
    editable = definition.owner_id == actor or (
        definition.owner_id is None and services.agent.can_manage_shared(actor)
    )
    if child:
        if not any(item.name == child for item in definition.private_agents):
            raise HTTPException(404, "该私有子 Agent 不存在")
        return agent + "/" + child, editable
    return agent, editable


@router.get("/runtime/settings")
def get_run_settings(
    services: ApplicationServicesDep,
    user_id: str | None = None,
    agent: str | None = None,
    child: str | None = None,
):
    key, editable = _run_settings_target(services, user_id, agent, child, write=False)
    return services.run_policies.view(key) | {"editable": editable}


@router.put("/runtime/settings")
def save_run_settings(
    body: RunSettingsUpdate,
    request: Request,
    services: ApplicationServicesDep,
    user_id: str | None = None,
    agent: str | None = None,
    child: str | None = None,
):
    if request.headers.get("sec-fetch-site") == "cross-site":
        raise HTTPException(403, "请从当前工作台保存配置")
    key, _ = _run_settings_target(services, user_id, agent, child, write=True)
    try:
        return services.run_policies.save(key, body.revision, body.overrides) | {"editable": True}
    except ValueError:
        raise HTTPException(422, "请检查参数范围和运行时类型") from None
