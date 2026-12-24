"""管理 TOS 中的 Skill 文件及 Agent 的 Skill 授权清单。"""

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import Response

from mercury_agent.api.dependencies import ApplicationServicesDep
from mercury_agent.api.identity import selected_actor
from mercury_agent.api.v1.routes.agents import require_binding_manager
from mercury_agent.api.v1.schemas import (
    AgentSkillBindingRequest,
    AgentSkillBindingResponse,
    SkillCatalogItem,
    SkillUploadResponse,
)
from mercury_agent.connectors.context import as_user
from mercury_agent.core.errors import ServiceUnavailableError

router = APIRouter(prefix="/skills", tags=["skills"])


def _service(services: ApplicationServicesDep):
    if services.skills is None:
        raise ServiceUnavailableError
    return services.skills


@router.get("", response_model=list[SkillCatalogItem], summary="列出已登记 Skill")
async def list_skills(
    services: ApplicationServicesDep, user_id: str | None = None
) -> list[SkillCatalogItem]:
    """同时展示本地 Skill 与 TOS 管理的 Skill，以及绑定 Agent。"""
    user_id = selected_actor(user_id)
    if services.records:
        await services.records.get_user(user_id)
    # Skill 服务通过 AgentService 取得绑定列表，使用本次请求对应的账号范围。
    with as_user(user_id):
        return [SkillCatalogItem.model_validate(item) for item in await _service(services).list()]


@router.post("", response_model=SkillUploadResponse, status_code=201, summary="上传 Skill")
async def upload_skill(
    services: ApplicationServicesDep,
    name: str = Form(description="稳定 Skill 名称，例如 python-coach"),
    version: str = Form(default="1.0.0"),
    file: UploadFile = File(description="仅接受包含 YAML frontmatter 的 SKILL.md"),  # noqa: B008
) -> SkillUploadResponse:
    """校验 SKILL.md 后上传至 TOS，并同步元数据和本地只读缓存。"""
    if file.filename and file.filename.rsplit("/", 1)[-1] != "SKILL.md":
        from mercury_agent.core.errors import SkillValidationError

        raise SkillValidationError("skill_filename_must_be_SKILL_md")
    content = await file.read(65_537)
    result = await _service(services).upload(name=name, version=version, content=content)
    return SkillUploadResponse.model_validate(result)


@router.get("/{name}/download", summary="从 TOS 下载 SKILL.md")
async def download_skill(name: str, services: ApplicationServicesDep) -> Response:
    """下载管理型 Skill 的原始 Markdown 文件。"""
    filename, content = await _service(services).download(name)
    return Response(
        content=content,
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("/agents/{agent_name}", response_model=AgentSkillBindingResponse)
async def get_agent_skills(
    agent_name: str,
    services: ApplicationServicesDep,
    user_id: str | None = None,
) -> AgentSkillBindingResponse:
    user_id = selected_actor(user_id)
    if services.records:
        await services.records.get_user(user_id)
    definition = services.agent.definition(agent_name, user_id=user_id)
    return AgentSkillBindingResponse(
        agent_name=agent_name,
        skill_names=definition.skill_names,
        edit_revision=definition.edit_revision,
    )


@router.put("/agents/{agent_name}", response_model=AgentSkillBindingResponse)
async def bind_agent_skills(
    agent_name: str,
    body: AgentSkillBindingRequest,
    request: Request,
    services: ApplicationServicesDep,
    user_id: str | None = None,
) -> AgentSkillBindingResponse:
    """完整替换 Agent 的 Skill 授权清单；成功后立即重建该 Agent Runtime。"""
    if request.headers.get("sec-fetch-site") == "cross-site":
        raise HTTPException(403, "请从本机工作台保存配置")
    user_id = selected_actor(user_id)
    if services.records:
        await services.records.get_user(user_id)
    current = services.agent.editable_definition(agent_name, user_id=user_id)
    require_binding_manager(current, services, user_id)
    revision = current.edit_revision if body.expected_revision is None else body.expected_revision
    with as_user(user_id):
        updated = await _service(services).bind(
            agent_name, body.skill_names, expected_revision=revision
        )
    return AgentSkillBindingResponse(
        agent_name=agent_name, skill_names=updated.skill_names, edit_revision=updated.edit_revision
    )
