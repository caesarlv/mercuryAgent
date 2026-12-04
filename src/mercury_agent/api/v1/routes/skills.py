"""管理 TOS 中的 Skill 文件及 Agent 的 Skill 授权清单。"""

from fastapi import APIRouter, File, Form, UploadFile
from fastapi.responses import Response

from mercury_agent.api.dependencies import ApplicationServicesDep
from mercury_agent.api.v1.schemas import (
    AgentSkillBindingRequest,
    AgentSkillBindingResponse,
    SkillCatalogItem,
    SkillUploadResponse,
)
from mercury_agent.core.errors import ServiceUnavailableError

router = APIRouter(prefix="/skills", tags=["skills"])


def _service(services: ApplicationServicesDep):
    if services.skills is None:
        raise ServiceUnavailableError
    return services.skills


@router.get("", response_model=list[SkillCatalogItem], summary="列出已登记 Skill")
async def list_skills(services: ApplicationServicesDep) -> list[SkillCatalogItem]:
    """同时展示本地 Skill 与 TOS 管理的 Skill，以及绑定 Agent。"""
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
) -> AgentSkillBindingResponse:
    return AgentSkillBindingResponse(
        agent_name=agent_name,
        skill_names=await _service(services).bound(agent_name),
    )


@router.put("/agents/{agent_name}", response_model=AgentSkillBindingResponse)
async def bind_agent_skills(
    agent_name: str,
    body: AgentSkillBindingRequest,
    services: ApplicationServicesDep,
) -> AgentSkillBindingResponse:
    """完整替换 Agent 的 Skill 授权清单；成功后立即重建该 Agent Runtime。"""
    names = await _service(services).bind(agent_name, body.skill_names)
    return AgentSkillBindingResponse(agent_name=agent_name, skill_names=names)
