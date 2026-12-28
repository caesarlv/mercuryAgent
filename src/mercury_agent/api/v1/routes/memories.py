"""按当前身份管理 Mem0 长期记忆管理接口。"""

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from pydantic import BaseModel, ConfigDict, Field

from mercury_agent.api.dependencies import ApplicationServicesDep
from mercury_agent.api.identity import selected_actor
from mercury_agent.api.v1.schemas import (
    MemoryAddRequest,
    MemoryDeleteAllRequest,
    MemoryHistoryResponse,
    MemoryListResponse,
    MemoryOperationResponse,
    MemoryRecordResponse,
    MemorySearchRequest,
    MemorySearchResponse,
    MemoryUpdateRequest,
)
from mercury_agent.application.memory import MemoryService
from mercury_agent.application.memory_policy import safe_text, weather_hint
from mercury_agent.application.memory_store import binding, put, target_for
from mercury_agent.application.profile import INSTRUCTIONS, NOTE, note_key, valid_field
from mercury_agent.core.errors import MemoryUnavailableError

router = APIRouter(prefix="/memories", tags=["memory"])


async def _memory_service(
    services: ApplicationServicesDep,
    response: Response,
    user_id: str | None = None,
) -> MemoryService:
    response.headers["Cache-Control"] = "no-store"
    if services.memory is None:
        raise MemoryUnavailableError
    actor = selected_actor(user_id)
    if services.records:
        await services.records.get_user(actor)
    return services.memory.for_user(actor)


MemoryDep = Annotated[MemoryService, Depends(_memory_service)]


class PreferenceChange(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)
    weather_city: str | None = Field(None, pattern=r"^[一-鿿A-Za-z ·-]{0,40}$")
    recent_enabled: bool | None = None
    forget_recent: bool = False


@router.get("/preferences")
async def preferences(
    memory: MemoryDep, services: ApplicationServicesDep, agent_name: str | None = None
) -> dict:
    """预览地点依据。只查本地数据，不发起模型请求。"""
    if not memory.records:
        raise MemoryUnavailableError
    result = await memory.records.memory_preferences(memory.user_id)
    result["profile"] = await memory.records.profile_fields(memory.user_id)
    if agent_name:
        services.agent.require_agent(agent_name, user_id=memory.user_id)
        result["memory_mode"] = services.agent.memory_mode(agent_name)
        if result["memory_mode"] in ("read", "read_write"):
            result["hint"] = await weather_hint(memory.records, memory.user_id, agent_name)
    return result


class ProfileChange(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)
    name: str = Field(
        default="", max_length=40, description="留空保存一句话，instructions 表示个人指令"
    )
    value: str = Field(max_length=800, description="清空已有条目时传空字符串")
    always_on: bool = True
    create_only: bool = False


@router.patch("/preferences/profile")
async def change_profile(body: ProfileChange, memory: MemoryDep) -> dict:
    """更新当前用户的单条偏好。新增时可以禁止同名覆盖。"""
    if not memory.records:
        raise MemoryUnavailableError
    key = body.name or note_key(body.value)
    if not valid_field(key, body.value) or (not body.value and (not body.name or body.create_only)):
        raise HTTPException(422, "请检查偏好名称、长度和敏感内容。")
    if key == INSTRUCTIONS and (not body.always_on or body.create_only):
        raise HTTPException(422, "请使用个人指令编辑区。")
    if body.name.startswith(NOTE) and key not in await memory.records.profile_fields(
        memory.user_id
    ):
        raise HTTPException(404, "该条偏好不存在。")
    await memory.records.set_profile(
        memory.user_id,
        {key: body.value},
        source="manual",
        always_on=body.always_on,
        create_only=body.create_only,
    )
    return await memory.records.profile_fields(memory.user_id)


@router.patch("/preferences")
async def change_preferences(body: PreferenceChange, memory: MemoryDep) -> dict:
    if not memory.records:
        raise MemoryUnavailableError
    return await memory.records.change_memory_preferences(
        memory.user_id,
        city=body.weather_city,
        recent=body.recent_enabled,
        forget_recent=body.forget_recent,
    )


@router.post("", response_model=MemorySearchResponse, status_code=status.HTTP_201_CREATED)
async def add_memory(
    body: MemoryAddRequest,
    memory: MemoryDep,
) -> MemorySearchResponse:
    """按原文添加一条个人记忆。"""
    result = await memory.add(body.text)
    return MemorySearchResponse(results=result)


@router.post("/search", response_model=MemorySearchResponse)
async def search_memories(
    body: MemorySearchRequest,
    memory: MemoryDep,
) -> MemorySearchResponse:
    """对当前用户自己的长期记忆做语义搜索。"""
    result = await memory.search(body.query, top_k=body.top_k)
    return MemorySearchResponse(results=result)


@router.get("/summary", response_model=MemoryOperationResponse)
async def summarize_memories(memory: MemoryDep) -> MemoryOperationResponse:
    """根据当前用户已保存记忆生成摘要。"""
    result = await memory.summary()
    return MemoryOperationResponse(result=result)


class PersonalMemoryPage(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)
    agent_name: str = Field(default="", max_length=63)
    page: int = Field(default=1, ge=1)
    query: str = Field(default="", max_length=500)


@router.post("/personal")
async def personal_memories(
    body: PersonalMemoryPage, memory: MemoryDep, services: ApplicationServicesDep
) -> dict:
    """合并当前账号的个人记忆。查询词通过请求体传递，避免出现在访问日志中。"""
    if body.agent_name:
        services.agent.require_agent(body.agent_name, user_id=memory.user_id)
    return await memory.personal(
        page=body.page, page_size=15, query=body.query, agent=body.agent_name
    )


@router.get("", response_model=MemoryListResponse)
async def list_memories(
    memory: MemoryDep,
    page: int = Query(default=1, ge=1, le=100),
    page_size: int = Query(default=50, ge=1, le=200),
) -> MemoryListResponse:
    """按最后更新时间降序分页，同一时刻按创建时间与 ID 打破平局。"""
    result = await memory.list(page=page, page_size=page_size)
    return MemoryListResponse(**result)


@router.delete("/all", response_model=MemoryOperationResponse)
async def delete_all_memories(
    body: MemoryDeleteAllRequest,
    memory: MemoryDep,
) -> MemoryOperationResponse:
    """清空当前用户的长期记忆，要求请求体显式确认。"""
    result = await memory.delete_all()
    return MemoryOperationResponse(result=result)


class BindingChange(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    agent_name: str = Field(min_length=1, max_length=63)
    project: str = Field(default="", pattern=r"^[\w. -]{0,64}$")
    default_scope: Literal["agent", "user", "project"] = "user"


class ScopedEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    agent_name: str = Field(min_length=1, max_length=63)
    scope: Literal["agent", "user", "project"]
    topic: str = Field(min_length=1, max_length=40)
    text: str = Field(min_length=1, max_length=450)
    days: int | None = Field(default=None, ge=1, le=3650, strict=True)


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["approve", "reject", "invalidate", "delete"]


def checked_store(memory, services, agent):
    services.agent.require_agent(agent, user_id=memory.user_id)
    if not memory.store:
        raise MemoryUnavailableError
    return memory.store


@router.get("/ledger")
async def ledger(agent_name: str, memory: MemoryDep, services: ApplicationServicesDep) -> dict:
    """展示对当前账号及选中 Agent 可见的版本、后台任务与审核状态。"""
    store = checked_store(memory, services, agent_name)
    result = await store.dashboard(memory.user_id, agent_name)
    result["mode"] = services.agent.memory_mode(agent_name)
    result["auto_capture_enabled"] = bool(memory.worker and memory.worker.auto_capture)
    result["per_turn"] = bool(getattr(memory.worker, "per_turn", False))
    result["session_idle_seconds"] = memory.worker.idle_seconds if memory.worker else 0
    result["session_max_turns"] = memory.worker.max_turns if memory.worker else 0
    result["session_enabled"] = bool(
        memory.worker
        and memory.worker.auto_capture
        and (memory.worker.idle_seconds or result["per_turn"])
        and result["mode"] == "read_write"
    )
    failed = [job["id"] for job in result["jobs"] if job["status"] == "failed"]
    retryable = (
        await memory.worker.retryable_jobs(memory.user_id, agent_name, failed)
        if failed and result["auto_capture_enabled"] and result["mode"] in ("write", "read_write")
        else set()
    )
    for job in result["jobs"]:
        job["retryable"] = job["id"] in retryable and (
            job["kind"] != "session" or result["session_enabled"]
        )
    return result


@router.put("/binding")
async def configure_binding(
    body: BindingChange, memory: MemoryDep, services: ApplicationServicesDep
):
    """指定新会话的项目及默认写入范围，不改变存量会话。"""
    store = checked_store(memory, services, body.agent_name)
    if (body.default_scope == "project" and not body.project) or (
        body.project and not safe_text(body.project)
    ):
        raise HTTPException(422, "请填写有效项目名。")
    await store.bind(memory.user_id, body.agent_name, body.project, body.default_scope)
    return {"saved": True}


@router.post("/cards", status_code=201)
async def add_card(body: ScopedEntry, memory: MemoryDep, services: ApplicationServicesDep):
    """用户指定的主题再次写入将取代旧版。"""
    store = checked_store(memory, services, body.agent_name)
    if not safe_text(body.text) or not safe_text(body.topic):
        raise HTTPException(422, "请勿保存敏感内容。")

    def save(db):
        project, _ = binding(db, memory.user_id, body.agent_name)
        if body.scope == "project" and not project:
            raise HTTPException(422, "请先保存项目绑定。")
        return put(
            db,
            memory.user_id,
            agent=body.agent_name,
            scope=body.scope,
            target=target_for(body.scope, body.agent_name, project),
            topic=body.topic,
            kind="preference",
            content=body.topic + "：" + body.text,
            days=body.days,
        )

    return {"id": await store.run(save, write=True)}


@router.post("/cards/{uid}/review")
async def review_card(uid: str, body: Review, memory: MemoryDep):
    """确认或拒绝经验，停用或删除自己的记录。"""
    if not memory.store:
        raise MemoryUnavailableError
    async with memory._writing():
        await memory.store.review(memory.user_id, uid, body.action)
    return {"saved": True}


class SessionReview(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    agent_name: str = Field(min_length=1, max_length=63)
    thread_id: str | None = Field(default=None, min_length=1, max_length=128)


@router.post("/sessions/review", status_code=202)
async def review_sessions(body: SessionReview, memory: MemoryDep, services: ApplicationServicesDep):
    """按当前用户和助手排队，指定会话时只整理该会话的新消息。"""
    checked_store(memory, services, body.agent_name)
    if (
        not memory.worker
        or not memory.worker.auto_capture
        or not memory.worker.idle_seconds
        or services.agent.memory_mode(body.agent_name) != "read_write"
    ):
        raise HTTPException(409, "当前助手未启用会话整理。")
    if body.thread_id:
        record = await memory.records.get_conversation(body.thread_id, user_id=memory.user_id)
        if record["agent_name"] != body.agent_name:
            raise HTTPException(404, "会话不存在。")
    jobs = await memory.worker.schedule_sessions(
        user=memory.user_id, agent=body.agent_name, thread=body.thread_id
    )
    return {"queued": len(jobs), "job_ids": jobs}


class RetryJob(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    agent_name: str = Field(min_length=1, max_length=63)


@router.post("/jobs/{job_id}/retry", status_code=202)
async def retry_job(
    job_id: str, body: RetryJob, memory: MemoryDep, services: ApplicationServicesDep
):
    """保留原任务和消息 ID。只恢复本账号、本助手的失败任务。"""
    checked_store(memory, services, body.agent_name)
    if not memory.worker or not memory.worker.auto_capture:
        raise HTTPException(409, "自动整理已关闭。")
    if not services.agent.can_write_memory(
        memory.user_id, body.agent_name, review=job_id.startswith("session:")
    ):
        raise HTTPException(409, "当前助手没有相应记忆写入权限。")
    if not await memory.worker.retry_job(memory.user_id, body.agent_name, job_id):
        raise HTTPException(409, "任务状态、原始消息或授权已变化，请刷新后查看。")
    return {"queued": 1, "job_ids": [job_id]}


@router.post("/dream")
async def dream(memory: MemoryDep):
    """立即整理当前用户的记忆，不调用外部模型。"""
    if not memory.store:
        raise MemoryUnavailableError
    report = await memory.store.dream(memory.user_id)
    if memory.worker:
        try:
            await memory.worker.clean_index(memory.user_id)
        except MemoryUnavailableError:
            report["index_cleanup"] = "deferred"
    return report


@router.get("/{memory_id}/history", response_model=MemoryHistoryResponse)
async def memory_history(
    memory_id: str,
    memory: MemoryDep,
) -> MemoryHistoryResponse:
    """读取 Mem0 对某条记忆的变更历史。"""
    result = await memory.history(memory_id)
    return MemoryHistoryResponse(history=result)


@router.get("/{memory_id}", response_model=MemoryRecordResponse)
async def get_memory(
    memory_id: str,
    memory: MemoryDep,
) -> MemoryRecordResponse:
    return MemoryRecordResponse(memory=await memory.get(memory_id))


@router.patch("/{memory_id}", response_model=MemoryOperationResponse)
async def update_memory(
    memory_id: str,
    body: MemoryUpdateRequest,
    memory: MemoryDep,
) -> MemoryOperationResponse:
    result = await memory.update(
        memory_id,
        text=body.text,
        metadata=body.metadata,
    )
    return MemoryOperationResponse(result=result)


@router.delete("/{memory_id}", response_model=MemoryOperationResponse)
async def delete_memory(
    memory_id: str,
    memory: MemoryDep,
) -> MemoryOperationResponse:
    result = await memory.delete(memory_id)
    return MemoryOperationResponse(result=result)
