"""面向本地单用户学习环境的 Mem0 长期记忆管理接口。"""

from fastapi import APIRouter, Query, status

from mercury_agent.api.dependencies import ApplicationServicesDep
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
from mercury_agent.core.errors import MemoryUnavailableError

router = APIRouter(prefix="/memories", tags=["memory"])


def _memory_service(services: ApplicationServicesDep) -> MemoryService:
    if services.memory is None:
        raise MemoryUnavailableError
    return services.memory


@router.post("", response_model=MemorySearchResponse, status_code=status.HTTP_201_CREATED)
async def add_memory(
    body: MemoryAddRequest,
    services: ApplicationServicesDep,
) -> MemorySearchResponse:
    """手动添加一条事实；Mem0 会自动提取并合并记忆。"""
    result = await _memory_service(services).add(body.text)
    return MemorySearchResponse(results=result)


@router.post("/search", response_model=MemorySearchResponse)
async def search_memories(
    body: MemorySearchRequest,
    services: ApplicationServicesDep,
) -> MemorySearchResponse:
    """对配置用户自己的长期记忆做语义搜索。"""
    result = await _memory_service(services).search(body.query, top_k=body.top_k)
    return MemorySearchResponse(results=result)


@router.get("/summary", response_model=MemoryOperationResponse)
async def summarize_memories(services: ApplicationServicesDep) -> MemoryOperationResponse:
    """根据当前用户已保存记忆生成摘要。"""
    result = await _memory_service(services).summary()
    return MemoryOperationResponse(result=result)


@router.get("", response_model=MemoryListResponse)
async def list_memories(
    services: ApplicationServicesDep,
    page: int = Query(default=1, ge=1, le=100),
    page_size: int = Query(default=50, ge=1, le=200),
) -> MemoryListResponse:
    """分页查看当前配置用户的记忆目录。"""
    result = await _memory_service(services).list(page=page, page_size=page_size)
    return MemoryListResponse(**result)


@router.delete("/all", response_model=MemoryOperationResponse)
async def delete_all_memories(
    body: MemoryDeleteAllRequest,
    services: ApplicationServicesDep,
) -> MemoryOperationResponse:
    """清空当前配置用户的长期记忆，要求请求体显式确认。"""
    result = await _memory_service(services).delete_all()
    return MemoryOperationResponse(result=result)


@router.get("/{memory_id}/history", response_model=MemoryHistoryResponse)
async def memory_history(
    memory_id: str,
    services: ApplicationServicesDep,
) -> MemoryHistoryResponse:
    """读取 Mem0 对某条记忆的变更历史。"""
    result = await _memory_service(services).history(memory_id)
    return MemoryHistoryResponse(history=result)


@router.get("/{memory_id}", response_model=MemoryRecordResponse)
async def get_memory(
    memory_id: str,
    services: ApplicationServicesDep,
) -> MemoryRecordResponse:
    return MemoryRecordResponse(memory=await _memory_service(services).get(memory_id))


@router.patch("/{memory_id}", response_model=MemoryOperationResponse)
async def update_memory(
    memory_id: str,
    body: MemoryUpdateRequest,
    services: ApplicationServicesDep,
) -> MemoryOperationResponse:
    result = await _memory_service(services).update(
        memory_id,
        text=body.text,
        metadata=body.metadata,
    )
    return MemoryOperationResponse(result=result)


@router.delete("/{memory_id}", response_model=MemoryOperationResponse)
async def delete_memory(
    memory_id: str,
    services: ApplicationServicesDep,
) -> MemoryOperationResponse:
    result = await _memory_service(services).delete(memory_id)
    return MemoryOperationResponse(result=result)
