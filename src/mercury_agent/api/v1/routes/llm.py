"""LangChain 单轮调用接口。"""

from fastapi import APIRouter

from mercury_agent.api.dependencies import ApplicationServicesDep
from mercury_agent.api.v1.schemas import ErrorResponse, InvokeRequest, InvokeResponse

router = APIRouter(prefix="/llm", tags=["langchain"])


@router.post(
    "/invoke",
    response_model=InvokeResponse,
    responses={502: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    summary="发起一次 LangChain 调用",
)
async def invoke(
    body: InvokeRequest,
    services: ApplicationServicesDep,
) -> InvokeResponse:
    """执行一次独立的提示词、模型和文本解析链调用。"""
    answer = await services.langchain.invoke(body.message)
    return InvokeResponse(answer=answer)
