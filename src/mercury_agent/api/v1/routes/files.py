"""接收图片上传并返回后续对话引用的文件 ID。"""

import logging
from typing import Annotated

from fastapi import APIRouter, File, Form, Query, Response, UploadFile

from mercury_agent.api.dependencies import ApplicationServicesDep
from mercury_agent.api.identity import require_actor
from mercury_agent.api.v1.schemas import ErrorResponse, FileUploadResponse
from mercury_agent.core.errors import UploadValidationError
from mercury_agent.infra import uploads

router = APIRouter(prefix="/files", tags=["files"])
logger = logging.getLogger(__name__)


def _log_rejection(
    user_id: str,
    filename: str,
    content_type: str,
    size: int | None,
    error_code: str,
) -> None:
    logger.warning(
        "file_upload_rejected",
        extra={
            "user_id": user_id,
            "original_filename": filename,
            "content_type": content_type,
            "size": size,
            "error_code": error_code,
        },
    )


@router.post(
    "",
    response_model=FileUploadResponse,
    responses={code: {"model": ErrorResponse} for code in (403, 404, 422, 502)},
    summary="上传供多模态对话引用的图片",
)
async def upload_file(
    services: ApplicationServicesDep,
    file: Annotated[UploadFile, File(description="PNG、JPEG 或 WebP 图片，最大 10MB")],
    query_user_id: Annotated[
        str | None, Query(alias="user_id", min_length=1, max_length=128)
    ] = None,
    form_user_id: Annotated[str | None, Form(alias="user_id", min_length=1, max_length=128)] = None,
) -> FileUploadResponse:
    user_id = form_user_id if form_user_id is not None else query_user_id or "local-user"
    require_actor(user_id)
    if services.records:
        await services.records.get_user(user_id)
    filename = (file.filename or "").replace("\\", "/").split("/")[-1][:255]
    content_type = (file.content_type or "").split(";", 1)[0].strip().lower()
    declared_size = file.size
    logger.info(
        "file_upload_received",
        extra={
            "user_id": user_id,
            "original_filename": filename,
            "content_type": content_type,
            "size": declared_size,
        },
    )
    if content_type not in uploads.MIME_EXTENSIONS:
        await file.close()
        _log_rejection(user_id, filename, content_type, declared_size, "unsupported_file_type")
        raise UploadValidationError("unsupported_file_type", "仅支持 PNG、JPEG 或 WebP 图片。")

    try:
        # 一次有界读取，读完立即释放 Starlette 的内存缓冲或临时文件。
        data = await file.read(uploads.MAX_FILE_BYTES + 1)
    finally:
        await file.close()

    try:
        metadata = await services.images.save(user_id, filename, content_type, data)
    except UploadValidationError as exc:
        size = declared_size if declared_size is not None else len(data)
        _log_rejection(user_id, filename, content_type, size, exc.code)
        raise
    return FileUploadResponse.model_validate(metadata)


@router.get(
    "/{file_id}",
    response_class=Response,
    responses={
        200: {
            "content": {
                mime: {"schema": {"type": "string", "format": "binary"}}
                for mime in uploads.MIME_EXTENSIONS
            }
        },
        **{code: {"model": ErrorResponse} for code in (403, 404, 502)},
    },
    summary="按当前账号读取聊天图片",
)
async def read_image(
    file_id: str,
    services: ApplicationServicesDep,
    user_id: Annotated[str, Query(min_length=1, max_length=128)] = "local-user",
) -> Response:
    require_actor(user_id)
    if services.records:
        await services.records.get_user(user_id)
    data, meta = await services.images.get(user_id, file_id)
    return Response(
        content=data,
        media_type=meta["content_type"],
        headers={
            "Cache-Control": "private, no-store",
            "X-Content-Type-Options": "nosniff",
            "Cross-Origin-Resource-Policy": "same-origin",
            "Content-Security-Policy": "default-src 'none'; sandbox",
        },
    )
