"""接收图片上传并返回后续对话引用的文件 ID。"""

import asyncio
import logging
from typing import Annotated

from fastapi import APIRouter, File, Form, Query, UploadFile

from mercury_agent.api.identity import require_actor
from mercury_agent.api.v1.schemas import ErrorResponse, FileUploadResponse
from mercury_agent.core.errors import UploadValidationError
from mercury_agent.infra import uploads

router = APIRouter(prefix="/files", tags=["files"])
logger = logging.getLogger(__name__)
_READ_CHUNK_BYTES = 1024 * 1024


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
    responses={403: {"model": ErrorResponse}, 422: {"model": ErrorResponse}},
    summary="上传供多模态对话引用的图片",
)
async def upload_file(
    file: Annotated[UploadFile, File(description="PNG、JPEG 或 WebP 图片，最大 10MB")],
    query_user_id: Annotated[
        str | None, Query(alias="user_id", min_length=1, max_length=128)
    ] = None,
    form_user_id: Annotated[
        str | None, Form(alias="user_id", min_length=1, max_length=128)
    ] = None,
) -> FileUploadResponse:
    user_id = form_user_id if form_user_id is not None else query_user_id or "local-user"
    require_actor(user_id)
    filename = file.filename or ""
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
        _log_rejection(
            user_id, filename, content_type, declared_size, "unsupported_file_type"
        )
        raise UploadValidationError(
            "unsupported_file_type", "仅支持 PNG、JPEG 或 WebP 图片。"
        )

    data = bytearray()
    while chunk := await file.read(_READ_CHUNK_BYTES):
        if len(data) + len(chunk) > uploads.MAX_FILE_BYTES:
            size = declared_size if declared_size is not None else len(data) + len(chunk)
            _log_rejection(user_id, filename, content_type, size, "file_too_large")
            raise UploadValidationError("file_too_large", "图片大小不能超过 10MB。")
        data.extend(chunk)

    try:
        metadata = await asyncio.to_thread(
            uploads.save, user_id, filename, content_type, bytes(data)
        )
    except UploadValidationError as exc:
        size = declared_size if declared_size is not None else len(data)
        _log_rejection(user_id, filename, content_type, size, exc.code)
        raise
    return FileUploadResponse.model_validate(metadata)
