"""按用户隔离保存图片附件及其元数据；对象写入火山引擎 TOS。

对象布局：{user_id}/{file_id} 为图片本体，{user_id}/{file_id}.json 为 sidecar 元数据。
"""

import json
import logging
import re
from datetime import UTC, datetime
from uuid import uuid4

from mercury_agent.core.config import Settings
from mercury_agent.core.errors import (
    UploadAccessDeniedError,
    UploadNotFoundError,
    UploadValidationError,
)
from mercury_agent.infra.tos import TosSkillStorage

MAX_FILE_BYTES = 10 * 1024 * 1024
MIME_EXTENSIONS = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/webp": ".webp",
}

logger = logging.getLogger(__name__)
_FILE_ID = re.compile(r"[0-9a-f]{32}\.(?:png|jpg|webp)")
_storage: TosSkillStorage | None = None


def _storage_client() -> TosSkillStorage:
    """懒加载 TOS 客户端；测试可 monkeypatch 此函数注入内存实现。"""
    global _storage
    if _storage is None:
        settings = Settings()
        _storage = TosSkillStorage(
            access_key=settings.tos_access_key,
            secret_key=settings.tos_secret_key,
            endpoint=settings.tos_endpoint,
            region=settings.tos_region,
            bucket=settings.tos_upload_bucket,
        )
    return _storage


def _validate_user_id(user_id: str) -> None:
    if (
        not user_id.strip()
        or len(user_id) > 128
        or user_id in {".", ".."}
        or "/" in user_id
        or "\\" in user_id
        or "\x00" in user_id
    ):
        raise UploadValidationError("invalid_user_id", "用户 ID 不能作为存储目录。")


def _validate_file(content_type: str, data: bytes) -> str:
    extension = MIME_EXTENSIONS.get(content_type)
    if extension is None:
        raise UploadValidationError("unsupported_file_type", "仅支持 PNG、JPEG 或 WebP 图片。")
    if len(data) > MAX_FILE_BYTES:
        raise UploadValidationError("file_too_large", "图片大小不能超过 10MB。")
    return extension


def save(user_id: str, filename: str, content_type: str, data: bytes) -> dict[str, object]:
    _validate_user_id(user_id)
    extension = _validate_file(content_type, data)
    file_id = f"{uuid4().hex}{extension}"
    metadata: dict[str, object] = {
        "file_id": file_id,
        "filename": filename,
        "content_type": content_type,
        "size": len(data),
        "uploaded_at": datetime.now(UTC).isoformat(),
    }
    client = _storage_client()
    object_key = f"{user_id}/{file_id}"
    client.upload(object_key, data)
    try:
        sidecar = f"{object_key}.json"
        client.upload(sidecar, json.dumps(metadata, ensure_ascii=False).encode("utf-8"))
    except Exception:
        client.delete(object_key)
        raise
    logger.info(
        "upload_saved",
        extra={
            "user_id": user_id,
            "file_id": file_id,
            "original_filename": filename,
            "content_type": content_type,
            "size": len(data),
        },
    )
    return metadata


def get(user_id: str, file_id: str) -> tuple[bytes, dict[str, object]]:
    _validate_user_id(user_id)
    if not _FILE_ID.fullmatch(file_id):
        raise UploadNotFoundError
    client = _storage_client()
    try:
        sidecar = client.download(f"{user_id}/{file_id}.json")
        metadata = json.loads(sidecar.decode("utf-8"))
        data = client.download(f"{user_id}/{file_id}")
    except UploadAccessDeniedError:
        raise
    except Exception:
        # 本用户下缺失时，区分"不存在"与"属于他人"。
        if client.exists_prefix(file_id):
            logger.warning(
                "upload_access_denied",
                extra={"user_id": user_id, "file_id": file_id},
            )
            raise UploadAccessDeniedError from None
        raise UploadNotFoundError from None
    return data, metadata
