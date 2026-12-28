"""图片对象按账号隔离。云端模式只在请求内处理图片字节，保留旧本地文件的读取能力。"""

import asyncio
import json
import logging
import re
from contextlib import suppress
from datetime import UTC, datetime
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from uuid import uuid4

from PIL import Image

from mercury_agent.application.image_catalog import ImageCatalog
from mercury_agent.core.config import PROJECT_ROOT
from mercury_agent.core.errors import (
    ImageStorageError,
    UploadAccessDeniedError,
    UploadNotFoundError,
    UploadValidationError,
)
from mercury_agent.infra.image_objects import TosImageObjects, image_key

UPLOAD_ROOT = PROJECT_ROOT / "data" / "uploads"
MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 20_000_000
MIME_EXTENSIONS = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}
_FILE_ID = re.compile(r"[0-9a-f]{32}\.(?:png|jpg|webp)")
logger = logging.getLogger(__name__)


def _validate_owner(user_id: str) -> None:
    if (
        not user_id.strip()
        or len(user_id) > 128
        or user_id in {".", ".."}
        or any(ch in user_id for ch in "/\\\x00")
    ):
        raise UploadValidationError("invalid_user_id", "无效的用户 ID。")


def _validate_file(content_type: str, data: bytes) -> str:
    extension = MIME_EXTENSIONS.get(content_type)
    if not extension:
        raise UploadValidationError("unsupported_file_type", "仅支持 PNG、JPEG 或 WebP 图片。")
    if len(data) > MAX_FILE_BYTES:
        raise UploadValidationError("file_too_large", "图片大小不能超过 10MB。")
    # MIME 由浏览器提供。先检查格式和解码尺寸，再完整解码，防止伪装文件和超大像素图。
    try:
        with Image.open(BytesIO(data), formats=("PNG", "JPEG", "WEBP")) as image:
            if image.get_format_mimetype() != content_type:
                raise ValueError
            if image.width * image.height > MAX_PIXELS or getattr(image, "is_animated", False):
                raise UploadValidationError(
                    "invalid_image_dimensions", "请上传不超过 2000 万像素的静态图片。"
                )
            image.load()
    except (ValueError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise UploadValidationError("invalid_image", "图片损坏或与声明的格式不符。") from exc
    return extension


def _local_path(user_id: str, file_id: str, tenant: str = "") -> Path:
    directory = (
        UPLOAD_ROOT.parent / "tenants" / tenant / "uploads" if tenant else UPLOAD_ROOT
    ) / user_id
    path = directory / file_id
    if (
        directory.is_symlink()
        or path.is_symlink()
        or path.with_suffix(path.suffix + ".json").is_symlink()
    ):
        raise UploadAccessDeniedError
    return path


def _local_metadata(user_id: str, file_id: str, tenant: str = "") -> dict:
    path = _local_path(user_id, file_id, tenant)
    if not path.is_file():
        if any(p.is_file() for p in UPLOAD_ROOT.glob(f"*/{file_id}")):
            raise UploadAccessDeniedError
        raise UploadNotFoundError
    try:
        meta = json.loads(path.with_suffix(path.suffix + ".json").read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError) as exc:
        raise UploadNotFoundError from exc
    if (
        meta.get("file_id") != file_id
        or MIME_EXTENSIONS.get(meta.get("content_type")) != path.suffix
        or not 0 < path.stat().st_size <= MAX_FILE_BYTES
        or meta.get("size") != path.stat().st_size
    ):
        raise UploadNotFoundError
    return meta


class ImageStore:
    """上传接口、历史回显和视觉模型共享同一个存储实例。"""

    def __init__(
        self,
        catalog: ImageCatalog | None = None,
        objects: TosImageObjects | None = None,
        *,
        tenant: str = "",
    ):
        self.tenant = tenant
        if (catalog is None) != (objects is None):
            raise ValueError("云端图片需要同时配置对象存储和元数据目录。")
        self.catalog = catalog
        self.objects = objects
        self._uploads = asyncio.Semaphore(2)
        self._downloads = asyncio.Semaphore(4)

    def _key(self, user_id, file_id):
        prefix = f"tenants/{self.tenant}/" if self.tenant else ""
        return prefix + image_key(user_id, file_id)

    async def save(self, user_id: str, filename: str, content_type: str, data: bytes) -> dict:
        async with self._uploads:
            return await asyncio.to_thread(self._save, user_id, filename, content_type, data)

    def _save(self, user_id: str, filename: str, content_type: str, data: bytes) -> dict:
        _validate_owner(user_id)
        extension = _validate_file(content_type, data)
        file_id = f"{uuid4().hex}{extension}"
        meta = {
            "file_id": file_id,
            "filename": filename,
            "content_type": content_type,
            "size": len(data),
            "uploaded_at": datetime.now(UTC).isoformat(),
        }
        if self.catalog and self.objects:
            key = self._key(user_id, file_id)
            self.catalog.reserve(user_id, meta, sha256(data).hexdigest())
            # 网络超时无法确认是否已写入，pending 记录留给后台回收，绝不转成本地保存。
            self.objects.put(key, data, content_type)
            try:
                self.catalog.ready(file_id)
            except Exception:
                # 仅补偿本次已经成功创建的对象，失败时保留待回收记录。
                with suppress(ImageStorageError):
                    self.objects.delete(key)
                    self.catalog.forget(file_id)
                raise
        else:
            path = _local_path(user_id, file_id, self.tenant)
            path.parent.mkdir(parents=True, exist_ok=True)
            sidecar = path.with_suffix(path.suffix + ".json")
            try:
                path.write_bytes(data)
                sidecar.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
            except Exception:
                path.unlink(missing_ok=True)
                sidecar.unlink(missing_ok=True)
                raise
        logger.info("upload_saved", extra={"file_id": file_id, "size": len(data)})
        return meta

    def _lookup(self, user_id: str, file_id: str) -> dict:
        _validate_owner(user_id)
        if not _FILE_ID.fullmatch(file_id):
            raise UploadNotFoundError
        row = self.catalog.lookup(user_id, file_id) if self.catalog else None
        return row if row is not None else _local_metadata(user_id, file_id, self.tenant)

    async def metadata(self, user_id: str, file_id: str) -> dict:
        row = await asyncio.to_thread(self._lookup, user_id, file_id)
        return {k: row[k] for k in ("file_id", "size", "filename", "content_type", "uploaded_at")}

    async def get(self, user_id: str, file_id: str) -> tuple[bytes, dict]:
        async with self._downloads:
            return await asyncio.to_thread(self._get, user_id, file_id)

    def _get(self, user_id: str, file_id: str) -> tuple[bytes, dict]:
        row = self._lookup(user_id, file_id)
        if self.objects and "bucket" in row:
            if not 0 < row["size"] <= MAX_FILE_BYTES:
                raise ImageStorageError("invalid_image_size")
            data = self.objects.get(self._key(user_id, file_id), row["size"])
            if len(data) != row["size"] or sha256(data).hexdigest() != row["digest"]:
                raise ImageStorageError("image_integrity_error")
        else:
            data = _local_path(user_id, file_id, self.tenant).read_bytes()
        return data, {
            k: row[k] for k in ("file_id", "size", "filename", "content_type", "uploaded_at")
        }

    async def collect(self, stop: asyncio.Event | None = None) -> None:
        """只删除本应用登记且已无引用的对象。删除失败保留记录，后续重试。"""
        if self.catalog and self.objects:
            for row in await asyncio.to_thread(self.catalog.unreferenced):
                if stop and stop.is_set():
                    break
                try:
                    key = self._key(row["user_id"], row["file_id"])
                    await asyncio.to_thread(self.objects.delete, key)
                    await asyncio.to_thread(self.catalog.forget, row["file_id"])
                except ImageStorageError:
                    logger.warning("image_cleanup_deferred", extra={"file_id": row["file_id"]})

    async def run_cleanup(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            try:
                await self.collect(stop)
            except Exception:
                logger.exception("image_cleanup_failed")
            with suppress(TimeoutError):
                await asyncio.wait_for(stop.wait(), timeout=300)


# 保留原本地调用方式，应用服务统一从依赖注入取得 ImageStore。
async def save(user_id: str, filename: str, content_type: str, data: bytes) -> dict:
    return await ImageStore().save(user_id, filename, content_type, data)


async def get(user_id: str, file_id: str) -> tuple[bytes, dict]:
    return await ImageStore().get(user_id, file_id)
