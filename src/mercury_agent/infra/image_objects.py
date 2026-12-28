"""私有图片对象的 TOS 适配器。所有 I/O 均由 ImageStore 在线程池执行。"""

import logging
from hashlib import sha256

from mercury_agent.core.config import Settings
from mercury_agent.core.errors import ConfigurationError, ImageStorageError, UploadNotFoundError

logger = logging.getLogger(__name__)


def image_key(user_id: str, file_id: str) -> str:
    """对象名不携带原始文件名、用户名或用户提交的路径。"""
    owner = sha256(user_id.encode()).hexdigest()
    return f"mercury/chat-images/{owner}/{file_id}"


class TosImageObjects:
    def __init__(self, settings: Settings):
        import tos

        ak, sk = settings.tos_access_key, settings.tos_secret_key
        self.bucket = settings.tos_upload_bucket
        if not (ak and sk and self.bucket and settings.tos_endpoint.startswith("https://")):
            raise ConfigurationError("tos_image_config_missing")
        self._client = tos.TosClientV2(
            ak.get_secret_value(),
            sk.get_secret_value(),
            settings.tos_endpoint,
            settings.tos_region,
            max_retry_count=1,
            connection_time=5,
            request_timeout=20,
            socket_timeout=20,
            max_connections=8,
            dns_cache_time=0,
        )

    def close(self) -> None:
        self._client.close()

    def put(self, key: str, data: bytes, content_type: str) -> None:
        from tos.enum import ACLType

        try:
            self._client.put_object(
                self.bucket,
                key,
                content=data,
                content_type=content_type,
                acl=ACLType.ACL_Private,
                cache_control="private, no-store",
                forbid_overwrite=True,
            )
        except Exception as exc:
            raise _error("upload", exc) from None

    def get(self, key: str, size: int) -> bytes:
        try:
            # 即使对象被外部替换，也不能下载一个比元数据更大的文件。
            obj = self._client.get_object(self.bucket, key, range_start=0, range_end=size - 1)
            return obj.read()
        except Exception as exc:
            if getattr(exc, "status_code", None) == 404:
                raise UploadNotFoundError from None
            raise _error("download", exc) from None

    def delete(self, key: str) -> None:
        try:
            self._client.delete_object(self.bucket, key)
        except Exception as exc:
            if getattr(exc, "status_code", None) != 404:
                raise _error("delete", exc) from None


def _error(operation: str, exc: Exception) -> ImageStorageError:
    # 不记录请求头、签名 URL、原始上游报文或图片正文。
    logger.warning(
        "tos_image_operation_failed",
        extra={
            "operation": operation,
            "http_status": getattr(exc, "status_code", None),
            "error_type": type(exc).__name__,
        },
    )
    return ImageStorageError(f"tos_image_{operation}_failed")
