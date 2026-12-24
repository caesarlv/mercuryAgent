"""火山引擎 TOS 对象存储适配器。"""

from __future__ import annotations

import asyncio

from pydantic import SecretStr

from mercury_agent.core.errors import ConfigurationError, SkillStorageError


class TosSkillStorage:
    """只负责 Skill 对象的读写；业务元数据仍保存在 SQLite。"""

    def __init__(
        self,
        *,
        access_key: SecretStr | None,
        secret_key: SecretStr | None,
        endpoint: str,
        region: str,
        bucket: str,
    ) -> None:
        self._access_key = access_key.get_secret_value() if access_key else ""
        self._secret_key = secret_key.get_secret_value() if secret_key else ""
        self._endpoint = endpoint
        self._region = region
        self._bucket = bucket

    @property
    def configured(self) -> bool:
        return bool(self._access_key and self._secret_key)

    def _client(self):
        if not self.configured:
            raise ConfigurationError("tos_credentials_missing")
        try:
            import tos
        except ImportError as exc:
            raise ConfigurationError("tos_sdk_not_installed") from exc
        return tos.TosClientV2(
            self._access_key,
            self._secret_key,
            self._endpoint,
            self._region,
        )

    def exists_prefix(self, prefix: str) -> bool:
        """判断 bucket 中任意前缀路径下是否存在匹配对象，用于附件的 403/404 区分。"""
        try:
            response = self._client().list_objects(self._bucket, prefix=prefix)
        except Exception as exc:
            raise SkillStorageError("tos_list_failed") from exc
        return bool(getattr(response, "contents", None))

    async def upload(self, object_key: str, content: bytes) -> None:
        await asyncio.to_thread(self._upload, object_key, content)

    def _upload(self, object_key: str, content: bytes) -> None:
        try:
            response = self._client().put_object(
                self._bucket,
                object_key,
                content=content,
            )
            if getattr(response, "status_code", 200) >= 300:
                raise SkillStorageError("tos_upload_failed")
        except (ConfigurationError, SkillStorageError):
            raise
        except Exception as exc:
            raise SkillStorageError("tos_upload_failed") from exc

    async def download(self, object_key: str) -> bytes:
        return await asyncio.to_thread(self._download, object_key)

    def _download(self, object_key: str) -> bytes:
        try:
            response = self._client().get_object(self._bucket, object_key)
            if getattr(response, "status_code", 200) >= 300:
                raise SkillStorageError("tos_download_failed")
            body = getattr(response, "body", response)
            data = body.read()
            return data.encode("utf-8") if isinstance(data, str) else bytes(data)
        except (ConfigurationError, SkillStorageError):
            raise
        except Exception as exc:
            raise SkillStorageError("tos_download_failed") from exc

    async def delete(self, object_key: str) -> None:
        await asyncio.to_thread(self._delete, object_key)

    def _delete(self, object_key: str) -> None:
        try:
            self._client().delete_object(self._bucket, object_key)
        except ConfigurationError:
            raise
        except Exception as exc:
            raise SkillStorageError("tos_delete_failed") from exc
