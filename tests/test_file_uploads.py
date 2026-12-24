import json
import logging
import re

import pytest
from fastapi.testclient import TestClient

from mercury_agent.application.services import ApplicationServices
from mercury_agent.core.config import Settings
from mercury_agent.main import create_app


class FakeTosStorage:
    """内存对象存储替身，接口对齐 TosSkillStorage 中上传域用到的子集。"""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def upload(self, object_key: str, content: bytes) -> None:
        self.objects[object_key] = bytes(content)

    def download(self, object_key: str) -> bytes:
        if object_key not in self.objects:
            raise KeyError(object_key)
        return self.objects[object_key]

    def delete(self, object_key: str) -> None:
        self.objects.pop(object_key, None)

    def exists_prefix(self, prefix: str) -> bool:
        return any(key.startswith(prefix) for key in self.objects)


@pytest.fixture
def fake_storage(monkeypatch):
    from mercury_agent.infra import uploads

    storage = FakeTosStorage()
    monkeypatch.setattr(uploads, "_storage_client", lambda: storage)
    return storage


def _client(settings: Settings | None = None) -> TestClient:
    services = ApplicationServices(  # type: ignore[arg-type]
        langchain=None,
        agent=None,
    )
    return TestClient(
        create_app(
            settings or Settings(connector_access_keys={}),
            services_override=services,
        )
    )


def test_save_and_get_preserve_content_and_metadata(fake_storage) -> None:
    from mercury_agent.infra import uploads

    content = b"\x89PNG\r\n\x1a\nimage-content"
    metadata = uploads.save("alice", "截图.png", "image/png", content)

    file_id = metadata["file_id"]
    assert re.fullmatch(r"[0-9a-f]{32}\.png", file_id)
    assert metadata == {
        "file_id": file_id,
        "filename": "截图.png",
        "content_type": "image/png",
        "size": len(content),
        "uploaded_at": metadata["uploaded_at"],
    }
    assert fake_storage[f"alice/{file_id}"] == content
    assert json.loads(fake_storage[f"alice/{file_id}.json"]) == metadata

    loaded, loaded_metadata = uploads.get("alice", file_id)
    assert loaded == content
    assert loaded_metadata == metadata


def test_get_rejects_file_owned_by_another_user(fake_storage) -> None:
    from mercury_agent.infra import uploads

    metadata = uploads.save("owner", "private.webp", "image/webp", b"webp")

    with pytest.raises(uploads.UploadAccessDeniedError) as caught:
        uploads.get("other-user", metadata["file_id"])
    assert caught.value.status_code == 403


def test_get_reports_missing_file_as_not_found(fake_storage) -> None:
    from mercury_agent.infra import uploads

    with pytest.raises(uploads.UploadNotFoundError) as caught:
        uploads.get("alice", f"{'0' * 32}.png")
    assert caught.value.status_code == 404


def test_save_rejects_user_id_that_escapes_upload_root(fake_storage) -> None:
    from mercury_agent.infra import uploads

    with pytest.raises(uploads.UploadValidationError):
        uploads.save("../outside", "image.png", "image/png", b"png")
    assert fake_storage.objects == {}


@pytest.mark.parametrize("user_id_location", ["query", "form"])
def test_upload_accepts_user_id_from_query_or_form(
    fake_storage, user_id_location: str
) -> None:
    from mercury_agent.infra import uploads

    content = b"jpeg-content"
    url = "/api/v1/files"
    data = None
    if user_id_location == "query":
        url += "?user_id=alice"
    else:
        data = {"user_id": "alice"}

    with _client() as client:
        response = client.post(
            url,
            data=data,
            files={"file": ("photo.jpg", content, "image/jpeg")},
        )

    assert response.status_code == 200
    payload = response.json()
    assert set(payload) == {"file_id", "filename", "content_type", "size"}
    assert re.fullmatch(r"[0-9a-f]{32}\.jpg", payload["file_id"])
    assert payload["filename"] == "photo.jpg"
    assert payload["content_type"] == "image/jpeg"
    assert payload["size"] == len(content)
    assert uploads.MAX_FILE_BYTES > 0
    assert any(
        key.startswith("alice/") and not key.endswith(".json")
        for key in fake_storage.objects
    )


def test_upload_rejects_unsupported_mime_without_writing(fake_storage) -> None:
    with _client() as client:
        response = client.post(
            "/api/v1/files?user_id=alice",
            files={"file": ("document.pdf", b"pdf-content", "application/pdf")},
        )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "unsupported_file_type"
    assert fake_storage.objects == {}


def test_oversize_upload_is_limited_and_leaves_no_file(
    fake_storage, caplog
) -> None:
    from mercury_agent.infra import uploads

    content = b"x" * (uploads.MAX_FILE_BYTES + 1)
    caplog.set_level(logging.INFO, logger="mercury_agent")

    with _client() as client:
        response = client.post(
            "/api/v1/files?user_id=alice",
            files={"file": ("huge.png", content, "image/png")},
        )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "file_too_large"
    assert fake_storage.objects == {}
    rejection = next(
        record for record in caplog.records if record.getMessage() == "file_upload_rejected"
    )
    assert rejection.user_id == "alice"
    assert rejection.original_filename == "huge.png"
    assert rejection.content_type == "image/png"
    assert rejection.size == len(content)
    assert content.decode() not in caplog.text


def test_upload_rejects_user_that_does_not_match_authenticated_actor(
    fake_storage,
) -> None:
    settings = Settings(connector_access_keys={"alice": "0123456789abcdef"})

    with _client(settings) as client:
        response = client.post(
            "/api/v1/files?user_id=bob",
            headers={"Authorization": "Bearer 0123456789abcdef"},
            files={"file": ("image.png", b"png", "image/png")},
        )

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "identity_mismatch"
    assert fake_storage.objects == {}
