import io
import json
import logging
import re

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from mercury_agent.application.services import ApplicationServices
from mercury_agent.core.config import Settings
from mercury_agent.main import create_app


def sample(kind):
    data = io.BytesIO()
    Image.new("RGB", (4, 4), "blue").save(data, kind)
    return data.getvalue()


def _client(settings: Settings | None = None) -> TestClient:
    services = ApplicationServices(  # type: ignore[arg-type]
        langchain=None,
        agent=None,
    )
    return TestClient(
        create_app(
            settings or Settings(_env_file=None, connector_access_keys={}),
            services_override=services,
        )
    )


@pytest.fixture
def upload_root(tmp_path, monkeypatch):
    from mercury_agent.infra import uploads

    monkeypatch.setattr(uploads, "UPLOAD_ROOT", tmp_path)
    return tmp_path


async def test_save_and_get_preserve_content_and_metadata(upload_root) -> None:
    from mercury_agent.infra import uploads

    content = sample("PNG")
    metadata = await uploads.save("alice", "截图.png", "image/png", content)

    file_id = metadata["file_id"]
    assert re.fullmatch(r"[0-9a-f]{32}\.png", file_id)
    assert metadata == {
        "file_id": file_id,
        "filename": "截图.png",
        "content_type": "image/png",
        "size": len(content),
        "uploaded_at": metadata["uploaded_at"],
    }
    path = upload_root / "alice" / file_id
    assert path.read_bytes() == content
    sidecar = upload_root / "alice" / f"{file_id}.json"
    assert json.loads(sidecar.read_text(encoding="utf-8")) == metadata

    loaded, loaded_metadata = await uploads.get("alice", file_id)
    assert loaded == content
    assert loaded_metadata == metadata


async def test_get_rejects_file_owned_by_another_user(upload_root) -> None:
    from mercury_agent.infra import uploads

    metadata = await uploads.save("owner", "private.webp", "image/webp", sample("WEBP"))

    with pytest.raises(uploads.UploadAccessDeniedError) as caught:
        await uploads.get("other-user", metadata["file_id"])
    assert caught.value.status_code == 403


async def test_get_reports_missing_file_as_not_found(upload_root) -> None:
    from mercury_agent.infra import uploads

    with pytest.raises(uploads.UploadNotFoundError) as caught:
        await uploads.get("alice", f"{'0' * 32}.png")
    assert caught.value.status_code == 404


async def test_save_rejects_user_id_that_escapes_upload_root(upload_root) -> None:
    from mercury_agent.infra import uploads

    with pytest.raises(uploads.UploadValidationError):
        await uploads.save("../outside", "image.png", "image/png", b"png")
    assert not (upload_root / "outside").exists()


@pytest.mark.parametrize("user_id_location", ["query", "form"])
def test_upload_accepts_user_id_from_query_or_form(upload_root, user_id_location: str) -> None:
    content = sample("JPEG")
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
    assert (upload_root / "alice" / payload["file_id"]).read_bytes() == content


def test_upload_rejects_unsupported_mime_without_writing(upload_root) -> None:
    with _client() as client:
        response = client.post(
            "/api/v1/files?user_id=alice",
            files={"file": ("document.pdf", b"pdf-content", "application/pdf")},
        )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "unsupported_file_type"
    assert not list(upload_root.rglob("*"))


def test_oversize_upload_is_limited_and_leaves_no_file(upload_root, caplog) -> None:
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
    assert not list(upload_root.rglob("*"))
    rejection = next(
        record for record in caplog.records if record.getMessage() == "file_upload_rejected"
    )
    assert rejection.user_id == "alice"
    assert rejection.original_filename == "huge.png"
    assert rejection.content_type == "image/png"
    assert rejection.size == len(content)
    assert content.decode() not in caplog.text


def test_upload_rejects_user_that_does_not_match_authenticated_actor(
    upload_root,
) -> None:
    settings = Settings(_env_file=None, connector_access_keys={"alice": "0123456789abcdef"})

    with _client(settings) as client:
        response = client.post(
            "/api/v1/files?user_id=bob",
            headers={"Authorization": "Bearer 0123456789abcdef"},
            files={"file": ("image.png", b"png", "image/png")},
        )

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "identity_mismatch"
    assert not list(upload_root.rglob("*"))
