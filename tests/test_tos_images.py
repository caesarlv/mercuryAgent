"""在隔离的 SQLite 和内存对象存储上验证上传、回显和删除。"""

import io
import sqlite3
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from mercury_agent.application.local_data import LocalDataService
from mercury_agent.application.services import ApplicationServices
from mercury_agent.core.config import Settings
from mercury_agent.core.errors import (
    ConfigurationError,
    ImageStorageError,
    UploadAccessDeniedError,
    UploadNotFoundError,
)
from mercury_agent.infra import uploads
from mercury_agent.infra.image_objects import TosImageObjects, image_key
from mercury_agent.main import create_app


class Objects:
    def __init__(self):
        self.data = {}
        self.reads = 0

    def put(self, key, data, content_type):
        assert content_type == "image/png"
        assert "local-user" not in key and "private" not in key
        self.data[key] = data

    def get(self, key, size):
        self.reads += 1
        return self.data[key][:size]

    def delete(self, key):
        self.data.pop(key, None)


@pytest.fixture
async def cloud(tmp_path, monkeypatch):
    monkeypatch.setattr(uploads, "UPLOAD_ROOT", tmp_path / "uploads")
    db = tmp_path / "test.sqlite3"
    records = LocalDataService(db)
    await records.initialize()
    await records.ensure_user("bob", "Bob")
    objects = Objects()
    images = uploads.ImageStore(records.images("user-file"), objects)
    out = io.BytesIO()
    Image.new("RGB", (3, 3), "green").save(out, "PNG")
    return db, records, images, objects, out.getvalue()


async def test_cloud_private_read_and_no_local_copy(cloud):
    db, records, images, objects, png = cloud
    settings = Settings(
        _env_file=None,
        connector_access_keys={"local-user": "1234567890abcdef", "bob": "abcdef1234567890"},
    )
    services = ApplicationServices(langchain=None, agent=None, records=records, images=images)
    api = create_app(settings, services_override=services)
    with TestClient(api) as client:
        client.headers["Authorization"] = "Bearer 1234567890abcdef"
        upload = client.post("/api/v1/files", files={"file": ("private.png", png, "image/png")})
        assert upload.status_code == 200
        meta = upload.json()
        assert set(meta) == {"file_id", "filename", "content_type", "size"}
        file_id = meta["file_id"]
        assert list(objects.data) == [image_key("local-user", file_id)]
        url = f"/api/v1/files/{file_id}"
        client.headers["Authorization"] = "Bearer abcdef1234567890"
        assert client.get(url).status_code == 403
        assert client.get(url + "?user_id=bob").status_code == 403
        assert objects.reads == 0
        client.headers["Authorization"] = "Bearer 1234567890abcdef"
        assert client.get(url, headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
        res = client.get(url)
        assert res.status_code == 200 and res.content == png
        assert res.headers["cache-control"] == "private, no-store"
        assert not uploads.UPLOAD_ROOT.exists()
        assert png not in db.read_bytes()
        objects.data[next(iter(objects.data))] = b"unexpected"
        assert client.get(url).json()["error"]["code"] == "image_integrity_error"
        assert objects.reads == 2


@pytest.mark.parametrize("delete", ["message", "conversation", "account"])
async def test_cleanup_retains_shared_object_until_last_reference(cloud, delete):
    db, records, images, objects, png = cloud
    meta = await images.save("local-user", "private.png", "image/png", png)
    fid = meta["file_id"]

    async def link(mid, user="local-user"):
        return await records.get_or_create_for_chat(
            user_id=user,
            conversation_id=None,
            message="describe",
            agent_name="demo",
            attachments=[meta],
            message_id=mid,
        )

    with pytest.raises(UploadAccessDeniedError):
        await link("unauthorized", "bob")
    await link("a")
    thread = await link("b")
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE chat_images SET uploaded_at='2000-01-01'")
    await records.delete_message("a", user_id="local-user")
    await images.collect()
    assert (await images.get("local-user", fid))[0] == png
    if delete == "message":
        await records.delete_message("b", user_id="local-user")
    elif delete == "conversation":
        await records.delete_conversation(thread, user_id="local-user")
    else:
        await records.delete_user("local-user")
    with pytest.raises(UploadNotFoundError):
        await images.get("local-user", fid)
    if delete != "account":
        with pytest.raises(UploadNotFoundError):
            await link("stale")
    await images.collect()
    assert not objects.data


async def test_cleanup_unsent_upload_and_retries_failed_delete(cloud, monkeypatch):
    db, _, images, objects, png = cloud
    await images.save("local-user", "private.png", "image/png", png)
    await images.collect()
    assert objects.data
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE chat_images SET uploaded_at='2000-01-01'")
    with monkeypatch.context() as patch:
        patch.setattr(objects, "delete", Mock(side_effect=ImageStorageError()))
        await images.collect()
        assert objects.data
    await images.collect()
    assert not objects.data


async def test_upload_timeout_never_writes_to_local_directory(cloud, monkeypatch):
    db, _, images, objects, png = cloud
    put = objects.put

    def timeout(*args):
        put(*args)
        raise ImageStorageError

    monkeypatch.setattr(objects, "put", timeout)
    with pytest.raises(ImageStorageError):
        await images.save("local-user", "private.png", "image/png", png)
    assert not uploads.UPLOAD_ROOT.exists()
    with sqlite3.connect(db) as conn:
        fid, state = conn.execute("SELECT file_id,state FROM chat_images").fetchone()
        assert state == "pending"
        conn.execute("UPDATE chat_images SET uploaded_at='2000-01-01'")
    with pytest.raises(UploadNotFoundError):
        await images.get("local-user", fid)
    await images.collect()
    assert not objects.data


async def test_reject_forged_mime_and_bad_credentials(cloud):
    _, _, images, objects, png = cloud
    for kind, data in [("image/png", b""), ("image/png", b"text"), ("image/jpeg", png)]:
        with pytest.raises(uploads.UploadValidationError):
            await images.save("local-user", "private.png", kind, data)
    assert not objects.data
    with pytest.raises(ConfigurationError):
        TosImageObjects(Settings(_env_file=None, tos_access_key=None, tos_secret_key=None))
