"""用业务库管理云端图片归属和引用。删除消息和登记待回收对象共用同一事务。"""

import sqlite3
from datetime import UTC, datetime, timedelta

from mercury_agent.core.errors import UploadAccessDeniedError, UploadNotFoundError

SCHEMA = """
CREATE TABLE IF NOT EXISTS chat_images (
    file_id TEXT PRIMARY KEY, user_id TEXT NOT NULL, filename TEXT NOT NULL,
    content_type TEXT NOT NULL, size INTEGER NOT NULL, uploaded_at TEXT NOT NULL,
    bucket TEXT NOT NULL, digest TEXT NOT NULL,
    state TEXT NOT NULL CHECK(state IN ('pending','ready','deleting'))
);
CREATE INDEX IF NOT EXISTS ix_chat_images_cleanup ON chat_images(bucket,state,uploaded_at);
CREATE TABLE IF NOT EXISTS chat_image_links (
    message_id TEXT NOT NULL REFERENCES conversation_messages(id) ON DELETE CASCADE,
    file_id TEXT NOT NULL REFERENCES chat_images(file_id),
    PRIMARY KEY(message_id,file_id)
);
CREATE INDEX IF NOT EXISTS ix_image_links_file ON chat_image_links(file_id);
CREATE TRIGGER IF NOT EXISTS last_chat_image_link_removed
AFTER DELETE ON chat_image_links
WHEN NOT EXISTS (SELECT 1 FROM chat_image_links WHERE file_id=OLD.file_id)
BEGIN
    UPDATE chat_images SET state='deleting' WHERE file_id=OLD.file_id;
END;
CREATE TRIGGER IF NOT EXISTS chat_image_user_deleted
AFTER DELETE ON users
BEGIN
    UPDATE chat_images SET state='deleting' WHERE user_id=OLD.id;
END;
"""


def link_images(db: sqlite3.Connection, message_id: str, user_id: str, attachments: list) -> None:
    """在消息事务内再次检查归属，避免回收与新引用竞争。旧的本地文件没有云端记录。"""
    for item in attachments:
        file_id = item["file_id"]
        row = db.execute(
            "SELECT user_id,state FROM chat_images WHERE file_id=?", (file_id,)
        ).fetchone()
        if row is None:
            continue
        if row["user_id"] != user_id:
            raise UploadAccessDeniedError
        if row["state"] != "ready":
            raise UploadNotFoundError
        db.execute("INSERT OR IGNORE INTO chat_image_links VALUES (?,?)", (message_id, file_id))


class ImageCatalog:
    """小事务在本地完成。任何远程请求都在 SQLite 事务外执行。"""

    def __init__(self, connection, bucket: str):
        self._connection = connection
        self.bucket = bucket

    def reserve(self, user_id: str, meta: dict, digest: str) -> None:
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            if not db.execute("SELECT 1 FROM users WHERE id=?", (user_id,)).fetchone():
                raise UploadNotFoundError
            db.execute(
                """INSERT INTO chat_images
                   (file_id,user_id,filename,content_type,size,uploaded_at,bucket,digest,state)
                   VALUES (:file_id,:user_id,:filename,:content_type,:size,:uploaded_at,
                           :bucket,:digest,'pending')""",
                {**meta, "user_id": user_id, "bucket": self.bucket, "digest": digest},
            )

    def ready(self, file_id: str) -> None:
        with self._connection() as db:
            result = db.execute(
                "UPDATE chat_images SET state='ready' WHERE file_id=? AND state='pending'",
                (file_id,),
            )
            if result.rowcount != 1:
                raise UploadNotFoundError

    def lookup(self, user_id: str, file_id: str) -> dict | None:
        with self._connection() as db:
            row = db.execute("SELECT * FROM chat_images WHERE file_id=?", (file_id,)).fetchone()
        if row is None:
            return None
        if row["state"] != "ready" or row["bucket"] != self.bucket:
            raise UploadNotFoundError
        if row["user_id"] != user_id:
            raise UploadAccessDeniedError
        return dict(row)

    def unreferenced(self) -> list[dict]:
        # 上传后没有发消息，或中途崩溃的预留记录，给 24 小时重试期。
        cutoff = (datetime.now(UTC) - timedelta(days=1)).isoformat()
        with self._connection() as db:
            db.execute(
                """UPDATE chat_images SET state='deleting'
                   WHERE bucket=? AND state IN ('pending','ready') AND uploaded_at < ?
                   AND NOT EXISTS (SELECT 1 FROM chat_image_links l
                                   WHERE l.file_id=chat_images.file_id)""",
                (self.bucket, cutoff),
            )
            return [
                dict(row)
                for row in db.execute(
                    """SELECT user_id,file_id FROM chat_images
                   WHERE bucket=? AND state='deleting' ORDER BY uploaded_at LIMIT 100""",
                    (self.bucket,),
                )
            ]

    def forget(self, file_id: str) -> None:
        with self._connection() as db:
            db.execute("DELETE FROM chat_images WHERE file_id=? AND state!='ready'", (file_id,))
