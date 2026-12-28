"""Tenant-local credentials and roles. User records returned by business APIs never carry hashes."""

from __future__ import annotations

import re
import secrets
import sqlite3
from datetime import UTC, datetime
from uuid import uuid4

from cryptography.exceptions import InvalidKey
from cryptography.hazmat.primitives.kdf.argon2 import Argon2id

from mercury_agent.connectors.credentials import CredentialError
from mercury_agent.core.errors import ResourceConflictError

USERNAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{2,31}")
# Existing identities keep their deployment-managed lifecycle. New registrations are independent.
SCHEMA = (
    """CREATE TABLE IF NOT EXISTS user_accounts (
        user_id VARCHAR(128) PRIMARY KEY,
        password_hash VARCHAR(255),
        provisioned INTEGER NOT NULL DEFAULT 0,
        enabled INTEGER NOT NULL DEFAULT 1,
        FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
    )""",
    """CREATE TABLE IF NOT EXISTS user_roles (
        user_id VARCHAR(128) NOT NULL, role VARCHAR(32) NOT NULL,
        PRIMARY KEY(user_id,role),
        FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
    )""",
    """CREATE TABLE IF NOT EXISTS registration_reviews (
        user_id VARCHAR(128) PRIMARY KEY,
        status VARCHAR(16) NOT NULL CHECK (status IN ('pending','approved','rejected')),
        submitted_at VARCHAR(40) NOT NULL, reviewed_at VARCHAR(40),
        reviewer_tenant VARCHAR(40), reviewer_id VARCHAR(128),
        FOREIGN KEY(user_id) REFERENCES user_accounts(user_id) ON DELETE CASCADE
    )""",
)
# Only new registrations have a review row. Existing members retain their prior access.
ACCOUNT_SOURCE = """
    FROM user_accounts a
    LEFT JOIN registration_reviews rr ON rr.user_id=a.user_id
"""
ACTIVE = "a.enabled=1 AND COALESCE(rr.status,'approved')='approved'"
MEMBER_FIELDS = f"""
    u.username, a.provisioned, ({ACTIVE}) AS enabled,
    COALESCE(rr.status,'approved') AS registration_status,
    CASE WHEN EXISTS(SELECT 1 FROM user_roles r WHERE r.user_id=u.id
                     AND r.role='super_admin') THEN 'super_admin'
         WHEN EXISTS(SELECT 1 FROM user_roles r WHERE r.user_id=u.id
                     AND r.role='admin') THEN 'admin' ELSE 'user' END AS role
"""
ACCOUNT = f"""
    SELECT u.id AS user_id, a.password_hash, {MEMBER_FIELDS}
    {ACCOUNT_SOURCE} JOIN users u ON u.id=a.user_id
"""
REVIEW_TRANSITIONS = {
    "approve": ("pending", "approved"),
    "reject": ("pending", "rejected"),
    "reopen": ("rejected", "pending"),
}


def valid_password(password: str) -> bool:
    return 8 <= len(password) <= 128 and bool(password.strip())


def hash_password(password: str) -> str:
    if not valid_password(password):
        raise ValueError("密码需为 8–128 个字符，不能全为空格。")
    kdf = Argon2id(
        salt=secrets.token_bytes(16), length=32, iterations=2, lanes=1, memory_cost=19456
    )
    return kdf.derive_phc_encoded(password.encode("utf-8"))


def check_password(password: str, encoded: str | None) -> bool:
    if not encoded:
        # Make an unknown account do comparable work without storing a fallback password.
        hash_password(secrets.token_urlsafe(24))
        return False
    try:
        Argon2id.verify_phc_encoded(password.encode("utf-8"), encoded)
    except (InvalidKey, ValueError):
        return False
    return True


class AccountStore:
    def __init__(self, connection):
        self.connection = connection

    def provision(self, members, admins):
        """Import configured API identities once. Startup must never undo a DBA's revocation."""
        with self.connection() as db:
            for user in members:
                if not db.execute("SELECT 1 FROM users WHERE id=?", (user,)).fetchone():
                    continue
                created = db.execute(
                    "INSERT OR IGNORE INTO user_accounts(user_id,provisioned) VALUES(?,1)",
                    (user,),
                )
                if created.rowcount and user in admins:
                    db.execute(
                        "INSERT OR IGNORE INTO user_roles(user_id,role) VALUES(?,'admin')", (user,)
                    )

    def by_username(self, username: str):
        with self.connection() as db:
            return db.execute(ACCOUNT + "WHERE u.username=?", (username,)).fetchone()

    def by_id(self, user_id: str):
        with self.connection() as db:
            return db.execute(ACCOUNT + "WHERE u.id=?", (user_id,)).fetchone()

    def register(self, username: str, password: str):
        if not USERNAME.fullmatch(username):
            raise ValueError("用户名格式错误。")
        encoded = hash_password(password)
        uid = str(uuid4())
        stamp = datetime.now(UTC).isoformat(timespec="milliseconds")
        try:
            with self.connection() as db:
                db.execute(
                    """INSERT INTO users (id,username,display_name,created_at,updated_at)
                       VALUES (?,?,?,?,?)""",
                    (uid, username, username, stamp, stamp),
                )
                db.execute(
                    "INSERT INTO user_accounts(user_id,password_hash,enabled) VALUES(?,?,0)",
                    (uid, encoded),
                )
                db.execute(
                    """INSERT INTO registration_reviews(user_id,status,submitted_at)
                       VALUES(?,'pending',?)""",
                    (uid, stamp),
                )
                return db.execute(ACCOUNT + "WHERE u.id=?", (uid,)).fetchone()
        except sqlite3.IntegrityError as exc:
            raise ResourceConflictError("username_already_exists") from exc

    def replace_password(self, account, password: str):
        """Compare and update atomically so concurrent changes cannot overwrite a newer password."""
        encoded = hash_password(password)
        user = account["user_id"]
        previous = account["password_hash"]
        with self.connection() as db:
            changed = db.execute(
                """UPDATE user_accounts SET password_hash=? WHERE user_id=?
                   AND (password_hash=? OR (password_hash IS NULL AND ? IS NULL))""",
                (encoded, user, previous, previous),
            )
            if not changed.rowcount:
                return None
            db.execute("DELETE FROM web_sessions WHERE user_id=?", (user,))
            return db.execute(ACCOUNT + "WHERE u.id=?", (user,)).fetchone()

    def pending_count(self) -> int:
        with self.connection() as db:
            return db.execute(
                "SELECT COUNT(*) FROM registration_reviews WHERE status='pending'"
            ).fetchone()[0]

    def members(self, keys):
        with self.connection() as db:
            rows = db.execute(
                f"""SELECT u.id,u.display_name,rr.submitted_at,rr.reviewed_at,{MEMBER_FIELDS}
                    {ACCOUNT_SOURCE} JOIN users u ON u.id=a.user_id ORDER BY u.username"""
            )
            return [
                dict(
                    id=r["id"],
                    username=r["username"],
                    display_name=r["display_name"],
                    role=r["role"],
                    enabled=bool(r["enabled"]),
                    registration_status=r["registration_status"],
                    submitted_at=r["submitted_at"],
                    reviewed_at=r["reviewed_at"],
                )
                for r in rows
                if not r["provisioned"] or r["id"] in keys
            ]

    def suspend_workspace(self):
        with self.connection() as db:
            if db.execute("SELECT 1 FROM user_roles WHERE role='super_admin' LIMIT 1").fetchone():
                raise CredentialError(409, "protected", "请先在数据库中转移该工作区的超级管理员。")
            db.execute("DELETE FROM web_sessions")

    @staticmethod
    def _review(db, row, decision, reviewer):
        if not reviewer or not reviewer[1] or decision not in REVIEW_TRANSITIONS:
            raise CredentialError(422, "invalid_review", "缺少有效的审核人或审核操作。")
        if row["role"] != "user" or row["provisioned"]:
            raise CredentialError(409, "not_applicant", "此账号没有可审核的注册申请。")
        before, after = REVIEW_TRANSITIONS[decision]
        # Check the expected state in the write itself, including for concurrent reviewers.
        updated = db.execute(
            """UPDATE registration_reviews
               SET status=?, reviewed_at=?, reviewer_tenant=?, reviewer_id=?
               WHERE user_id=? AND status=?""",
            (
                after,
                datetime.now(UTC).isoformat(timespec="milliseconds"),
                *reviewer,
                row["user_id"],
                before,
            ),
        )
        if not updated.rowcount:
            raise CredentialError(409, "review_changed", "申请状态已变更，请刷新后查看。")
        db.execute(
            "UPDATE user_accounts SET enabled=? WHERE user_id=?",
            (int(after == "approved"), row["user_id"]),
        )
        db.execute("DELETE FROM web_sessions WHERE user_id=?", (row["user_id"],))

    def update_member(self, user_id, keys, changes, *, reviewer: tuple[str, str] | None = None):
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(ACCOUNT + "WHERE u.id=?", (user_id,)).fetchone()
            if not row or (row["provisioned"] and user_id not in keys):
                raise CredentialError(404, "unknown_member", "此工作区无该成员。")
            if row["role"] == "super_admin":
                raise CredentialError(403, "protected", "超级管理员只能由数据库维护。")
            if "review" in changes:
                return self._review(db, row, changes["review"], reviewer)
            if row["registration_status"] != "approved":
                raise CredentialError(409, "review_required", "请先完成注册审核，再管理此成员。")
            if "role" in changes:
                if not row["enabled"] and changes["role"] == "admin":
                    raise CredentialError(409, "disabled", "请先恢复该账号。")
                if changes["role"] == "admin":
                    db.execute(
                        "INSERT OR IGNORE INTO user_roles(user_id,role) VALUES(?,'admin')",
                        (user_id,),
                    )
                else:
                    db.execute(
                        "DELETE FROM user_roles WHERE user_id=? AND role='admin'", (user_id,)
                    )
            else:
                if row["role"] != "user":
                    raise CredentialError(403, "protected", "只能停用或恢复普通成员。")
                db.execute(
                    "UPDATE user_accounts SET enabled=? WHERE user_id=?",
                    (int(changes["enabled"]), user_id),
                )
                if not changes["enabled"]:
                    db.execute("DELETE FROM web_sessions WHERE user_id=?", (user_id,))
