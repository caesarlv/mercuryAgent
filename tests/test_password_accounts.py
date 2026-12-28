"""浏览器注册、密码会话、工作区隔离和数据库角色的回归测试。"""

import sqlite3
from contextlib import closing

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from test_tenant_workspaces import auth, workspace
from test_web_sessions import ACCOUNT, HEADER, LOCAL, RESTORE, SESSION

from mercury_agent.core.config import Settings
from mercury_agent.main import create_app
from mercury_agent.tenancy import Tenant, tenant_settings

REGISTER = SESSION + "/register"
PASSWORD = SESSION + "/password"
DIRECTORY = SESSION + "/workspaces"
MANAGEMENT = "/api/v1/management"
TENANTS = MANAGEMENT + "/tenants"
CREDENTIALS = {"tenant": "a", "username": "alice", "password": "test-pass-01"}


@pytest.fixture
def browser(tmp_path):
    with TestClient(create_app(workspace(tmp_path)), base_url=LOCAL) as client:
        yield client


def database(tmp_path):
    settings = workspace(tmp_path)
    child = tenant_settings(settings, Tenant.model_validate(settings.tenants[0]))
    return closing(sqlite3.connect(child.sqlite_db_path))


def apply_for_account(client, **changes):
    body = {**CREDENTIALS, **changes}
    before = dict(client.cookies)
    response = client.post(REGISTER, headers=RESTORE, json=body)
    assert response.status_code == 202, response.text
    assert "no-store" in response.headers["cache-control"]
    assert "set-cookie" not in response.headers and dict(client.cookies) == before
    assert body["password"] not in response.text
    data = response.json()
    assert set(data) == {"status", "tenant", "tenant_name", "username"}
    assert data["status"] == "pending" and data["tenant"] == body["tenant"]
    assert data["username"] == body["username"]
    return body


def login_password(client, body):
    response = client.post(SESSION, headers=RESTORE, json=body)
    assert response.status_code == 200, response.text
    assert "no-store" in response.headers["cache-control"]
    assert body["password"] not in response.text
    info = response.json()
    assert info["role"] == "user" and info["actor"]
    assert info["username"] == body["username"] and info["tenant"] == body["tenant"]
    assert client.get(SESSION, headers=RESTORE).json() == info
    return info, {HEADER: info["session_id"]}


def register(client, **changes):
    """创建并审批测试成员。未通过审核时没有可用于业务请求的会话。"""
    body = apply_for_account(client, **changes)
    tenant = body["tenant"] or "default"
    admin = auth(body["tenant"] or "a")
    path = f"{TENANTS}/{tenant}/members"
    result = client.get(path, headers=admin)
    assert result.status_code == 200, result.text
    (member,) = [m for m in result.json()["members"] if m["username"] == body["username"]]
    assert member["registration_status"] == "pending" and not member["enabled"]
    response = client.patch(path + "/" + member["id"], headers=admin, json={"review": "approve"})
    assert response.status_code == 200, response.text
    return login_password(client, body)


def test_registration_requires_admin_approval_and_manual_login(browser, tmp_path):
    body = apply_for_account(browser)
    request = browser.post(SESSION, headers=RESTORE, json=body)
    assert request.status_code == 403
    assert request.json()["error"]["code"] == "registration_pending"
    assert "set-cookie" not in request.headers
    assert browser.get(SESSION, headers=RESTORE).status_code == 401
    assert browser.get("/api/v1/agents").status_code == 401
    assert browser.post(REGISTER, headers=RESTORE, json=body).status_code == 409
    wrong = {**body, "password": "different-password"}
    assert browser.post(SESSION, headers=RESTORE, json=wrong).status_code == 401
    with database(tmp_path) as db:
        (uid,) = db.execute("SELECT id FROM users WHERE username=?", (body["username"],)).fetchone()
        assert not db.execute("SELECT 1 FROM web_sessions WHERE user_id=?", (uid,)).fetchone()
    users = browser.get("/api/v1/users", headers=auth("a")).json()["users"]
    assert uid not in {u["id"] for u in users}
    target = f"{TENANTS}/a/members/{uid}"
    assert browser.patch(target, headers=auth("a"), json={"review": "approve"}).status_code == 200
    with database(tmp_path) as db:
        assert db.execute(
            "SELECT reviewer_tenant,reviewer_id FROM registration_reviews WHERE user_id=?", (uid,)
        ).fetchone() == ("a", "owner")
    assert browser.get(SESSION, headers=RESTORE).status_code == 401
    info, page = login_password(browser, body)
    assert info["actor"] == uid
    assert browser.get(MANAGEMENT, headers=page).status_code == 403


def test_existing_password_account_keeps_session_and_roles_without_review_record(tmp_path):
    with TestClient(create_app(workspace(tmp_path)), base_url=LOCAL) as client:
        info, page = register(client)
    # 使用旧版账号的数据形态：账号和会话已存在，没有注册审核记录。
    with database(tmp_path) as db:
        db.execute("DELETE FROM registration_reviews WHERE user_id=?", (info["actor"],))
        db.execute("INSERT INTO user_roles VALUES (?, 'super_admin')", (info["actor"],))
        db.commit()
    with TestClient(create_app(workspace(tmp_path)), base_url=LOCAL) as restarted:
        restarted.cookies.update(client.cookies)
        assert restarted.get(MANAGEMENT, headers=page).json()["role"] == "super_admin"
        assert restarted.delete(SESSION, headers=page).status_code == 204
        result = restarted.post(SESSION, headers=RESTORE, json=CREDENTIALS)
        assert result.status_code == 200 and result.json()["role"] == "super_admin"


def test_reviewed_registration_does_not_expose_credentials(browser, tmp_path):
    directory = browser.get(DIRECTORY, headers=RESTORE)
    assert directory.json() == {"workspaces": [{"id": "a", "name": "A"}, {"id": "b", "name": "B"}]}
    info, page = register(browser)
    assert info["tenant_name"] == "A"
    assert browser.get(ACCOUNT, headers=page).json()["actor"] == info["actor"]
    assert browser.get(ACCOUNT + "?user_id=owner", headers=page).status_code == 403
    assert browser.get(ACCOUNT, headers={**page, "X-Tenant-ID": "b"}).status_code == 401

    # 同密码的两名用户必须独立加盐，用户资料和会话 API 都不能返回密码或摘要。
    register(browser, username="alice_2")
    with database(tmp_path) as db:
        hashes = [
            row[0]
            for row in db.execute(
                "SELECT password_hash FROM user_accounts WHERE password_hash IS NOT NULL"
            )
        ]
    assert len(hashes) == 2 and len(set(hashes)) == 2
    for encoded in hashes:
        assert encoded and CREDENTIALS["password"] not in encoded
    profiles = browser.get("/api/v1/users", headers=auth("a"))
    assert profiles.is_success
    assert not any(
        value in profiles.text or value in str(info) for value in [*hashes, CREDENTIALS["password"]]
    )


def test_workspace_conversation_defaults_to_the_only_shared_agent(tmp_path):
    settings = workspace(tmp_path).model_copy(
        update={"volcengine_search_api_key": SecretStr("offline")}
    )
    with TestClient(create_app(settings), base_url=LOCAL) as browser:
        info, page = register(browser)
        result = browser.post(
            "/api/v1/conversations", headers=page, json={"user_id": info["actor"]}
        )
        assert result.status_code == 201, result.text
        assert result.json()["agent_name"] == "web-search-agent"


def test_legacy_accounts_and_case_insensitive_duplicates_cannot_be_claimed(browser):
    info, page = register(browser)
    for name in ("ALICE", "owner", "DEV"):
        body = {**CREDENTIALS, "username": name, "password": "other-test-pass"}
        assert browser.post(REGISTER, headers=RESTORE, json=body).status_code == 409
        assert browser.post(SESSION, headers=RESTORE, json=body).status_code == 401
    assert browser.get(SESSION, headers=RESTORE).json() == info
    assert browser.delete(SESSION, headers=page).status_code == 204
    assert browser.get(ACCOUNT, headers=auth("a")).json()["actor"] == "owner"
    signed_in = browser.post(SESSION, headers=RESTORE, json=CREDENTIALS)
    assert signed_in.status_code == 200 and signed_in.json()["actor"] == info["actor"]


def test_equal_names_in_two_workspaces_have_independent_credentials(browser):
    first, old_page = register(browser)
    body = {**CREDENTIALS, "tenant": "b"}
    assert browser.post(SESSION, headers=RESTORE, json=body).status_code == 401
    second, page = register(browser, tenant="b", password="tenant-b-password")
    assert second["actor"] != first["actor"]
    assert browser.get(ACCOUNT, headers=old_page).status_code == 401
    assert browser.get(ACCOUNT, headers=page).json()["tenant"] == "b"
    assert browser.post(SESSION, headers=RESTORE, json=body).status_code == 401


def test_submitting_an_application_does_not_replace_existing_session(browser):
    info, page = register(browser)
    pending = apply_for_account(browser, tenant="b")
    assert browser.post(SESSION, headers=RESTORE, json=pending).status_code == 403
    assert browser.get(SESSION, headers=RESTORE).json() == info
    assert browser.get(ACCOUNT, headers=page).json()["actor"] == info["actor"]


def test_registration_validation_rejects_privileges_and_malformed_input(browser):
    for fields in (
        {"role": "admin"},
        {"enabled": True},
        {"registration_status": "approved"},
        {"review": "approve"},
        {"user_id": "owner"},
        {"username": "ab"},
        {"username": "-alice"},
        {"username": "a" * 33},
        {"password": "short"},
        {"password": " " * 8},
        {"password": "x" * 129},
    ):
        body = {**CREDENTIALS, **fields}
        response = browser.post(REGISTER, headers=RESTORE, json=body)
        assert response.status_code == 422 and response.json()["error"]["message"]
        assert body["password"] not in response.text
    assert browser.get(SESSION, headers=RESTORE).status_code == 401
    register(browser)


def test_foreign_origin_cannot_create_login_or_change_password(browser):
    foreign = {"Origin": "https://foreign.test"}
    for path in (REGISTER, SESSION):
        response = browser.post(path, headers={**RESTORE, **foreign}, json=CREDENTIALS)
        assert response.status_code == 403
    _, page = register(browser)
    change = {"current_password": CREDENTIALS["password"], "new_password": "next-password"}
    assert browser.post(PASSWORD, headers={**page, **foreign}, json=change).status_code == 403
    assert browser.post(PASSWORD, headers=RESTORE, json=change).status_code in (401, 403)
    assert browser.get(ACCOUNT, headers=page).is_success


def test_password_change_rotates_session_and_revokes_other_devices(browser):
    info, first = register(browser)
    first["Cookie"] = browser.get(ACCOUNT, headers=first).request.headers["cookie"]
    browser.cookies.clear()  # 同一用户的第二个浏览器独立登录。
    login = browser.post(SESSION, headers=RESTORE, json=CREDENTIALS)
    second = {HEADER: login.json()["session_id"]}
    assert browser.get(ACCOUNT, headers=first).is_success
    change = {"current_password": "wrong-password", "new_password": "test-pass-02"}
    assert browser.post(PASSWORD, headers=second, json=change).status_code == 401
    assert browser.get(ACCOUNT, headers=second).is_success
    change["current_password"] = CREDENTIALS["password"]
    renewed = browser.post(PASSWORD, headers=second, json=change)
    assert renewed.status_code == 200 and renewed.json()["actor"] == info["actor"]
    fresh = {HEADER: renewed.json()["session_id"]}
    assert browser.get(ACCOUNT, headers=fresh).is_success
    assert browser.get(ACCOUNT, headers=first).status_code == 401
    assert browser.get(ACCOUNT, headers=second).status_code == 401
    assert browser.delete(SESSION, headers=fresh).status_code == 204
    assert browser.post(SESSION, headers=RESTORE, json=CREDENTIALS).status_code == 401
    updated = {**CREDENTIALS, "password": change["new_password"]}
    assert browser.post(SESSION, headers=RESTORE, json=updated).json()["actor"] == info["actor"]


def test_database_role_changes_apply_to_active_session_and_survive_restart(tmp_path):
    def check(client, page, admin):
        assert client.get(SESSION, headers=RESTORE).json()["role"] == ("admin" if admin else "user")
        assert client.get(ACCOUNT, headers=page).json()["admin"] is admin
        assert client.get("/api/v1/agents", headers=page).json()["can_manage_shared"] is admin
        assert client.get(ACCOUNT + "?user_id=owner", headers=page).status_code == (
            200 if admin else 403
        )

    with TestClient(create_app(workspace(tmp_path)), base_url=LOCAL) as client:
        info, page = register(client)
        check(client, page, False)
        with database(tmp_path) as db:
            db.execute("INSERT INTO user_roles(user_id,role) VALUES (?, 'admin')", (info["actor"],))
            db.commit()
        check(client, page, True)

    with TestClient(create_app(workspace(tmp_path)), base_url=LOCAL) as restarted:
        restarted.cookies.update(client.cookies)
        check(restarted, page, True)
        with database(tmp_path) as db:
            db.execute("DELETE FROM user_roles WHERE user_id=? AND role='admin'", (info["actor"],))
            db.commit()
        check(restarted, page, False)


def test_password_login_with_one_workspace(tmp_path):
    settings = Settings(
        _env_file=None,
        openai_api_key="offline",
        memory_enabled=False,
        sqlite_db_path=str(tmp_path / "app.db"),
        mcp_filesystem_root=str(tmp_path / "files"),
        connector_access_keys={"local-user": "a" * 20},
    )
    with TestClient(create_app(settings), base_url=LOCAL) as client:
        assert len(client.get(DIRECTORY, headers=RESTORE).json()["workspaces"]) == 1
        assert client.get(MANAGEMENT, headers=auth("a")).json()["tenant"] == "default"
        info, page = register(client, tenant="")
        assert client.get(ACCOUNT, headers=page).json()["actor"] == info["actor"]
        assert client.delete(SESSION, headers=page).status_code == 204
        body = {**CREDENTIALS, "tenant": ""}
        assert client.post(SESSION, headers=RESTORE, json=body).json()["actor"] == info["actor"]
