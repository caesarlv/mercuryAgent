"""用浏览器式的 Cookie jar 验证跨页登录、工作区隔离和退出。"""

import time
from http.cookies import SimpleCookie

import pytest
from fastapi.testclient import TestClient
from test_tenant_workspaces import auth, workspace

from mercury_agent.core.config import Settings
from mercury_agent.main import create_app

SESSION = "/api/v1/session"
ACCOUNT = "/api/v1/connectors"
HEADER = "X-Mercury-Session"
RESTORE = {HEADER: "browser"}
LOCAL = "http://127.0.0.1:8000"
CLOUD = "http://127.0.0.1:18000"


@pytest.fixture
def browser(tmp_path):
    with TestClient(create_app(workspace(tmp_path)), base_url=LOCAL) as client:
        yield client


def login(client, tenant="a", member="owner", *, origin=LOCAL):
    key = auth(tenant, 20 if member == "owner" else 21)
    headers = {**RESTORE, **key, "Origin": origin, "Sec-Fetch-Site": "same-origin"}
    response = client.post(origin + SESSION, headers=headers)
    assert response.status_code == 200, response.text
    info = response.json()
    assert (info["tenant"], info["tenant_name"], info["actor"]) == (tenant, tenant.upper(), member)
    assert info["session_id"] and info["session_id"] != "browser"
    assert key["Authorization"].removeprefix("Bearer ") not in response.text
    assert "no-store" in response.headers["cache-control"]
    return {HEADER: info["session_id"]}


def test_one_login_for_navigation_refresh_and_another_tab(browser):
    assert browser.get(SESSION, headers=RESTORE).status_code == 401
    assert browser.post(SESSION, headers={**RESTORE, **auth("z")}).status_code == 401
    page = login(browser)
    for path in ("/", "/knowledge", "/graph", "/connectors", "/memories", "/admin", "/"):
        html = browser.get(path)
        assert html.status_code == 200 and SESSION in html.text
        assert "cookie" not in html.request.headers
        restored = browser.get(SESSION, headers=RESTORE)
        assert restored.status_code == 200
        assert "no-store" in restored.headers["cache-control"]
        assert restored.json()["session_id"] == page[HEADER]
        assert restored.json()["actor"] == "owner"
        assert "authorization" not in restored.request.headers
    assert browser.get(ACCOUNT, headers=page).json()["tenant"] == "a"
    assert browser.get("/api/v1/knowledge/bases?user_id=owner", headers=page).is_success


def test_https_cookie_and_public_session_id_are_distinct(tmp_path):
    origin = "https://mercury.test"
    with TestClient(create_app(workspace(tmp_path)), base_url=origin) as client:
        before = time.time()
        response = client.post(SESSION, headers={**RESTORE, **auth("a"), "Origin": origin})
        assert response.status_code == 200
        info = response.json()
        week = 7 * 24 * 3600
        assert before + week - 2 <= info["expires_at"] <= time.time() + week + 2
        (cookie,) = SimpleCookie(response.headers["set-cookie"]).values()
        assert cookie["httponly"] and cookie["secure"]
        assert cookie["samesite"].lower() == "strict" and cookie["path"] == "/api/v1/"
        assert not cookie["domain"] and int(cookie["max-age"]) == week
        assert "a" * 20 not in cookie.value
        assert cookie.value not in response.text
        page = {HEADER: info["session_id"]}
        assert client.get(ACCOUNT, headers=page).is_success
        assert client.get(ACCOUNT).status_code in (401, 403)
        client.cookies.clear()
        assert client.get(ACCOUNT, headers=page).status_code == 401


def test_logout_invalidates_server_session_even_with_old_cookie(browser):
    page = login(browser)
    cookie = browser.get(ACCOUNT, headers=page).request.headers["cookie"]
    assert browser.delete(SESSION, headers=page).status_code == 204
    restored = browser.get(SESSION, headers=RESTORE)
    assert restored.status_code == 401 and "cookie" not in restored.request.headers
    assert browser.get(ACCOUNT, headers={**page, "Cookie": cookie}).status_code == 401
    assert browser.get(SESSION, headers={**RESTORE, "Cookie": cookie}).status_code == 401
    assert login(browser) != page


def test_restart_restores_same_session_without_extending_expiry(tmp_path, monkeypatch):
    with TestClient(create_app(workspace(tmp_path)), base_url=LOCAL) as client:
        page = login(client)
        before = client.get(SESSION, headers=RESTORE).json()
    later = time.time() + 3600
    monkeypatch.setattr(time, "time", lambda: later)
    with TestClient(create_app(workspace(tmp_path)), base_url=LOCAL) as restarted:
        restarted.cookies.update(client.cookies)
        restored = restarted.get(SESSION, headers=RESTORE)
        assert restored.status_code == 200 and restored.json() == before
        assert restarted.get(ACCOUNT, headers=page).json()["tenant"] == "a"


def test_server_rejects_replayed_cookie_at_expiry(browser, monkeypatch):
    page = login(browser)
    info = browser.get(SESSION, headers=RESTORE)
    expires_at = info.json()["expires_at"]
    # 显式重放 Cookie，避免浏览器自动清理过期 Cookie 掩盖服务端漏检。
    cookie = {"Cookie": info.request.headers["cookie"]}
    monkeypatch.setattr(time, "time", lambda: expires_at - 1)
    assert browser.get(ACCOUNT, headers={**page, **cookie}).is_success
    monkeypatch.setattr(time, "time", lambda: expires_at)
    assert browser.get(SESSION, headers={**RESTORE, **cookie}).status_code == 401
    assert browser.get(ACCOUNT, headers={**page, **cookie}).status_code == 401


def test_rotating_access_key_invalidates_existing_session(tmp_path):
    with TestClient(create_app(workspace(tmp_path)), base_url=LOCAL) as client:
        page = login(client)
    settings = workspace(tmp_path)
    settings.tenants[0]["keys"]["owner"] = "z" * 20
    with TestClient(create_app(settings), base_url=LOCAL) as restarted:
        restarted.cookies.update(client.cookies)
        assert restarted.get(SESSION, headers=RESTORE).status_code == 401
        assert restarted.get(ACCOUNT, headers=page).status_code == 401
        assert restarted.post(SESSION, headers={**RESTORE, **auth("a")}).status_code == 401
        renewed = restarted.post(SESSION, headers={**RESTORE, **auth("z")})
        assert renewed.status_code == 200 and renewed.json()["session_id"] != page[HEADER]
        assert renewed.json()["actor"] == "owner" and renewed.json()["tenant"] == "a"


def test_changed_account_rejects_stale_tabs_and_preserves_member_permissions(browser):
    old_page = login(browser, "a")
    current_page = login(browser, "b")
    assert old_page != current_page
    # 同名 owner 仍是不同身份。旧标签页禁止读、写、退出新会话。
    assert browser.get(ACCOUNT, headers=old_page).status_code == 401
    bases = "/api/v1/knowledge/bases?user_id=owner"
    data = {"name": "未提交草稿", "semantic": False}
    assert browser.post(bases, headers=old_page, json=data).status_code == 401
    assert browser.delete(SESSION, headers=old_page).status_code == 401
    assert browser.get(bases, headers=current_page).json()["bases"] == []
    wrong = {**current_page, "X-Tenant-ID": "a"}
    assert browser.get(ACCOUNT, headers=wrong).status_code == 401
    member = login(browser, "b", "dev")
    assert browser.get(ACCOUNT, headers=member).json()["actor"] == "dev"
    assert browser.get(ACCOUNT + "?user_id=owner", headers=member).status_code == 403
    assert browser.get(bases, headers=member).status_code == 403


def test_same_host_different_ports_keep_independent_logins(browser):
    local = login(browser)
    assert browser.get(CLOUD + SESSION, headers=RESTORE).status_code == 401
    cloud = login(browser, "b", origin=CLOUD)
    assert browser.get(CLOUD + ACCOUNT, headers=cloud).json()["tenant"] == "b"
    assert browser.get(ACCOUNT, headers=local).json()["tenant"] == "a"
    assert browser.delete(CLOUD + SESSION, headers=cloud).status_code == 204
    assert browser.get(SESSION, headers=RESTORE).json()["session_id"] == local[HEADER]


def test_explicit_bearer_does_not_inherit_cookie_identity(browser):
    page = login(browser)
    assert browser.get(ACCOUNT, headers={**page, **auth("z")}).status_code == 401
    assert browser.get(ACCOUNT, headers=auth("b")).json()["tenant"] == "b"
    assert browser.get(ACCOUNT, headers=page).json()["tenant"] == "a"


def test_foreign_origins_cannot_login_restore_use_or_logout(browser):
    page = login(browser)
    for source in (
        {"Origin": CLOUD},
        {"Origin": "https://foreign.test"},
        {"Sec-Fetch-Site": "cross-site"},
    ):
        headers = {**RESTORE, **source}
        assert browser.post(SESSION, headers={**headers, **auth("b")}).status_code == 403
        assert browser.get(SESSION, headers=headers).status_code == 403
        assert browser.get(ACCOUNT, headers={**page, **source}).status_code == 403
        assert browser.delete(SESSION, headers={**page, **source}).status_code == 403
    assert browser.get(ACCOUNT, headers=page).json()["tenant"] == "a"


def test_single_workspace_with_access_keys(tmp_path):
    settings = Settings(
        _env_file=None,
        openai_api_key="offline",
        memory_enabled=False,
        sqlite_db_path=str(tmp_path / "app.db"),
        mcp_filesystem_root=str(tmp_path / "files"),
        connector_access_keys={"local-user": "a" * 20},
    )
    with TestClient(create_app(settings), base_url=LOCAL) as client:
        assert client.post(SESSION, headers={**RESTORE, **auth("a"), "Origin": LOCAL}).is_success
        info = client.get(SESSION, headers=RESTORE).json()
        assert info["actor"] == "local-user" and not info["tenant"]
        page = {HEADER: info["session_id"]}
        assert client.get(ACCOUNT, headers=page).json()["actor"] == "local-user"
        assert client.delete(SESSION, headers=page).status_code == 204
        assert client.get(ACCOUNT, headers=page).status_code == 401
