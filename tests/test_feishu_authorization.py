"""通过 FastAPI 和临时 SQLite 测试飞书授权。登录、CLI 与 MCP 均不访问真实服务。"""

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from mercury_agent.connectors.feishu_cli import FeishuCLI, FeishuStatus
from mercury_agent.connectors.feishu_login import FeishuLogin
from mercury_agent.connectors.pool import ConnectionManager
from mercury_agent.core.config import Settings
from mercury_agent.main import create_app

ROOT = "/api/v1/connectors"
LOGIN = f"{ROOT}/feishu/authorize"
CHECK = f"{LOGIN}/check"
CANCEL = f"{LOGIN}/cancel"
GRANT = f"{ROOT}/feishu/grant"
OWNER = "local-user"
ACCOUNT = "a" * 64
OTHER_ACCOUNT = "b" * 64
META = "feishu_document_meta"
INFO = "feishu_spreadsheet_info"
READ = "feishu_spreadsheet_read"
META_SCOPE = "drive:drive.metadata:readonly"
SHEET_SCOPE = "sheets:spreadsheet:read"
USER_SCOPES = frozenset({META_SCOPE, SHEET_SCOPE, "im:chat:read"})
CHALLENGE = {
    "verification_url": "https://accounts.feishu.cn/device/verify?user_code=example",
    "expires_in": 300,
}
ENABLE = {"enabled": True, "user_id": OWNER, "actions": [META]}


@pytest.fixture
def backend(monkeypatch):
    fake = SimpleNamespace(
        login_state="expired",
        login_requests=[],
        checks=[],
        user=FeishuStatus("ready", ACCOUNT, USER_SCOPES),
        app_scopes=USER_SCOPES,
    )

    async def status(self):
        fake.checks.append("status")
        return fake.user

    async def permissions(self, *, account):
        fake.checks.append(("app", account))
        return fake.app_scopes

    async def start(self, scopes):
        fake.login_requests.append(scopes)
        fake.login_state = "pending"
        return dict(CHALLENGE)

    async def check(self):
        fake.checks.append("login")
        return fake.login_state

    async def cancel(self):
        fake.checks.append("cancel")
        fake.login_state = "expired"

    async def forbid(*args, **kwargs):
        pytest.fail("离线授权测试不允许启动 CLI、查询用户资料或访问 MCP")

    monkeypatch.setattr(FeishuLogin, "start", start)
    monkeypatch.setattr(FeishuLogin, "check", check)
    monkeypatch.setattr(FeishuLogin, "cancel", cancel)
    monkeypatch.setattr(FeishuCLI, "status", status)
    monkeypatch.setattr(FeishuCLI, "application_scopes", permissions)
    for method in ("_run", "_start", "invoke"):
        monkeypatch.setattr(FeishuCLI, method, forbid)
    for method in ("list_tools", "invoke"):
        monkeypatch.setattr(ConnectionManager, method, forbid)
    return fake


def _app(tmp_path, **options):
    return create_app(
        Settings(
            _env_file=None,
            openai_api_key="offline",
            memory_enabled=False,
            sqlite_db_path=str(tmp_path / "main.sqlite3"),
            mcp_filesystem_root=str(tmp_path / "files"),
            **options,
        )
    )


@pytest.fixture
def client(tmp_path, backend):
    with TestClient(_app(tmp_path)) as http:
        yield http


def _view(client):
    response = client.get(ROOT)
    assert response.is_success
    assert ACCOUNT not in response.text and OTHER_ACCOUNT not in response.text
    assert CHALLENGE["verification_url"] not in response.text
    return next(item for item in response.json()["items"] if item["name"] == "feishu")


def _conflict(response, code):
    assert response.status_code == 409
    assert response.json()["error"]["code"] == code
    assert ACCOUNT not in response.text and OTHER_ACCOUNT not in response.text
    assert CHALLENGE["verification_url"] not in response.text


def test_login_without_prior_binding_needs_separate_explicit_grant(client, backend):
    backend.user = FeishuStatus("login_required")
    assert not _view(client)["granted"]
    response = client.post(LOGIN, json={"actions": [META, INFO, READ]})
    assert response.is_success and response.json() == CHALLENGE
    assert ("app", None) not in backend.checks
    # 两个表格操作共用读权限，不请求账号已有的其他权限。
    assert backend.login_requests == [frozenset({META_SCOPE, SHEET_SCOPE})]
    assert client.post(CHECK).json() == {"state": "pending"}
    assert not _view(client)["granted"]
    backend.login_state = "completed"
    backend.user = FeishuStatus("ready", ACCOUNT, USER_SCOPES)
    assert client.post(CHECK).json() == {"state": "completed"}
    assert not _view(client)["granted"]
    assert client.put(GRANT, json=ENABLE).is_success
    bound = _view(client)
    assert bound["granted"] and bound["selected_actions"] == [META]
    assert bound["available_actions"] == [META]


def test_login_expiration_cancellation_and_retry_never_create_a_binding(client, backend):
    assert client.post(LOGIN, json={"actions": [META]}).is_success
    backend.login_state = "expired"
    assert client.post(CHECK).json() == {"state": "expired"}
    assert client.post(LOGIN, json={"actions": [META]}).is_success
    assert client.post(CANCEL).json() == {"state": "cancelled"}
    assert "cancel" in backend.checks
    assert client.post(CHECK).json() == {"state": "expired"}
    assert not _view(client)["granted"]


def test_unbound_owner_can_log_in_as_another_account_then_choose_actions(client, backend):
    assert client.post(LOGIN, json={"actions": [META]}).is_success
    backend.login_state = "completed"
    backend.user = FeishuStatus("ready", OTHER_ACCOUNT, USER_SCOPES)
    assert client.post(CHECK).json() == {"state": "completed"}
    item = _view(client)
    assert not item["granted"] and item["cli_status"] != "account_changed"
    assert not item["selected_actions"] and not item["available_actions"]
    assert client.put(GRANT, json=ENABLE).is_success
    assert _view(client)["available_actions"] == [META]


def test_only_same_origin_requests_can_manage_sensitive_login_data(client, backend):
    for headers in ({"Origin": "https://other.invalid"}, {"Sec-Fetch-Site": "cross-site"}):
        for path, body in ((LOGIN, {"actions": [META]}), (CHECK, None), (CANCEL, None)):
            response = client.post(path, json=body, headers=headers)
            assert response.status_code == 403 and response.json()["error"]["code"] == "cross_site"
    assert not backend.login_requests
    for path, body in ((LOGIN, {"actions": [META]}), (CHECK, None), (CANCEL, None)):
        response = client.post(path, json=body, headers={"Origin": "http://testserver"})
        assert response.is_success
        assert response.headers["cache-control"] == "no-store"
        assert response.headers["referrer-policy"] == "no-referrer"


@pytest.mark.parametrize("snapshot", [None, frozenset({SHEET_SCOPE})])
def test_unknown_or_missing_app_permissions_do_not_block_scan(client, backend, snapshot):
    backend.app_scopes = snapshot
    backend.user = FeishuStatus("ready", ACCOUNT, frozenset({SHEET_SCOPE}))
    assert client.put(GRANT, json={**ENABLE, "actions": [META, READ]}).is_success
    assert client.post(f"{ROOT}/feishu/sync").is_success
    assert _view(client)["available_actions"] == [READ]
    assert client.post(LOGIN, json={"actions": [META, READ]}).json() == CHALLENGE
    assert backend.login_requests == [frozenset({META_SCOPE, SHEET_SCOPE})]
    assert _view(client)["available_actions"] == [READ]
    backend.user = FeishuStatus("ready", ACCOUNT, USER_SCOPES)
    backend.login_state = "completed"
    if snapshot is not None:
        _conflict(client.post(CHECK), "app_scope_missing")
        assert _view(client)["available_actions"] == [READ]
    else:
        assert client.post(CHECK).json()["state"] == "completed"


def test_completed_login_rechecks_actual_personal_grant(client, backend):
    assert client.post(LOGIN, json={"actions": [META, INFO]}).is_success
    backend.user = FeishuStatus("ready", ACCOUNT, frozenset({SHEET_SCOPE}))
    backend.login_state = "completed"
    _conflict(client.post(CHECK), "missing_scope")
    assert not _view(client)["granted"]


def test_changed_account_before_or_during_authorization_requires_rebinding(client, backend):
    assert client.put(GRANT, json=ENABLE).is_success
    assert client.post(LOGIN, json={"actions": [READ]}).is_success
    backend.user = FeishuStatus("ready", OTHER_ACCOUNT, USER_SCOPES)
    backend.login_state = "completed"
    _conflict(client.post(CHECK), "account_changed")
    _conflict(client.post(LOGIN, json={"actions": [READ]}), "account_changed")
    _conflict(client.put(GRANT, json=ENABLE), "account_changed")
    assert len(backend.login_requests) == 1
    denied = _view(client)
    assert denied["cli_status"] == "account_changed" and not denied["available_actions"]


def test_invalid_action_lists_and_raw_scopes_are_never_forwarded(client, backend):
    for payload in (
        {},
        {"actions": None},
        {"actions": []},
        {"actions": [META, META]},
        {"actions": [META, "feishu_send_message"]},
        {"actions": [META_SCOPE]},
        {"actions": ["document_meta"]},
        {"actions": ["feishu_cli_execute"]},
        {"actions": ["weather_get_forecast"]},
        {"actions": META},
        {"actions": [META], "scopes": ["im:message:send_as_user"]},
        {"actions": [META], "command": "auth login --domain all"},
    ):
        assert client.post(LOGIN, json=payload).status_code == 422
        body = {"enabled": True, "user_id": OWNER, **payload}
        assert client.put(GRANT, json=body).status_code == 422
    assert not backend.login_requests
    assert not _view(client)["granted"]


def test_same_scope_does_not_enable_unselected_actions_even_after_restart(tmp_path, backend):
    with TestClient(_app(tmp_path)) as client:
        assert client.put(GRANT, json={**ENABLE, "actions": [INFO]}).is_success
        assert _view(client)["available_actions"] == [INFO]
        assert client.post(LOGIN, json={"actions": [READ]}).is_success
        backend.login_state = "completed"
        assert client.post(CHECK).json()["state"] == "completed"
        assert _view(client)["selected_actions"] == [INFO]
    with TestClient(_app(tmp_path)) as client:
        assert _view(client)["available_actions"] == [INFO]
        assert client.put(GRANT, json={**ENABLE, "actions": [READ]}).is_success
        assert _view(client)["available_actions"] == [READ]
        assert client.put(GRANT, json={"enabled": False, "user_id": OWNER}).is_success
        item = _view(client)
        assert (
            not item["granted"] and not item["available_actions"] and not item["selected_actions"]
        )


def test_selected_actions_intersect_with_personal_and_app_scopes(client, backend):
    backend.user = FeishuStatus("ready", ACCOUNT, frozenset({META_SCOPE}))
    assert client.put(GRANT, json={**ENABLE, "actions": [META, INFO]}).is_success
    view = _view(client)
    assert set(view["selected_actions"]) == {META, INFO}
    assert view["available_actions"] == [META]
    backend.user = FeishuStatus("ready", ACCOUNT, USER_SCOPES)
    backend.app_scopes = frozenset({SHEET_SCOPE})
    assert client.post(f"{ROOT}/feishu/sync").is_success
    view = _view(client)
    assert view["app_scopes_checked"]
    assert set(view["selected_actions"]) == {META, INFO}
    assert view["available_actions"] == [INFO]
    assert client.put(GRANT, json=ENABLE).is_success
    narrowed = _view(client)
    assert narrowed["selected_actions"] == [META]
    assert not narrowed["available_actions"] and not narrowed["available_tools"]


def test_other_admin_and_nonadmin_owner_cannot_manage_cli_login(tmp_path, backend):
    owner_key = "offline-test-owner-key-01"
    second_key = "offline-test-other-key-02"
    with TestClient(_app(tmp_path)) as client:
        other = client.post(
            "/api/v1/users", json={"username": "ops", "display_name": "测试管理员"}
        ).json()["id"]
    app = _app(
        tmp_path,
        connector_access_keys={OWNER: owner_key, other: second_key},
        connector_admins=(other,),
    )
    with TestClient(app) as client:
        assert client.post(LOGIN, json={"actions": [META]}).status_code == 401
        for key in (owner_key, second_key):
            client.headers.update({"Authorization": f"Bearer {key}"})
            assert client.post(LOGIN, json={"actions": [META]}).status_code == 403
            assert client.post(CHECK).status_code == 403
            assert client.post(CANCEL).status_code == 403
            assert client.put(GRANT, json=ENABLE).status_code == 403
        assert not backend.login_requests
        assert "status" not in backend.checks
