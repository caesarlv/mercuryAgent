"""用替身授权服务验证 PKCE、持久化与撤权，不读取用户环境或访问公网。"""

import asyncio
import base64
import hashlib
import sqlite3
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from cryptography.fernet import Fernet
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import SecretStr, ValidationError

from mercury_agent.api.v1.routes.connector_auth import router
from mercury_agent.connectors.context import as_user
from mercury_agent.connectors.credentials import CredentialError, CredentialVault, OAuthConfig

_SETTINGS = {
    "authorization_url": "https://id.example.com/authorize",
    "token_url": "https://id.example.com/token",
    "client_id": "mercury",
    "redirect_uri": "http://127.0.0.1:8000/api/v1/connectors/oauth/callback",
    "scopes": ["mail.read", "mail.search"],
    "resource": "https://mcp.example.com/mail",
}
CONFIG = OAuthConfig(**_SETTINGS)


def _vault(path, handler):
    return CredentialVault(
        path, Fernet.generate_key().decode(), transport=httpx.MockTransport(handler)
    )


def _start(vault, config=CONFIG):
    url = vault.start("mail", "alice", config)
    return parse_qs(urlsplit(url).query)


def _success(**fields):
    return httpx.Response(
        200, json={"token_type": "Bearer", "access_token": "sample.access", **fields}
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"token_url": "http://id.example.com/token"},
        {"authorization_url": "https://id.example.com/?redirect_uri=evil"},
        {"redirect_uri": "http://other.example.com/callback"},
        {"redirect_uri": "http://127.0.0.1@other.example.com/callback"},
        {"token_auth_method": "client_secret_basic"},
        {"client_secret": "not-for-none", "token_auth_method": "none"},
        {"scopes": ["read write"]},
    ],
)
def test_reject_invalid_endpoints_and_client_config(changes):
    with pytest.raises(ValidationError):
        OAuthConfig(**(_SETTINGS | changes))


async def test_bearer_isolated_encrypted_and_revocable(tmp_path):
    db = tmp_path / "tokens.db"
    key = Fernet.generate_key().decode()
    vault = CredentialVault(db, None)
    assert not vault.enabled
    with pytest.raises(CredentialError, match="密钥"):
        vault.put("mail", "alice", "secret")
    vault = CredentialVault(db, key)
    token = "fake.bearer.Access-Token"
    vault.put("mail", "alice", token, audience="https://example.com/mcp")
    vault.put("mail", "bob", "bob-token")
    assert token.encode() not in db.read_bytes()
    assert vault.has("mail", "alice")
    restored = CredentialVault(db, key)
    data = await restored.get("mail", "alice", audience="https://example.com/mcp")
    assert data[0] == token and data[1]
    with pytest.raises(CredentialError):
        await restored.get("mail", "alice", audience="https://other.example.com/mcp")
    with pytest.raises(CredentialError):
        await restored.get("mail", "alice", CONFIG)
    with pytest.raises(CredentialError):
        await restored.get("drive", "alice")
    with pytest.raises(CredentialError):
        restored.put("mail", "alice", "invalid\nX-Header: yes")
    with pytest.raises(CredentialError, match="解密"):
        await CredentialVault(db, Fernet.generate_key().decode()).get("mail", "alice")
    vault.put("mail", "alice", "newer")
    assert (await restored.get("mail", "alice"))[1] != data[1]
    vault.revoke_user("alice")
    assert not restored.has("mail", "alice")
    assert (await restored.get("mail", "bob"))[0] == "bob-token"


async def test_pkce_once_refresh_rotation_and_isolation(tmp_path):
    db = tmp_path / "tokens.db"
    forms = []

    async def handler(request):
        assert str(request.url) == CONFIG.token_url
        form = parse_qs(request.content.decode())
        assert form["client_id"] == ["mercury"]
        assert form["resource"] == [CONFIG.resource]
        assert "authorization" not in request.headers
        forms.append(form)
        await asyncio.sleep(0)
        if len(forms) == 1:
            assert form["code"] == ["fake.code"]
            assert form["redirect_uri"] == [CONFIG.redirect_uri]
            verifier = form["code_verifier"][0].encode()
            challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier).digest())
            assert challenge.rstrip(b"=").decode() == query["code_challenge"][0]
            assert verifier not in db.read_bytes()
            return _success(expires_in=1, refresh_token="first-refresh")
        assert form["grant_type"] == ["refresh_token"]
        if len(forms) == 2:
            assert form["refresh_token"] == ["first-refresh"]
            return _success(
                access_token="second.access", expires_in=3600, refresh_token="second-refresh"
            )
        assert form["refresh_token"] == ["second-refresh"]
        return _success(access_token="third.access", expires_in=3600)

    vault = _vault(db, handler)
    query = _start(vault)
    assert query["code_challenge_method"] == ["S256"]
    assert query["scope"] == ["mail.read mail.search"]
    state = query["state"][0]
    assert state.encode() not in db.read_bytes()
    assert await vault.callback("fake.code", state, {"mail": CONFIG}) == ("mail", "alice")
    with pytest.raises(CredentialError):
        await vault.callback("fake.code", state, {"mail": CONFIG})
    with pytest.raises(CredentialError):
        await vault.get("mail", "bob", CONFIG)
    with pytest.raises(CredentialError):
        await vault.get("mail", "alice")
    changed = OAuthConfig(**(_SETTINGS | {"client_id": "other"}))
    with pytest.raises(CredentialError):
        await vault.get("mail", "alice", changed)
    refreshed = await asyncio.gather(*(vault.get("mail", "alice", CONFIG) for _ in range(12)))
    assert len(set(refreshed)) == 1 and refreshed[0][0] == "second.access"
    assert len(forms) == 2
    assert b"first-refresh" not in db.read_bytes() and b"second.access" not in db.read_bytes()
    # 人为调整有效期，确保刷新时使用轮换后的 refresh_token。
    with vault._db(write=True) as conn:
        row = conn.execute("SELECT * FROM connector_credentials").fetchone()
        payload = vault._open(row, row["revision"])
        vault._save(conn, "mail", "alice", {**payload, "expires_at": 0})
    assert (await vault.get("mail", "alice", CONFIG))[0] == "third.access"


async def test_expired_replaced_and_issuer_mismatch_state(tmp_path):
    def unexpected(request):
        pytest.fail("校验失败时不应发起网络请求")

    db = tmp_path / "tokens.db"
    vault = _vault(db, unexpected)
    config = OAuthConfig(**_SETTINGS, issuer="https://id.example.com")
    old = _start(vault, config)["state"][0]
    state = _start(vault, config)["state"][0]
    for value, settings, issuer in [
        (old, config, config.issuer),
        (state, CONFIG, None),
        (state, config, None),
        (state, config, "https://wrong.example.com"),
    ]:
        with pytest.raises(CredentialError):
            await vault.callback("fake", value, {"mail": settings}, issuer=issuer)
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE connector_oauth_states SET expires_at=0")
    with pytest.raises(CredentialError):
        await vault.callback("fake", state, {"mail": config}, issuer=config.issuer)


@pytest.mark.parametrize("stage", ["callback", "refresh"])
async def test_revoke_during_provider_request_never_revives_token(tmp_path, stage):
    async def handler(request):
        if stage == "callback" or b"grant_type=refresh_token" in request.content:
            vault.revoke("mail", "alice")
        return _success(expires_in=1, refresh_token="first-refresh")

    vault = _vault(tmp_path / "tokens.db", handler)
    state = _start(vault)["state"][0]
    with pytest.raises(CredentialError):
        await vault.callback("sample", state, {"mail": CONFIG})
        await vault.get("mail", "alice", CONFIG)
    assert not vault.has("mail", "alice")


@pytest.mark.parametrize("method", ["client_secret_basic", "client_secret_post"])
async def test_confidential_client_and_sanitized_provider_errors(tmp_path, method):
    config = OAuthConfig(**_SETTINGS, client_secret="fake-secret", token_auth_method=method)
    assert "fake-secret" not in repr(config)
    attempts = 0

    async def handler(request):
        nonlocal attempts
        attempts += 1
        if method == "client_secret_basic":
            assert request.headers["authorization"].startswith("Basic ")
            assert b"fake-secret" not in request.content
        else:
            assert b"client_secret=fake-secret" in request.content
        return httpx.Response(
            302, headers={"Location": "https://other.example.com/token"}, text="fake-secret"
        )

    vault = _vault(tmp_path / "tokens.db", handler)
    state = _start(vault, config)["state"][0]
    with pytest.raises(CredentialError) as captured:
        await vault.callback("sample", state, {"mail": config})
    assert "fake-secret" not in str(captured.value)
    assert not vault.has("mail", "alice") and attempts == 1


_BASE = "/api/v1/connectors"


@pytest.fixture
async def api(tmp_path):
    app = FastAPI()
    app.include_router(router, prefix=_BASE)
    service = SimpleNamespace(
        settings=SimpleNamespace(
            connector_access_keys={"alice": SecretStr("a"), "bob": SecretStr("b")}
        ),
        vault=_vault(tmp_path / "tokens.db", lambda request: _success()),
        oauth_configs={"mail": CONFIG},
        remotes={
            "mail": SimpleNamespace(url=CONFIG.resource, oauth=CONFIG),
            "docs": SimpleNamespace(url="https://mcp.example.com/docs", oauth=None),
        },
        require_grant=Mock(),
        invalidate=AsyncMock(),
    )
    app.state.connectors = service

    @app.exception_handler(CredentialError)
    async def format_error(request, exc):
        return JSONResponse({"code": exc.code, "message": exc.message}, status_code=exc.status)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8000"
    ) as browser:
        yield browser, service


async def test_oauth_browser_binding_and_callback(api):
    browser, service = api
    with as_user("alice"):
        response = await browser.post(_BASE + "/mail/oauth/start")
    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "no-store"
    assert "HttpOnly" in response.headers["set-cookie"]
    assert "samesite=lax" in response.headers["set-cookie"].lower()
    state = parse_qs(urlsplit(response.json()["url"]).query)["state"][0]
    oauth_url = CONFIG.redirect_uri + "?state=" + state + "&code=sample"
    cookies = httpx.Cookies(browser.cookies)
    browser.cookies.clear()
    assert (await browser.get(oauth_url)).status_code == 400
    assert not service.vault.has("mail", "alice")
    browser.cookies.update(cookies)
    # 回调参数即使带有另一个用户 ID 也不会影响实际绑定身份。
    result = await browser.get(oauth_url + "&user_id=bob")
    assert result.status_code == 200 and result.json() == {"server": "mail", "authorized": True}
    assert not browser.cookies
    assert service.vault.has("mail", "alice") and not service.vault.has("mail", "bob")
    token, _ = await service.vault.get("mail", "alice", CONFIG, audience=CONFIG.resource)
    assert token == "sample.access"
    with pytest.raises(CredentialError):
        await service.vault.get("mail", "alice", CONFIG, audience="https://another.example.com")
    service.invalidate.assert_awaited_once_with("mail", "alice")
    assert (await browser.get(oauth_url)).status_code == 400


async def test_manual_credentials_require_access_and_no_secrets_in_errors(api):
    browser, service = api
    path = _BASE + "/docs/credential"
    data = {"token": "test-token"}
    assert (await browser.put(path, json=data)).status_code == 401
    with as_user("alice"):
        assert (await browser.put(_BASE + "/mail/credential", json=data)).status_code == 409
        assert (await browser.post(_BASE + "/docs/oauth/start")).status_code == 409
        invalid = await browser.put(path, json={**data, "user_id": "bob"})
        assert invalid.status_code == 422 and "test-token" not in invalid.text
        bound = await browser.put(path, json=data)
        assert bound.status_code == 200 and "test-token" not in bound.text
        assert (await service.vault.get("docs", "alice", audience=service.remotes["docs"].url))[
            0
        ] == "test-token"
        assert (await browser.delete(path)).status_code == 200
        assert not service.vault.has("docs", "alice")
        assert service.invalidate.await_count == 2
        service.settings.connector_access_keys.clear()
        assert (await browser.put(path, json=data)).status_code == 403
        assert (await browser.get(CONFIG.redirect_uri)).status_code == 403


async def test_oauth_check_grant_again_after_start(api):
    browser, service = api
    with as_user("alice"):
        response = await browser.post(_BASE + "/mail/oauth/start")
    state = parse_qs(urlsplit(response.json()["url"]).query)["state"][0]
    service.require_grant.side_effect = CredentialError(403, "no_grant", "该授权已被管理员移除")
    result = await browser.get(CONFIG.redirect_uri, params={"state": state, "code": "sample"})
    assert result.status_code == 403
    assert not service.vault.has("mail", "alice")
    service.invalidate.assert_not_awaited()
