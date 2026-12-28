"""Grant platform authority only through the DB. Administrative APIs never switch identities."""

from datetime import datetime

from fastapi.testclient import TestClient
from test_password_accounts import (
    CREDENTIALS,
    REGISTER,
    TENANTS,
    apply_for_account,
    database,
    login_password,
    register,
)
from test_tenant_workspaces import auth, workspace
from test_web_sessions import ACCOUNT, HEADER, LOCAL, RESTORE, SESSION

from mercury_agent.main import create_app

ROOT = "/api/v1/management"


def promote(tmp_path, actor):
    with database(tmp_path) as db:
        db.execute("INSERT INTO user_roles(user_id,role) VALUES(?,'super_admin')", (actor,))
        db.commit()


def test_review_is_tenant_scoped_and_rejection_survives_restart(tmp_path):
    admin = auth("a")
    members = TENANTS + "/a/members"

    def applicant(client, state, count):
        overview = client.get(ROOT, headers=admin).json()
        assert overview["tenants"][0]["pending_count"] == count
        response = client.get(members, headers=admin)
        assert "password_hash" not in response.text and CREDENTIALS["password"] not in response.text
        rows = {m["username"]: m for m in response.json()["members"]}
        assert rows["owner"]["registration_status"] == "approved"
        member = rows["alice"]
        assert member["registration_status"] == state
        assert member["enabled"] is (state == "approved")
        assert datetime.fromisoformat(member["submitted_at"]).tzinfo
        if state != "pending":
            assert datetime.fromisoformat(member["reviewed_at"]).tzinfo
        return members + "/" + member["id"]

    with TestClient(create_app(workspace(tmp_path)), base_url=LOCAL) as c:
        body = apply_for_account(c)
        path = applicant(c, "pending", 1)
        for other in (auth("b"), auth("a", 21)):
            assert c.get(members, headers=other).status_code == 403
            assert c.patch(path, headers=other, json={"review": "approve"}).status_code == 403
        for change in ({"enabled": True}, {"enabled": False}, {"review": "reopen"}):
            assert c.patch(path, headers=admin, json=change).status_code == 409
        mixed = {"review": "approve", "enabled": True}
        assert c.patch(path, headers=admin, json=mixed).status_code == 422
        assert c.patch(path, headers=admin, json={"review": "accept"}).status_code == 422
        assert c.patch(path, headers=admin, json={"review": "reject"}).status_code == 200
        assert applicant(c, "rejected", 0) == path

    with TestClient(create_app(workspace(tmp_path)), base_url=LOCAL) as c:
        result = c.post(SESSION, headers=RESTORE, json=body)
        assert (
            result.status_code == 403 and result.json()["error"]["code"] == "registration_rejected"
        )
        wrong = {**body, "password": "incorrect"}
        assert c.post(SESSION, headers=RESTORE, json=wrong).status_code == 401
        assert c.post(REGISTER, headers=RESTORE, json=body).status_code == 409
        for change in ({"enabled": True}, {"review": "approve"}, {"review": "reject"}):
            assert c.patch(path, headers=admin, json=change).status_code == 409
        assert c.patch(path, headers=admin, json={"review": "reopen"}).status_code == 200
        assert applicant(c, "pending", 1) == path
        assert c.post(SESSION, headers=RESTORE, json=body).status_code == 403
        assert c.patch(path, headers=admin, json={"review": "approve"}).status_code == 200
        assert applicant(c, "approved", 0) == path
        for action in ("approve", "reject", "reopen"):
            assert c.patch(path, headers=admin, json={"review": action}).status_code == 409
        _, page = login_password(c, body)
        assert c.patch(path, headers=admin, json={"enabled": False}).is_success
        assert c.get(ACCOUNT, headers=page).status_code == 401
        assert c.patch(path, headers=admin, json={"review": "approve"}).status_code == 409
        assert c.patch(path, headers=admin, json={"enabled": True}).is_success
        login_password(c, body)


def test_scope_and_member_permissions(tmp_path):
    with TestClient(create_app(workspace(tmp_path)), base_url=LOCAL) as c:
        info, page = register(c)
        assert c.get(ROOT, headers=page).status_code == 403
        assert (
            c.post(
                REGISTER, headers=RESTORE, json={**CREDENTIALS, "role": "super_admin"}
            ).status_code
            == 422
        )
        assert len(c.get(ROOT, headers=auth("a")).json()["tenants"]) == 1
        assert c.post(TENANTS, headers=auth("a"), json={"id": "z", "name": "Z"}).status_code == 403
        assert c.get(TENANTS + "/b/members", headers=auth("a")).status_code == 403
        assert (
            c.patch(
                TENANTS + "/a/members/dev", headers=auth("a"), json={"role": "admin"}
            ).status_code
            == 403
        )
        promote(tmp_path, info["actor"])
        assert c.get(SESSION, headers=RESTORE).json()["role"] == "super_admin"
        assert len(c.get(ROOT, headers=page).json()["tenants"]) == 2
        own = TENANTS + "/a/members/" + info["actor"]
        assert c.patch(own, headers=page, json={"role": "user"}).status_code == 403
        assert c.patch(TENANTS + "/a", headers=page, json={"enabled": False}).status_code == 409
        member = TENANTS + "/b/members/dev"
        assert c.patch(member, headers=page, json={"role": "super_admin"}).status_code == 422
        assert c.patch(member, headers=page, json={"role": "admin"}).is_success
        assert c.get(ACCOUNT, headers=auth("b", 21)).json()["admin"]
        assert not c.get(ACCOUNT, headers=auth("a", 21)).json()["admin"]
        assert c.patch(member, headers=auth("b"), json={"enabled": False}).status_code == 403
        assert c.patch(member, headers=page, json={"role": "user"}).is_success
        assert not c.get(ACCOUNT, headers=auth("b", 21)).json()["admin"]
        assert c.patch(member, headers=auth("b"), json={"enabled": False}).is_success
        assert c.get(ACCOUNT, headers=auth("b", 21)).status_code == 401
        assert c.patch(member, headers=auth("b"), json={"enabled": True}).is_success
        assert c.get(ACCOUNT, headers=auth("b", 21)).is_success
        assert c.patch(TENANTS + "/b/members/owner", headers=page, json={"role": "user"}).is_success
    with TestClient(create_app(workspace(tmp_path)), base_url=LOCAL) as c:
        assert c.get(ROOT, headers=auth("b")).status_code == 403


def test_tenant_lifecycle_and_internal_knowledge(tmp_path):
    tenant = TENANTS + "/trial"
    with TestClient(create_app(workspace(tmp_path)), base_url=LOCAL) as c:
        info, page = register(c)
        promote(tmp_path, info["actor"])
        body = {"id": "trial", "name": "新团队", "registration_open": False}
        response = c.post(TENANTS, headers=page, json=body)
        assert response.status_code == 201, response.text
        assert c.post(TENANTS, headers=page, json=body).status_code == 409
        assert c.post(TENANTS, headers=page, json={**body, "id": "x/bad"}).status_code == 422
        assert c.get(tenant + "/members", headers=page).json()["members"] == []
        assert (
            c.post(REGISTER, headers=RESTORE, json={**CREDENTIALS, "tenant": "trial"}).status_code
            == 403
        )
        assert c.patch(
            tenant, headers=page, json={"registration_open": True, "name": "试用团队"}
        ).is_success
        # 新租户还没有管理员，第一名申请人也要由平台审核并单独授予角色。
        credentials = apply_for_account(c, tenant="trial")
        assert c.get(ROOT, headers=page).json()["tenants"][-1]["pending_count"] == 1
        (candidate,) = c.get(tenant + "/members", headers=page).json()["members"]
        path = tenant + "/members/" + candidate["id"]
        assert c.patch(path, headers=page, json={"role": "admin"}).status_code == 409
        assert c.patch(path, headers=page, json={"enabled": True}).status_code == 409
        assert c.patch(path, headers=page, json={"review": "approve"}).status_code == 200
        super_cookies = dict(c.cookies)
        c.cookies.clear()
        trial, trial_page = login_password(c, credentials)
        assert trial["actor"] == candidate["id"]
        assert trial["tenant_name"] == "试用团队"
        trial_cookies = dict(c.cookies)
        assert c.get(ROOT, headers=trial_page).status_code == 403
        catalog = c.get("/api/v1/agents", headers=trial_page).json()
        assert [a["name"] for a in catalog["definitions"]] == ["web-search-agent"]
        assert catalog["default_agent"] == "web-search-agent"
        assert c.get(ACCOUNT, headers=trial_page).json()["actor"] == trial["actor"]
        c.cookies.clear()
        c.cookies.update(super_cookies)
        assert c.patch(
            tenant + "/members/" + trial["actor"], headers=page, json={"role": "admin"}
        ).is_success
        assert c.patch(tenant, headers=page, json={"enabled": False}).is_success
        assert (
            c.post(SESSION, headers=RESTORE, json={**CREDENTIALS, "tenant": "trial"}).status_code
            >= 400
        )
    with TestClient(create_app(workspace(tmp_path)), base_url=LOCAL) as c:
        c.cookies.update(super_cookies)
        assert c.get(ROOT, headers=page).json()["tenants"][-1]["enabled"] is False
        assert c.patch(tenant, headers=page, json={"enabled": True}).is_success
        c.cookies.clear()
        c.cookies.update(trial_cookies)
        assert c.get(SESSION, headers=RESTORE).status_code == 401
        c.cookies.clear()
        session = c.post(SESSION, headers=RESTORE, json={**CREDENTIALS, "tenant": "trial"}).json()
        assert session["role"] == "admin"
        me = c.get(ROOT, headers={HEADER: session["session_id"]}).json()
        assert me["tenants"] == [
            {
                "id": "trial",
                "name": "试用团队",
                "registration_open": True,
                "enabled": True,
                "pending_count": 0,
            }
        ]
