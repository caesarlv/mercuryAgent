import pytest
from fastapi.testclient import TestClient

from mercury_agent.core.config import Settings
from mercury_agent.main import create_app


def workspace(tmp_path):
    return Settings(
        _env_file=None,
        openai_api_key="test-local",
        memory_enabled=False,
        sqlite_db_path=str(tmp_path / "data" / "app.db"),
        tenants=[
            {
                "id": t,
                "name": t.upper(),
                "keys": {"owner": t * 20, "dev": t * 21},
                "admins": ["owner"],
            }
            for t in ["a", "b"]
        ],
    )


def auth(t, n=20):
    return {"Authorization": "Bearer " + t * n}


def test_shared_names_separate_data(tmp_path):
    settings = workspace(tmp_path)
    api = "/api/v1/"
    with TestClient(create_app(settings)) as c:
        assert c.get(api + "agents").status_code == 401
        assert c.get(api + "agents", headers={**auth("a"), "X-Tenant-ID": "b"}).status_code == 401
        for t in "ab":
            r = c.get(api + "connectors", headers=auth(t))
            assert r.json()["tenant"] == t
            assert c.get(api + "agents?user_id=dev", headers=auth(t)).status_code == 403
            assert (
                c.get(api + "knowledge/bases?user_id=owner", headers=auth(t)).json()["bases"] == []
            )
            r = c.post(
                api + "knowledge/bases?user_id=owner",
                json={"name": "手册", "semantic": False},
                headers=auth(t),
            )
            assert r.is_success, r.text
            kb = r.json()["id"]
            assert (
                c.get(
                    api + "knowledge/bases/" + kb + "/documents?user_id=owner",
                    headers=auth("b" if t == "a" else "a"),
                ).status_code
                == 404
            )
            a = c.post(
                api + "agents",
                json=dict(
                    name="same",
                    display_name=t,
                    version="1",
                    system_prompt="test",
                    model="offline",
                    runtime_type="deepagents",
                    tool_names=[],
                    skill_names=[],
                    knowledge_base_ids=[kb],
                ),
                headers=auth(t),
            )
            assert a.status_code == 201, a.text
            assert "same" not in c.get(api + "agents", headers=auth(t, 21)).json()["agents"]
    with TestClient(create_app(settings)) as c:
        for t in "ab":
            agent = next(
                a
                for a in c.get(api + "agents", headers=auth(t)).json()["definitions"]
                if a["name"] == "same"
            )
            assert agent["display_name"] == t


def test_ambiguous_token_fails_closed(tmp_path):
    settings = workspace(tmp_path)
    settings.tenants[1]["keys"]["owner"] = "a" * 20
    with pytest.raises(ValueError):
        create_app(settings)


def test_member_access_and_revocation(tmp_path):
    with TestClient(create_app(workspace(tmp_path))) as c:
        path = "/api/v1/knowledge/bases"
        kb = c.post(
            path + "?user_id=owner", headers=auth("a"), json={"name": "部门资料", "semantic": False}
        ).json()["id"]
        base = path + "/" + kb
        admin = base + "/members?user_id=owner"
        read = base + "/graph/insights?user_id=dev"
        assert c.get(read, headers=auth("a", 21)).status_code == 404
        assert c.get(admin, headers=auth("a")).json()["available"] == ["dev"]
        assert (
            c.put(
                admin, headers=auth("a"), json={"member": "bad", "permission": "read"}
            ).status_code
            == 422
        )
        for right in ("read", "write", "remove"):
            assert c.put(
                admin, headers=auth("a"), json={"member": "dev", "permission": right}
            ).is_success
            granted = c.get(path + "?user_id=dev", headers=auth("a", 21)).json()["bases"]
            assert c.get(read, headers=auth("b", 21)).status_code == 404
            if right == "remove":
                assert not granted
                assert c.get(read, headers=auth("a", 21)).status_code == 404
                continue
            assert granted[0]["can_write"] == (right == "write")
            assert c.get(read, headers=auth("a", 21)).is_success
            assert c.get(read + "&history=true", headers=auth("a", 21)).status_code == 403
            assert c.get(base + "/members?user_id=dev", headers=auth("a", 21)).status_code == 403
        assert c.get("/graph/manage").status_code == 200
        assert c.post("/api/v1/skills", headers=auth("a")).status_code == 405
        assert (
            c.get(
                "/api/v1/skills/agents/python-coach/missing/download", headers=auth("a")
            ).status_code
            == 404
        )


def install_example_agents(tmp_path):
    # 这些例子仅用于测试上传、持久化和多租户隔离，不再预装到工作区。
    from mercury_agent.core.config import PROJECT_ROOT

    for tenant in ("a", "b"):
        root = tmp_path / "data" / "tenants" / tenant / "agents"
        root.mkdir(parents=True, exist_ok=True)
        for name in ("python-coach.toml", "writing-coach.toml"):
            (root / name).write_bytes((PROJECT_ROOT / "agent_definitions" / name).read_bytes())


def test_skill_upload_is_scoped_and_immediately_bound(tmp_path, monkeypatch):
    from mercury_agent.infra.tos import TosSkillStorage

    install_example_agents(tmp_path)
    blobs = {}

    async def put(self, key, data):
        blobs[key] = data

    async def get(self, key):
        return blobs[key]

    monkeypatch.setattr(TosSkillStorage, "upload", put)
    monkeypatch.setattr(TosSkillStorage, "download", get)
    url = "/api/v1/skills/agents/"
    with TestClient(create_app(workspace(tmp_path))) as c:
        for t in "ab":
            content = f"---\nname: my-guide\ndescription: {t} 工作流程\n---\n做测试".encode()
            form = dict(
                data={"name": "my-guide"}, files={"file": ("SKILL.md", content, "text/markdown")}
            )
            assert (
                c.post(url + "python-coach/upload", headers=auth(t, 21), **form).status_code == 403
            )
            res = c.post(url + "python-coach/upload", headers=auth(t), **form)
            assert res.status_code == 201, res.text
            assert res.json()["object_key"].startswith(f"tenants/{t}/")
            assert "my-guide" in c.get(url + "python-coach", headers=auth(t)).json()["skill_names"]
            assert (
                c.get(url + "writing-coach/my-guide/download", headers=auth(t)).status_code == 404
            )
            assert c.post(url + "writing-coach/upload", headers=auth(t), **form).status_code == 422
            assert c.post(
                "/api/v1/agents",
                headers=auth(t),
                json=dict(
                    name="second",
                    display_name="测试",
                    version="1",
                    system_prompt="test",
                    model="offline",
                    runtime_type="deepagents",
                    tool_names=[],
                    skill_names=[],
                ),
            ).is_success
            assert c.post(url + "second/upload", headers=auth(t), **form).status_code == 409
        assert len(blobs) == 2
        for t in "ab":
            assert (t + " 工作流程") in c.get(
                url + "python-coach/my-guide/download", headers=auth(t)
            ).text
        assert c.put(url + "python-coach", headers=auth("a"), json={"skill_names": []}).is_success
        assert "my-guide" not in c.get("/api/v1/skills", headers=auth("a")).text
        assert (
            c.put(
                url + "python-coach", headers=auth("a"), json={"skill_names": ["my-guide"]}
            ).status_code
            == 422
        )


def test_workspace_resources(tmp_path):
    from mercury_agent.infra.uploads import ImageStore
    from mercury_agent.tenancy import Tenant, tenant_settings

    s = workspace(tmp_path)
    a, b = [tenant_settings(s, Tenant.model_validate(t)) for t in s.tenants]
    for attr in (
        "sqlite_db_path",
        "mcp_filesystem_root",
        "agent_definitions_dir",
        "memory_milvus_uri",
        "memory_runtime_dir",
        "memory_history_db_path",
        "collection_suffix",
    ):
        assert getattr(a, attr) != getattr(b, attr)
    assert ImageStore(tenant=a.workspace_id)._key("dev", "foo") != ImageStore(
        tenant=b.workspace_id
    )._key("dev", "foo")


def test_provision_no_secret_echo(tmp_path, monkeypatch):
    from mercury_agent.tenancy import Tenant
    from mercury_agent.tenant_admin import manage

    monkeypatch.delenv("TENANTS", raising=False)
    path = tmp_path / ".env"
    path.write_text("MEMORY_ENABLED=false\n")
    manage(path, "create", "north", name="北区", members=["owner", "dev"])
    manage(path, "add", "north", members=["mobile_user"])
    before = Tenant.model_validate(Settings(_env_file=path).tenants[0])
    manage(path, "rotate", "north", members=["dev"])
    manage(path, "revoke", "north", members=["mobile_user"])
    after = Tenant.model_validate(Settings(_env_file=path).tenants[0])
    assert before.keys["dev"] != after.keys["dev"]
    assert before.keys["owner"] == after.keys["owner"]
    assert set(after.keys) == {"owner", "dev"}
    assert path.stat().st_mode & 0o077 == 0
    old = path.read_text()
    with pytest.raises(ValueError):
        manage(path, "revoke", "north", members=["owner"])
    assert path.read_text() == old


def test_session_cannot_be_read_by_another_tenant_or_member(tmp_path):
    install_example_agents(tmp_path)
    with TestClient(create_app(workspace(tmp_path))) as c:
        url = "/api/v1/conversations"
        created = c.post(
            url,
            headers=auth("a"),
            json={"user_id": "owner", "agent_name": "python-coach", "title": "内部会议"},
        )
        assert created.status_code == 201, created.text
        session = url + "/" + created.json()["id"]
        assert c.get(session + "?user_id=owner", headers=auth("a")).is_success
        assert c.get(session + "?user_id=owner", headers=auth("b")).status_code == 404
        assert c.get(session + "?user_id=owner", headers=auth("a", 21)).status_code == 403
        assert c.get(session + "?user_id=dev", headers=auth("a", 21)).status_code == 404
        assert c.get(url + "?user_id=owner", headers=auth("b")).json()["conversations"] == []
        assert c.delete(session + "?user_id=owner", headers=auth("b")).status_code == 404
        assert c.get(session + "?user_id=owner", headers=auth("a")).is_success
