"""Local provisioning is opt-in, independent of tenant count and SQL credentials."""

from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from mercury_agent.core.config import Settings
from mercury_agent.infra import local_stores
from mercury_agent.main import create_app


def test_environment_defaults_and_validation(tmp_path, monkeypatch):
    for name in ("APP_ENV", "DATABASE_BACKEND"):
        monkeypatch.delenv(name, raising=False)
    env = tmp_path / ".env"
    assert Settings(_env_file=None).app_env == "prod"
    for name, backend in (("dev", "sqlite"), ("prod", "mysql")):
        env.write_text(f"APP_ENV={name}\n")
        assert Settings(_env_file=env).database_backend == backend
    env.write_text("APP_ENV=deev\n")
    with pytest.raises(ValidationError):
        Settings(_env_file=env)


@pytest.mark.parametrize("mode, count", [("prod", 0), ("dev", 1)])
@pytest.mark.parametrize("tenants", [[], ["north", "south"]])
def test_startup_once_per_root(tmp_path, monkeypatch, mode, count, tenants):
    start = Mock()
    monkeypatch.setattr(local_stores, "_start", start)
    settings = Settings(
        _env_file=None,
        app_env=mode,
        openai_api_key="test",
        memory_enabled=False,
        sqlite_db_path=str(tmp_path / "app.sqlite3"),
        tenants=[dict(id=t, name=t, keys={}, admins=[]) for t in tenants],
    )
    with TestClient(create_app(settings)) as client:
        assert client.get("/health/ready").is_success
        label = "本地开发" if mode == "dev" else "阿里云 ECS"
        assert f'data-environment="{label}"' in client.get("/").text
    assert start.call_count == count


async def test_only_enabled_loopback_services(monkeypatch):
    settings = Settings(
        _env_file=None,
        app_env="dev",
        memory_milvus_uri="http://127.0.0.1:19530",
        graph_enabled=True,
        neo4j_password="test-secret",
    )
    run = Mock()
    monkeypatch.setattr(local_stores.sys, "platform", "darwin")
    monkeypatch.setattr(local_stores.subprocess, "run", run)
    local_stores._start(settings)
    assert [c.args[0][-1].split("/")[-1] for c in run.call_args_list] == ["milvus.sh", "neo4j.sh"]
    assert run.call_args.kwargs["env"]["NEO4J_PASSWORD"] == "test-secret"
    assert "test-secret" not in str(run.call_args.args)
    run.reset_mock()
    for overrides in (
        {"memory_enabled": False, "graph_enabled": False},
        {"memory_milvus_uri": "./lite.db", "neo4j_uri": "bolt://db:7687"},
        {"memory_milvus_uri": "http://remote:19530", "neo4j_uri": "bolt://127.0.0.1:8765"},
    ):
        local_stores._start(settings.model_copy(update=overrides))
    run.assert_not_called()
