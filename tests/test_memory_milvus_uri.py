"""Milvus service URLs and Lite paths must be kept distinct."""

import subprocess
from pathlib import Path

import pytest

from mercury_agent.infra import local_milvus
from mercury_agent.infra.memory import _milvus_uri


@pytest.mark.parametrize("url", ["http://127.0.0.1:19530", "https://example.org:19530"])
def test_service_uri_does_not_create_directories(tmp_path: Path, url: str):
    assert _milvus_uri(url, tmp_path) == url
    assert not list(tmp_path.iterdir())


def test_lite_creates_parent_relative_to_project(tmp_path: Path):
    db = tmp_path / "data" / "mem0.db"
    assert _milvus_uri("data/mem0.db", tmp_path) == str(db)
    assert db.parent.is_dir()
    assert _milvus_uri(str(db), tmp_path / "another") == str(db)


def test_start_only_project_milvus(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(local_milvus, "PROJECT_ROOT", tmp_path)
    script = tmp_path / "deploy/milvus.sh"
    script.parent.mkdir()
    script.write_text('echo ready > "$HOME/started"\n')
    marker = tmp_path / "started"
    uri = "http://127.0.0.1:19530"
    assert not local_milvus.is_local_milvus(uri)

    profile = tmp_path / ".colima/mercury/colima.yaml"
    profile.parent.mkdir(parents=True)
    profile.touch()
    for other in ("./data/mem0.db", "https://example.org:19530", "http://127.0.0.1:19531"):
        assert not local_milvus.is_local_milvus(other)
    assert not marker.exists()

    assert local_milvus.is_local_milvus(uri)
    local_milvus.start_local_milvus()
    assert marker.read_text().strip() == "ready"
    script.write_text("exit 1\n")
    with pytest.raises(subprocess.CalledProcessError):
        local_milvus.start_local_milvus()
