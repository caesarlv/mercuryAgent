"""飞书 CLI 工作区的离线验证，只运行测试替身。"""

import asyncio
import os
import stat
import sys
from pathlib import Path

import pytest

from mercury_agent.connectors.feishu_sandbox import cli_workspace


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["help", "im"],
        ["schema", "calendar.calendar.event.get"],
        ["skills", "read", "lark-sheets/SKILL.md"],
        ["version"],
        ["--version"],
        ["im", "+chat-search", "--help"],
        ["docs", "+fetch", "-h"],
    ],
)
def test_reference_commands_get_an_empty_home(tmp_path, monkeypatch, args):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USER", "private")
    monkeypatch.setenv("LOGNAME", "private")
    with cli_workspace(sys.executable, args) as launch:
        root = Path(launch.cwd)
        assert launch.env["HOME"] == launch.env["TMPDIR"] == str(root)
        assert root != tmp_path and not list(root.iterdir())
        assert "private" not in launch.env.values()
        if os.name == "posix":
            assert stat.S_IMODE(root.stat().st_mode) == 0o700
        (root / "cache").write_text("demo")
    assert not root.exists()


@pytest.mark.parametrize("args", [["auth", "status", "--json"], ["im", "+chat-list"]])
def test_auth_and_tool_calls_preserve_login_location_only(tmp_path, monkeypatch, args):
    monkeypatch.setenv("HOME", str(tmp_path))
    for key in ("LARK_APP_SECRET", "OPENAI_API_KEY", "NODE_OPTIONS", "PYTHONPATH", "HTTPS_PROXY"):
        monkeypatch.setenv(key, "secret")
    parent_cwd = Path.cwd()
    parent_env = os.environ.copy()
    with cli_workspace(sys.executable, args) as launch:
        assert launch.env["HOME"] == str(tmp_path)
        assert set(launch.env) <= {"PATH", "TMPDIR", "LANG", "USER", "LOGNAME", "HOME"}
        assert "secret" not in launch.env.values()
        assert launch.env["TMPDIR"] == launch.cwd != str(tmp_path)
        assert launch.argv == (sys.executable, *args)
        assert str(tmp_path) not in repr(launch)
        assert Path.cwd() == parent_cwd and os.environ == parent_env


def test_path_lookup_rejects_cwd_and_relative_directories(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    absolute = tmp_path / "trusted"
    absolute.mkdir()
    for directory in (tmp_path, absolute):
        target = directory / "fake-lark-cli"
        target.write_text("stub")
        target.chmod(0o700)
    monkeypatch.setenv("PATH", os.pathsep.join(["", ".", "trusted", str(absolute)]))
    with cli_workspace("fake-lark-cli", ["help"]) as launch:
        assert launch.argv[0] == str(absolute / "fake-lark-cli")
        assert launch.env["PATH"] == str(absolute)
    with pytest.raises(FileNotFoundError):
        with cli_workspace("missing-cli", ["help"]):
            pytest.fail("找不到 CLI 时不得返回执行参数")


async def test_child_writes_to_its_private_directory_and_parallel_calls_have_no_shared_cwd():
    code = (
        "from pathlib import Path; import os; "
        "assert Path.cwd().samefile(os.environ['TMPDIR']); "
        "Path('output').write_text('demo')"
    )
    with cli_workspace(sys.executable, ["-I", "-c", code]) as first:
        with cli_workspace(sys.executable, ["--help"]) as second:
            assert first.cwd != second.cwd
            process = await asyncio.create_subprocess_exec(
                *first.argv, cwd=first.cwd, env=first.env, stdin=asyncio.subprocess.DEVNULL
            )
            assert await process.wait() == 0
            assert (Path(first.cwd) / "output").read_text() == "demo"
            assert not (Path(second.cwd) / "output").exists()
        assert not Path(second.cwd).exists() and Path(first.cwd).is_dir()
    assert not Path(first.cwd).exists()


@pytest.mark.parametrize("reason", [asyncio.CancelledError, TimeoutError, OSError])
def test_cleanup_survives_cancellation_and_subprocess_failures(tmp_path, reason):
    with pytest.raises(reason):
        with cli_workspace(sys.executable, ["--help"]) as launch:
            root = Path(launch.cwd)
            (root / "nested").mkdir()
            (root / "nested" / "output").write_text("temporary")
            if os.name == "posix":
                (root / "outside").symlink_to(tmp_path, target_is_directory=True)
            raise reason
    assert not root.exists() and tmp_path.exists()
